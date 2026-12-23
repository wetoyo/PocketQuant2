"""
Credit-spread gate on the NASDAQ Composite, 1987-2026
====================================================
Idea: equity drawdowns tend to come with widening credit spreads. Hold the NASDAQ Composite only
while the Moody's Baa corporate yield minus the 10-year Treasury yield (FRED BAA10Y) is below its
own N-day moving average (spreads tightening or stable); hold T-bills (DTB3) otherwise.

Protocol (all fixed before any out-of-sample number was computed)
  * Data: FRED NASDAQCOM (price index), BAA10Y (daily from 1986-01-02), DTB3; keyless, cached.
  * Rules: "MA63", "MA126", "MA252" = in while spread_t < mean of its last N observations;
    "CHG21" = in while spread_t - spread_{t-21} <= 0 (1-month change as the exit). Picked by
    in-sample excess Sharpe after costs on 1987-02-02..2005-12-30; 2006-01-03..end is out of sample.
  * Execution: the spread at close t (on the bond calendar, forward-filled to stock days) sets the
    position for day t+1 (close t -> close t+1). 10 bp per round trip, half on entry and half on exit.
  * Dividends: 1%/yr assumed on the index for both the strategy and buy-and-hold (as in the TOM study).
  * Significance (OOS): Newey-West t of daily (strategy - buy & hold); NW t of NASDAQ excess return on
    in-days minus out-days; circular-shift placebo (positions rolled by >= 1 year, 2000 draws); the
    repo's timing_test; paired bootstrap of the Sharpe difference.

Run: python experiments/credit_spread_gate/backtest.py  (prints; writes results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.gates import below_ma, not_rising, positions_on, switches  # noqa: E402
from ideas_lib.perf import (bonferroni, circular_shift_placebo, metrics, nw_mean_diff, nw_tstat,  # noqa: E402
                            repo_stats, sharpe_diff_bootstrap)
from ideas_lib.seasonality import daily_rf, strategy_returns  # noqa: E402

IS = ("1987-02-01", "2005-12-31")  # first full month with all four signals (MA252 needs 252 obs from 1986-01-02)
OOS = ("2006-01-01", "2026-12-31")
COST_RT = 0.0010
DIV_YIELD = 0.01
RULES = {"MA63": ("ma", 63), "MA126": ("ma", 126), "MA252": ("ma", 252), "CHG21": ("chg", 21)}
N_PLACEBO = 2000


def signal(spread, rule):
    kind, n = RULES[rule]
    return below_ma(spread, n) if kind == "ma" else not_rising(spread, n)


def load():
    px = fred("NASDAQCOM")
    spread = fred("BAA10Y")
    end = min(px.index[-1], spread.index[-1])
    ret = px.loc[:end].pct_change().dropna().loc[IS[0]:]
    rf = daily_rf(fred("DTB3"), ret.index)
    days = ret.index.to_series().diff().dt.days.fillna(1).to_numpy()
    div = pd.Series(DIV_YIELD * days / 365.0, index=ret.index)
    return ret + div, ret, rf, spread


def run(asset, rf, pos, cost=COST_RT):
    flags = pos.reindex(asset.index).fillna(0).astype(bool)
    r = strategy_returns(asset, rf, flags, cost)
    m = metrics(r, rf, 252)
    m["exposure"] = float(flags.mean())
    m["switches"] = switches(flags.astype(float))
    m["switches_per_year"] = m["switches"] / m["Years"]
    return r, m


def fmt(name, m):
    return (f"  {name:24s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}"
            + (f"  in {m['exposure']:4.0%}  switches {m['switches']} ({m['switches_per_year']:.1f}/yr)"
               if "exposure" in m else ""))


def main():
    st = repo_stats()
    ret, ret_px, rf, spread = load()
    print(f"NASDAQCOM daily returns {ret.index[0].date()} -> {ret.index[-1].date()} ({len(ret)} days); "
          f"BAA10Y {spread.index[0].date()} -> {spread.index[-1].date()}; DTB3 cash; "
          f"{DIV_YIELD:.0%}/yr assumed dividend; cost {COST_RT * 1e4:.0f} bp per round trip")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    all_days = fred("NASDAQCOM").index  # shift on the full stock calendar, then trim to the sample
    pos = {k: positions_on(signal(spread, k), all_days, lag=1).reindex(ret.index) for k in RULES}
    assert all(p.loc[IS[0]:].notna().all() for p in pos.values()), "signal not available at IS start"

    # ── 1. in-sample choice ────────────────────────────────────────────────
    a, r_f = ret.loc[sl["IS"]], rf.loc[sl["IS"]]
    print("\n=== 1. In-sample (1987-2005) after costs; rule picked by excess Sharpe ===")
    print(fmt("Buy & hold", metrics(a, r_f, 252)))
    is_tab = {}
    for k in RULES:
        _, m = run(a, r_f, pos[k].loc[sl["IS"]])
        is_tab[k] = m
        print(fmt(k, m))
    best = max(is_tab, key=lambda k: is_tab[k]["Sharpe"])
    print(f"Chosen on IS only: {best} (IS Sharpe {is_tab[best]['Sharpe']:.2f})")
    res = {"chosen_rule": best, "is_table": is_tab}

    # ── 2. IS / OOS performance and tests ──────────────────────────────────
    print("\n=== 2. Performance and significance ===")
    perf = {}
    for per in ("IS", "OOS"):
        a, r_f, p = ret.loc[sl[per]], rf.loc[sl[per]], pos[best].loc[sl[per]]
        sr, m = run(a, r_f, p)
        mb = metrics(a, r_f, 252)
        _, m_px = run(ret_px.loc[sl[per]], r_f, p)
        mb_px = metrics(ret_px.loc[sl[per]], r_f, 252)
        ex = a - r_f
        d = nw_tstat(sr - a)
        io = nw_mean_diff(ex, p.astype(bool))
        pl = circular_shift_placebo(p, ex, N_PLACEBO, min_shift=252, ppy=252, seed=3)
        tt = st.timing_test(p, ex, n_permutations=N_PLACEBO, random_state=1)
        sd = sharpe_diff_bootstrap(sr - r_f, ex, 252, n_boot=1000, seed=1)
        print(f"[{per}] {a.index[0].date()} -> {a.index[-1].date()}")
        print(fmt(f"Gate {best}", m))
        print(fmt("Buy & hold (+1% div)", mb))
        print(fmt(f"Gate {best} price-only", m_px))
        print(fmt("Buy & hold price-only", mb_px))
        print(f"  daily strategy - B&H: mean {d['mean'] * 1e4:+.2f} bp, NW t={d['t']:.2f} (one-sided p={d['p_one_sided']:.3f})")
        print(f"  NASDAQ excess on in-days {io['mean_in'] * 1e4:+.2f} bp vs out-days {io['mean_out'] * 1e4:+.2f} bp; "
              f"NW t of difference={io['t']:.2f} (one-sided p={io['p_one_sided']:.3f})")
        print(f"  circular-shift placebo (>=1y shifts, gross): Sharpe {pl['actual_sharpe']:.2f} vs null median "
              f"{pl['null_median']:.2f}, 95th {pl['null_95pct']:.2f}; p={pl['p_value']:.3f}; repo timing_test p={tt['p_value']:.3f}")
        print(f"  Sharpe gate - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        perf[per] = {"gate": m, "buy_hold": mb, "gate_price_only": m_px, "buy_hold_price_only": mb_px,
                     "strategy_minus_bh": d, "in_minus_out": io, "shift_placebo": pl, "timing_test": tt,
                     "sharpe_diff_vs_bh": sd}
    perf["IS"]["in_minus_out"]["p_bonferroni_4"] = bonferroni(perf["IS"]["in_minus_out"]["p_one_sided"], len(RULES))
    res["performance"] = perf

    # ── 3. OOS robustness (information only) ───────────────────────────────
    print("\n=== 3. OOS robustness (information only; nothing here was used to choose) ===")
    a, r_f = ret.loc[sl["OOS"]], rf.loc[sl["OOS"]]
    rob = {"all_rules": {}, "cost_bp_rt": {}, "extra_day_lag": None, "subperiods": {}}
    for k in RULES:
        _, m = run(a, r_f, pos[k].loc[sl["OOS"]])
        rob["all_rules"][k] = m
        print(fmt(f"OOS {k}", m))
    for c in (0, 10, 20, 40):
        _, m = run(a, r_f, pos[best].loc[sl["OOS"]], c / 1e4)
        rob["cost_bp_rt"][c] = m
        print(f"  cost {c:2d} bp RT: CAGR {m['CAGR']:.1%}  Sharpe(ex) {m['Sharpe']:.2f}")
    p2 = positions_on(signal(spread, best), all_days, lag=2).reindex(ret.index).loc[sl["OOS"]]
    _, m2 = run(a, r_f, p2)
    rob["extra_day_lag"] = m2
    print(fmt("OOS lag 2 (H.15 delay)", m2))
    for lab, (s, e) in {"2006-2012": ("2006-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
                        "2020-2026": ("2020-01-01", OOS[1])}.items():
        _, m = run(ret.loc[s:e], rf.loc[s:e], pos[best].loc[s:e])
        mb = metrics(ret.loc[s:e], rf.loc[s:e], 252)
        rob["subperiods"][lab] = {"gate": m, "buy_hold": mb}
        print(f"  {lab}: gate CAGR {m['CAGR']:.1%} Sharpe {m['Sharpe']:.2f} MaxDD {m['MaxDD']:.0%} | "
              f"B&H CAGR {mb['CAGR']:.1%} Sharpe {mb['Sharpe']:.2f} MaxDD {mb['MaxDD']:.0%}")
    res["robustness"] = rob
    res["data"] = cache_info(["NASDAQCOM", "BAA10Y", "DTB3"])
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_rt": COST_RT, "div_yield_assumed": DIV_YIELD,
                       "rules": {k: list(v) for k, v in RULES.items()}, "placebo_draws": N_PLACEBO}
    json.dump(res, open(HERE / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
