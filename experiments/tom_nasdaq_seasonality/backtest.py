"""
Turn-of-the-month (TOM) seasonality on the NASDAQ Composite, 1971-2026
======================================================================
Idea: equity returns bunch up around the turn of the month (pension/payroll flows, window
dressing; Ariel 1987, Lakonishok-Smidt 1988). Hold the index only over the last N trading
days of each month plus the first M of the next, and T-bills (DTB3) otherwise.

Protocol
  * Data: FRED NASDAQCOM (daily price index, no dividends) and DTB3, keyless, cached.
  * Window (N, M) chosen on 1971-1999 ONLY (grid N, M in 0..5, 35 combos), by in-sample
    excess Sharpe after 10 bp round-trip costs. 2000-2026 is out of sample and was not used
    to choose anything.
  * Execution: buy at the close before the first window day, sell at the close of the last.
    The trading calendar is known in advance, so no look-ahead. 10 bp per round trip base.
  * Dividends: assumed 1%/yr accrued daily on the index (both strategy and buy & hold);
    price-only numbers are shown too.
  * Significance (OOS): Newey-West t-stat of in-window minus out-of-window daily excess
    return; random-window placebo (same number of contiguous days per month at random
    positions, 2000 draws, gross); the repo's timing_test (circular shift) and p_value_test;
    paired bootstrap of the Sharpe difference vs buy & hold.

Run: python experiments/tom_nasdaq_seasonality/backtest.py  (prints; writes results/results.json)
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
from ideas_lib.perf import bonferroni, metrics, nw_tstat, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf, random_contiguous_flags, strategy_returns, tom_flags  # noqa: E402

IS = ("1971-03-01", "1999-12-31")
OOS = ("2000-01-01", "2026-11-30")
COST_RT = 0.0010
DIV_YIELD = 0.01
GRID = [(n, m) for n in range(6) for m in range(6) if (n, m) != (0, 0)]
N_PLACEBO = 2000
OUT = HERE / "results"


def load():
    px = fred("NASDAQCOM")
    px = px[px.index < px.index[-1].to_period("M").start_time]  # complete months only
    ret = px.pct_change().dropna()
    ret = ret.loc[IS[0]:]
    rf = daily_rf(fred("DTB3"), ret.index)
    # Calendar days between closes, so the dividend accrues over weekends too.
    days = ret.index.to_series().diff().dt.days.fillna(1).to_numpy()
    div = pd.Series(DIV_YIELD * days / 365.0, index=ret.index)
    return ret, rf, div


def window_stats(asset, rf, flags, cost):
    r = strategy_returns(asset, rf, flags, cost)
    m = metrics(r, rf, 252)
    ex = asset - rf
    m["exposure"] = float(flags.mean())
    m["mean_ex_in_bp"] = float(ex[flags].mean() * 1e4)
    m["mean_ex_out_bp"] = float(ex[~flags].mean() * 1e4)
    return r, m


def in_minus_out_t(asset, rf, flags):
    """Monthly series of (mean excess in-window) - (mean excess out-of-window); NW t-stat."""
    ex = asset - rf
    key = ex.index.to_period("M")
    df = pd.DataFrame({"ex": ex, "in": flags, "k": key})
    g = df.groupby(["k", "in"])["ex"].mean().unstack()
    d = (g[True] - g[False]).dropna()
    return nw_tstat(d)


def placebo(asset, rf, flags, n_draws, seed=7):
    """Random contiguous windows of the same length each month; gross excess Sharpe."""
    rng = np.random.default_rng(seed)
    length = int(round(flags.groupby(flags.index.to_period("M")).sum().median()))
    ex = (asset - rf).to_numpy()

    def sh(f):
        x = np.where(f, ex, 0.0)
        return x.mean() / x.std(ddof=1) * np.sqrt(252)

    actual = sh(flags.to_numpy())
    null = np.array([sh(random_contiguous_flags(asset.index, length, rng).to_numpy()) for _ in range(n_draws)])
    return {"length_days": length, "actual_gross_ex_sharpe": float(actual), "null_median": float(np.median(null)),
            "null_95pct": float(np.quantile(null, 0.95)), "p_value": float((np.sum(null >= actual) + 1) / (n_draws + 1))}


def fmt_row(name, m):
    return (f"  {name:28s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}" + (f"  exposure {m['exposure']:4.0%}" if "exposure" in m else ""))


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    ret_px, rf, div = load()
    ret = ret_px + div
    print(f"NASDAQCOM daily returns {ret.index[0].date()} -> {ret.index[-1].date()} ({len(ret)} days); "
          f"DTB3 for cash; assumed dividend yield {DIV_YIELD:.0%}/yr; cost {COST_RT * 1e4:.0f} bp per round trip")

    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. in-sample grid ──────────────────────────────────────────────────
    a_is, rf_is = ret.loc[sl["IS"]], rf.loc[sl["IS"]]
    grid = {}
    for n, m in GRID:
        f = tom_flags(ret.index, n, m).loc[sl["IS"]]
        _, mm = window_stats(a_is, rf_is, f, COST_RT)
        grid[(n, m)] = mm["Sharpe"]
    gs = pd.Series(grid).unstack()
    gs.index.name, gs.columns.name = "last N", "first M"
    best = max(grid, key=grid.get)
    print("\n=== 1. In-sample (1971-1999) excess Sharpe after costs, grid last N x first M ===")
    print(gs.round(2).to_string())
    print(f"Chosen on IS only: last {best[0]} + first {best[1]} trading days (IS Sharpe {grid[best]:.2f})")

    flags = tom_flags(ret.index, *best)
    res = {"chosen_window": {"last_n": best[0], "first_m": best[1]}, "is_grid_sharpe": {f"{k[0]},{k[1]}": v for k, v in grid.items()}}

    # ── 2. IS and OOS performance ──────────────────────────────────────────
    print("\n=== 2. Performance (Sharpe is over T-bills, 252 days) ===")
    perf = {}
    for per in ("IS", "OOS"):
        a, r_f, f = ret.loc[sl[per]], rf.loc[sl[per]], flags.loc[sl[per]]
        tom_r, m_tom = window_stats(a, r_f, f, COST_RT)
        m_bh = metrics(a, r_f, 252)
        m_px = metrics(ret_px.loc[sl[per]], r_f, 252)
        _, m_tom_px = window_stats(ret_px.loc[sl[per]], r_f, f, COST_RT)
        t_io = in_minus_out_t(a, r_f, f)
        timing = st.timing_test(f.astype(float), a - r_f, n_permutations=2000, random_state=1)
        pv = st.p_value_test((tom_r - r_f), n_permutations=2000, random_state=1)
        sd = sharpe_diff_bootstrap(tom_r - r_f, a - r_f, 252, n_boot=1000, seed=1)
        print(f"[{per}] {a.index[0].date()} -> {a.index[-1].date()}")
        print(fmt_row(f"TOM last{best[0]}+first{best[1]}", m_tom))
        print(fmt_row("Buy & hold (+1% div)", m_bh))
        print(fmt_row("TOM price-only", m_tom_px))
        print(fmt_row("Buy & hold price-only", m_px))
        print(f"  mean daily excess return in window {m_tom['mean_ex_in_bp']:.1f} bp vs out {m_tom['mean_ex_out_bp']:.1f} bp; "
              f"monthly in-minus-out NW t={t_io['t']:.2f} (one-sided p={t_io['p_one_sided']:.4f})")
        print(f"  repo timing_test (circular shift, gross): p={timing['p_value']:.4f}; "
              f"repo p_value_test on TOM excess returns: p={pv['p_value']:.4f}")
        print(f"  Sharpe TOM - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        perf[per] = {"tom": m_tom, "buy_hold": m_bh, "tom_price_only": m_tom_px, "buy_hold_price_only": m_px,
                     "in_minus_out": t_io, "timing_test": timing, "p_value_test": pv, "sharpe_diff_vs_bh": sd}
    perf["IS"]["in_minus_out"]["p_bonferroni_35"] = bonferroni(perf["IS"]["in_minus_out"]["p_one_sided"], len(GRID))
    res["performance"] = perf

    # ── 3. OOS placebo ─────────────────────────────────────────────────────
    a, r_f, f = ret.loc[sl["OOS"]], rf.loc[sl["OOS"]], flags.loc[sl["OOS"]]
    pl = placebo(a, r_f, f, N_PLACEBO)
    print(f"\n=== 3. OOS random-window placebo ({N_PLACEBO} draws, {pl['length_days']} contiguous days/month, gross) ===")
    print(f"  actual gross excess Sharpe {pl['actual_gross_ex_sharpe']:.2f} vs placebo median {pl['null_median']:.2f}, "
          f"95th pct {pl['null_95pct']:.2f}; p={pl['p_value']:.4f}")
    res["oos_placebo"] = pl

    # ── 4. robustness (OOS, information only: nothing here was used to choose) ──
    print("\n=== 4. OOS robustness (information only) ===")
    rob = {"cost_bp_rt": {}, "subperiods": {}, "years_beating_cash": None}
    for c in (0, 10, 20, 40):
        _, mm = window_stats(a, r_f, f, c / 1e4)
        rob["cost_bp_rt"][c] = mm
        print(f"  cost {c:2d} bp RT: CAGR {mm['CAGR']:.1%}  Sharpe(ex) {mm['Sharpe']:.2f}")
    for lab, (s, e) in {"2000-2012": ("2000-01-01", "2012-12-31"), "2013-2026": ("2013-01-01", OOS[1])}.items():
        tr, mm = window_stats(ret.loc[s:e], rf.loc[s:e], flags.loc[s:e], COST_RT)
        mb = metrics(ret.loc[s:e], rf.loc[s:e], 252)
        tio = in_minus_out_t(ret.loc[s:e], rf.loc[s:e], flags.loc[s:e])
        rob["subperiods"][lab] = {"tom": mm, "buy_hold": mb, "in_minus_out": tio}
        print(f"  {lab}: TOM CAGR {mm['CAGR']:.1%} Sharpe {mm['Sharpe']:.2f} | B&H CAGR {mb['CAGR']:.1%} "
              f"Sharpe {mb['Sharpe']:.2f} | in-out t={tio['t']:.2f}")
    tom_r = strategy_returns(a, r_f, f, COST_RT)
    yr = (tom_r - r_f).groupby(tom_r.index.year).sum()
    rob["years_beating_cash"] = f"{int((yr > 0).sum())}/{len(yr)}"
    print(f"  calendar years with positive TOM excess return: {rob['years_beating_cash']}")
    oos_grid = {}
    for n, m in GRID:
        _, mm = window_stats(a, r_f, tom_flags(ret.index, n, m).loc[sl["OOS"]], COST_RT)
        oos_grid[(n, m)] = mm["Sharpe"]
    og = pd.Series(oos_grid).unstack()
    og.index.name, og.columns.name = "last N", "first M"
    print("  OOS excess Sharpe for every grid window (NOT used for selection):")
    print(og.round(2).to_string())
    rob["oos_grid_sharpe"] = {f"{k[0]},{k[1]}": v for k, v in oos_grid.items()}
    rank = pd.Series(oos_grid).rank(ascending=False)[best]
    rank_corr = float(pd.Series(grid).rank().corr(pd.Series(oos_grid).rank()))  # Spearman without scipy
    print(f"  chosen window ranks {int(rank)}/{len(GRID)} out of sample; IS-vs-OOS grid rank corr {rank_corr:.2f}")
    rob["chosen_oos_rank"] = int(rank)
    rob["is_oos_rank_corr"] = rank_corr
    res["robustness"] = rob
    res["data"] = cache_info(["NASDAQCOM", "DTB3"])
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_rt": COST_RT, "div_yield_assumed": DIV_YIELD}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
