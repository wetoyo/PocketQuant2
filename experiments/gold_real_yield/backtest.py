"""
Gold timed by the 10-year TIPS real yield, 2004-2026
====================================================
Idea: gold pays no coupon, so its opportunity cost is the real yield. When the 10y TIPS
yield (FRED DFII10) has been falling, hold gold (GLD); when it has been rising, hold T-bills.

Protocol
  * Data: Yahoo v8 chart adjusted closes for GLD (from 2004-11-18); FRED DFII10 (daily, from
    2003) and DTB3. Cached under experiments/ideas_lib/data/ (gitignored). Data to 2026-11-30.
  * Decision at the close of the last trading day of each week (D). DFII10 for day t is
    published by the Fed (H.15) after the close of t+1, so at D only values dated D-1 or
    earlier are used, and the trade fills at the close of D+1 (one extra day of safety).
    Signal: in gold if DFII10(known at D) - DFII10(known N weeks earlier) < 0.
  * Grid (in-sample only): N in {4, 8, 13, 26, 52} weeks, chosen by net excess Sharpe over
    2004-12..2014-12. Out of sample: 2015-01..2026-11, never used for any choice.
  * Costs: 2 bp per side on each switch. Cash earns DTB3.
  * Benchmarks: GLD buy & hold; GLD at a constant weight equal to the strategy's own average
    exposure, rebalanced monthly.
  * Significance (OOS): Newey-West t of mean weekly GLD excess return in-signal minus
    out-of-signal; paired bootstrap of the Sharpe difference vs buy & hold; the repo's
    timing_test (circular shift of the daily position, 2000 draws, gross).
  * Diagnostic: contemporaneous weekly regression of GLD returns on DFII10 changes, IS vs OOS.

Run: python experiments/gold_real_yield/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib import yahoo_chart  # noqa: E402
from ideas_lib.exposure import (in_minus_out, known_asof, period_end_days, schedule,  # noqa: E402
                                simulate_exposure)
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import metrics, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402

IS = ("2004-12-01", "2014-12-31")
OOS = ("2015-01-01", "2026-11-30")
LAST = "2026-11-30"
COST = 0.0002
NS = (4, 8, 13, 26, 52)
OUT = HERE / "results"


def load():
    px = yahoo_chart.chart("GLD")["adjclose"].loc[:LAST]
    r = px.pct_change().dropna()
    rf = daily_rf(fred("DTB3"), r.index)
    return r, rf, fred("DFII10")


def signal(r, dfii, n_weeks):
    """1.0 (gold) / 0.0 (cash) per weekly decision day, plus the trailing change used."""
    dec = period_end_days(r.index, "W")
    lvl = known_asof(dfii, dec, strictly_before=True)
    chg = lvl - lvl.shift(n_weeks)
    sig = (chg < 0).astype(float).where(chg.notna())
    return sig, chg


def run(r, rf, dfii, n_weeks, cost=COST):
    sig, _ = signal(r, dfii, n_weeks)
    return simulate_exposure(schedule(sig, r.index, lag=1), r, rf, cost)


def constant(r, rf, weight, start, cost=COST):
    days = period_end_days(r.index, "M")
    dec = pd.Series(weight, index=days[days >= pd.Timestamp(start)])
    dec.loc[r.index[r.index >= pd.Timestamp(start)][0]] = weight
    return simulate_exposure(schedule(dec.sort_index(), r.index, lag=0), r, rf, cost)


def weekly(x):
    return (1 + x).groupby(x.index.to_period("W-FRI")).prod() - 1


def fmt(name, m, extra=""):
    return (f"  {name:28s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}{extra}")


def held_vs_not(sim, ex):
    """Weekly GLD excess return in weeks the strategy held gold vs weeks it did not (NW t)."""
    w = sim.w.groupby(sim.index.to_period("W-FRI")).mean()
    return in_minus_out(weekly(ex), w > 0.5)


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    r, rf, dfii = load()
    ex = r - rf
    print(f"GLD daily total returns {r.index[0].date()} -> {r.index[-1].date()} ({len(r)} days); DFII10 "
          f"{dfii.index[0].date()} -> {dfii.index[-1].date()} (t-1 values, trade D+1 close); cost {COST * 1e4:.0f} bp/side")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. in-sample grid ──────────────────────────────────────────────────
    runs = {n: run(r, rf, dfii, n) for n in NS}
    grid = {n: metrics(runs[n].net.loc[sl["IS"]], rf.loc[sl["IS"]])["Sharpe"] for n in NS}
    print("\n=== 1. In-sample (2004-12..2014-12) net excess Sharpe by lookback N weeks ===")
    for n in NS:
        print(f"  N {n:2d}  Sharpe {grid[n]:.3f}  exposure {runs[n].w.loc[sl['IS']].mean():.0%}  "
              f"switches/yr {runs[n].traded.loc[sl['IS']].sum() / 10.1:.1f}")
    best = max(grid, key=grid.get)
    print(f"Chosen on IS only: N = {best} weeks (IS Sharpe {grid[best]:.3f})")
    res = {"chosen": {"n_weeks": best}, "is_grid_sharpe": grid}
    sim = runs[best]
    bh = constant(r, rf, 1.0, r.index[0])

    # ── 2. IS and OOS performance ──────────────────────────────────────────
    print("\n=== 2. Performance (net; Sharpe over T-bills, 252 days) ===")
    perf = {}
    for per in ("IS", "OOS"):
        s, b, f = sim.loc[sl[per]], bh.loc[sl[per]], rf.loc[sl[per]]
        avg_w = float(s.w.mean())
        same = constant(r, rf, avg_w, s.index[0]).loc[sl[per]]
        m_s, m_b, m_e = metrics(s.net, f), metrics(b.net, f), metrics(same.net, f)
        io = held_vs_not(s, ex.loc[sl[per]])
        sd = sharpe_diff_bootstrap(s.net - f, b.net - f, 252, n_boot=1000, seed=1)
        sd_e = sharpe_diff_bootstrap(s.net - f, same.net - f, 252, n_boot=1000, seed=2)
        timing = st.timing_test(s.w, ex.loc[sl[per]], n_permutations=2000, random_state=1)
        print(f"[{per}] {s.index[0].date()} -> {s.index[-1].date()}")
        print(fmt("Gold when real yield falling", m_s, f"  exposure {avg_w:.0%}, switches/yr {s.traded.sum() / m_s['Years']:.1f}"))
        print(fmt("GLD buy & hold", m_b))
        print(fmt(f"GLD constant {avg_w:.2f}x", m_e))
        print(f"  weekly GLD excess when held {io['mean_on'] * 1e4:+.1f} bp vs not held {io['mean_off'] * 1e4:+.1f} bp; "
              f"difference NW t={io['t']:.2f} (one-sided p={io['p_one_sided']:.4f})")
        print(f"  Sharpe timed - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), boot p={sd['p_one_sided']:.3f}; "
              f"vs same exposure {sd_e['diff']:+.2f}, boot p={sd_e['p_one_sided']:.3f}; timing_test (circular shift) p={timing['p_value']:.4f}")
        perf[per] = {"timed": m_s, "buy_hold": m_b, "same_exposure": m_e, "exposure": avg_w,
                     "in_minus_out": io, "sharpe_diff_vs_bh": sd, "sharpe_diff_vs_same_exposure": sd_e,
                     "timing_test": timing}
    res["performance"] = perf

    # ── 3. diagnostic: contemporaneous gold / real-yield relation ──────────
    print("\n=== 3. Diagnostic: weekly GLD excess return on weekly change in DFII10 (same week) ===")
    lvl = known_asof(dfii, period_end_days(r.index, "W"), strictly_before=False)
    d_lvl = lvl.diff()
    d_lvl.index = d_lvl.index.to_period("W-FRI")
    wk = weekly(ex)
    diag = {}
    for per, (a_, b_) in {"IS": IS, "OOS": OOS, "2015-2021": ("2015-01-01", "2021-12-31"),
                          "2022-2026": ("2022-01-01", LAST)}.items():
        df = pd.concat([wk, d_lvl], axis=1, keys=["g", "d"]).dropna()
        df = df[(df.index.start_time >= pd.Timestamp(a_)) & (df.index.start_time <= pd.Timestamp(b_))]
        reg = ols_alpha(df.g, df.d, 52)
        corr = float(df.g.corr(df.d))
        diag[per] = {"gld_return_per_10bp_rise": reg["beta"] * 0.1, "corr": corr, "n": reg["n"]}
        print(f"  {per:10s} GLD {reg['beta'] * 0.1:+.2%} per +10 bp of real yield, corr {corr:+.2f} ({reg['n']} weeks)")
    res["diagnostic_contemporaneous"] = diag

    # ── 4. OOS robustness (information only) ───────────────────────────────
    print("\n=== 4. OOS robustness (information only; nothing here was used to choose) ===")
    o, fo = sl["OOS"], rf.loc[sl["OOS"]]
    rob = {"costs": {}, "subperiods": {}, "oos_grid": {}}
    for c in (0, 2, 10):
        m = metrics(run(r, rf, dfii, best, cost=c / 1e4).net.loc[o], fo)
        rob["costs"][c] = m
        print(f"  cost {c:2d} bp/side: CAGR {m['CAGR']:.1%}  Sharpe {m['Sharpe']:.2f}")
    for lab, (a_, b_) in {"2015-2021": ("2015-01-01", "2021-12-31"), "2022-2026": ("2022-01-01", LAST)}.items():
        ms, mb = metrics(sim.net.loc[a_:b_], rf.loc[a_:b_]), metrics(bh.net.loc[a_:b_], rf.loc[a_:b_])
        rob["subperiods"][lab] = {"timed": ms, "buy_hold": mb}
        print(f"  {lab}: timed CAGR {ms['CAGR']:.1%} Sharpe {ms['Sharpe']:.2f} | B&H CAGR {mb['CAGR']:.1%} Sharpe {mb['Sharpe']:.2f}")
    for n in NS:
        rob["oos_grid"][n] = metrics(runs[n].net.loc[o], fo)["Sharpe"]
        print(f"    N {n:2d}: OOS Sharpe {rob['oos_grid'][n]:.2f}")
    res["robustness"] = rob
    res["data"] = {"yahoo": yahoo_chart.cache_info(["GLD"]), "fred": cache_info(["DFII10", "DTB3"])}
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_per_side": COST,
                       "execution": "decision at last close of week D with DFII10 dated <= D-1; trade close D+1"}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
