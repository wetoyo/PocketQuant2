"""
Volatility-managed SPY (Moreira-Muir 2017), 1993-2026
=====================================================
Idea: when recent realized volatility is high, cut equity exposure; when it is low, lever up.
Vol is persistent but the equity premium barely rises with it, so scaling exposure by
target / trailing vol should raise the Sharpe ratio (Moreira & Muir, JF 2017).

Protocol
  * Data: Yahoo v8 chart adjusted closes for SPY (total return), FRED DTB3 for T-bills.
    Cached under experiments/ideas_lib/data/ (gitignored). Complete months only (to 2026-11).
  * Weight = (TARGET / trailing vol) ** power, clipped to [0, 1.5]. TARGET = 15% is fixed ex
    ante (roughly the long-run S&P 500 vol before 1993), not tuned. Rest in T-bills; weight
    above 1 borrows at T-bill + 50 bp/yr.
  * Execution: vol is measured through the close of day D; the trade fills at the close of
    D+1. Weights drift between trades. Costs 2 bp per side on what trades.
  * Grid (in-sample only): vol window {21, 63, 126} days x power {1 (inverse vol),
    2 (inverse variance)} x rebalance {monthly, daily with a 0.10 no-trade band} = 12.
    Chosen by IS net excess Sharpe over 1994-01..2009-12 (every grid point live).
    Out of sample: 2010-01..2026-11, never used for any choice.
  * Benchmarks: SPY buy & hold; and SPY at a constant weight equal to the strategy's own
    average weight over the same period ("same average exposure"), rebalanced monthly.
  * Significance (OOS): Moreira-Muir alpha (monthly strategy excess on SPY excess, Newey-West
    t); paired bootstrap of the Sharpe difference vs buy & hold; random-timing placebos
    (repo timing_test circular shift of the daily weight, and a shuffle of the monthly
    average weights, 2000 draws each, gross).

Run: python experiments/vol_managed_spy/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib import yahoo_chart  # noqa: E402
from ideas_lib.exposure import (period_end_days, schedule, simulate_exposure, trailing_vol,  # noqa: E402
                                vol_target_weight)
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import metrics, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402

IS = ("1994-01-01", "2009-12-31")
OOS = ("2010-01-01", "2026-11-30")
LAST = "2026-11-30"
TARGET, CAP = 0.15, 1.5
COST = 0.0002          # per side
SPREAD = 0.0050        # borrow spread over T-bills for weight > 1
BAND = 0.10
GRID = list(product((21, 63, 126), (1, 2), ("monthly", "daily_band")))
N_PLACEBO = 2000
OUT = HERE / "results"


def load():
    px = yahoo_chart.chart("SPY")["adjclose"].loc[:LAST]
    r = px.pct_change().dropna()
    rf = daily_rf(fred("DTB3"), r.index)
    return r, rf


def targets(r, window, power, rebalance):
    w = vol_target_weight(trailing_vol(r, window), TARGET, CAP, power)
    if rebalance == "monthly":
        w = w.reindex(period_end_days(r.index, "M"))
    return schedule(w, r.index, lag=1)


def run(r, rf, window, power, rebalance, cost=COST, spread=SPREAD):
    band = BAND if rebalance == "daily_band" else 0.0
    return simulate_exposure(targets(r, window, power, rebalance), r, rf, cost, spread, band)


def constant(r, rf, weight, start, cost=COST, spread=SPREAD):
    """Constant weight from ``start``, rebalanced monthly (weight 1 never needs rebalancing)."""
    days = period_end_days(r.index, "M")
    dec = pd.Series(weight, index=days[days >= pd.Timestamp(start)])
    first = r.index[r.index >= pd.Timestamp(start)][0]
    dec.loc[first] = weight
    return simulate_exposure(schedule(dec.sort_index(), r.index, lag=0), r, rf, cost, spread)


def monthly(x):
    return (1 + x).groupby(x.index.to_period("M")).prod() - 1


def fmt(name, m, extra=""):
    return (f"  {name:30s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}{extra}")


def shuffle_months_placebo(w, ex, n, seed=3):
    """Gross excess Sharpe with each month's average weight reassigned to a random month."""
    rng = np.random.default_rng(seed)
    per = w.index.to_period("M")
    mw = w.groupby(per).mean()
    ex_np = ex.to_numpy()
    codes = pd.Index(mw.index).get_indexer(per)

    def sh(x):
        return x.mean() / x.std(ddof=1) * np.sqrt(252)

    actual = sh(mw.to_numpy()[codes] * ex_np)
    null = np.array([sh(rng.permutation(mw.to_numpy())[codes] * ex_np) for _ in range(n)])
    return {"actual_gross_ex_sharpe": float(actual), "null_median": float(np.median(null)),
            "null_95pct": float(np.quantile(null, 0.95)),
            "p_value": float((np.sum(null >= actual) + 1) / (n + 1))}


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    r, rf = load()
    ex = r - rf
    print(f"SPY daily total returns {r.index[0].date()} -> {r.index[-1].date()} ({len(r)} days); DTB3 cash; "
          f"target vol {TARGET:.0%}, cap {CAP}x, cost {COST * 1e4:.0f} bp/side, borrow T-bill+{SPREAD * 1e4:.0f} bp")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. in-sample grid ──────────────────────────────────────────────────
    runs = {g: run(r, rf, *g) for g in GRID}
    grid = {g: metrics(runs[g].net.loc[sl["IS"]], rf.loc[sl["IS"]])["Sharpe"] for g in GRID}
    print("\n=== 1. In-sample (1994-2009) net excess Sharpe, grid ===")
    for g in GRID:
        print(f"  window {g[0]:3d}  power {g[1]}  {g[2]:10s}  Sharpe {grid[g]:.3f}  "
              f"avg weight {runs[g].w.loc[sl['IS']].mean():.2f}")
    best = max(grid, key=grid.get)
    bh_is = metrics(constant(r, rf, 1.0, r.index[0]).net.loc[sl["IS"]], rf.loc[sl["IS"]])["Sharpe"]
    print(f"Chosen on IS only: window {best[0]}, power {best[1]}, {best[2]} (IS Sharpe {grid[best]:.3f}; "
          f"SPY buy & hold IS Sharpe {bh_is:.3f})")
    res = {"chosen": {"window": best[0], "power": best[1], "rebalance": best[2]},
           "is_grid_sharpe": {f"{a},{b},{c}": v for (a, b, c), v in grid.items()}}

    sim = runs[best]
    bh = constant(r, rf, 1.0, r.index[0])

    # ── 2. IS and OOS performance ──────────────────────────────────────────
    print("\n=== 2. Performance (net; Sharpe is over T-bills, 252 days) ===")
    perf = {}
    for per in ("IS", "OOS"):
        s, b, f = sim.loc[sl[per]], bh.loc[sl[per]], rf.loc[sl[per]]
        avg_w = float(s.w.mean())
        same = constant(r, rf, avg_w, s.index[0]).loc[sl[per]]
        m_s, m_b, m_e = metrics(s.net, f), metrics(b.net, f), metrics(same.net, f)
        turnover = float(s.turnover.sum() / m_s["Years"])
        sm, bm = monthly(s.net - f), monthly(b.net - f)
        alpha = ols_alpha(sm, bm, 12)
        sd = sharpe_diff_bootstrap(s.net - f, b.net - f, 252, n_boot=1000, seed=1)
        sd_e = sharpe_diff_bootstrap(s.net - f, same.net - f, 252, n_boot=1000, seed=2)
        timing = st.timing_test(s.w, ex.loc[sl[per]], n_permutations=N_PLACEBO, random_state=1)
        shuf = shuffle_months_placebo(s.w, ex.loc[sl[per]], N_PLACEBO)
        print(f"[{per}] {s.index[0].date()} -> {s.index[-1].date()}")
        print(fmt("Vol-managed (chosen)", m_s, f"  avg w {avg_w:.2f}, w>1 {float((s.w > 1).mean()):.0%} of days, "
                                                f"turnover {turnover:.1f}x/yr"))
        print(fmt("SPY buy & hold", m_b))
        print(fmt(f"SPY constant {avg_w:.2f}x", m_e))
        print(f"  Moreira-Muir alpha (monthly, vs SPY excess): {alpha['alpha_ann']:+.2%}/yr, beta {alpha['beta']:.2f}, "
              f"NW t={alpha['alpha_t']:.2f} (one-sided p={alpha['alpha_p_one_sided']:.4f})")
        print(f"  Sharpe VM - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), boot p={sd['p_one_sided']:.3f}; "
              f"vs same-exposure: {sd_e['diff']:+.2f}, boot p={sd_e['p_one_sided']:.3f}")
        print(f"  random timing (gross): circular-shift p={timing['p_value']:.4f}; "
              f"shuffled-months p={shuf['p_value']:.4f} (actual {shuf['actual_gross_ex_sharpe']:.2f} vs null median "
              f"{shuf['null_median']:.2f}, 95th {shuf['null_95pct']:.2f})")
        perf[per] = {"vol_managed": m_s, "buy_hold": m_b, "same_exposure": m_e, "avg_weight": avg_w,
                     "share_days_levered": float((s.w > 1).mean()), "turnover_per_yr": turnover,
                     "borrow_cost_per_yr": float(s.borrow.sum() / m_s["Years"]),
                     "cost_per_yr": float(s.cost.sum() / m_s["Years"]), "mm_alpha": alpha,
                     "sharpe_diff_vs_bh": sd, "sharpe_diff_vs_same_exposure": sd_e,
                     "timing_test": timing, "shuffled_months_placebo": shuf}
    res["performance"] = perf

    # ── 3. OOS robustness (information only) ───────────────────────────────
    print("\n=== 3. OOS robustness (information only; nothing here was used to choose) ===")
    o, fo = sl["OOS"], rf.loc[sl["OOS"]]
    rob = {"costs": {}, "subperiods": {}, "oos_grid": {}}
    for c, sp in ((0, 0), (2, 50), (5, 150), (10, 300)):
        m = metrics(run(r, rf, *best, cost=c / 1e4, spread=sp / 1e4).net.loc[o], fo)
        rob["costs"][f"{c}bp_side_{sp}bp_borrow"] = m
        print(f"  cost {c:2d} bp/side, borrow +{sp:3d} bp: CAGR {m['CAGR']:.1%}  Sharpe {m['Sharpe']:.2f}  MaxDD {m['MaxDD']:.1%}")
    for lab, (a, b_) in {"2010-2019": ("2010-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", LAST)}.items():
        ms = metrics(sim.net.loc[a:b_], rf.loc[a:b_])
        mb = metrics(bh.net.loc[a:b_], rf.loc[a:b_])
        rob["subperiods"][lab] = {"vol_managed": ms, "buy_hold": mb}
        print(f"  {lab}: VM CAGR {ms['CAGR']:.1%} Sharpe {ms['Sharpe']:.2f} MaxDD {ms['MaxDD']:.1%} | "
              f"B&H CAGR {mb['CAGR']:.1%} Sharpe {mb['Sharpe']:.2f} MaxDD {mb['MaxDD']:.1%}")
    print("  OOS net Sharpe of every grid point:")
    for g in GRID:
        mo = metrics(runs[g].net.loc[o], fo)
        al = ols_alpha(monthly(runs[g].net.loc[o] - fo), monthly(bh.net.loc[o] - fo), 12)
        rob["oos_grid"][f"{g[0]},{g[1]},{g[2]}"] = {"Sharpe": mo["Sharpe"], "alpha_t": al["alpha_t"]}
        print(f"    window {g[0]:3d} power {g[1]} {g[2]:10s} Sharpe {mo['Sharpe']:.2f}  MM alpha t {al['alpha_t']:+.2f}")
    is_rank = pd.Series(grid).rank()
    oos_rank = pd.Series({g: rob["oos_grid"][f"{g[0]},{g[1]},{g[2]}"]["Sharpe"] for g in GRID}).rank()
    rob["is_oos_rank_corr"] = float(is_rank.corr(oos_rank))
    rob["chosen_oos_rank"] = int(oos_rank.rank(ascending=False)[best])
    print(f"  chosen ranks {rob['chosen_oos_rank']}/{len(GRID)} OOS; IS-vs-OOS rank corr {rob['is_oos_rank_corr']:.2f}")
    res["robustness"] = rob
    res["data"] = {"yahoo": yahoo_chart.cache_info(["SPY"]), "fred": cache_info(["DTB3"])}
    res["settings"] = {"IS": IS, "OOS": OOS, "target_vol": TARGET, "cap": CAP, "cost_per_side": COST,
                       "borrow_spread": SPREAD, "band": BAND, "execution": "decision close D, trade close D+1"}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
