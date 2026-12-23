"""
Sector momentum rotation across the nine original Select Sector SPDRs, 1999-2026
==============================================================================
Idea: industry momentum (Moskowitz-Grinblatt 1999). Each month hold the top-k sectors by
trailing total return, skipping the most recent month, equal weight.

Protocol
  * Data: Yahoo v8 chart adjusted closes (total return) for XLB XLE XLF XLI XLK XLP XLU XLV
    XLY and SPY; FRED DTB3 for T-bills. Cached under experiments/ideas_lib/data/ (gitignored).
    Complete months only (through 2026-11).
  * Signal at month-end t: return from month-end t-1-L to t-1 (skip one month). It is known a
    month before the trade, so trading at the close of month-end t is not look-ahead.
  * Grid: L in {3, 6, 12} months, k in {2, 3, 4}. Chosen by in-sample net excess Sharpe over
    holding months 2000-02 .. 2012-12 (the first month every grid point is live, so all nine
    are compared on the same window). Out of sample: holding months 2013-01 .. 2026-11.
  * Costs: 10 bp per side on turnover, measured against drifted weights. The equal-weight
    benchmark pays the same on its monthly rebalance. SPY buy & hold pays nothing.
  * Significance (OOS): paired stationary bootstrap of Sharpe(strategy) - Sharpe(EW 9);
    alpha vs SPY with a Newey-West t; random-sector placebo (k random sectors each month,
    2000 draws, gross vs gross); the repo's p_value_test. Break-even cost vs EW.

Run: python experiments/sector_momentum/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib import yahoo_chart  # noqa: E402
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import metrics, nw_tstat, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.rotation import (equal_weights, momentum_score, month_end, monthly_rf,  # noqa: E402
                                random_topk_gross, rebalance_returns, topk_weights)
from ideas_lib.seasonality import daily_rf  # noqa: E402

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
IS = ("2000-02-01", "2012-12-31")
OOS = ("2013-01-01", "2026-11-30")
LAST = "2026-11-30"
COST = 0.0010  # per side
LOOKBACKS, KS = (3, 6, 12), (2, 3, 4)
N_PLACEBO = 2000
OUT = HERE / "results"


def load():
    px = yahoo_chart.adj_closes(SECTORS + ["SPY"]).loc[:LAST]
    px = px.loc["1998-12-22":].dropna()
    rf_d = daily_rf(fred("DTB3"), px.index)
    px_m = month_end(px)
    rets = px_m.pct_change().iloc[1:]
    rf_m = monthly_rf(rf_d).reindex(rets.index).fillna(0.0)
    return px_m, rets, rf_m


def run(px_m, rets, L, k, cost=COST):
    w = topk_weights(momentum_score(px_m[SECTORS], L, 1), k)
    return rebalance_returns(w, rets[SECTORS], cost), w


def fmt(name, m):
    return (f"  {name:26s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}")


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    px_m, rets, rf = load()
    print(f"Sector SPDRs month-end total returns {rets.index[0].date()} -> {rets.index[-1].date()} "
          f"({len(rets)} months); cost {COST * 1e4:.0f} bp per side; Sharpe over DTB3, 12 periods/yr")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    ew = rebalance_returns(equal_weights(rets[SECTORS]), rets[SECTORS], COST)
    spy = rets["SPY"]

    # ── 1. in-sample grid ──────────────────────────────────────────────────
    grid = {}
    print("\n=== 1. In-sample (holding 2000-02..2012-12) net excess Sharpe, lookback L x top k ===")
    for L in LOOKBACKS:
        for k in KS:
            r, _ = run(px_m, rets, L, k)
            grid[(L, k)] = metrics(r.net.loc[sl["IS"]], rf, 12)["Sharpe"]
    gs = pd.Series(grid).unstack()
    gs.index.name, gs.columns.name = "L months", "top k"
    print(gs.round(2).to_string())
    print(f"  EW-9 IS Sharpe {metrics(ew.net.loc[sl['IS']], rf, 12)['Sharpe']:.2f}; "
          f"SPY IS Sharpe {metrics(spy.loc[sl['IS']], rf, 12)['Sharpe']:.2f}")
    best = max(grid, key=grid.get)
    L, k = best
    print(f"Chosen on IS only: L = {L} months, top k = {k} (IS Sharpe {grid[best]:.2f})")
    res = {"chosen": {"lookback_months": L, "k": k}, "is_grid_sharpe": {f"L{a},k{b}": v for (a, b), v in grid.items()}}

    strat, w = run(px_m, rets, L, k)

    # ── 2. performance ─────────────────────────────────────────────────────
    print("\n=== 2. Performance (net) ===")
    perf = {}
    for per in ("IS", "OOS"):
        s, e, b = strat.loc[sl[per]], ew.loc[sl[per]], spy.loc[sl[per]]
        r_f = rf.loc[sl[per]]
        ms, me, mb = metrics(s.net, r_f, 12), metrics(e.net, r_f, 12), metrics(b, r_f, 12)
        ms["turnover_per_year"] = float(s.turnover.mean() * 12)
        me["turnover_per_year"] = float(e.turnover.mean() * 12)
        sd = sharpe_diff_bootstrap(s.net - r_f, e.net - r_f, 12, n_boot=2000, seed=1)
        a_spy = ols_alpha(s.net - r_f, b - r_f, 12)
        a_ew = ols_alpha(s.net - r_f, e.net - r_f, 12)
        diff_t = nw_tstat(s.net - e.net)
        pv = st.p_value_test((s.net - r_f).to_numpy(), n_permutations=2000, periods_per_year=12, random_state=1)
        # break-even cost per side vs EW: mean gross edge / extra turnover
        g_edge = float((s.gross - e.gross).mean())
        d_turn = float((s.turnover - e.turnover).mean())
        be = g_edge / d_turn if g_edge > 0 and d_turn > 0 else None
        print(f"[{per}] holding {s.index[0].date()} -> {s.index[-1].date()} ({len(s)} months)")
        print(fmt(f"Top-{k} momentum L={L}", ms) + f"  turnover {ms['turnover_per_year']:.1f}x/yr")
        print(fmt("Equal weight 9 (monthly)", me) + f"  turnover {me['turnover_per_year']:.2f}x/yr")
        print(fmt("SPY buy & hold", mb))
        print(f"  Sharpe strat - EW = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        print(f"  monthly net strat - EW: mean {diff_t['mean'] * 1e4:+.1f} bp, NW t={diff_t['t']:.2f} (p={diff_t['p_one_sided']:.3f})")
        print(f"  alpha vs SPY {a_spy['alpha_ann']:+.2%}/yr beta {a_spy['beta']:.2f} NW t={a_spy['alpha_t']:.2f} "
              f"(p={a_spy['alpha_p_one_sided']:.3f}); alpha vs EW {a_ew['alpha_ann']:+.2%}/yr t={a_ew['alpha_t']:.2f}")
        print(f"  repo p_value_test on strat excess: p={pv['p_value']:.4f}")
        print(f"  break-even cost per side vs EW: " + (f"{be * 1e4:.0f} bp" if be else "n/a (no gross edge over EW)"))
        perf[per] = {"strategy": ms, "equal_weight": me, "spy": mb, "sharpe_diff_vs_ew": sd,
                     "net_minus_ew_monthly": diff_t, "alpha_vs_spy": a_spy, "alpha_vs_ew": a_ew,
                     "p_value_test": pv, "breakeven_cost_per_side_vs_ew": be}
    res["performance"] = perf

    # ── 3. OOS random-sector placebo ───────────────────────────────────────
    s = strat.loc[sl["OOS"]]
    r_f = rf.reindex(s.index).to_numpy()
    R = rets[SECTORS].reindex(s.index)
    null = random_topk_gross(R, k, N_PLACEBO, np.random.default_rng(7))

    def sh(x):
        ex = x - r_f
        return ex.mean(axis=-1) / ex.std(axis=-1, ddof=1) * np.sqrt(12)

    actual = float(sh(s.gross.to_numpy()))
    nsh = sh(null)
    pl = {"actual_gross_ex_sharpe": actual, "null_median": float(np.median(nsh)),
          "null_95pct": float(np.quantile(nsh, 0.95)), "p_value": float((np.sum(nsh >= actual) + 1) / (N_PLACEBO + 1))}
    print(f"\n=== 3. OOS placebo: {k} random sectors each month ({N_PLACEBO} draws, gross) ===")
    print(f"  actual gross excess Sharpe {actual:.2f} vs placebo median {pl['null_median']:.2f}, "
          f"95th pct {pl['null_95pct']:.2f}; p={pl['p_value']:.4f}")
    res["oos_placebo"] = pl

    # ── 4. robustness (information only) ───────────────────────────────────
    print("\n=== 4. OOS robustness (information only, nothing here chose anything) ===")
    rob = {"oos_grid_sharpe": {}, "cost_sweep": {}, "subperiods": {}}
    og = {}
    for LL in LOOKBACKS:
        for kk in KS:
            r, _ = run(px_m, rets, LL, kk)
            og[(LL, kk)] = metrics(r.net.loc[sl["OOS"]], rf, 12)["Sharpe"]
    ogs = pd.Series(og).unstack()
    ogs.index.name, ogs.columns.name = "L months", "top k"
    print("  OOS net excess Sharpe, every grid point:")
    print(ogs.round(2).to_string())
    print(f"  EW-9 OOS Sharpe {perf['OOS']['equal_weight']['Sharpe']:.2f}; SPY {perf['OOS']['spy']['Sharpe']:.2f}")
    rob["oos_grid_sharpe"] = {f"L{a},k{b}": v for (a, b), v in og.items()}
    rob["is_oos_rank_corr"] = float(pd.Series(grid).rank().corr(pd.Series(og).rank()))
    print(f"  IS-vs-OOS grid rank corr {rob['is_oos_rank_corr']:.2f}")
    for c in (0, 10, 25, 50):
        r, _ = run(px_m, rets, L, k, c / 1e4)
        mm = metrics(r.net.loc[sl["OOS"]], rf, 12)
        rob["cost_sweep"][c] = mm
        print(f"  cost {c:2d} bp/side: CAGR {mm['CAGR']:.1%}  Sharpe {mm['Sharpe']:.2f}")
    for lab, (a, b) in {"2013-2019": ("2013-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", OOS[1])}.items():
        m1 = metrics(strat.net.loc[a:b], rf, 12)
        m2 = metrics(ew.net.loc[a:b], rf, 12)
        m3 = metrics(spy.loc[a:b], rf, 12)
        rob["subperiods"][lab] = {"strategy": m1, "equal_weight": m2, "spy": m3}
        print(f"  {lab}: strat CAGR {m1['CAGR']:.1%} Sharpe {m1['Sharpe']:.2f} | EW {m2['CAGR']:.1%} / "
              f"{m2['Sharpe']:.2f} | SPY {m3['CAGR']:.1%} / {m3['Sharpe']:.2f}")
    held = (w.loc["2012-12-31":"2026-10-31"] > 0).mean().sort_values(ascending=False)
    rob["oos_share_of_months_held"] = held.round(3).to_dict()
    print("  share of OOS months each sector was held: " + ", ".join(f"{t} {v:.0%}" for t, v in held.items()))
    res["robustness"] = rob
    res["data"] = {**yahoo_chart.cache_info(SECTORS + ["SPY"]), **cache_info(["DTB3"])}
    res["settings"] = {"IS_holding": IS, "OOS_holding": OOS, "cost_per_side": COST, "skip_months": 1,
                       "grid": {"lookback": LOOKBACKS, "k": KS}}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
