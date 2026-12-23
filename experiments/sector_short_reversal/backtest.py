"""
Weekly short-term reversal across the nine original Select Sector SPDRs, 1999-2026
==================================================================================
Idea: short-horizon reversal (Lehmann 1990, Lo-MacKinlay 1990). Last week's losing sectors
should beat last week's winners next week, as liquidity-driven price pressure unwinds. This is
the opposite horizon to the monthly sector momentum study (experiments/sector_momentum on an
open branch), which was binned.

Protocol
  * Data: Yahoo v8 chart adjusted closes (total return) for XLB XLE XLF XLI XLK XLP XLU XLV
    XLY and SPY; FRED DTB3 for T-bills. Cached under experiments/ideas_lib/data/ (gitignored).
    Data through 2026-11-30.
  * Decision at the close of the last trading day of each week (D). Score = each sector's
    return over the last L trading days, through D's close. Trades fill at the close of the
    next trading day (D+1) and are held to the following week's D+1 close. A same-close
    (lag 0) version is shown gross, for information only.
  * Portfolios: long-short (+1/k in the k worst sectors, -1/k in the k best; T-bills on the
    collateral; shorts pay 25 bp/yr) and long-only (the k worst sectors) against an
    equal-weight-9 portfolio rebalanced weekly.
  * Grid (in-sample only): L in {5, 10} days x k in {1, 2, 3} = 6, chosen by the long-short
    book's net excess Sharpe over decisions 1999-02..2012-12. Out of sample: decisions
    2013-01..2026-11, never used for any choice.
  * Costs: 2 bp per side on what trades (weights drift between rebalances). Sweep 0-10 bp.
  * Significance (OOS): Newey-West t of the long-short net weekly return and of long-only
    minus equal weight; paired bootstrap of Sharpe(long-only) - Sharpe(EW 9); random-sector
    placebo (random k long / k short each week, 2000 draws, gross vs gross); the repo's
    p_value_test.

Run: python experiments/sector_short_reversal/backtest.py  (prints; writes results/results.json)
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
from ideas_lib.exposure import period_end_days  # noqa: E402
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import metrics, nw_tstat, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402
from ideas_lib.xsection import (period_returns, period_rf, random_k_gross, rank_weights,  # noqa: E402
                                rebalance_returns, trailing_return)

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
IS = ("1999-02-01", "2012-12-31")
OOS = ("2013-01-01", "2026-11-30")
LAST = "2026-11-30"
COST = 0.0002       # per side
SHORT_FEE = 0.0025  # per year on short notional
LOOKBACKS, KS = (5, 10), (1, 2, 3)
N_PLACEBO = 2000
PPY = 52
OUT = HERE / "results"


def load():
    px = yahoo_chart.adj_closes(SECTORS + ["SPY"]).loc["1998-12-22":LAST].dropna()
    rf_d = daily_rf(fred("DTB3"), px.index)
    return px, rf_d


class Book:
    """Period returns for one execution lag."""

    def __init__(self, px, rf_d, lag):
        self.dec = period_end_days(px.index, "W")
        self.rets = period_returns(px, self.dec, lag)
        self.rf = period_rf(rf_d, px.index, self.dec, lag)
        self.px = px
        self.ew = rebalance_returns(pd.DataFrame(1 / 9, index=self.rets.index, columns=SECTORS),
                                    self.rets[SECTORS], self.rf, COST)
        self.spy = rebalance_returns(pd.DataFrame(1.0, index=self.rets.index, columns=["SPY"]),
                                     self.rets[["SPY"]], self.rf, 0.0)

    def run(self, L, k, mode, cost=COST):
        score = trailing_return(self.px[SECTORS], self.dec, L).reindex(self.rets.index)
        w = rank_weights(score, k, mode)
        return rebalance_returns(w, self.rets[SECTORS], self.rf, cost, SHORT_FEE if mode == "long_short" else 0.0)


def fmt(name, m):
    return (f"  {name:30s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}")


def placebo(rets, actual_gross_ex, k, long_short, rf, seed=11):
    rng = np.random.default_rng(seed)
    R = rets.to_numpy() - (0.0 if long_short else rf.to_numpy()[:, None])
    null = random_k_gross(pd.DataFrame(R), k, N_PLACEBO, rng, long_short=long_short)
    sh = null.mean(axis=1) / null.std(axis=1, ddof=1) * np.sqrt(PPY)
    a = actual_gross_ex.mean() / actual_gross_ex.std(ddof=1) * np.sqrt(PPY)
    return {"actual_gross_ex_sharpe": float(a), "null_median": float(np.median(sh)),
            "null_95pct": float(np.quantile(sh, 0.95)), "p_value": float((np.sum(sh >= a) + 1) / (N_PLACEBO + 1))}


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    px, rf_d = load()
    bk = Book(px, rf_d, lag=1)
    print(f"Sector SPDR daily total-return closes {px.index[0].date()} -> {px.index[-1].date()}; "
          f"{len(bk.rets)} weekly holding periods; cost {COST * 1e4:.0f} bp/side, short fee {SHORT_FEE * 1e4:.0f} bp/yr; "
          f"Sharpe over DTB3, 52 periods/yr")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. in-sample grid (long-short book) ───────────────────────────────
    grid, runs = {}, {}
    for L, k in product(LOOKBACKS, KS):
        runs[(L, k)] = bk.run(L, k, "long_short")
        x = runs[(L, k)].loc[sl["IS"]]
        grid[(L, k)] = metrics(x.net, x.rf, PPY)["Sharpe"]
    print("\n=== 1. In-sample (decisions 1999-02..2012-12) long-short net excess Sharpe ===")
    for g, v in grid.items():
        print(f"  L {g[0]:2d} days  k {g[1]}  Sharpe {v:+.3f}  turnover {runs[g].turnover.loc[sl['IS']].mean() * PPY:.0f}x/yr")
    best = max(grid, key=grid.get)
    L, k = best
    print(f"Chosen on IS only: L = {L} days, k = {k} (IS Sharpe {grid[best]:+.3f})")
    res = {"chosen": {"lookback_days": L, "k": k}, "is_grid_sharpe": {f"{a},{b}": v for (a, b), v in grid.items()}}

    ls = runs[best]
    lo = bk.run(L, k, "long_bottom")
    lt = bk.run(L, k, "long_top")
    ls0 = Book(px, rf_d, lag=0).run(L, k, "long_short", cost=0.0)

    # ── 2. IS and OOS performance ──────────────────────────────────────────
    print("\n=== 2. Performance (net) ===")
    perf = {}
    for per in ("IS", "OOS"):
        a, o, t, e, s = (x.loc[sl[per]] for x in (ls, lo, lt, bk.ew, bk.spy))
        rf = a.rf
        m = {n: metrics(x.net, rf, PPY) for n, x in
             (("long_short", a), ("long_worst_k", o), ("long_best_k", t), ("equal_weight_9", e), ("spy", s))}
        t_ls = nw_tstat(a.net - rf)
        t_lo = nw_tstat(o.net - e.net)
        sd = sharpe_diff_bootstrap(o.net - rf, e.net - rf, PPY, n_boot=1000, seed=1)
        pv = st.p_value_test(a.net - rf, n_permutations=2000, periods_per_year=PPY, random_state=1)
        pl_ls = placebo(bk.rets.loc[sl[per], SECTORS], a.gross - rf, k, True, rf)
        pl_lo = placebo(bk.rets.loc[sl[per], SECTORS], o.gross - rf, k, False, rf)
        g0 = ls0.loc[sl[per]]
        m0 = metrics(g0.net, g0.rf, PPY)
        print(f"[{per}] decisions {a.index[0].date()} -> {a.index[-1].date()} ({len(a)} weeks)")
        print(fmt(f"Long-short worst{k}-best{k}", m["long_short"]))
        print(fmt(f"Long worst {k}", m["long_worst_k"]))
        print(fmt(f"Long best {k} (for reference)", m["long_best_k"]))
        print(fmt("Equal weight 9 (weekly)", m["equal_weight_9"]))
        print(fmt("SPY buy & hold", m["spy"]))
        print(f"  long-short net weekly mean {t_ls['mean'] * 1e4:+.1f} bp, NW t={t_ls['t']:.2f} (one-sided p={t_ls['p_one_sided']:.4f}); "
              f"repo p_value_test p={pv['p_value']:.4f}; turnover {a.turnover.mean() * PPY:.0f}x/yr")
        print(f"  long worst-k minus EW: {t_lo['mean'] * 1e4:+.1f} bp/wk, NW t={t_lo['t']:.2f} (p={t_lo['p_one_sided']:.4f}); "
              f"Sharpe diff {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), boot p={sd['p_one_sided']:.3f}")
        print(f"  random-sector placebo (gross): long-short p={pl_ls['p_value']:.4f} (actual {pl_ls['actual_gross_ex_sharpe']:.2f}, "
              f"null 95th {pl_ls['null_95pct']:.2f}); long-only p={pl_lo['p_value']:.4f}")
        print(f"  same-close execution (lag 0, gross, information only): long-short Sharpe {m0['Sharpe']:+.2f}, CAGR {m0['CAGR']:.1%}")
        perf[per] = {**m, "ls_nw": t_ls, "lo_minus_ew_nw": t_lo, "lo_vs_ew_sharpe_diff": sd, "ls_p_value_test": pv,
                     "placebo_long_short": pl_ls, "placebo_long_only": pl_lo, "ls_turnover_per_yr": float(a.turnover.mean() * PPY),
                     "ls_same_close_gross": m0}
    res["performance"] = perf

    # ── 3. OOS robustness (information only) ───────────────────────────────
    print("\n=== 3. OOS robustness (information only; nothing here was used to choose) ===")
    o_sl = sl["OOS"]
    rob = {"costs": {}, "subperiods": {}, "oos_grid": {}}
    for c in (0, 2, 5, 10):
        x = bk.run(L, k, "long_short", cost=c / 1e4).loc[o_sl]
        y = bk.run(L, k, "long_bottom", cost=c / 1e4).loc[o_sl]
        rob["costs"][c] = {"long_short": metrics(x.net, x.rf, PPY), "long_worst_k": metrics(y.net, y.rf, PPY)}
        print(f"  cost {c:2d} bp/side: long-short Sharpe {rob['costs'][c]['long_short']['Sharpe']:+.2f}  "
              f"long-worst-k Sharpe {rob['costs'][c]['long_worst_k']['Sharpe']:.2f}")
    for lab, (a_, b_) in {"2013-2019": ("2013-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", LAST)}.items():
        x = ls.loc[a_:b_]
        tt = nw_tstat(x.net - x.rf)
        rob["subperiods"][lab] = {"long_short": metrics(x.net, x.rf, PPY), "nw": tt}
        print(f"  {lab}: long-short Sharpe {rob['subperiods'][lab]['long_short']['Sharpe']:+.2f}, NW t {tt['t']:+.2f}")
    print("  OOS long-short net Sharpe of every grid point:")
    for g in grid:
        x = runs[g].loc[o_sl]
        rob["oos_grid"][f"{g[0]},{g[1]}"] = metrics(x.net, x.rf, PPY)["Sharpe"]
        print(f"    L {g[0]:2d} k {g[1]}  Sharpe {rob['oos_grid'][f'{g[0]},{g[1]}']:+.2f}")
    res["robustness"] = rob
    res["data"] = {"yahoo": yahoo_chart.cache_info(SECTORS + ["SPY"]), "fred": cache_info(["DTB3"])}
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_per_side": COST, "short_fee": SHORT_FEE,
                       "execution": "decision at last close of week D, trade close D+1, hold one week"}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
