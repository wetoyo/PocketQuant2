"""
Term-spread duration timing: 10y Treasury only when the curve is steep, 1962-2026
================================================================================
Idea: a steep curve means a large term premium / carry, so hold duration then and T-bills
when the curve is flat or inverted (Fama-Bliss 1987, Campbell-Shiller 1991 predictability).

Protocol
  * Data: FRED DGS10 and DTB3, keyless, cached under experiments/ideas_lib/data/fred/.
    Asset: synthetic constant-maturity 10y par bond total return (ideas_lib/bonds.py) minus a
    0.10%/yr wrapper fee while held. Cash: DTB3 accrued act/360 on the prior day's rate.
  * Signal: spread = DGS10 - DTB3. The position for return day t is set at the close of t-1
    using the spread through t-2: H.15 yields for a day are published the next afternoon,
    so that is the latest value known on day t-1. (A one-day-lag version is shown as a
    sensitivity, not used for choices.)
  * Rule grid (in-sample only): spread > 0, 0.5, 1.0, 1.5 pts, or spread > its trailing
    5-year (1260 obs) median. Chosen by net excess Sharpe over 1967-01 .. 1999-12 (the
    median rule needs 5 years of warm-up, so all five are compared on the same window).
    Out of sample: 2000-01 .. 2026-11.
  * Costs: 5 bp per switch (each move into or out of the bond).
  * Significance (OOS): paired stationary bootstrap (mean block 63 days) of Sharpe(timed) -
    Sharpe(always long 10y); circular-shift placebo of the position series (same time in
    market and spell lengths, net of costs, 2000 draws); the repo's timing_test (gross);
    Newey-West alpha vs always-long.

Run: python experiments/term_spread_duration/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.bonds import bond_total_return  # noqa: E402
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import metrics, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf, strategy_returns  # noqa: E402

IS = ("1967-01-01", "1999-12-31")
IS_FULL = ("1962-01-01", "1999-12-31")
OOS = ("2000-01-01", "2026-11-30")
COST_SWITCH = 0.0005
FEE = 0.0010
RULES = ["gt0.0", "gt0.5", "gt1.0", "gt1.5", "gt_5y_median"]
N_PLACEBO = 2000
OUT = HERE / "results"


def load():
    dgs10, dtb3 = fred("DGS10"), fred("DTB3")
    bond = bond_total_return(dgs10, 10.0).loc[:OOS[1]]
    idx = bond.index
    rf = daily_rf(dtb3, idx)
    days = idx.to_series().diff().dt.days.fillna(1).to_numpy()
    bond = bond - FEE * days / 365.25
    both = pd.concat([dgs10, dtb3], axis=1, keys=["y10", "b3"], sort=True).ffill()
    spread = (both.y10 - both.b3).reindex(idx)
    return bond, rf, spread


def positions(spread: pd.Series, rule: str, lag: int = 2) -> pd.Series:
    """True when long the bond on return day t; uses spread data through row t-lag."""
    if rule == "gt_5y_median":
        med = spread.rolling(1260, min_periods=1260).median()
        sig = (spread > med).where(med.notna())
    else:
        sig = (spread > float(rule[2:])).where(spread.notna())
    return sig.shift(lag).fillna(0.0).astype(bool)


def run(bond, rf, flags):
    return strategy_returns(bond, rf, flags, 2 * COST_SWITCH)  # cost_rt/2 per entry and per exit


def fmt(name, m):
    return (f"  {name:26s} CAGR {m['CAGR']:6.2%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}" + (f"  in-market {m['exposure']:4.0%}  switches/yr {m['switches_per_year']:.1f}"
                                          if "exposure" in m else ""))


def strat_metrics(r, rf, f):
    m = metrics(r, rf, 252)
    m["exposure"] = float(f.mean())
    m["switches_per_year"] = float((f.astype(int).diff().abs().sum()) / m["Years"])
    return m


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    bond, rf, spread = load()
    print(f"Synthetic 10y UST total return (minus {FEE:.2%}/yr fee) {bond.index[0].date()} -> {bond.index[-1].date()}; "
          f"cash DTB3; {COST_SWITCH * 1e4:.0f} bp per switch; signal lag 2 rows (spread through t-2)")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. in-sample grid ──────────────────────────────────────────────────
    print("\n=== 1. In-sample net excess Sharpe by rule (selection window 1967-1999; 1962-1999 for info) ===")
    grid, grid_full = {}, {}
    for rule in RULES:
        f = positions(spread, rule)
        r = run(bond, rf, f)
        grid[rule] = strat_metrics(r.loc[sl["IS"]], rf.loc[sl["IS"]], f.loc[sl["IS"]])
        if rule != "gt_5y_median":
            grid_full[rule] = metrics(r.loc[slice(*IS_FULL)], rf.loc[slice(*IS_FULL)], 252)["Sharpe"]
        print(fmt(rule, grid[rule]) + (f"   [1962-99 Sharpe {grid_full[rule]:.2f}]" if rule in grid_full else ""))
    print(fmt("always long 10y", metrics(bond.loc[sl["IS"]], rf.loc[sl["IS"]], 252)))
    best = max(grid, key=lambda k: grid[k]["Sharpe"])
    print(f"Chosen on IS only: {best} (IS Sharpe {grid[best]['Sharpe']:.2f})")
    res = {"chosen_rule": best, "is_grid": grid, "is_grid_sharpe_1962_1999": grid_full}

    flags = positions(spread, best)
    strat = run(bond, rf, flags)

    # ── 2. performance ─────────────────────────────────────────────────────
    print("\n=== 2. Performance (net) ===")
    perf = {}
    for per in ("IS", "OOS"):
        s, b, r_f, f = strat.loc[sl[per]], bond.loc[sl[per]], rf.loc[sl[per]], flags.loc[sl[per]]
        ms, mb = strat_metrics(s, r_f, f), metrics(b, r_f, 252)
        sd = sharpe_diff_bootstrap(s - r_f, b - r_f, 252, n_boot=2000, mean_block=63, seed=1)
        al = ols_alpha(s - r_f, b - r_f, 252)
        tt = st.timing_test(f.astype(float), b - r_f, n_permutations=2000, random_state=1)
        # break-even cost per switch vs always-long: gross mean edge / switches per day
        gross = strategy_returns(b, r_f, f, 0.0)
        edge = float((gross - b).mean())
        sw_day = float(f.astype(int).diff().abs().fillna(0).mean())
        be = edge / sw_day if edge > 0 and sw_day > 0 else None
        print(f"[{per}] {s.index[0].date()} -> {s.index[-1].date()}")
        print(fmt(f"timed ({best})", ms))
        print(fmt("always long 10y", mb))
        print(f"  Sharpe timed - long = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        print(f"  alpha vs always-long {al['alpha_ann']:+.2%}/yr beta {al['beta']:.2f} NW t={al['alpha_t']:.2f} "
              f"(p={al['alpha_p_one_sided']:.3f}); repo timing_test (gross) p={tt['p_value']:.3f}")
        print("  break-even cost per switch vs always-long (mean return): "
              + (f"{be * 1e4:.0f} bp" if be else "n/a (no gross return edge over always-long)"))
        perf[per] = {"timed": ms, "always_long": mb, "sharpe_diff_vs_long": sd, "alpha_vs_long": al,
                     "timing_test": tt, "breakeven_cost_per_switch_vs_long_mean": be}
    res["performance"] = perf

    # ── 3. OOS circular-shift placebo (net) ────────────────────────────────
    s_f = flags.loc[sl["OOS"]].to_numpy()
    b, r_f = bond.loc[sl["OOS"]], rf.loc[sl["OOS"]]
    rng = np.random.default_rng(7)

    def net_sharpe(fl):
        r = strategy_returns(b, r_f, pd.Series(fl, index=b.index), 2 * COST_SWITCH)
        ex = r - r_f
        return ex.mean() / ex.std(ddof=1) * np.sqrt(252)

    actual = net_sharpe(s_f)
    null = np.array([net_sharpe(np.roll(s_f, int(k))) for k in rng.integers(1, len(s_f), N_PLACEBO)])
    pl = {"actual_net_ex_sharpe": float(actual), "null_median": float(np.median(null)),
          "null_95pct": float(np.quantile(null, 0.95)), "p_value": float((np.sum(null >= actual) + 1) / (N_PLACEBO + 1)),
          "time_in_market": float(s_f.mean())}
    print(f"\n=== 3. OOS random-timing placebo: circular shifts of the position series ({N_PLACEBO} draws, net) ===")
    print(f"  actual net excess Sharpe {actual:.2f} vs placebo median {pl['null_median']:.2f}, "
          f"95th pct {pl['null_95pct']:.2f}; p={pl['p_value']:.4f} (time in market {pl['time_in_market']:.0%})")
    res["oos_placebo"] = pl

    # ── 4. robustness (information only) ───────────────────────────────────
    print("\n=== 4. OOS robustness (information only, nothing here chose anything) ===")
    rob = {"oos_rules": {}, "lag1": {}, "cost_sweep": {}, "subperiods": {}}
    for rule in RULES:
        f = positions(spread, rule)
        m = strat_metrics(run(bond, rf, f).loc[sl["OOS"]], rf.loc[sl["OOS"]], f.loc[sl["OOS"]])
        f1 = positions(spread, rule, lag=1)
        m1 = metrics(run(bond, rf, f1).loc[sl["OOS"]], rf.loc[sl["OOS"]], 252)
        rob["oos_rules"][rule], rob["lag1"][rule] = m, m1
        print(f"  {rule:13s} OOS Sharpe {m['Sharpe']:.2f} CAGR {m['CAGR']:.2%} in-market {m['exposure']:.0%} "
              f"| lag-1 signal Sharpe {m1['Sharpe']:.2f}")
    for c in (0, 5, 20, 50):
        m = metrics(strategy_returns(b, r_f, flags.loc[sl["OOS"]], 2 * c / 1e4), r_f, 252)
        rob["cost_sweep"][c] = m
        print(f"  cost {c:2d} bp/switch: CAGR {m['CAGR']:.2%} Sharpe {m['Sharpe']:.2f}")
    for lab, (a, z) in {"2000-2012": ("2000-01-01", "2012-12-31"), "2013-2026": ("2013-01-01", OOS[1])}.items():
        m1 = metrics(strat.loc[a:z], rf.loc[a:z], 252)
        m2 = metrics(bond.loc[a:z], rf.loc[a:z], 252)
        rob["subperiods"][lab] = {"timed": m1, "always_long": m2}
        print(f"  {lab}: timed CAGR {m1['CAGR']:.2%} Sharpe {m1['Sharpe']:.2f} MaxDD {m1['MaxDD']:.1%} | "
              f"long CAGR {m2['CAGR']:.2%} Sharpe {m2['Sharpe']:.2f} MaxDD {m2['MaxDD']:.1%}")
    yr_s = strat.loc[sl["OOS"]].groupby(strat.loc[sl["OOS"]].index.year).apply(lambda x: (1 + x).prod() - 1)
    yr_b = b.groupby(b.index.year).apply(lambda x: (1 + x).prod() - 1)
    for y in (2008, 2013, 2022, 2023):
        print(f"  {y}: timed {yr_s[y]:+.1%} vs long {yr_b[y]:+.1%} (in market {flags.loc[str(y)].mean():.0%})")
    rob["calendar_years"] = {int(y): {"timed": float(yr_s[y]), "long": float(yr_b[y])} for y in yr_s.index}
    res["robustness"] = rob
    res["data"] = cache_info(["DGS10", "DTB3"])
    res["settings"] = {"IS_select": IS, "OOS": OOS, "cost_per_switch": COST_SWITCH, "fee": FEE, "signal_lag_rows": 2,
                       "rules": RULES}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
