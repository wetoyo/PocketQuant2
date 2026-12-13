"""
Cross-asset time-series momentum: NASDAQ Composite + synthetic 10y Treasury, 1972-2026
======================================================================
Idea: trend following across asset classes (Moskowitz-Ooi-Pedersen 2012; Hurst-Ooi-Pedersen
"A Century of Evidence on Trend-Following"). Each month, go long an asset whose trailing
L-month excess return is positive and short (or flat) otherwise, sized to a 10% vol target.

Protocol
  * Data (FRED, keyless, cached): NASDAQCOM (price index; +1%/yr assumed dividend, as in the
    TOM study), DGS10 -> synthetic constant-maturity 10y total return (ideas_lib/bonds.py,
    minus 0.10%/yr for a futures/ETF wrapper), DTB3 for cash and financing.
    WTI is left out: FRED's DCOILWTICO is spot, and spot returns ignore the futures roll that
    dominates what an investor actually earned in oil.
  * Signal at each month's last trading day D: sign of the trailing L-month excess return;
    size = 10% / (63-day realized vol), capped at 2x per asset. Filled at D+1's close, so the
    new weights first earn day D+2. Long/short and long/flat versions.
  * L in {1, 3, 6, 9, 12} months chosen on 1972-1999 ONLY (long/short net Sharpe);
    2000-2026 is out of sample. The same L is used for long/flat.
  * Costs: 5 bp (Nasdaq) / 2 bp (bonds) per unit of weight change; +0.25%/yr over T-bills on any
    net long exposure above 100%. Positions are financed at the T-bill rate (futures-like).
  * Benchmark: 60/40 Nasdaq/10y, rebalanced monthly with the same lag and costs.
  * Significance: Newey-West t of excess returns, the repo's p_value_test, alpha vs 60/40
    (NW t), paired bootstrap of the Sharpe difference vs 60/40, and a circular-shift placebo of
    the monthly signs (vol sizing kept) for the timing.

Run: python experiments/cross_asset_tsmom/backtest.py  (prints; writes results/results.json)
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
from ideas_lib.perf import metrics, nw_tstat, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402
from ideas_lib.tsmom import (daily_weights, month_end_days, portfolio_returns, realized_vol,  # noqa: E402
                             trailing_excess, tsmom_weights)

IS = ("1972-03-01", "1999-12-31")
OOS = ("2000-01-01", "2026-11-30")
LOOKBACKS = [1, 3, 6, 9, 12]
TARGET_VOL, CAP = 0.10, 2.0
COST = {"NASDAQ": 0.0005, "UST10": 0.0002}
BORROW_SPREAD = 0.0025
DIV_YIELD, BOND_FEE = 0.01, 0.0010
N_SHIFT = 1000
OUT = HERE / "results"


def load():
    nq = fred("NASDAQCOM")
    ust = bond_total_return(fred("DGS10"))
    idx = nq.index.intersection(ust.index)
    idx = idx[idx < idx[-1].to_period("M").start_time]  # complete months only
    days = idx.to_series().diff().dt.days.fillna(1).to_numpy()
    r_nq = nq.reindex(idx).pct_change() + DIV_YIELD * days / 365.0
    # Bond returns are compounded over any FRED gap so the two calendars line up.
    w = (1 + ust).cumprod().reindex(ust.index.union(idx)).ffill().reindex(idx)
    r_ust = w.pct_change() - BOND_FEE * days / 365.0
    asset = pd.DataFrame({"NASDAQ": r_nq, "UST10": r_ust}).iloc[1:]
    rf = daily_rf(fred("DTB3"), asset.index)
    return asset, rf


def build(asset, rf, L, long_only=False, shift=0):
    dd = month_end_days(asset.index)
    ex = asset.sub(rf, axis=0)
    sig = trailing_excess(ex, dd, L)
    if shift:
        sig = pd.DataFrame(np.roll(sig.to_numpy(), shift, axis=0), index=sig.index, columns=sig.columns)
    vol = realized_vol(asset, dd)
    w_m = tsmom_weights(sig, vol, TARGET_VOL, CAP, long_only)
    w_d = daily_weights(w_m, asset.index)
    return portfolio_returns(w_d, asset, rf, COST, BORROW_SPREAD), w_m


def sixty_forty(asset, rf):
    dd = month_end_days(asset.index)
    w_m = pd.DataFrame({"NASDAQ": 0.6, "UST10": 0.4}, index=dd)
    return portfolio_returns(daily_weights(w_m, asset.index), asset, rf, COST, BORROW_SPREAD)


def row(r, rf, bench=None):
    m = metrics(r, rf, 252)
    ex = (r - rf).dropna()
    t = nw_tstat(ex, lags=10)
    m.update({"t": t["t"], "p_one_sided": t["p_one_sided"]})
    if bench is not None:
        m.update(ols_alpha(ex, (bench - rf).reindex(ex.index), 252, lags=10))
    return m


def fmt(name, m):
    s = (f"  {name:30s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
         f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}  NW t {m['t']:5.2f}")
    if "alpha_ann" in m:
        s += f"  alpha vs 60/40 {m['alpha_ann']:6.2%} (t {m['alpha_t']:5.2f}, beta {m['beta']:5.2f})"
    return s


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    asset, rf = load()
    print(f"Daily NASDAQ (+{DIV_YIELD:.0%} div) and synthetic 10y UST TR (-{BOND_FEE:.2%} fee) "
          f"{asset.index[0].date()} -> {asset.index[-1].date()}; asset vols "
          + ", ".join(f"{c} {asset[c].std() * np.sqrt(252):.1%}" for c in asset))
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    bench = sixty_forty(asset, rf).net

    print("\n=== 1. In-sample 1972-1999: lookback grid (net, Sharpe over T-bills) ===")
    grid = {}
    for L in LOOKBACKS:
        for lo in (False, True):
            r, _ = build(asset, rf, L, lo)
            grid[(L, "long/flat" if lo else "long/short")] = metrics(r.net.loc[sl["IS"]], rf, 252)["Sharpe"]
    g = pd.Series(grid).unstack()
    print(g.round(2).to_string())
    L = max(LOOKBACKS, key=lambda x: grid[(x, "long/short")])
    print(f"Lookback chosen on IS only (long/short): L = {L} months")

    res = {"is_grid_sharpe": {f"{k[0]}|{k[1]}": v for k, v in grid.items()}, "chosen_L": L, "periods": {}}
    runs = {"TSMOM long/short": build(asset, rf, L, False), "TSMOM long/flat": build(asset, rf, L, True)}
    print("\n=== 2. IS vs OOS (net of costs) ===")
    for per in ("IS", "OOS"):
        out = {}
        rfp, bp = rf.loc[sl[per]], bench.loc[sl[per]]
        print(f"[{per}] {rfp.index[0].date()} -> {rfp.index[-1].date()}")
        for name, (r, w_m) in runs.items():
            rp = r.net.loc[sl[per]]
            m = row(rp, rfp, bp)
            m["p_value_test"] = st.p_value_test(rp - rfp, n_permutations=2000, random_state=5)["p_value"]
            m["sharpe_diff_vs_6040"] = sharpe_diff_bootstrap(rp - rfp, bp - rfp, 252, n_boot=1000, seed=5)
            wm = w_m.loc[sl[per]]
            m["avg_weights"] = wm.mean().to_dict()
            m["share_months_long"] = (wm > 0).mean().to_dict()
            m["cost_per_yr"] = float((r.tc + r.borrow).loc[sl[per]].mean() * 252)
            out[name] = m
            print(fmt(name, m) + f"  repo p {m['p_value_test']:.3f}  dSharpe vs 60/40 {m['sharpe_diff_vs_6040']['diff']:+.2f} "
                  f"(boot p {m['sharpe_diff_vs_6040']['p_one_sided']:.3f})")
        mb = row(bp, rfp)
        out["60/40 benchmark"] = mb
        print(fmt("60/40 Nasdaq/UST10", mb))
        for c in asset:
            mc = row(asset[c].loc[sl[per]], rfp)
            out[f"Buy & hold {c}"] = mc
            print(fmt(f"Buy & hold {c}", mc))
        res["periods"][per] = out

    print(f"\n=== 3. OOS timing placebo: circular shifts of the monthly signs ({N_SHIFT} draws, vol sizing kept) ===")
    rng = np.random.default_rng(9)
    n_months = len(month_end_days(asset.index))
    for name, lo in (("TSMOM long/short", False), ("TSMOM long/flat", True)):
        act = metrics(runs[name][0].net.loc[sl["OOS"]], rf, 252)["Sharpe"]
        shifts = rng.integers(12, n_months - 12, size=N_SHIFT)
        null = np.array([metrics(build(asset, rf, L, lo, int(k))[0].net.loc[sl["OOS"]], rf, 252)["Sharpe"] for k in shifts])
        p = float((np.sum(null >= act) + 1) / (N_SHIFT + 1))
        print(f"  {name}: OOS Sharpe {act:.2f} vs shifted-signal median {np.median(null):.2f} (95th pct "
              f"{np.quantile(null, 0.95):.2f}); p={p:.3f}")
        res.setdefault("oos_shift_placebo", {})[name] = {"actual": act, "null_median": float(np.median(null)),
                                                          "null_95pct": float(np.quantile(null, 0.95)), "p_value": p}

    print("\n=== 4. OOS information only (not used for any choice) ===")
    info = {}
    for Lx in LOOKBACKS:
        for lo in (False, True):
            r, _ = build(asset, rf, Lx, lo)
            info[(Lx, "long/flat" if lo else "long/short")] = metrics(r.net.loc[sl["OOS"]], rf, 252)["Sharpe"]
    print("OOS Sharpe by lookback:")
    print(pd.Series(info).unstack().round(2).to_string())
    res["oos_grid_sharpe"] = {f"{k[0]}|{k[1]}": v for k, v in info.items()}
    sub = {}
    for lab, (a, b) in {"2000-2009": ("2000-01-01", "2009-12-31"), "2010-2019": ("2010-01-01", "2019-12-31"),
                        "2020-2026": ("2020-01-01", OOS[1])}.items():
        sub[lab] = {k: metrics(v[0].net.loc[a:b], rf, 252)["Sharpe"] for k, v in runs.items()}
        sub[lab]["60/40"] = metrics(bench.loc[a:b], rf, 252)["Sharpe"]
    print("OOS sub-period Sharpe:")
    print(pd.DataFrame(sub).round(2).to_string())
    res["oos_subperiod_sharpe"] = sub
    yr = {}
    for name, (r, _) in runs.items():
        y = r.net.loc[sl["OOS"]].groupby(r.net.loc[sl["OOS"]].index.year).apply(lambda x: (1 + x).prod() - 1)
        yr[name] = y
    yr["60/40"] = bench.loc[sl["OOS"]].groupby(bench.loc[sl["OOS"]].index.year).apply(lambda x: (1 + x).prod() - 1)
    yt = pd.DataFrame(yr)
    print("OOS calendar-year returns:")
    print(yt.map(lambda v: f"{v:6.1%}").to_string())
    res["oos_calendar_years"] = {str(k): v for k, v in yt.T.to_dict().items()}
    last = runs["TSMOM long/short"][1].iloc[-1]
    print(f"Latest long/short weights (decided {runs['TSMOM long/short'][1].index[-1].date()}): {last.round(2).to_dict()}")
    res["latest_weights_long_short"] = last.to_dict()
    res["data"] = cache_info(["NASDAQCOM", "DGS10", "DTB3"])
    res["settings"] = {"IS": IS, "OOS": OOS, "target_vol": TARGET_VOL, "cap": CAP, "cost": COST,
                       "borrow_spread": BORROW_SPREAD, "div_yield_assumed": DIV_YIELD, "bond_fee": BOND_FEE}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
