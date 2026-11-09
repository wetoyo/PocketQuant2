"""
Macro Growth-Trend Timing (monthly, infrequent)
======================================================================
Idea: equity bear markets that do real damage happen in recessions, and
recessions show up in the labour market before they are official. Price trend
alone gets whipsawed in non-recession corrections (1998, 2011, 2015-16, 2018,
2022). So only leave equities when BOTH of these hold:

  1. Growth signal: the latest *published* unemployment rate (UNRATE for month
     M-1, released early in month M) is above its own 12-month average.
  2. Trend signal: SPY's month-end total-return close is below its 10-month
     average.

Otherwise hold 100% SPY. When out, hold 3-month T-bills (FRED DTB3).
Decisions are made at each month-end close and executed at the NEXT trading
day's close (1-day lag). Both parameters are literature defaults chosen before
looking at results (10-month SMA: Faber 2007; 12-month UNRATE average: the
"growth-trend timing" rule), and the OOS window was not used to pick them.

Tests
  A. Daily vectorbt backtest on SPY (1994-2026), IS 1994-2009 / OOS 2010-2026.
  B. Monthly long-history check on the Fama-French market (1949-2026).
  C. Robustness: repo p_value_test + monte_carlo, a random-timing null that
     circularly shifts the signal (keeps time-out and spell lengths), and a
     parameter sensitivity grid.

Run:  python experiments/macro_growth_trend/backtest.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt
from vectorbt.portfolio.enums import SizeType

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent.parent))
sys.path.append(str(HERE))

from backtester import Backtester, monte_carlo, p_value_test  # noqa: E402
from macro_data import fama_french_monthly, fred  # noqa: E402

START, END = "1993-01-01", "2026-11-07"
BT_START = "1994-01-01"
IS_END, OOS_START = "2009-12-31", "2010-01-01"
FEES, SLIP = 0.001, 0.001
UR_MA, PX_MA = 12, 10
OUT = HERE / "results"


# ── signal ──────────────────────────────────────────────────────────────────
def known_unrate(unrate: pd.Series) -> pd.Series:
    """UNRATE as known at each month-end: month M sees the M-1 print."""
    s = unrate.copy()
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s.ffill().shift(1)  # ffill covers skipped prints (e.g. Oct 2025 shutdown)


def target_weight(px_m: pd.Series, ur_known: pd.Series, ur_ma=UR_MA, px_ma=PX_MA, rule="and") -> pd.Series:
    """Equity weight decided at each month-end (1 = SPY, 0 = T-bills)."""
    ur = ur_known.reindex(px_m.index, method="ffill")
    growth_bad = ur > ur.rolling(ur_ma).mean()
    trend_bad = px_m < px_m.rolling(px_ma).mean()
    out = {"and": growth_bad & trend_bad, "trend": trend_bad, "growth": growth_bad, "hold": trend_bad & False}[rule]
    w = (~out).astype(float)
    warm = max(ur_ma, px_ma)
    return w.iloc[warm:]


# ── daily engine (vectorbt) ─────────────────────────────────────────────────
def tbill_price(index: pd.DatetimeIndex) -> pd.Series:
    rate = fred("DTB3").reindex(index.union(fred("DTB3").index)).ffill().reindex(index) / 100.0
    days = index.to_series().diff().dt.days.fillna(0).to_numpy()
    r = rate.shift(1).fillna(0).to_numpy() * days / 360.0
    return pd.Series(np.cumprod(1 + r) * 100.0, index=index, name="TBILL")


def run_daily(w_m: pd.Series, prices: pd.DataFrame, start=BT_START) -> vbt.Portfolio:
    prices = prices.loc[start:]
    idx = prices.index
    size = pd.DataFrame(np.nan, index=idx, columns=prices.columns)
    prev = None
    for m_end, w in w_m.items():
        after = idx[idx > m_end]
        if len(after) == 0 or after[0] < idx[0]:
            continue
        exec_day = after[0]  # next trading day's close
        if prev is None or w != prev:
            size.loc[exec_day, "SPY"] = w
            size.loc[exec_day, "TBILL"] = 1 - w
            prev = w
    first = size.dropna(how="all").index[0]
    prices, size = prices.loc[first:], size.loc[first:]
    return vbt.Portfolio.from_orders(
        close=prices, size=size, size_type=SizeType.TargetPercent,
        fees=FEES, slippage=SLIP, init_cash=10_000, cash_sharing=True,
        group_by=True, call_seq="auto", freq="D",
    )


# ── metrics ─────────────────────────────────────────────────────────────────
def metrics(r: pd.Series, rf: pd.Series, ppy: int) -> dict:
    r = r.dropna()
    rf = rf.reindex(r.index).fillna(0)
    eq = (1 + r).cumprod()
    yrs = len(r) / ppy
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    dd = (eq / eq.cummax() - 1).min()
    ex = r - rf
    down = r[r < 0].std() * np.sqrt(ppy)
    m = r.resample("ME").apply(lambda x: (1 + x).prod() - 1) if ppy > 12 else r
    return {
        "CAGR": cagr, "Vol": r.std() * np.sqrt(ppy),
        "Sharpe": r.mean() / r.std() * np.sqrt(ppy),
        "Sharpe_excess": ex.mean() / ex.std() * np.sqrt(ppy),
        "Sortino": r.mean() * ppy / down, "MaxDD": dd, "Calmar": cagr / abs(dd),
        "ProfitFactor_monthly": m[m > 0].sum() / -m[m < 0].sum(),
    }


def alpha_beta(r: pd.Series, b: pd.Series, rf: pd.Series, ppy: int) -> dict:
    df = pd.concat([r, b, rf], axis=1, keys=["s", "b", "rf"]).dropna()
    y, x = df.s - df.rf, df.b - df.rf
    beta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    a = y.mean() - beta * x.mean()
    resid = y - a - beta * x
    se_a = resid.std(ddof=2) / np.sqrt(len(df))
    return {"beta": beta, "alpha_ann": a * ppy, "alpha_t": a / se_a}


def switches(w_m: pd.Series) -> int:
    return int((w_m.diff().fillna(0) != 0).sum())


# ── monthly engine (fast; for long history, nulls and grids) ────────────────
def monthly_strategy(w_m: pd.Series, eq_r: pd.Series, rf_r: pd.Series, cost=FEES + SLIP) -> pd.Series:
    """Weight decided at month-end M earns month M+1's return; cost per switch."""
    w = w_m.shift(1).reindex(eq_r.index).dropna()
    r = w * eq_r.loc[w.index] + (1 - w) * rf_r.loc[w.index]
    turn = w.diff().abs().fillna(0)
    return r - turn * cost * 2  # sell one leg, buy the other


def shift_null(w_m, eq_r, rf_r, n_min=24) -> dict:
    """Random-timing null: circularly shift the signal; keep exposure and spell lengths."""
    actual = monthly_strategy(w_m, eq_r, rf_r)
    ex = actual - rf_r.loc[actual.index]
    stat = ex.mean() / ex.std()
    vals = w_m.to_numpy()
    null = []
    for k in range(n_min, len(vals) - n_min):
        ws = pd.Series(np.roll(vals, k), index=w_m.index)
        rr = monthly_strategy(ws, eq_r, rf_r)
        e = rr - rf_r.loc[rr.index]
        null.append(e.mean() / e.std())
    null = np.array(null)
    return {"actual_sharpe_ex": stat * np.sqrt(12), "null_median": np.median(null) * np.sqrt(12),
            "p_value": float((null >= stat).mean()), "n_shifts": len(null)}


def main():
    OUT.mkdir(exist_ok=True)
    unrate = fred("UNRATE")
    urk = known_unrate(unrate)

    # ── A. daily SPY ────────────────────────────────────────────────────────
    bt = Backtester(tickers=["SPY"], start_date=START, end_date=END, scraper_type="yfinance",
                    interval="1d", adjusted=True)
    bt.run_pipeline(save_folder_raw=None, save_folder_features=None)
    spy = bt.get_price_data("CLOSE")["SPY"]
    if getattr(spy.index, "tz", None) is not None:
        spy.index = spy.index.tz_localize(None)
    spy = spy.dropna()
    spy.index = spy.index.normalize()
    prices = pd.DataFrame({"SPY": spy, "TBILL": tbill_price(spy.index)})
    rf_d = prices["TBILL"].pct_change().fillna(0)
    print(f"SPY data {spy.index[0].date()} -> {spy.index[-1].date()}, UNRATE last {unrate.index[-1].date()}")

    px_m = spy.resample("ME").last()
    px_m = px_m[px_m.index < spy.index[-1]]  # completed months only
    rules = {"Growth-Trend (AND)": "and", "Trend only (10m SMA)": "trend", "Growth only (UNRATE)": "growth",
             "Buy & hold SPY": "hold"}
    pfs, wts = {}, {}
    for name, rule in rules.items():
        wts[name] = target_weight(px_m, urk, rule=rule)
        pfs[name] = run_daily(wts[name], prices)

    rows = {}
    for period, (a, b) in {"Full 1994-2026": (BT_START, END), "IS 1994-2009": (BT_START, IS_END),
                           "OOS 2010-2026": (OOS_START, END)}.items():
        for name, pf in pfs.items():
            r = pf.returns().loc[a:b]
            m = metrics(r, rf_d, 252)
            m.update(alpha_beta(r, pfs["Buy & hold SPY"].returns().loc[a:b], rf_d, 252))
            if name == "Buy & hold SPY":
                m["alpha_t"] = np.nan  # regression on itself
            w = wts[name].loc[a:b]
            m["Switches"] = switches(w)
            m["TimeInSPY"] = w.mean()
            rows[(period, name)] = m
    table = pd.DataFrame(rows).T
    pd.set_option("display.width", 200)
    print("\n=== A. Daily SPY backtest (fees 0.1% + slippage 0.1% per side) ===")
    fmt = table.copy()
    for c in ["CAGR", "Vol", "MaxDD", "alpha_ann", "TimeInSPY"]:
        fmt[c] = fmt[c].map(lambda v: f"{v:.1%}")
    for c in ["Sharpe", "Sharpe_excess", "Sortino", "Calmar", "ProfitFactor_monthly", "beta", "alpha_t"]:
        fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
    print(fmt.to_string())

    main_w = wts["Growth-Trend (AND)"]
    flips = main_w[main_w.diff().fillna(0) != 0]
    print("\nGrowth-Trend switch log (decision month-end -> weight in SPY):")
    for d, v in flips.items():
        print(f"  {d.date()}  -> {'SPY' if v == 1 else 'T-BILLS'}")
    print(f"Current signal (decided {main_w.index[-1].date()}): {'SPY' if main_w.iloc[-1] == 1 else 'T-BILLS'}")

    # ── B. long history (Fama-French market, monthly) ───────────────────────
    ff = fama_french_monthly()
    ff_tr = (1 + ff["MKT"]).cumprod()
    lh = {}
    lh_start = "1949-12-31"
    for name, rule in rules.items():
        w = target_weight(ff_tr, urk, rule=rule).loc[lh_start:]
        lh[name] = (monthly_strategy(w, ff["MKT"], ff["RF"]), w)
    lrows = {}
    for name, (r, w) in lh.items():
        m = metrics(r, ff["RF"], 12)
        m.update(alpha_beta(r, lh["Buy & hold SPY"][0], ff["RF"], 12))
        m["Switches"], m["TimeInMkt"] = switches(w), w.mean()
        lrows[name.replace("SPY", "market")] = m
    ltable = pd.DataFrame(lrows).T
    print(f"\n=== B. Long history, Fama-French US market {ltable.index.size and lh['Buy & hold SPY'][0].index[0].date()}"
          f" -> {ff.index[-1].date()} (monthly, 0.2%/side per switch) ===")
    print(ltable.round(3).to_string())

    dec = {}
    gt, bh = lh["Growth-Trend (AND)"][0], lh["Buy & hold SPY"][0]
    for d0 in range(1950, 2030, 10):
        s, e = f"{d0}-01-01", f"{d0 + 9}-12-31"
        if len(gt.loc[s:e]) < 12:
            continue
        g, b = gt.loc[s:e], bh.loc[s:e]
        dec[f"{d0}s"] = {"GT_CAGR": (1 + g).prod() ** (12 / len(g)) - 1, "BH_CAGR": (1 + b).prod() ** (12 / len(b)) - 1,
                         "GT_MaxDD": ((1 + g).cumprod() / (1 + g).cumprod().cummax() - 1).min(),
                         "BH_MaxDD": ((1 + b).cumprod() / (1 + b).cumprod().cummax() - 1).min()}
    dtable = pd.DataFrame(dec).T
    print("\nBy decade (Growth-Trend vs buy & hold):")
    print(dtable.map(lambda v: f"{v:.1%}").to_string())

    # ── C. robustness ───────────────────────────────────────────────────────
    print("\n=== C. Robustness ===")
    gt_pf = pfs["Growth-Trend (AND)"]
    pv = p_value_test(gt_pf, n_permutations=2_000, random_state=42)
    print(f"Repo p_value_test (return shuffle): p={pv['p_value']:.3f}, Sharpe={pv['actual_metric']:.3f}, "
          f"null median={pv['median_null']:.3f} +/- {pv['std_null']:.4f}")
    print("  note: shuffling a return series leaves its mean and std unchanged, so Sharpe is identical on every"
          " path. This test can't judge timing; the shift null below replaces it.")
    mc = monte_carlo(gt_pf, n_simulations=1_000, random_state=42)
    null_mc, act = mc[mc.simulation_id != -1], mc[mc.simulation_id == -1].iloc[0]
    dd_pct = (null_mc["max_drawdown"] <= act["max_drawdown"]).mean()
    print(f"Repo monte_carlo: actual MaxDD {act['max_drawdown']:.1%} is shallower than {dd_pct:.1%} of shuffled paths")

    spy_m = px_m.pct_change()
    tb_m = prices["TBILL"].resample("ME").last().pct_change().reindex(spy_m.index)
    nulls = {
        "SPY era 1994-2026": shift_null(main_w, spy_m, tb_m),
        "SPY OOS 2010-2026": shift_null(main_w.loc[OOS_START:], spy_m, tb_m),
        "Fama-French 1950-2026": shift_null(lh["Growth-Trend (AND)"][1], ff["MKT"], ff["RF"]),
    }
    for k, v in nulls.items():
        print(f"Random-timing null [{k}]: excess Sharpe {v['actual_sharpe_ex']:.2f} vs null median "
              f"{v['null_median']:.2f}, p={v['p_value']:.3f} ({v['n_shifts']} shifts)")
    for k in ("Trend only (10m SMA)",):
        v = shift_null(lh[k][1], ff["MKT"], ff["RF"])
        print(f"Random-timing null [Fama-French, {k}]: excess Sharpe {v['actual_sharpe_ex']:.2f}, p={v['p_value']:.3f}")

    grid_ur, grid_px = [6, 9, 12, 15, 18], [6, 8, 10, 12, 14]
    sens_spy, sens_ff = {}, {}
    for u in grid_ur:
        for p in grid_px:
            w = target_weight(px_m, urk, ur_ma=u, px_ma=p)
            r = run_daily(w, prices).returns()
            sens_spy[(u, p)] = metrics(r, rf_d, 252)["Sharpe"]
            w2 = target_weight(ff_tr, urk, ur_ma=u, px_ma=p).loc[lh_start:]
            sens_ff[(u, p)] = metrics(monthly_strategy(w2, ff["MKT"], ff["RF"]), ff["RF"], 12)["Sharpe"]
    s1 = pd.Series(sens_spy).unstack()
    s2 = pd.Series(sens_ff).unstack()
    s1.index.name = s2.index.name = "UNRATE MA \\ SMA months"
    print(f"\nSensitivity, Sharpe (rf=0), SPY daily 1994-2026 (buy&hold "
          f"{table.loc[('Full 1994-2026', 'Buy & hold SPY'), 'Sharpe']:.2f}):")
    print(s1.round(2).to_string())
    print(f"\nSensitivity, Sharpe (rf=0), Fama-French 1950-2026 (buy&hold "
          f"{ltable.loc['Buy & hold market', 'Sharpe']:.2f}):")
    print(s2.round(2).to_string())

    # ── save ────────────────────────────────────────────────────────────────
    eq = pd.DataFrame({k: v.value() for k, v in pfs.items()})
    eq.resample("W").last().to_csv(OUT / "equity_spy_weekly.csv")
    pd.DataFrame({k: (1 + v[0]).cumprod() for k, v in lh.items()}).to_csv(OUT / "equity_ff_monthly.csv")
    table.to_csv(OUT / "table_spy.csv")
    ltable.to_csv(OUT / "table_ff.csv")
    dtable.to_csv(OUT / "table_decades.csv")
    s1.to_csv(OUT / "sens_spy.csv")
    s2.to_csv(OUT / "sens_ff.csv")
    main_w.to_csv(OUT / "signal_spy.csv")
    lh["Growth-Trend (AND)"][1].to_csv(OUT / "signal_ff.csv")
    json.dump({"nulls": nulls, "p_value_test": pv, "mc_dd_pct": dd_pct,
               "flips": [(str(d.date()), float(v)) for d, v in flips.items()]},
              open(OUT / "robustness.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
