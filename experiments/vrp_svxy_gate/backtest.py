"""SVXY held only when the variance risk premium is positive.

Idea: short-VIX-futures ETFs (SVXY) earn the volatility risk premium but give it
back in vol spikes. Gate exposure on the simplest live estimate of that premium,
VRP = VIX - 21-day realized SPY volatility (annualised, %). Hold SVXY when
VRP > threshold, cash otherwise.

Timing: VRP from day t's closes sets the position held from close t+1 to
close t+2 (one full day of delay, so no same-close execution is assumed).
Costs: 10 bp per side on every change of position (5 bp fee + 5 bp slippage).
Cash earns nothing (conservative for the gated book).

Split: threshold picked on 2011-10..2019-12 from {-2, 0, 2, 4, 6} by net Sharpe;
judged only on 2020-01..2026-12. SVXY changed from -1x to -0.5x VIX futures on
2018-02-28; both periods are reported.

    python experiments/vrp_svxy_gate/backtest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import yahoo_chart  # noqa: E402
from stats_loader import stats  # noqa: E402

COST = 0.0010
THRESHOLDS = [-2.0, 0.0, 2.0, 4.0, 6.0]
IS_END = "2019-12-31"
OOS_START = "2020-01-01"


def load():
    px = yahoo_chart.closes(["^VIX", "SPY", "SVXY"], HERE / "data").dropna()
    spy_r = np.log(px["SPY"]).diff()
    rv = spy_r.rolling(21).std() * np.sqrt(252) * 100
    df = pd.DataFrame({"vix": px["^VIX"], "rv": rv, "svxy_r": px["SVXY"].pct_change()}).dropna()
    df["vrp"] = df["vix"] - df["rv"]
    return df


def run(df: pd.DataFrame, thr: float, lag: int = 2) -> pd.DataFrame:
    sig = (df["vrp"] > thr).astype(float)
    pos = sig.shift(lag).fillna(0.0)  # lag 2: decided at close t, held over close t+1 -> t+2
    gross = pos * df["svxy_r"]
    cost = pos.diff().abs().fillna(pos.iloc[0]) * COST
    return pd.DataFrame({"pos": pos, "gross": gross, "net": gross - cost, "bh": df["svxy_r"]})


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {"cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "vol": float(r.std() * np.sqrt(252)),
            "sharpe": float(stats._sharpe(r.to_numpy())), "max_dd": float(stats._max_drawdown(r.to_numpy())),
            "worst_day": float(r.min())}


def main():
    df = load()
    print(f"{df.index[0].date()} .. {df.index[-1].date()}, {len(df)} days")
    is_ = df.loc[:IS_END]
    print("\nIn-sample threshold scan (net Sharpe):")
    scan = {}
    for t in THRESHOLDS:
        res = run(is_, t)
        scan[t] = metrics(res["net"])["sharpe"]
        print(f"  VRP > {t:+.0f}: Sharpe {scan[t]:.2f}, time in market {res['pos'].mean():.0%}")
    best = max(scan, key=scan.get)
    print(f"picked threshold {best:+.0f}")

    full = run(df, best)
    out = {"threshold": best, "is_scan": scan}
    rows = []
    for name, sl in [("IS 2011-10..2019", slice(None, IS_END)), ("OOS 2020..2026", slice(OOS_START, None)),
                     ("OOS 2022..2026", slice("2022-01-01", None))]:
        part = full.loc[sl]
        g, b = metrics(part["net"]), metrics(part["bh"])
        rows.append({"period": name, "gated_cagr": g["cagr"], "gated_sharpe": g["sharpe"], "gated_maxdd": g["max_dd"],
                     "bh_cagr": b["cagr"], "bh_sharpe": b["sharpe"], "bh_maxdd": b["max_dd"],
                     "in_market": float(part["pos"].mean())})
    tab = pd.DataFrame(rows)
    print("\n" + tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    oos = full.loc[OOS_START:]
    tt = stats.timing_test(oos["pos"], oos["bh"], n_permutations=5000, random_state=7)
    pv = stats.p_value_test(oos["net"].to_numpy(), n_permutations=5000, random_state=7)
    # does gating beat buy-and-hold? block-bootstrap the daily difference
    diff = (oos["net"] - oos["bh"]).to_numpy()
    pdiff = stats.p_value_test(diff, n_permutations=5000, random_state=7, metric="total_return")
    print(f"\nOOS timing test (gated vs same exposure at random offsets): p = {tt['p_value']:.3f} "
          f"(actual Sharpe {tt['actual_metric']:.2f}, null median {tt['median_null']:.2f})")
    print(f"OOS p-value (net mean return > 0): p = {pv['p_value']:.3f}")
    print(f"OOS gated minus buy-and-hold, bootstrap p (difference > 0): p = {pdiff['p_value']:.3f}")
    worst = oos.sort_values("bh").head(5)
    print("\nFive worst SVXY days out of sample, and the gate's position:")
    print(worst[["bh", "pos"]].to_string())
    out.update(periods=rows, oos_timing_p=tt["p_value"], oos_pvalue=pv["p_value"], oos_vs_bh_p=pdiff["p_value"],
               oos_worst_days={str(k.date()): [float(v["bh"]), float(v["pos"])] for k, v in worst.iterrows()})
    lag1 = run(df, best, lag=1).loc[OOS_START:]
    m1 = metrics(lag1["net"])
    print(f"\nReference, trading at the signal's own close (lag 1, optimistic): OOS Sharpe {m1['sharpe']:.2f}, "
          f"CAGR {m1['cagr']:.3f}, max DD {m1['max_dd']:.3f}")
    out["oos_lag1"] = m1
    (HERE / "results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
