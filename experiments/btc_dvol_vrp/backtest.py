"""BTC variance risk premium from Deribit DVOL: sell 30-day vol, always or only when implied > realized?

Each day t (UTC close) a 30-day short-vol trade is opened at strike K = DVOL_t - COST:
  vol-swap P&L       = K - RV            (vol points; approximates a delta-hedged ATM straddle)
  variance-swap P&L  = (K^2 - RV^2) / (2K)  (vega-notional, the convex short-variance version)
RV = realized vol of BTC-PERPETUAL daily log returns over days t+1..t+30, annualised with 365 days
and no mean removed (swap convention). COST = 2 vol points taken off the strike (half-spread plus
hedging on Deribit options, fixed before looking at results).

Gate: open only when DVOL_t - RV_trailing30_t > g. g picked on trades opened 2021-04..2024-06 from
{always, 0, 5, 10} by Sharpe of the vol-swap P&L; judged on trades opened 2024-07..2026-11.
Trades overlap (one per day), so significance uses a Newey-West t-stat with 30 lags, plus a
non-overlapping monthly series for Sharpe.

    python experiments/btc_dvol_vrp/backtest.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402

H = 30
COST = 2.0
GATES = [None, 0.0, 5.0, 10.0]
IS_END = "2024-06-30"
OOS_START = "2024-07-01"


def nw_t(x: np.ndarray, lags: int = H) -> tuple[float, float]:
    """Mean and Newey-West (Bartlett) t-stat."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean()), float(x.mean() / math.sqrt(s / n))


def p_one_sided(t: float) -> float:
    return 0.5 * math.erfc(t / math.sqrt(2))


def build() -> pd.DataFrame:
    dv = data.dvol().iloc[:-1]           # drop today's partial candle
    px = data.perp_close().iloc[:-1]
    r = np.log(px).diff()
    df = pd.DataFrame({"dvol": dv, "r": r}).dropna()
    r2 = df["r"] ** 2
    fwd = r2[::-1].rolling(H).sum()[::-1].shift(-1)        # sum over t+1..t+H
    df["rv_fwd"] = np.sqrt(fwd * 365 / H) * 100
    df["rv_trail"] = np.sqrt(r2.rolling(H).sum() * 365 / H) * 100
    df["vrp"] = df["dvol"] - df["rv_trail"]
    k = df["dvol"] - COST
    df["volswap"] = k - df["rv_fwd"]
    df["varswap"] = (k**2 - df["rv_fwd"] ** 2) / (2 * k)
    return df.dropna(subset=["rv_trail"])


def summarize(sub: pd.DataFrame, col: str) -> dict:
    x = sub[col].dropna()
    if len(x) < 40:
        return {"n": len(x)}
    m, t = nw_t(x.to_numpy())
    monthly = x.iloc[::H]   # non-overlapping (one start offset)
    # average Sharpe over the 30 possible start offsets of a non-overlapping monthly series
    shs = []
    for off in range(H):
        s = x.iloc[off::H]
        if len(s) > 3 and s.std() > 0:
            shs.append(s.mean() / s.std() * math.sqrt(12))
    return {"n": int(len(x)), "mean_volpts": m, "nw_t": t, "p": p_one_sided(t),
            "hit": float((x > 0).mean()), "worst": float(x.min()), "monthly_sharpe": float(np.mean(shs)),
            "n_nonoverlap": int(len(monthly))}


def main():
    df = build()
    done = df.dropna(subset=["rv_fwd"])
    print(f"trades opened {done.index[0].date()} .. {done.index[-1].date()} ({len(done)})")
    print(f"mean DVOL {done['dvol'].mean():.1f}, mean forward RV {done['rv_fwd'].mean():.1f}, "
          f"mean DVOL-RV {(done['dvol'] - done['rv_fwd']).mean():.1f} vol pts")
    is_, oos = done.loc[:IS_END], done.loc[OOS_START:]

    def gated(sub, g):
        return sub if g is None else sub[sub["vrp"] > g]

    print("\nIn-sample gate scan (vol-swap P&L after the 2-pt cost):")
    scan = {}
    for g in GATES:
        s = summarize(gated(is_, g), "volswap")
        scan[str(g)] = s
        print(f"  gate {str(g):>5}: n {s['n']:4d}, mean {s['mean_volpts']:+.2f} pts, NW t {s['nw_t']:+.2f}, "
              f"monthly Sharpe {s['monthly_sharpe']:.2f}")
    best = max(GATES, key=lambda g: scan[str(g)]["monthly_sharpe"])
    print(f"picked gate: {best}")

    rows = []
    for label, sub in [("IS 2021-04..2024-06", is_), ("OOS 2024-07..2026-11", oos)]:
        for g in ([None] if best is None else [None, best]):
            for col in ["volswap", "varswap"]:
                s = summarize(gated(sub, g), col)
                rows.append({"period": label, "rule": "always" if g is None else f"vrp>{g:g}", "payoff": col, **s})
    tab = pd.DataFrame(rows)
    cols = ["period", "rule", "payoff", "n", "mean_volpts", "nw_t", "p", "hit", "worst", "monthly_sharpe"]
    print("\n" + tab[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # does the gate help out of sample? compare gated vs ungated on the same days
    if best is not None:
        g_on = oos["vrp"] > best
        diff = oos["volswap"].where(g_on, 0.0) - oos["volswap"] * g_on.mean()
        m, t = nw_t(diff.to_numpy())
        print(f"\nOOS gate value vs same average exposure, NW t = {t:+.2f}")
    by_year = done.groupby(done.index.year)["volswap"].agg(["count", "mean"]).round(2)
    print("\nVol-swap P&L by year opened (always sell):\n" + by_year.to_string())
    (HERE / "results.json").write_text(json.dumps({"cost_volpts": COST, "gate": best, "is_scan": scan,
                                                   "table": rows, "by_year": by_year.to_dict("index")},
                                                  indent=2, default=float))


if __name__ == "__main__":
    main()
