"""Overnight (close-to-open) vs intraday (open-to-close) return legs from daily OHLC.

Yahoo's open/close are split-adjusted but not dividend-adjusted. On an ex-dividend day the
open has already dropped by about the dividend, which a holder from the prior close receives,
so the cash dividend is added to the overnight leg:

    overnight[t] = (open[t] + div[t]) / close[t-1] - 1
    intraday[t]  = close[t] / open[t] - 1

so (1 + overnight)(1 + intraday) is within a few 1e-5 of the adjusted-close (total) return
(the dividend is credited at the open rather than reinvested at the close).

Cash interest: brokers credit interest on balances held overnight. The overnight strategy
holds the ETF overnight and cash only intraday, so it earns no T-bill interest. The intraday
strategy holds cash overnight, so it earns the full day's T-bill accrual.
"""

from __future__ import annotations

import pandas as pd


def legs(df: pd.DataFrame) -> pd.DataFrame:
    """Overnight, intraday and total (adjclose) daily returns; first row dropped."""
    pc = df["close"].shift(1)
    out = pd.DataFrame({
        "overnight": (df["open"] + df["dividend"]) / pc - 1.0,
        "intraday": df["close"] / df["open"] - 1.0,
        "total": df["adjclose"].pct_change(),
    }, index=df.index)
    return out.iloc[1:]


def strategy_returns(lg: pd.DataFrame, rf: pd.Series, cost_per_side: float) -> pd.DataFrame:
    """Daily net returns of the overnight-only, intraday-only and buy & hold strategies.

    Overnight and intraday each trade twice a day (one buy, one sell): 2 * cost_per_side.
    Buy & hold pays nothing.
    """
    rf = rf.reindex(lg.index).fillna(0.0)
    c = 2.0 * cost_per_side
    return pd.DataFrame({
        "overnight": lg["overnight"] - c,
        "intraday": (1.0 + rf) * (1.0 + lg["intraday"]) - 1.0 - c,
        "buy_hold": lg["total"],
    }, index=lg.index)
