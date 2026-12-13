"""Perpetual-swap funding helpers (Deribit BTC-PERPETUAL style), pure pandas.

Deribit's ``get_funding_rate_history`` rows are hourly. In the data, ``interest_8h`` equals the
sum of the last eight ``interest_1h`` values (corr 0.999, median ratio 1.000), so ``interest_1h``
is the funding accrued in the hour ending at the row's timestamp (as a fraction of notional; a
positive value means longs pay shorts) and ``interest_8h`` is its trailing 8-hour total.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_funding(interest_1h: pd.Series) -> pd.Series:
    """Funding accrued over each UTC day D (hours ending D 01:00 .. D+1 00:00), labelled D."""
    s = interest_1h.dropna()
    day = (s.index - pd.Timedelta(hours=1)).floor("D")
    return s.groupby(day).sum().rename("funding")


def trailing_8h_rate(daily: pd.Series, days: int = 7) -> pd.Series:
    """Mean 8-hour funding rate over the trailing ``days`` UTC days (known at day D's close)."""
    return (daily.rolling(days, min_periods=days).sum() / (3 * days)).rename("signal")


def threshold_positions(signal: pd.Series, lo: float, hi: float | None = None) -> pd.Series:
    """+1 when signal < lo; -1 when hi is given and signal > hi; else 0. NaN where signal is NaN.

    The result is the target known at each day's close; shift it one day before trading.
    """
    p = pd.Series(0.0, index=signal.index)
    p[signal < lo] = 1.0
    if hi is not None:
        p[signal > hi] = -1.0
    return p.where(signal.notna())


def perp_returns(price_ret: pd.Series, funding: pd.Series, pos: pd.Series, cost_side: float) -> pd.Series:
    """Daily P&L of holding ``pos`` (already lagged: the position during day t) in the perp.

    pos * (price return - funding accrued that day) - cost_side * |pos_t - pos_{t-1}|.
    Longs pay positive funding and shorts receive it. Missing positions count as flat.
    """
    df = pd.concat([price_ret, funding, pos], axis=1, keys=["r", "f", "p"]).dropna(subset=["r"])
    p = df.p.fillna(0.0)
    f = df.f.fillna(0.0)
    turn = p.diff().abs().fillna(p.abs())
    return (p * (df.r - f) - cost_side * turn).rename("strategy")
