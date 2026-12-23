"""Regime gates on a daily indicator (e.g. a credit spread) and lagged positions on trading days.

A gate is computed on the indicator's own dates (its own N observations), forward-filled onto the
traded asset's calendar, then shifted so that the value known at close t is the position held over
day t+1 (earning close t -> close t+1). Pure pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def below_ma(x: pd.Series, n: int) -> pd.Series:
    """True when x_t < its trailing n-observation mean (including t); NaN until n obs exist."""
    x = x.dropna()
    ma = x.rolling(n, min_periods=n).mean()
    out = (x < ma).astype(float)
    return out.where(ma.notna())


def not_rising(x: pd.Series, n: int) -> pd.Series:
    """True when x_t - x_{t-n} <= 0 (n observations back); NaN until available."""
    x = x.dropna()
    ch = x - x.shift(n)
    return (ch <= 0).astype(float).where(ch.notna())


def positions_on(signal: pd.Series, dates: pd.DatetimeIndex, lag: int = 1) -> pd.Series:
    """Signal known at each date's close, as the position held DURING each of ``dates``.

    The signal is forward-filled onto ``dates`` (latest value dated on or before each date), then
    shifted ``lag`` trading days. Days with no signal yet are NaN.
    """
    d = pd.DatetimeIndex(dates)
    s = signal.reindex(d.union(signal.index)).ffill().reindex(d)
    return s.shift(lag)


def switches(pos: pd.Series) -> int:
    """Number of position changes (each entry or exit counts once)."""
    p = pos.dropna().to_numpy(dtype=float)
    return int(np.count_nonzero(np.diff(p)))
