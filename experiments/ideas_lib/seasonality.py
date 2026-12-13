"""Turn-of-the-month (TOM) helpers.

A TOM window (last_n, first_m) holds the index over the returns of the last ``last_n``
trading days of each month and the first ``first_m`` trading days of the next one. The
trading calendar is published in advance, so knowing "the 2nd-last trading day of the month"
at the time is not look-ahead. A return on day t is close(t-1) -> close(t): to earn the
returns of the window you buy at the close of the day before its first day and sell at the
close of its last day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_positions(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per trading day: 1-based position from the month's start and from its end."""
    d = pd.DatetimeIndex(dates)
    key = d.year * 12 + d.month
    s = pd.Series(1, index=d)
    from_start = s.groupby(key).cumsum().to_numpy()
    size = s.groupby(key).transform("size").to_numpy()
    return pd.DataFrame({"from_start": from_start, "from_end": size - from_start + 1}, index=d)


def tom_flags(dates: pd.DatetimeIndex, last_n: int, first_m: int) -> pd.Series:
    """True on days whose return is held under the (last_n, first_m) window."""
    p = month_positions(dates)
    return pd.Series((p.from_end <= last_n) | (p.from_start <= first_m), index=p.index, name="in")


def daily_rf(dtb3: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Daily T-bill return from DTB3 (% discount, actual/360), using the previous day's rate."""
    d = pd.DatetimeIndex(dates)
    rate = dtb3.reindex(d.union(dtb3.index)).ffill().reindex(d) / 100.0
    days = d.to_series().diff().dt.days.fillna(0).to_numpy()
    return pd.Series(rate.shift(1).fillna(0).to_numpy() * days / 360.0, index=d, name="rf")


def round_trip_costs(flags: pd.Series, cost_rt: float) -> pd.Series:
    """Return drag: half a round trip on each entry day and on each exit day.

    Entry happens at the close before the first flagged day, so its half is charged on that
    first flagged day's return; the exit half is charged on the last flagged day of a run.
    """
    f = flags.astype(int).to_numpy()
    prev = np.concatenate(([0], f[:-1]))
    nxt = np.concatenate((f[1:], [0]))
    entry = (f == 1) & (prev == 0)
    exit_ = (f == 1) & (nxt == 0)
    return pd.Series((entry.astype(float) + exit_.astype(float)) * cost_rt / 2.0, index=flags.index)


def strategy_returns(asset: pd.Series, rf: pd.Series, flags: pd.Series, cost_rt: float) -> pd.Series:
    """In the asset on flagged days, in T-bills otherwise, minus round-trip costs."""
    f = flags.reindex(asset.index).fillna(False).astype(bool)
    r = np.where(f, asset, rf.reindex(asset.index).fillna(0.0))
    return pd.Series(r, index=asset.index) - round_trip_costs(f, cost_rt)


def random_contiguous_flags(dates: pd.DatetimeIndex, length: int, rng) -> pd.Series:
    """Placebo: in each month, ``length`` contiguous trading days at a random start (within the month)."""
    p = month_positions(dates)
    size = (p.from_start + p.from_end - 1).to_numpy()
    key = pd.DatetimeIndex(dates).year * 12 + pd.DatetimeIndex(dates).month
    months, first_idx = np.unique(key, return_index=True)
    starts = np.empty(len(months), dtype=int)
    for j, i0 in enumerate(first_idx):
        n = size[i0]
        starts[j] = rng.integers(1, max(n - length + 1, 1) + 1)
    start_of = dict(zip(months, starts))
    st = np.array([start_of[k] for k in key])
    fs = p.from_start.to_numpy()
    return pd.Series((fs >= st) & (fs < st + length), index=p.index)
