"""Rule-based NYSE holiday calendar and pre/post-holiday flags (pure pandas, no network).

``nyse_holidays`` computes the *scheduled* full-day closures from the rules alone, so a study can
tell a holiday that was known in advance from an unscheduled closure (9/11, Hurricane Sandy, a
presidential funeral, the 1977 blackout), which shows up in price data as the same kind of gap.

Rules (observed dates; Saturday -> Friday, Sunday -> Monday unless noted):
  * New Year's Day, Jan 1. Sunday -> Monday. Saturday -> NOT observed (NYSE does not close on the
    Friday Dec 31 before; e.g. 2021-12-31 and 2010-12-31 were trading days).
  * Martin Luther King Jr. Day, 3rd Monday of January, from 1998.
  * Washington's Birthday / Presidents' Day, 3rd Monday of February (from 1971; Feb 22 before).
  * Good Friday, two days before Easter Sunday (Gregorian computus).
  * Memorial Day, last Monday of May (from 1971; May 30 before).
  * Juneteenth, June 19, from 2022.
  * Independence Day, July 4.
  * Labor Day, 1st Monday of September.
  * Presidential Election Day (Tuesday after the first Monday of November) in presidential
    election years up to 1980 -- the NYSE closed for it by rule until 1980 (optional, on by default).
  * Thanksgiving, 4th Thursday of November.
  * Christmas, Dec 25.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def easter_sunday(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian / Meeus-Jones-Butcher algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return dt.date(year, month, day + 1)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th (1-based) given weekday (Mon=0) of a month; n=-1 for the last one."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: dt.date, saturday_to_friday: bool = True) -> dt.date | None:
    if d.weekday() == 5:
        return d - dt.timedelta(days=1) if saturday_to_friday else None
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def nyse_holidays(start_year: int, end_year: int, election_days: bool = True) -> pd.Series:
    """Scheduled NYSE full-day closures for the years given, as a Series name-by-date (sorted)."""
    out = {}
    for y in range(start_year, end_year + 1):
        ny = _observed(dt.date(y, 1, 1), saturday_to_friday=False)
        if ny:
            out[ny] = "New Year's Day"
        if y >= 1998:
            out[nth_weekday(y, 1, 0, 3)] = "Martin Luther King Jr. Day"
        out[nth_weekday(y, 2, 0, 3) if y >= 1971 else _observed(dt.date(y, 2, 22))] = "Washington's Birthday"
        out[easter_sunday(y) - dt.timedelta(days=2)] = "Good Friday"
        out[nth_weekday(y, 5, 0, -1) if y >= 1971 else _observed(dt.date(y, 5, 30))] = "Memorial Day"
        if y >= 2022:
            out[_observed(dt.date(y, 6, 19))] = "Juneteenth"
        out[_observed(dt.date(y, 7, 4))] = "Independence Day"
        out[nth_weekday(y, 9, 0, 1)] = "Labor Day"
        if election_days and y <= 1980 and y % 4 == 0:
            out[nth_weekday(y, 11, 0, 1) + dt.timedelta(days=1)] = "Election Day"
        out[nth_weekday(y, 11, 3, 4)] = "Thanksgiving"
        out[_observed(dt.date(y, 12, 25))] = "Christmas"
    s = pd.Series(out)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def weekday_gaps(trading_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Weekdays inside the span of ``trading_days`` with no trading row (NaN or absent rows alike)."""
    d = pd.DatetimeIndex(trading_days).sort_values()
    return pd.bdate_range(d[0], d[-1]).difference(d)


def split_closures(weekday_gaps: pd.DatetimeIndex, holidays: pd.Series) -> tuple[pd.Series, pd.DatetimeIndex]:
    """Split weekday no-trade dates into (scheduled holidays found in the data, unscheduled gaps)."""
    gaps = pd.DatetimeIndex(weekday_gaps)
    sched = holidays[holidays.index.isin(gaps)]
    return sched, gaps[~gaps.isin(holidays.index)]


def holiday_neighbour_flags(trading_days: pd.DatetimeIndex, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    """Per trading day: ``pre`` = last trading day before a holiday, ``post`` = first one after.

    Holidays outside the span of ``trading_days`` are ignored. Calendars are published in
    advance, so knowing at close t-1 that t is the last day before a holiday is not look-ahead.
    """
    d = pd.DatetimeIndex(trading_days).sort_values()
    h = pd.DatetimeIndex(holidays)
    h = h[(h > d[0]) & (h < d[-1])]
    pre_pos = np.searchsorted(d.values, h.values, side="left") - 1
    post_pos = np.searchsorted(d.values, h.values, side="right")
    pre = np.zeros(len(d), bool)
    post = np.zeros(len(d), bool)
    pre[pre_pos] = True
    post[post_pos] = True
    return pd.DataFrame({"pre": pre, "post": post}, index=d)


def random_days_per_year(dates: pd.DatetimeIndex, counts: pd.Series, rng) -> np.ndarray:
    """Placebo flags: in each year, ``counts[year]`` trading days drawn at random without replacement."""
    d = pd.DatetimeIndex(dates)
    years = d.year.to_numpy()
    out = np.zeros(len(d), bool)
    for y, k in counts.items():
        idx = np.flatnonzero(years == y)
        k = int(min(k, len(idx)))
        if k:
            out[rng.choice(idx, size=k, replace=False)] = True
    return out
