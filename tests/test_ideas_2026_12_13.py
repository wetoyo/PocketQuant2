"""Offline tests for the 2026-12-13 studies' shared helpers (no network, no vectorbt):
ideas_lib.market_calendar (rule-based NYSE holidays), ideas_lib.gates (credit-spread gate),
ideas_lib.funding (perp funding P&L) and the new ideas_lib.perf helpers.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from ideas_lib.funding import daily_funding, perp_returns, threshold_positions, trailing_8h_rate  # noqa: E402
from ideas_lib.gates import below_ma, not_rising, positions_on, switches  # noqa: E402
from ideas_lib.market_calendar import (easter_sunday, holiday_neighbour_flags, nth_weekday,  # noqa: E402
                                       nyse_holidays, random_days_per_year, split_closures, weekday_gaps)
from ideas_lib.perf import circular_shift_placebo, nw_mean_diff  # noqa: E402


# ---- market calendar

def test_easter_known_dates():
    known = {1971: "1971-04-11", 2000: "2000-04-23", 2019: "2019-04-21", 2024: "2024-03-31", 2025: "2025-04-20",
             2038: "2038-04-25"}
    for y, d in known.items():
        assert str(easter_sunday(y)) == d


def test_nth_weekday():
    assert str(nth_weekday(2024, 1, 0, 3)) == "2024-01-15"   # MLK
    assert str(nth_weekday(2024, 5, 0, -1)) == "2024-05-27"  # Memorial Day
    assert str(nth_weekday(2024, 11, 3, 4)) == "2024-11-28"  # Thanksgiving
    assert str(nth_weekday(2026, 9, 0, 1)) == "2026-09-07"   # Labor Day


def test_nyse_holidays_2022_matches_published_schedule():
    h = nyse_holidays(2022, 2022)
    expected = ["2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20", "2022-07-04",
                "2022-09-05", "2022-11-24", "2022-12-26"]  # New Year's on a Saturday is not observed
    assert [str(d.date()) for d in h.index] == expected


def test_nyse_holidays_observance_and_eras():
    h21 = nyse_holidays(2021, 2021).index
    assert pd.Timestamp("2021-07-05") in h21 and pd.Timestamp("2021-12-24") in h21   # Sun -> Mon, Sat -> Fri
    assert not any(d.month == 6 for d in h21)                                         # no Juneteenth before 2022
    assert pd.Timestamp("2021-12-31") not in h21                                      # 2022-01-01 Saturday
    h97 = nyse_holidays(1997, 1997)
    assert "Martin Luther King Jr. Day" not in h97.values
    assert "Martin Luther King Jr. Day" in nyse_holidays(1998, 1998).values
    assert pd.Timestamp("1976-11-02") in nyse_holidays(1976, 1976).index              # Election Day to 1980
    assert "Election Day" not in nyse_holidays(1984, 1984).values
    assert "Election Day" not in nyse_holidays(1976, 1976, election_days=False).values


def test_gaps_split_into_scheduled_and_unscheduled():
    days = pd.bdate_range("2001-08-27", "2001-09-30")
    closed = pd.DatetimeIndex(["2001-09-03", "2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14"])
    trading = days.difference(closed)
    gaps = weekday_gaps(trading)
    assert list(gaps) == list(closed)
    sched, unsched = split_closures(gaps, nyse_holidays(2001, 2001))
    assert list(sched.index) == [pd.Timestamp("2001-09-03")] and sched.iloc[0] == "Labor Day"
    assert [str(d.date()) for d in unsched] == ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14"]


def test_holiday_neighbour_flags_monday_holiday():
    days = pd.bdate_range("2024-05-20", "2024-06-07").difference(pd.DatetimeIndex(["2024-05-27"]))
    f = holiday_neighbour_flags(days, pd.DatetimeIndex(["2024-05-27", "2030-01-01"]))
    assert list(f.index[f.pre]) == [pd.Timestamp("2024-05-24")]   # Friday before Memorial Day
    assert list(f.index[f.post]) == [pd.Timestamp("2024-05-28")]  # Tuesday after


def test_random_days_per_year_counts():
    days = pd.bdate_range("2020-01-01", "2022-12-31")
    counts = pd.Series({2020: 9, 2021: 8, 2022: 10})
    f = random_days_per_year(days, counts, np.random.default_rng(0))
    got = pd.Series(f, index=days).groupby(days.year).sum()
    assert got.to_dict() == counts.to_dict()


# ---- gates

def _spread(n=800, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(3 + np.cumsum(rng.normal(0, 0.02, n)), index=idx)


def test_below_ma_and_not_rising_values():
    x = pd.Series([1.0, 2.0, 3.0, 1.0, 5.0], index=pd.bdate_range("2024-01-01", periods=5))
    b = below_ma(x, 3)
    assert np.isnan(b.iloc[1]) and b.iloc[2] == 0 and b.iloc[3] == 1 and b.iloc[4] == 0
    r = not_rising(x, 2)
    assert np.isnan(r.iloc[1]) and r.iloc[2] == 0 and r.iloc[3] == 1 and r.iloc[4] == 0


def test_gate_positions_do_not_look_ahead():
    s = _spread()
    stock_days = pd.bdate_range("2000-01-03", periods=900)
    cut = 500
    s2 = s.copy()
    s2.iloc[cut + 1:] = s2.iloc[cut + 1:] * -5 + 10   # scramble everything after the cutoff
    for sig in (lambda x: below_ma(x, 63), lambda x: not_rising(x, 21)):
        p1 = positions_on(sig(s), stock_days, lag=1)
        p2 = positions_on(sig(s2), stock_days, lag=1)
        # the position for day cut+1 uses data through day cut only
        pd.testing.assert_series_equal(p1.iloc[:cut + 2], p2.iloc[:cut + 2])
        assert not p1.iloc[cut + 2:].equals(p2.iloc[cut + 2:])


def test_positions_on_ffills_bond_holidays_and_lags():
    sig = pd.Series([1.0, 0.0, 1.0], index=pd.DatetimeIndex(["2024-10-11", "2024-10-15", "2024-10-16"]))
    days = pd.DatetimeIndex(["2024-10-11", "2024-10-14", "2024-10-15", "2024-10-16", "2024-10-17"])
    p = positions_on(sig, days, lag=1)
    assert np.isnan(p.iloc[0])
    assert p.iloc[1:].tolist() == [1.0, 1.0, 0.0, 1.0]   # Columbus Day: stocks open, bonds shut -> keep Friday's
    assert switches(p) == 2


# ---- funding

def test_daily_funding_labels_hours_ending_in_day():
    idx = pd.date_range("2024-01-01 00:00", "2024-01-03 00:00", freq="h")
    s = pd.Series(1.0, index=idx)
    d = daily_funding(s)
    # 2024-01-01 00:00 belongs to 2023-12-31; 01:00..2024-01-02 00:00 to 2024-01-01
    assert d.loc["2023-12-31"] == 1 and d.loc["2024-01-01"] == 24 and d.loc["2024-01-02"] == 24
    t = trailing_8h_rate(pd.Series(0.0003, index=pd.date_range("2024-01-01", periods=10)), days=7)
    assert np.isnan(t.iloc[5]) and np.isclose(t.iloc[6], 0.0001)


def test_threshold_positions():
    sig = pd.Series([np.nan, -1.0, 0.5, 2.0, 5.0])
    assert threshold_positions(sig, 1.0).tolist()[1:] == [1, 1, 0, 0]
    p = threshold_positions(sig, 1.0, 3.0)
    assert np.isnan(p.iloc[0]) and p.tolist()[1:] == [1, 1, 0, -1]


def test_perp_returns_funding_sign_and_costs():
    idx = pd.date_range("2024-01-01", periods=4)
    r = pd.Series([0.0, 0.01, 0.01, 0.01], index=idx)
    fund = pd.Series(0.001, index=idx)
    pos = pd.Series([np.nan, 1.0, 1.0, -1.0], index=idx)
    out = perp_returns(r, fund, pos, cost_side=0.0005)
    assert np.allclose(out.to_numpy(), [0.0, 0.01 - 0.001 - 0.0005, 0.009, -0.01 + 0.001 - 2 * 0.0005])


def test_funding_signal_does_not_look_ahead():
    rng = np.random.default_rng(3)
    idx = pd.date_range("2024-01-01 01:00", periods=24 * 60, freq="h")
    h = pd.Series(rng.normal(1e-5, 2e-5, len(idx)), index=idx)
    cut = pd.Timestamp("2024-02-01")                # end of UTC day 2024-01-31
    h2 = h.copy()
    h2[h2.index > cut] += 1e-3
    lo = 8e-5  # about the median trailing 8h rate of this series (24 * 7 * 1e-5 / 21)
    p1 = threshold_positions(trailing_8h_rate(daily_funding(h)), lo).shift(1)
    p2 = threshold_positions(trailing_8h_rate(daily_funding(h2)), lo).shift(1)
    # position held over 2024-02-01 is decided at the 2024-01-31 close: unchanged
    pd.testing.assert_series_equal(p1.loc[:"2024-02-01"], p2.loc[:"2024-02-01"])
    assert not p1.loc["2024-02-02":].equals(p2.loc["2024-02-02":])


# ---- perf helpers

def test_nw_mean_diff_matches_simple_means():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0, 1, 1000))
    f = pd.Series(rng.random(1000) < 0.1)
    d = nw_mean_diff(x, f)
    assert np.isclose(d["mean_in"], x[f].mean()) and np.isclose(d["mean_out"], x[~f].mean())
    assert np.isclose(d["diff"], x[f].mean() - x[~f].mean()) and d["n_in"] == int(f.sum())
    x2 = x + 0.5 * f
    assert nw_mean_diff(x2, f)["t"] > 3


def test_circular_shift_placebo_detects_perfect_timing():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 0.01, 2000))
    good = (a > 0).astype(float)
    res = circular_shift_placebo(good, a, n_draws=300, min_shift=20, seed=0)
    assert res["p_value"] < 0.01
    noise = pd.Series((rng.random(2000) < 0.5).astype(float))
    assert circular_shift_placebo(noise, a, n_draws=300, min_shift=20, seed=0)["p_value"] > 0.01
