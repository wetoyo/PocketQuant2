"""Offline tests for the 2026-12-15 idea studies (vol-managed SPY, weekly sector reversal,
gold vs real yields): experiments/ideas_lib/exposure.py, xsection.py and yahoo_chart.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from ideas_lib.exposure import (in_minus_out, known_asof, period_end_days, permuted_targets,  # noqa: E402
                                schedule, simulate_exposure, trailing_vol, vol_target_weight)
from ideas_lib.xsection import (execution_days, period_returns, period_rf, random_k_gross,  # noqa: E402
                                rank_weights, rebalance_returns, trailing_return)
from ideas_lib.yahoo_chart import parse_chart  # noqa: E402

DAYS = pd.bdate_range("2024-01-01", "2024-03-29")


# ---- exposure: calendars, vol weights, as-of lookups

def test_period_end_days_week_and_month():
    w = period_end_days(DAYS, "W")
    assert all(d.dayofweek == 4 for d in w)  # every week in a bdate_range ends on a Friday
    assert len(w) == len(set(DAYS.to_period("W-FRI")))
    m = period_end_days(DAYS, "M")
    assert list(m) == list(pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"]))
    holiday_week = DAYS.drop(pd.Timestamp("2024-01-05"))  # Friday missing -> Thursday ends the week
    assert pd.Timestamp("2024-01-04") in period_end_days(holiday_week, "W")


def test_trailing_vol_and_vol_target_weight():
    r = pd.Series(np.tile([0.01, -0.01], 30), index=DAYS[:60])
    v = trailing_vol(r, 20)
    assert v.iloc[:19].isna().all()
    assert v.iloc[19] == pytest.approx(r.iloc[:20].std() * np.sqrt(252))
    vol = pd.Series([0.10, 0.15, 0.30, 0.60])
    assert vol_target_weight(vol, 0.15, 1.5).tolist() == pytest.approx([1.5, 1.0, 0.5, 0.25])
    assert vol_target_weight(vol, 0.15, 1.5, power=2).tolist() == pytest.approx([1.5, 1.0, 0.25, 0.0625])


def test_known_asof_uses_previous_observation_when_strict():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04"]))
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    assert known_asof(s, dates, strictly_before=True).tolist() == [1.0, 2.0, 2.0, 3.0]
    assert known_asof(s, dates, strictly_before=False).tolist() == [2.0, 2.0, 3.0, 3.0]


def test_schedule_moves_decisions_to_execution_day():
    dec = pd.Series([0.5, np.nan, 1.2], index=DAYS[[1, 3, 9]])
    t = schedule(dec, DAYS[:10], lag=1)
    assert t.iloc[2] == 0.5 and t.notna().sum() == 1  # NaN decision dropped, last one past the end
    with pytest.raises(ValueError):
        schedule(pd.Series([1.0], index=[pd.Timestamp("2024-01-06")]), DAYS, lag=1)  # Saturday


# ---- exposure: simulator

def _flat(n=6, r=0.01, rf=0.0):
    idx = DAYS[:n]
    return pd.Series(r, index=idx), pd.Series(rf, index=idx)


def test_simulate_full_weight_tracks_asset_after_entry():
    r, rf = _flat()
    t = pd.Series(np.nan, index=r.index)
    t.iloc[0] = 1.0
    s = simulate_exposure(t, r, rf, cost_per_side=0.001)
    assert s.w.tolist() == [0, 1, 1, 1, 1, 1]
    assert s.net.iloc[0] == pytest.approx(-0.001)  # buy at day 0 close, pays cost, no return yet
    assert s.net.iloc[1:].tolist() == pytest.approx([0.01] * 5)
    assert s.turnover.sum() == pytest.approx(1.0)


def test_simulate_half_weight_drifts_and_rebalances():
    r, rf = _flat(r=0.10, rf=0.0)
    t = pd.Series(np.nan, index=r.index)
    t.iloc[0] = 0.5
    t.iloc[2] = 0.5
    s = simulate_exposure(t, r, rf, cost_per_side=0.0)
    drift = 0.5 * 1.1 / 1.05
    assert s.w.iloc[1] == pytest.approx(0.5)
    assert s.w.iloc[2] == pytest.approx(drift)
    assert s.net.iloc[2] == pytest.approx(drift * 0.10)
    assert s.turnover.iloc[2] == pytest.approx(abs(0.5 - drift * 1.1 / (1 + drift * 0.10)))
    assert s.w.iloc[3] == pytest.approx(0.5)


def test_simulate_leverage_pays_borrow_spread_and_band_skips_small_trades():
    r, rf = _flat(r=0.0, rf=0.0001)
    t = pd.Series(np.nan, index=r.index)
    t.iloc[0] = 1.5
    s = simulate_exposure(t, r, rf, cost_per_side=0.0, borrow_spread=0.0365)
    # day 1 is a Tuesday (1 calendar day): cash -0.5 pays rf and the spread
    assert s.net.iloc[1] == pytest.approx(-0.5 * 0.0001 - 0.5 * 0.0365 / 365)
    t.iloc[3] = 1.45
    sb = simulate_exposure(t, r, rf, cost_per_side=0.0, band=0.10)
    assert sb.traded.sum() == 1  # the 1.45 target is inside the band


def test_permuted_targets_keeps_values_and_days():
    t = pd.Series(np.nan, index=DAYS[:10])
    t.iloc[[1, 4, 7]] = [0.2, 0.5, 0.9]
    p = permuted_targets(t, np.random.default_rng(0))
    assert p.notna().tolist() == t.notna().tolist()
    assert sorted(p.dropna()) == [0.2, 0.5, 0.9]


def test_in_minus_out_difference_and_sign():
    rng = np.random.default_rng(1)
    on = pd.Series(np.tile([1, 1, 0, 0], 100), index=pd.RangeIndex(400)).astype(bool)
    e = pd.Series(rng.normal(0, 0.01, 400)) + on * 0.004
    res = in_minus_out(e, on)
    assert res["diff"] == pytest.approx(e[on].mean() - e[~on].mean())
    assert res["t"] > 2 and res["p_one_sided"] < 0.05


def test_vol_weights_do_not_look_ahead():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = pd.Series(rng.normal(0, 0.01, 300), index=idx)
    t1 = schedule(vol_target_weight(trailing_vol(r, 21), 0.15, 1.5), idx, lag=1)
    r2 = r.copy()
    r2.iloc[200:] *= 5  # change the future only
    t2 = schedule(vol_target_weight(trailing_vol(r2, 21), 0.15, 1.5), idx, lag=1)
    pd.testing.assert_series_equal(t1.iloc[:201], t2.iloc[:201])  # trade at 200's close uses data <= 199
    assert not np.allclose(t1.iloc[201:].dropna(), t2.iloc[201:].dropna())


# ---- xsection

PX = pd.DataFrame({"A": [100, 101, 102, 103, 104, 105.0], "B": [50, 49, 48, 50, 52, 51.0]}, index=DAYS[:6])


def test_execution_days_and_period_returns():
    dec = DAYS[[0, 2, 4]]
    ex = execution_days(PX.index, dec, lag=1)
    assert list(ex) == list(DAYS[[1, 3, 5]])
    pr = period_returns(PX, dec, lag=1)
    assert list(pr.index) == list(dec[:2])
    assert pr.loc[dec[0], "A"] == pytest.approx(103 / 101 - 1)
    assert pr.loc[dec[1], "B"] == pytest.approx(51 / 50 - 1)
    rf = pd.Series(0.001, index=PX.index)
    prf = period_rf(rf, PX.index, dec, lag=1)
    assert prf.iloc[0] == pytest.approx(1.001 ** 2 - 1)


def test_trailing_return_known_at_decision():
    tr = trailing_return(PX, DAYS[[2, 5]], 2)
    assert tr.loc[DAYS[2], "A"] == pytest.approx(102 / 100 - 1)
    assert tr.loc[DAYS[5], "B"] == pytest.approx(51 / 50 - 1)


def test_rank_weights_modes():
    s = pd.DataFrame([[0.03, -0.01, 0.02, -0.05], [np.nan, 0.0, 0.1, 0.2]], columns=list("abcd"))
    ls = rank_weights(s, 1, "long_short")
    assert ls.iloc[0].tolist() == [-1.0, 0.0, 0.0, 1.0]
    lb = rank_weights(s, 2, "long_bottom")
    assert lb.iloc[0].tolist() == [0.0, 0.5, 0.0, 0.5]
    lt = rank_weights(s, 1, "long_top")
    assert lt.iloc[1].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert rank_weights(s, 2, "long_short").iloc[1].isna().all()  # 3 scores < 2k
    with pytest.raises(ValueError):
        rank_weights(s, 1, "short_only")


def test_rebalance_returns_long_short_with_drift_fee_and_costs():
    idx = pd.date_range("2024-01-05", periods=2, freq="W-FRI")
    rets = pd.DataFrame({"a": [0.10, 0.0], "b": [-0.10, 0.0]}, index=idx)
    rf = pd.Series(0.001, index=idx)
    w = pd.DataFrame({"a": [0.5, 0.5], "b": [-0.5, -0.5]}, index=idx)
    out = rebalance_returns(w, rets, rf, cost_per_side=0.001, short_fee=0.052, years_per_period=1 / 52)
    assert out.gross.iloc[0] == pytest.approx(0.5 * 0.10 + 0.5 * 0.10 + 0.001)
    assert out.turnover.iloc[0] == pytest.approx(1.0)
    assert out.fee.iloc[0] == pytest.approx(0.5 * 0.001)
    nav = 1.101
    drift = np.array([0.5 * 1.1, -0.5 * 0.9]) / nav
    assert out.turnover.iloc[1] == pytest.approx(np.abs(np.array([0.5, -0.5]) - drift).sum())
    assert out.net.iloc[1] == pytest.approx(out.gross.iloc[1] - out.cost.iloc[1] - out.fee.iloc[1])


def test_rebalance_returns_long_only_equals_weighted_sum():
    idx = pd.date_range("2024-01-05", periods=3, freq="W-FRI")
    rets = pd.DataFrame({"a": [0.01, 0.02, -0.01], "b": [0.03, -0.02, 0.0]}, index=idx)
    w = pd.DataFrame(0.5, index=idx, columns=["a", "b"])
    out = rebalance_returns(w, rets, pd.Series(0.0, index=idx), 0.0)
    assert out.gross.tolist() == pytest.approx((rets * 0.5).sum(axis=1).tolist())


def test_random_k_gross_shapes_and_neutrality():
    rets = pd.DataFrame(np.full((5, 4), 0.01))
    lo = random_k_gross(rets, 2, 3, np.random.default_rng(0))
    ls = random_k_gross(rets, 2, 3, np.random.default_rng(0), long_short=True)
    assert lo.shape == (3, 5) and np.allclose(lo, 0.01) and np.allclose(ls, 0.0)


# ---- yahoo_chart parser (offline payload)

def test_parse_chart_payload():
    ts = [1704205800, 1704292200]  # 2024-01-02 / 2024-01-03 09:30 New York
    payload = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": ts,
        "indicators": {"quote": [{"open": [1, 2], "high": [1, 2], "low": [1, 2], "close": [10.0, 11.0],
                                  "volume": [5, 6]}],
                       "adjclose": [{"adjclose": [9.5, 10.5]}]},
        "events": {"dividends": {"x": {"amount": 0.25, "date": ts[1]}}},
    }]}}
    df = parse_chart(payload)
    assert list(df.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert df.adjclose.tolist() == [9.5, 10.5] and df.dividend.tolist() == [0.0, 0.25]
