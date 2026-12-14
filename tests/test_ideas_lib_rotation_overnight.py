"""Offline tests for experiments/ideas_lib yahoo_chart parsing, rotation (sector momentum) and
overnight-leg helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from ideas_lib.overnight import legs, strategy_returns  # noqa: E402
from ideas_lib.rotation import (equal_weights, momentum_score, month_end, monthly_rf,  # noqa: E402
                                random_topk_gross, rebalance_returns, topk_weights)
from ideas_lib.yahoo_chart import parse_chart  # noqa: E402


def _payload():
    # 2024-01-02/03/04 at 09:30 New York (14:30 UTC); dividend ex-date on the 3rd
    ts = [1704205800, 1704292200, 1704378600]
    return {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": ts,
        "indicators": {"quote": [{"open": [100.0, 100.0, 101.0], "high": [102, 102, 103], "low": [99, 99, 100],
                                  "close": [101.0, 100.5, 102.0], "volume": [10, 20, 30]}],
                       "adjclose": [{"adjclose": [99.5, 100.5, 102.0]}]},
        "events": {"dividends": {"1704292200": {"amount": 1.0, "date": 1704292200}}},
    }]}}


def test_parse_chart_dates_columns_and_dividend():
    df = parse_chart(_payload())
    assert list(df.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03", "2024-01-04"]
    assert list(df.columns) == ["open", "high", "low", "close", "volume", "adjclose", "dividend"]
    assert df["dividend"].tolist() == [0.0, 1.0, 0.0]


def test_overnight_leg_adds_dividend_and_legs_compound_to_total():
    df = parse_chart(_payload())
    lg = legs(df)
    assert lg["overnight"].iloc[0] == pytest.approx((100.0 + 1.0) / 101.0 - 1)
    assert lg["intraday"].iloc[0] == pytest.approx(100.5 / 100.0 - 1)
    tot = (1 + lg["overnight"]) * (1 + lg["intraday"]) - 1
    assert tot.iloc[1] == pytest.approx(102.0 / 100.5 - 1)  # no dividend: exact


def test_overnight_strategy_costs_and_cash():
    idx = pd.bdate_range("2024-01-01", periods=3)
    lg = pd.DataFrame({"overnight": 0.001, "intraday": 0.0, "total": 0.001}, index=idx)
    rf = pd.Series(0.0002, index=idx)
    s = strategy_returns(lg, rf, 0.0001)
    assert s["overnight"].tolist() == pytest.approx([0.0008] * 3)  # no interest, two sides
    assert s["intraday"].tolist() == pytest.approx([0.0002 - 0.0002] * 3)  # interest minus two sides
    assert s["buy_hold"].tolist() == pytest.approx([0.001] * 3)


def test_momentum_score_skips_last_month_and_has_no_lookahead():
    me = pd.date_range("2020-01-31", periods=8, freq="ME")
    px = pd.DataFrame({"A": np.arange(1.0, 9.0), "B": np.ones(8)}, index=me)
    s = momentum_score(px, lookback=3, skip=1)
    assert s["A"].iloc[4] == pytest.approx(px["A"].iloc[3] / px["A"].iloc[0] - 1)
    px2 = px.copy()
    px2.iloc[5:] = 999.0  # changing month 5+ must not change the score at month 5
    assert momentum_score(px2, 3, 1)["A"].iloc[5] == s["A"].iloc[5]


def test_topk_weights_and_rebalance_turnover_costs():
    me = pd.date_range("2020-01-31", periods=4, freq="ME")
    score = pd.DataFrame({"A": [np.nan, 3, 1, 1], "B": [np.nan, 2, 3, 3], "C": [np.nan, 1, 2, 2]}, index=me)
    w = topk_weights(score, 1)
    assert w.iloc[0].isna().all() and w.iloc[1].tolist() == [1, 0, 0] and w.iloc[2].tolist() == [0, 1, 0]
    rets = pd.DataFrame({"A": [0, 0, 0.1, 0.0], "B": [0, 0, 0.0, 0.2], "C": 0.0}, index=me)
    out = rebalance_returns(w, rets, 0.001)
    assert list(out.index) == list(me[2:])
    assert out["turnover"].tolist() == pytest.approx([1.0, 2.0])  # buy A; then sell A, buy B
    assert out["gross"].tolist() == pytest.approx([0.1, 0.2])
    assert out["net"].tolist() == pytest.approx([0.1 - 0.001, 0.2 - 0.002])


def test_equal_weight_rebalance_turnover_from_drift():
    me = pd.date_range("2020-01-31", periods=3, freq="ME")
    rets = pd.DataFrame({"A": [0.0, 0.1, 0.0], "B": [0.0, -0.1, 0.0]}, index=me)
    out = rebalance_returns(equal_weights(rets), rets, 0.0)
    # after month 2, A drifted to 0.55, B to 0.45: rebalancing trades 0.05 + 0.05
    assert out["turnover"].tolist() == pytest.approx([1.0, 0.1])


def test_month_end_monthly_rf_and_placebo_shapes():
    d = pd.bdate_range("2024-01-01", "2024-02-29")
    m = month_end(pd.DataFrame({"x": np.arange(len(d), dtype=float)}, index=d))
    assert m["x"].tolist() == [22.0, len(d) - 1.0]
    rf = monthly_rf(pd.Series(0.0001, index=d))
    assert rf.iloc[0] == pytest.approx(1.0001 ** 23 - 1)
    R = pd.DataFrame(np.eye(3), columns=list("abc"))
    p = random_topk_gross(R, 3, 5, np.random.default_rng(0))
    assert p.shape == (5, 3) and np.allclose(p, 1 / 3)
