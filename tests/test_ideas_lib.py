"""Offline tests for experiments/ideas_lib (TOM seasonality, G10 FX carry/momentum, cross-asset TSMOM)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from ideas_lib.bonds import bond_total_return, par_bond_price  # noqa: E402
from ideas_lib.fx import (excess_returns, momentum_signal, month_end_spot, net_returns,  # noqa: E402
                          rate_diff_signal, splice_rates, ts_weights, xs_weights)
from ideas_lib.perf import max_drawdown, metrics, nw_tstat, ols_alpha, repo_stats, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import (daily_rf, month_positions, random_contiguous_flags,  # noqa: E402
                                   round_trip_costs, strategy_returns, tom_flags)
from ideas_lib.tsmom import (daily_weights, month_end_days, portfolio_returns, trailing_excess,  # noqa: E402
                             tsmom_weights)

DAYS = pd.bdate_range("2024-01-01", "2024-03-31")


# ---- seasonality

def test_month_positions_and_tom_flags():
    p = month_positions(DAYS)
    jan = p.loc["2024-01"]
    assert jan.from_start.iloc[0] == 1 and jan.from_end.iloc[-1] == 1
    assert (jan.from_start + jan.from_end - 1 == len(jan)).all()
    f = tom_flags(DAYS, 2, 3)
    assert f.loc["2024-01"].tolist() == [True] * 3 + [False] * (len(jan) - 5) + [True] * 2
    assert f.sum() == 3 * 5


def test_round_trip_costs_charge_half_on_entry_and_exit():
    f = pd.Series([False, True, True, False, True, False], index=DAYS[:6])
    c = round_trip_costs(f, 0.002)
    assert c.tolist() == [0, 0.001, 0.001, 0, 0.002, 0]


def test_strategy_returns_use_cash_outside_window():
    a = pd.Series(0.01, index=DAYS[:4])
    rf = pd.Series(0.0001, index=DAYS[:4])
    f = pd.Series([False, True, True, False], index=DAYS[:4])
    r = strategy_returns(a, rf, f, 0.0)
    assert r.tolist() == pytest.approx([0.0001, 0.01, 0.01, 0.0001])


def test_daily_rf_uses_previous_rate_and_calendar_days():
    dtb3 = pd.Series([3.6, 7.2], index=pd.to_datetime(["2024-01-05", "2024-01-08"]))
    r = daily_rf(dtb3, pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"]))
    assert r.tolist() == pytest.approx([0.0, 0.036 * 3 / 360, 0.072 / 360])


def test_random_window_placebo_has_contiguous_days_per_month():
    f = random_contiguous_flags(DAYS, 4, np.random.default_rng(0))
    for _, g in f.groupby(f.index.to_period("M")):
        on = np.flatnonzero(g.to_numpy())
        assert len(on) == 4 and on[-1] - on[0] == 3


# ---- bonds

def test_par_bond_prices_at_par_and_carry_only_when_yield_flat():
    assert par_bond_price(0.05, 0.05, 9.99) == pytest.approx(1.0)
    y = pd.Series([4.0, 4.0], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert bond_total_return(y).iloc[0] == pytest.approx(0.04 / 365.25, rel=1e-6)


def test_bond_return_matches_duration_for_small_move():
    y = pd.Series([4.0, 4.01], index=pd.to_datetime(["2024-01-02", "2024-01-03"]))
    r = bond_total_return(y).iloc[0]
    # modified duration of a 10y 4% semiannual par bond is about 8.18
    assert r == pytest.approx(-8.18 * 0.0001 + 0.04 / 365.25, abs=2e-5)


# ---- fx

def test_month_end_spot_inverts_and_takes_last_obs():
    d = pd.Series([100.0, 110.0, 120.0], index=pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-28"]))
    m = month_end_spot(d, invert=True)
    assert m.tolist() == pytest.approx([1 / 110, 1 / 120])
    assert m.index[0] == pd.Timestamp("2024-01-31")


def test_splice_rates_prefers_first_series():
    idx = pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"])
    a = pd.Series([1.0, np.nan, 3.0], index=idx).dropna()
    b = pd.Series([9.0, 2.0, 9.0], index=idx)
    s = splice_rates([a, b])
    assert s.tolist() == [1.0, 2.0, 3.0] and s.index[0] == pd.Timestamp("2024-01-31")


def test_excess_returns_add_lagged_rate_differential():
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    spot = pd.DataFrame({"AUD": [1.0, 1.0, 1.1]}, index=idx)
    rates = pd.DataFrame({"AUD": [12.0, 12.0, 99.0], "USD": [0.0, 0.0, 0.0]}, index=idx)
    xr = excess_returns(spot, rates)
    assert xr.AUD.iloc[1] == pytest.approx(0.01)  # no spot move, 12%/12 carry
    assert xr.AUD.iloc[2] == pytest.approx(1.1 * 1.01 - 1)  # month 3 accrues month 2's rate


def test_carry_signal_is_lagged_and_momentum_has_no_lookahead():
    idx = pd.date_range("2024-01-31", periods=6, freq="ME")
    rates = pd.DataFrame({"AUD": np.arange(6.0), "USD": np.zeros(6)}, index=idx)
    assert rate_diff_signal(rates).AUD.iloc[3] == 2.0
    xr = pd.DataFrame({"A": [0.01, 0.02, -0.01, 0.03, 0.0, 0.01]}, index=idx)
    m1 = momentum_signal(xr, 3)
    xr2 = xr.copy()
    xr2.iloc[4:] = 0.5
    assert m1.iloc[:4].equals(momentum_signal(xr2, 3).iloc[:4])
    assert m1.A.iloc[2] == pytest.approx(1.01 * 1.02 * 0.99 - 1)


def test_xs_weights_include_usd_in_ranking():
    s = pd.DataFrame([[5, 4, 3, -1, -2, -3, 1, 2, 0.5]], columns=list("ABCDEFGHI"), index=[0])
    w = xs_weights(s, 3)
    assert w.loc[0, ["A", "B", "C"]].tolist() == pytest.approx([1 / 3] * 3)
    assert w.loc[0, ["D", "E", "F"]].tolist() == pytest.approx([-1 / 3] * 3)
    # USD (score 0) is among the bottom three when only two currencies are negative
    s2 = pd.DataFrame([[5, 4, 3, -1, -2, 3, 1, 2, 0.5]], columns=list("ABCDEFGHI"), index=[0])
    w2 = xs_weights(s2, 3)
    assert (w2.loc[0] < 0).sum() == 2 and w2.loc[0].sum() == pytest.approx(1 / 3)


def test_ts_weights_and_net_returns_lag_and_costs():
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    score = pd.DataFrame({"A": [1.0, -1.0, 1.0], "B": [1.0, np.nan, 1.0]}, index=idx)
    w = ts_weights(score)
    assert w.iloc[0].tolist() == [0.5, 0.5] and w.iloc[1].tolist() == [-1.0, 0.0]
    xr = pd.DataFrame({"A": [0.1, 0.02, 0.03], "B": [0.1, 0.01, 0.0]}, index=idx)
    r = net_returns(w, xr, cost_turnover=0.001, cost_roll=0.0)
    assert r.gross.tolist() == pytest.approx([0.0, 0.5 * 0.02 + 0.5 * 0.01, -0.03])
    assert r.turnover.tolist() == pytest.approx([0.0, 1.0, 2.0])


# ---- tsmom

def test_month_end_days_and_daily_weights_lag():
    me = month_end_days(DAYS)
    assert list(me) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-29")]
    w = daily_weights(pd.DataFrame({"X": [1.0, -1.0, 0.5]}, index=me), DAYS)
    assert w.loc["2024-02-01", "X"] == 0.0  # fill at D+1 close, earn from D+2
    assert w.loc["2024-02-02", "X"] == 1.0
    assert w.loc["2024-03-04", "X"] == -1.0


def test_trailing_excess_needs_full_history_and_has_no_lookahead():
    ex = pd.DataFrame({"X": np.full(len(DAYS), 0.001)}, index=DAYS)
    me = month_end_days(DAYS)
    t = trailing_excess(ex, me, 1)
    assert np.isnan(t.X.iloc[0])
    assert t.X.iloc[1] == pytest.approx(1.001 ** len(DAYS[(DAYS > me[0]) & (DAYS <= me[1])]) - 1)
    ex2 = ex.copy()
    ex2.loc["2024-03-01":] = 0.5
    assert trailing_excess(ex2, me, 1).X.iloc[1] == t.X.iloc[1]


def test_tsmom_weights_cap_and_long_only():
    sig = pd.DataFrame({"A": [0.1, -0.1], "B": [-0.2, 0.3]})
    vol = pd.DataFrame({"A": [0.2, 0.2], "B": [0.02, 0.05]})
    w = tsmom_weights(sig, vol, 0.1, 2.0)
    assert w.A.tolist() == [0.5, -0.5] and w.B.tolist() == [-2.0, 2.0]
    assert tsmom_weights(sig, vol, 0.1, 2.0, long_only=True).B.tolist() == [0.0, 2.0]


def test_portfolio_returns_cash_when_flat_and_costs_on_change():
    idx = DAYS[:3]
    asset = pd.DataFrame({"X": [0.01, 0.02, 0.03]}, index=idx)
    rf = pd.Series(0.0001, index=idx)
    w = pd.DataFrame({"X": [0.0, 1.0, 1.0]}, index=idx)
    r = portfolio_returns(w, asset, rf, {"X": 0.001})
    assert r.net.tolist() == pytest.approx([0.0001, 0.02 - 0.001, 0.03])


# ---- perf

def test_perf_helpers():
    assert max_drawdown([-0.1, 0.01]) == pytest.approx(-0.1)
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 2000))
    m = metrics(r)
    assert m["Sharpe"] > 1 and m["MaxDD"] < 0
    assert nw_tstat(r)["t"] > 3
    assert abs(nw_tstat(r - r.mean())["t"]) < 1e-6
    x = pd.Series(np.random.default_rng(1).normal(0, 0.01, 2000))
    a = ols_alpha(0.5 * x + 0.0005, x, 252)
    assert a["beta"] == pytest.approx(0.5) and a["alpha_ann"] == pytest.approx(0.0005 * 252)
    d = sharpe_diff_bootstrap(r, x, 252, n_boot=200)
    assert d["diff"] > 0 and d["p_one_sided"] < 0.05


def test_repo_stats_loads_without_vectorbt():
    st = repo_stats()
    assert hasattr(st, "p_value_test") and hasattr(st, "timing_test")
