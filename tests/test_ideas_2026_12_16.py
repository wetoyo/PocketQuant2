"""Offline tests (synthetic data, no network) for the 2026-12-16 studies:
experiments/halloween_nasdaq, experiments/btc_hour_of_day, experiments/ust_butterfly."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP = Path(__file__).resolve().parent.parent / "experiments"
sys.path.insert(0, str(EXP))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"study_{name}", EXP / name / "backtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hw = _load("halloween_nasdaq")
btc = _load("btc_hour_of_day")
fly = _load("ust_butterfly")


# ───────────────────────────── Halloween ─────────────────────────────

def test_window_months_wraps_year_end():
    assert hw.window_months(11, 4) == [11, 12, 1, 2, 3, 4]
    assert hw.window_months(5, 10) == [5, 6, 7, 8, 9, 10]
    assert hw.window_months(3, 3) == [3]


def test_season_flags_and_year_labels():
    d = pd.bdate_range("2020-10-01", "2021-11-30")
    f = hw.season_flags(d, 11, 4)
    assert not f.loc["2020-10"].any() and f.loc["2020-11"].all() and f.loc["2021-04"].all()
    assert not f.loc["2021-05"].any() and f.loc["2021-11"].all()
    y = pd.Series(hw.season_year(d, 11), index=d)
    assert (y.loc["2020-11":"2021-10"] == 2021).all() and (y.loc["2021-11"] == 2022).all()


def _synthetic_seasonal(effect_bp, years=30, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("1980-01-01", f"{1980 + years - 1}-12-31")
    ex = pd.Series(rng.normal(0, 0.01, len(d)), index=d)
    f = hw.season_flags(d, 11, 4)
    return ex + np.where(f, effect_bp / 1e4, 0.0), f


def test_seasonal_test_detects_injected_effect_and_not_noise():
    ex, f = _synthetic_seasonal(effect_bp=15)
    st = hw.seasonal_test(ex, f, 11)
    assert st["yearly_mean_diff_bp"] == pytest.approx(15, abs=6)
    assert st["sign_flip_p"] < 0.01 and st["yearly_t"] > 3
    ex0, f0 = _synthetic_seasonal(effect_bp=0, seed=3)
    assert hw.seasonal_test(ex0, f0, 11)["sign_flip_p"] > 0.05


def test_yearly_differences_drop_incomplete_years():
    ex, f = _synthetic_seasonal(effect_bp=0, years=3)
    yd = hw.yearly_differences(ex, f, 11)
    # 1980 has Jan-Apr winter + May-Oct summer (complete); 1983 holds only Nov-Dec 1982 -> dropped
    assert list(yd.index) == [1980, 1981, 1982]


def test_sign_flip_and_welch():
    assert hw.sign_flip_p(np.full(20, 1.0), n=2000) < 0.001
    assert hw.sign_flip_p(np.array([1.0, -1.0] * 10), n=2000) > 0.3
    w = hw.welch_t(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert w["diff"] == 0 and w["t"] == 0


def test_placebo_windows_are_mirror_images():
    ex, _ = _synthetic_seasonal(effect_bp=30, years=30)
    tab = hw.placebo_all_starts(ex)
    assert len(tab) == 12
    for s in range(6):
        assert tab.diff_bp[s] == pytest.approx(-tab.diff_bp[s + 6])
    assert tab.set_index("start").diff_bp.idxmax() == "Nov"


# ───────────────────────────── BTC hour of day ─────────────────────────────

H = pd.date_range("2021-01-01", periods=24 * 10, freq="h")


def test_hourly_means_and_top_k():
    r = pd.Series(np.tile(np.arange(24) / 1e4, 10), index=H)
    m = btc.hourly_means(r)
    assert m[23] == pytest.approx(23e-4) and list(m.index) == list(range(24))
    assert btc.top_k_hours(m, 3) == [21, 22, 23]


def test_trade_costs_count_runs_across_midnight():
    f = btc.hour_flags(H, [23, 0, 1])  # one contiguous run per night, wrapping midnight
    c = btc.trade_costs(f, 0.0005)
    # first day: hours 0-1 are a run (entry + exit); then 9 runs 23..1; last 23:00 run ends the sample
    assert btc.n_trades(f) == 11
    assert c.sum() == pytest.approx(0.0005 * 2 * 11)
    assert c.loc["2021-01-02 00:00"] == 0 and c.loc["2021-01-01 23:00"] == pytest.approx(0.0005)


def test_strategy_returns_with_funding_and_fast_path_agree():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.005, len(H)), index=H)
    fu = pd.Series(1e-5, index=H)
    hrs = [3, 4, 13]
    f = btc.hour_flags(H, hrs)
    s = btc.strategy_returns(r, fu, f, 0.0005)
    assert s[~f].abs().max() == 0  # flat hours: no return, no cost, no funding
    held = f.to_numpy()
    exp_mean = (r[held].sum() - 1e-5 * held.sum() - 0.0005 * 2 * btc.n_trades(f)) / len(r)
    assert s.mean() == pytest.approx(exp_mean)
    g, n = btc.fast_net_sharpe(r.to_numpy(), fu.to_numpy(), H.hour.to_numpy(), hrs, 0.0005)
    assert n == pytest.approx(btc.sharpe(s)) and g == pytest.approx(btc.sharpe(r.where(f, 0.0)))


def test_hour_sets_exhaustive_or_sampled():
    rng = np.random.default_rng(0)
    s, exact = btc.hour_sets(2, 1000, rng)
    assert exact and len(s) == math.comb(24, 2) == 276
    s, exact = btc.hour_sets(6, 500, rng)
    assert not exact and len(s) == 500 and all(len(x) == 6 for x in s)


def test_spearman_and_perm_p():
    a = np.arange(24.0)
    assert btc.spearman(a, a ** 3) == pytest.approx(1.0)
    assert btc.spearman_perm_p(a, a, n=2000) < 0.001
    assert btc.spearman_perm_p(a, -a, n=2000) > 0.99


def test_hourly_panel_fills_gaps_and_shifts_funding():
    idx = pd.date_range("2021-01-01", periods=72, freq="h")
    close = pd.Series(100.0 + np.arange(72), index=idx)
    candles = pd.DataFrame({"close": close, "volume": 1.0}).drop(idx[30])  # a missing hour
    funding = pd.DataFrame({"interest_1h": np.arange(72) * 1e-6}, index=idx)
    p = btc.hourly_panel(candles, funding)
    assert p.index[0] == pd.Timestamp("2021-01-01 01:00")
    assert p.ret.loc[idx[30]] == 0 and not p.traded.loc[idx[30]]
    assert p.ret.loc[idx[31]] == pytest.approx(close[idx[31]] / close[idx[29]] - 1)
    # funding stamped at the END of the hour is moved to the hour's start
    assert p.funding.loc[idx[40]] == pytest.approx(41e-6)


def test_daily_in_minus_out():
    r = pd.Series(np.where(H.hour == 5, 0.01, 0.0), index=H)
    d = btc.daily_in_minus_out(r, btc.hour_flags(H, [5]))
    assert len(d) == 10 and np.allclose(d, 0.01)


# ───────────────────────────── UST butterfly ─────────────────────────────

def test_par_duration_matches_numerical_derivative():
    from ideas_lib.bonds import par_bond_price
    for y in (0.01, 0.05, 0.12):
        for m in (2.0, 5.0, 10.0):
            h = 1e-6
            num = -(par_bond_price(y, y + h, m) - par_bond_price(y, y - h, m)) / (2 * h)
            assert float(fly.par_mod_duration(y, m)) == pytest.approx(float(num), rel=1e-5)
    assert float(fly.par_mod_duration(0.0, 5.0)) == 5.0


def _yields(n=300, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2000-01-03", periods=n)
    base = 0.04 + np.cumsum(rng.normal(0, 0.0005, n))
    return pd.DataFrame({"y2": base - 0.01, "y5": base, "y10": base + 0.008}, index=d)


def test_hedge_ratios_are_neutral():
    y = _yields()
    h = fly.hedge_ratios(y, "dv01_5050")
    assert np.allclose(h.h2 * h.D2, 0.5 * h.D5) and np.allclose(h.h10 * h.D10, 0.5 * h.D5)
    c = fly.hedge_ratios(y, "cash_duration")
    assert np.allclose(c.h2 + c.h10, 1.0) and np.allclose(c.h2 * c.D2 + c.h10 * c.D10, c.D5)


@pytest.mark.parametrize("w", ["dv01_5050", "cash_duration"])
def test_unit_pnl_parallel_shift_is_zero_and_belly_move_is_duration(w):
    y = _yields()  # all three move in parallel
    p = fly.unit_pnl(y, pd.Series(0.03, index=y.index), w)
    assert p.price.abs().max() < 1e-12
    y2 = y.copy()
    y2.iloc[150:, y2.columns.get_loc("y5")] += 0.0001  # belly cheapens 1 bp on day 150
    p2 = fly.unit_pnl(y2, pd.Series(0.03, index=y.index), w)
    d5 = fly.par_mod_duration(y2.y5.iloc[149], 5.0)
    assert p2.price.iloc[149] == pytest.approx(-d5 * 1e-4, rel=1e-9)


def test_unit_pnl_5050_equals_half_belly_duration_times_fly_change():
    y = _yields(seed=4)
    y["y5"] += np.random.default_rng(9).normal(0, 0.0003, len(y))
    p = fly.unit_pnl(y, pd.Series(0.0, index=y.index))
    d5 = pd.Series(fly.par_mod_duration(y.y5, 5.0), index=y.index).shift(1)
    expect = -0.5 * d5 * fly.fly(y).diff() / 1e4
    assert np.allclose(p.price, expect.iloc[1:])


def test_positions_state_machine():
    z = pd.Series([np.nan, 0.5, 1.2, 0.8, 0.1, -0.2, -1.3, -0.6, 0.2, 1.5, -1.6, 0.1])
    p = fly.positions(z, a=1.0, b=0.0)
    assert p.tolist() == [0, 0, 1, 1, 1, 0, -1, -1, 0, 1, -1, 0]
    p5 = fly.positions(z, a=1.0, b=0.5)
    assert p5.tolist() == [0, 0, 1, 1, 0, 0, -1, -1, 0, 1, -1, 0]


def test_zscore():
    x = pd.Series(np.arange(10.0))
    z = fly.zscore(x, 3)
    assert z.iloc[:2].isna().all() and z.iloc[5] == pytest.approx(1.0)


def test_strategy_pnl_costs_and_lag():
    idx = pd.bdate_range("2020-01-01", periods=6)
    pnl = pd.DataFrame({"price": 0.001, "carry": 0.0001, "dv01_sum": 10e-4}, index=idx)
    pos = pd.Series([1, 1, -1, -1, 0, 0], index=idx, dtype=float)
    out = fly.strategy_pnl(pos, pnl, cost_bp=0.25)
    c = 0.25 * 10e-4
    assert out.tolist() == pytest.approx([0, 0.001 - c, 0.001, -0.001 - 2 * c, -0.001, 0 - c])
    with_carry = fly.strategy_pnl(pos, pnl, 0.0, with_carry=True)
    assert with_carry.iloc[1] == pytest.approx(0.0011)
    lag2 = fly.strategy_pnl(pos, pnl, 0.0, lag=2)
    assert lag2.tolist() == pytest.approx([0, 0, 0.001, 0.001, -0.001, -0.001])


def test_runs_and_placebo_preserve_structure():
    pos = pd.Series([0, 0, 1, 1, 1, -1, -1, 0, 0, 0, 1, 0, 0], dtype=float)
    trades, gaps = fly.runs(pos)
    assert trades == [(1.0, 3), (-1.0, 2), (1.0, 1)] and gaps == [2, 0, 3, 2]
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = fly.placebo_path(trades, gaps, rng)
        assert len(p) == len(pos) and (p != 0).sum() == 6
        _, g2 = fly.runs(pd.Series(p))
        assert sum(g2) == sum(gaps)


def test_trade_pnls_sum_per_run():
    idx = pd.bdate_range("2020-01-01", periods=7)
    pos = pd.Series([1, 1, 0, -1, -1, 0, 0], index=idx, dtype=float)
    daily = pd.Series([0, 1, 2, 3, 4, 5, 6], index=idx, dtype=float)
    tp = fly.trade_pnls(pos, daily)
    assert tp.tolist() == [1 + 2, 4 + 5]
