"""Offline tests (synthetic data, no network) for the 2026-12-17 studies:
experiments/pension_rebalance, experiments/gap_fade, experiments/low_vol_sectors, and the
shared Yahoo OHLC parser experiments/ideas_lib/yahoo_ohlc.py."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EXP = Path(__file__).resolve().parent.parent / "experiments"
sys.path.insert(0, str(EXP))

from ideas_lib import yahoo_ohlc  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(f"study_{name}", EXP / name / "backtest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pr = _load("pension_rebalance")
gf = _load("gap_fade")
lv = _load("low_vol_sectors")


# ───────────────────────────── Yahoo OHLC parser ─────────────────────────────

def _payload(ts, o, c, adj, h=None, lo=None):
    return {"chart": {"result": [{"meta": {"exchangeTimezoneName": "America/New_York"}, "timestamp": ts,
                                  "indicators": {"quote": [{"open": o, "close": c, "high": h or c, "low": lo or c,
                                                            "volume": [1] * len(ts)}],
                                                 "adjclose": [{"adjclose": adj}]}}]}}


def test_parse_chart_dates_nulls_and_duplicates():
    t0 = int(pd.Timestamp("2024-01-02 14:30", tz="UTC").timestamp())
    day = 86400
    ts = [t0, t0 + day, t0 + day + 60, t0 + 2 * day]
    df = yahoo_ohlc.parse_chart(_payload(ts, [10, None, 11, 12], [10.5, 11, 11.5, 12.5], [10, 10.5, 11, 12]))
    assert list(df.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    assert df.loc["2024-01-03", "open"] == 11  # null row dropped, duplicate date keeps the last
    assert set(df.columns) == set(yahoo_ohlc.COLS)
    assert yahoo_ohlc.adj_factor(df).iloc[0] == pytest.approx(10 / 10.5)


# ───────────────────────────── pension_rebalance ─────────────────────────────

def _two_assets(seed=0, start="2010-01-01", end="2014-12-31"):
    d = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    return (pd.Series(rng.normal(0, 0.01, len(d)), index=d), pd.Series(rng.normal(0, 0.008, len(d)), index=d))


def test_month_signal_matches_manual_compounding():
    ra, rb = _two_assets()
    k, gap = 3, 2
    sig = pr.month_signal(ra, rb, k, gap)
    m = ra.loc["2011-03"]
    n = len(m)
    keep = n - (k + gap)  # days with from_end >= k + 1 + gap
    exp = (1 + ra.loc["2011-03"].iloc[:keep]).prod() - (1 + rb.loc["2011-03"].iloc[:keep]).prod()
    assert sig.loc[2011 * 12 + 2] == pytest.approx(exp, rel=1e-10)


def test_window_flags_month_end_and_next_month():
    d = pd.bdate_range("2021-01-01", "2021-03-31")
    me = pr.window_flags(d, 2)
    held = me[me >= 0]
    assert list(held.loc["2021-01"].index) == list(d[d.month == 1][-2:])
    assert (held.loc["2021-01"] == 2021 * 12).all()
    nm = pr.window_flags(d, 3, next_month=True)
    h2 = nm[nm >= 0]
    assert list(h2.loc["2021-02"].index) == list(d[d.month == 2][:3])
    assert (h2.loc["2021-02"] == 2021 * 12).all()  # traded on January's signal


def test_ls_returns_direction_threshold_and_costs():
    d = pd.bdate_range("2022-01-03", periods=4)
    ra = pd.Series([0.0, 0.01, 0.02, 0.0], index=d)
    rb = pd.Series([0.0, 0.00, 0.01, 0.0], index=d)
    key = pd.Series([-1, 5, 5, -1], index=d)
    sig = pd.Series({5: 0.03})  # asset a led the month -> reversal shorts a
    r = pr.ls_returns(ra, rb, sig, key, thr=0.01, direction=-1.0, cost_side=0.0002)
    assert r.iloc[1] == pytest.approx(-0.01 - 2 * 0.0002)
    assert r.iloc[2] == pytest.approx(-0.01 - 2 * 0.0002)
    assert r.iloc[0] == 0 and r.iloc[3] == 0
    r2 = pr.ls_returns(ra, rb, sig, key, thr=0.05, direction=-1.0, cost_side=0.0002)
    assert (r2 == 0).all()  # below threshold: no trade, no cost


def test_reversal_rule_finds_injected_month_end_reversal():
    ra, rb = _two_assets(seed=4, start="2000-01-01", end="2019-12-31")
    k = 3
    sig = pr.month_signal(ra, rb, k, 0)
    held = pr.window_flags(ra.index, k)
    s = sig.reindex(held.to_numpy()).to_numpy()
    push = np.where(held.to_numpy() >= 0, -np.sign(np.nan_to_num(s)) * 0.004, 0.0)
    ra2 = ra + push / 2
    rb2 = rb - push / 2
    st = pr.stats_block(pr.ls_returns(ra2, rb2, sig, held, 0.0, -1.0, 0.0002))
    assert st["nw_t"] > 3 and st["sign_flip_p"] < 0.01
    st0 = pr.stats_block(pr.ls_returns(ra, rb, sig, held, 0.0, -1.0, 0.0))
    assert abs(st0["nw_t"]) < 2.5


def test_sign_flip_p_bounds():
    rng = np.random.default_rng(1)
    assert pr.sign_flip_p(rng.normal(1, 1, 50), n=2000) < 0.01
    assert pr.sign_flip_p(rng.normal(0, 1, 50), n=2000) > 0.01
    assert pr.sign_flip_p(np.zeros(5)) == 1.0


# ───────────────────────────── gap_fade ─────────────────────────────

def _ohlc(opens, closes, adj=None):
    d = pd.bdate_range("2020-01-01", periods=len(closes))
    c = np.asarray(closes, float)
    return pd.DataFrame({"open": opens, "high": c, "low": c, "close": c, "volume": 1.0,
                         "adjclose": c if adj is None else adj}, index=d)


def test_gap_frame_ignores_ex_dividend_drop():
    # day 25 goes ex a $1 dividend and opens/closes exactly $1 below the prior close
    rng = np.random.default_rng(5)
    c = list(100 * np.cumprod(1 + rng.normal(0, 0.01, 25)))
    c.append(c[-1] - 1.0)
    closes = np.array(c)
    opens = closes.copy()
    factor = 1 - 1.0 / closes[24]
    adj = np.concatenate((closes[:25] * factor, closes[25:]))  # dividend-adjusted history
    g = gf.gap_frame(_ohlc(opens, closes, adj), vol_lb=3)
    assert g["gap"].iloc[-1] == pytest.approx(0.0, abs=1e-12)
    raw = gf.gap_frame(_ohlc(opens, closes), vol_lb=3)  # unadjusted: the dividend looks like a gap
    assert raw["gap"].iloc[-1] == pytest.approx(-1.0 / closes[24])


def test_gap_frame_vol_is_known_before_the_day():
    rng = np.random.default_rng(0)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, 60))
    df = _ohlc(c * (1 + rng.normal(0, 0.002, 60)), c)
    g1 = gf.gap_frame(df, vol_lb=10)
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("close")] *= 1.2
    df2.iloc[-1, df2.columns.get_loc("adjclose")] *= 1.2
    g2 = gf.gap_frame(df2, vol_lb=10)
    assert g1["vol"].iloc[-1] == pytest.approx(g2["vol"].iloc[-1])  # today's close not in today's vol


def test_fade_positions_and_trade_costs():
    g = pd.DataFrame({"gap": [0.02, -0.02, 0.001], "z": [3.0, -0.5, 0.1], "oc": [-0.01, 0.005, 0.02]},
                     index=pd.bdate_range("2021-01-04", periods=3))
    p = gf.fade_positions(g, "pct", 0.01)
    assert list(p) == [-1.0, 1.0, 0.0]
    assert list(gf.fade_positions(g, "vol", 1.0)) == [-1.0, 0.0, 0.0]
    r = gf.trade_returns(g, p, 0.0002)
    assert r.iloc[0] == pytest.approx(0.01 - 0.0004)
    assert r.iloc[1] == pytest.approx(0.005 - 0.0004)
    assert r.iloc[2] == 0.0


def test_random_day_placebo_detects_real_fade_and_not_noise():
    rng = np.random.default_rng(2)
    n = 3000
    gap = rng.normal(0, 0.005, n)
    oc = rng.normal(0, 0.008, n) - 0.5 * gap  # half the gap reverses intraday
    g = pd.DataFrame({"gap": gap, "z": gap / 0.005, "oc": oc}, index=pd.bdate_range("2000-01-03", periods=n))
    pos = gf.fade_positions(g, "pct", 0.005)
    assert gf.random_day_placebo(g, pos, n=500)["p_one_sided"] < 0.01
    g0 = g.assign(oc=rng.normal(0, 0.008, n))
    assert gf.random_day_placebo(g0, pos, n=500)["p_one_sided"] > 0.01


def test_book_is_equal_capital_with_missing_days_flat():
    d = pd.bdate_range("2021-01-04", periods=2)
    b = gf.book({"A": pd.Series([0.03, 0.0], index=d), "B": pd.Series([0.0], index=d[:1])})
    assert list(b) == pytest.approx([0.015, 0.0])


# ───────────────────────────── low_vol_sectors ─────────────────────────────

def _sectors(n=600, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2005-01-03", periods=n)
    vols = np.array([0.005, 0.01, 0.015, 0.02])
    return pd.DataFrame(rng.normal(0, 1, (n, 4)) * vols, index=d, columns=list("ABCD"))


def test_month_end_dates_and_lowest_k():
    d = pd.bdate_range("2021-01-01", "2021-03-31")
    me = lv.month_end_dates(d)
    assert list(me) == [pd.Timestamp("2021-01-29"), pd.Timestamp("2021-02-26"), pd.Timestamp("2021-03-31")]
    assert lv.lowest_k(pd.Series({"X": 2.0, "Y": 1.0, "Z": np.nan, "W": 1.0}), 2) == ["W", "Y"]


def test_target_weights_pick_low_vol_and_have_no_lookahead():
    R = _sectors()
    W = lv.target_weights(R, 63, 2)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert (W[["A", "B"]].mean() > 0.4).all()  # the two calm names dominate
    d = W.index[3]
    R2 = R.copy()
    R2.loc[R2.index > d, "A"] *= 50  # blow up A only after d
    W2 = lv.target_weights(R2, 63, 2)
    pd.testing.assert_series_equal(W.loc[d], W2.loc[d])


def test_simulate_drift_turnover_and_cost():
    d = pd.bdate_range("2021-01-27", "2021-02-03")  # Jan 27..29, Feb 1..3
    R = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.10, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=d)
    W = pd.DataFrame({"A": [0.5, 0.0], "B": [0.5, 1.0]}, index=[pd.Timestamp("2021-01-27"), pd.Timestamp("2021-02-02")])
    r, to = lv.simulate(R, W, 0.0002)
    assert to.iloc[0] == pytest.approx(1.0)  # from cash into 50/50
    assert r.loc["2021-01-28"] == pytest.approx(-1.0 * 0.0002)
    assert r.loc["2021-02-01"] == pytest.approx(0.05)
    w_a = 0.55 / 1.05  # drifted weight of A on Feb 2
    assert to.iloc[1] == pytest.approx(2 * w_a)
    assert r.loc["2021-02-03"] == pytest.approx(-2 * w_a * 0.0002)


def test_random_weights_shape():
    R = _sectors(n=200)
    tmpl = lv.target_weights(R, 21, 2)
    Wr = lv.random_weights(R, tmpl, 2, np.random.default_rng(0))
    assert list(Wr.index) == list(tmpl.index)
    assert ((Wr > 0).sum(axis=1) == 2).all() and np.allclose(Wr.sum(axis=1), 1.0)
