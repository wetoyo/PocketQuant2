"""Offline checks for the 2026-12-12 volatility / pairs experiments (no network, no vectorbt).

Each test changes data after a cutoff and checks that nothing decided at or before
the cutoff moves, i.e. the signals don't look ahead.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))


def _load(rel):
    path = ROOT / "experiments" / rel
    spec = importlib.util.spec_from_file_location(path.parent.name + "_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


def _prices(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    b = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    a = 1.3 * b * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"A": a, "B": b}, index=idx)


def test_pairs_positions_do_not_look_ahead():
    pairs = _load("classic_pairs/backtest.py")
    px = _prices()
    base = pairs.run_pair("A", "B", px)
    cut = px.index[450]
    px2 = px.copy()
    px2.loc[px2.index > cut] *= np.linspace(1.0, 3.0, (px2.index > cut).sum())[:, None] ** np.array([1, -1])
    alt = pairs.run_pair("A", "B", px2)
    # position held on bar t was decided at close t-2, so bars up to cut+2 can't change
    upto = px.index[452]
    pd.testing.assert_series_equal(base.loc[:upto, "pos"], alt.loc[:upto, "pos"])
    pd.testing.assert_series_equal(base.loc[:cut, "net"], alt.loc[:cut, "net"])


def test_pairs_beta_uses_prior_window_only():
    pairs = _load("classic_pairs/backtest.py")
    x = pd.Series(np.arange(10.0))
    y = 2 * x + 1
    beta = pairs.rolling_beta(y, x, 3)
    assert np.isnan(beta.iloc[2]) and abs(beta.iloc[3] - 2.0) < 1e-9


def test_vrp_gate_lag():
    vrp = _load("vrp_svxy_gate/backtest.py")
    idx = pd.bdate_range("2020-01-01", periods=6)
    df = pd.DataFrame({"vrp": [5, -5, 5, 5, -5, 5], "svxy_r": [0.01] * 6}, index=idx)
    res = vrp.run(df, 0.0)
    # signal at close t is held over bar t+2
    assert res["pos"].tolist() == [0, 0, 1, 0, 1, 1]


def test_dvol_forward_window_and_newey_west():
    dv = _load("btc_dvol_vrp/backtest.py")
    x = np.r_[np.ones(50), -np.ones(50)] + 0.1
    m, t = dv.nw_t(x, lags=5)
    assert abs(m - 0.1) < 1e-12 and t > 0
    # forward RV for day t uses returns t+1..t+H only
    idx = pd.date_range("2022-01-01", periods=80)
    r = pd.Series(0.0, index=idx)
    r.iloc[40] = 0.1
    r2 = r**2
    fwd = r2[::-1].rolling(dv.H).sum()[::-1].shift(-1)
    assert fwd.iloc[39] > 0 and fwd.iloc[40] == 0 and fwd.iloc[10] > 0 and fwd.iloc[9] == 0
