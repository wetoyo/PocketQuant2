"""Offline regression tests for the framework bugs in research/codex_review_2026-12-10.md."""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from backtester import monte_carlo, p_value_test, timing_test
from backtester.backtester import Backtester, periods_per_year
from backtester.stats import _max_drawdown
from scraper.api_clients.AlphaVantage import StockScraperAV
from scraper.api_clients.YFinance import StockScraper
from scraper.setup import BaseSetup
from scraper.utils import build_db


def noise(n=1000, mean=0.0, seed=0):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    return r - r.mean() + mean


def prices(dates, close, **extra):
    return pd.DataFrame({"DATE": dates, "OPEN": close, "HIGH": close, "LOW": close, "CLOSE": close,
                         "VOLUME": 100.0, **extra})


# ---- significance tests

@pytest.mark.parametrize("metric", ["sharpe", "total_return"])
def test_p_value_separates_edge_from_noise(metric):
    assert p_value_test(noise(mean=0.002), 500, metric, random_state=1)["p_value"] < 0.01
    assert p_value_test(noise(), 500, metric, random_state=1)["p_value"] > 0.2


def test_p_value_false_positive_rate():
    hits = [p_value_test(np.random.default_rng(s).normal(0, 0.01, 250), 200, random_state=s)["p_value"] < 0.05
            for s in range(200)]
    assert 0.01 < np.mean(hits) < 0.12


def test_timing_test_ignores_market_drift():
    asset = pd.Series(noise(mean=0.002))
    rng = np.random.default_rng(3)
    random_pos = pd.Series(np.repeat(rng.integers(0, 2, 100), 10))
    assert timing_test(random_pos, asset, 500, random_state=1)["p_value"] > 0.05
    perfect = (asset > 0).astype(int)
    assert timing_test(perfect, asset, 500, random_state=1)["p_value"] < 0.01


def test_monte_carlo_varies_sharpe_and_keeps_actual_row():
    df = monte_carlo(noise(mean=0.001), 300, random_state=1)
    assert len(df) == 301
    sims = df[df.simulation_id != -1]
    assert sims.sharpe.std() > 0.1
    assert sims.total_return.std() > 0.01


def test_drawdown_counts_the_first_loss():
    assert _max_drawdown(np.array([-0.10, 0.01])) == pytest.approx(-0.10)
    assert _max_drawdown(np.array([0.1, 0.1])) == 0


# ---- price data

@pytest.mark.parametrize("scraper", [
    StockScraper(["X"], "2024-01-01", "2024-01-10"),
    StockScraperAV("key", ["X"], "2024-01-01", "2024-01-10"),
])
def test_gaps_never_use_future_prices(scraper):
    dates = pd.date_range("2024-01-01", periods=4)
    scraper.data = {"X": prices(dates, [np.nan, 100.0, np.nan, 120.0])}
    scraper.clean_data()
    df = scraper.data["X"]
    assert np.isnan(df.CLOSE[0])
    assert df.CLOSE[1:].tolist() == [100, 100, 120]
    assert df.OPEN[2] == 100
    assert list(df.columns[:2]) == ["DATE", "OPEN"]


def test_missing_open_does_not_see_its_own_close():
    scraper = StockScraper(["X"], "2024-01-01", "2024-01-10")
    df = prices(pd.date_range("2024-01-01", periods=2), [100.0, 120.0])
    df.loc[1, "OPEN"] = np.nan
    scraper.data = {"X": df}
    scraper.clean_data()
    assert scraper.data["X"].OPEN[1] == 100


def test_cache_keeps_vendor_and_adjustment_apart(tmp_path):
    db = tmp_path / "m.db"
    d = pd.date_range("2024-01-01", periods=2)
    build_db.write_data_to_db({"X": prices(d, [10.0, 11.0])}, db)
    build_db.write_data_to_db({"X": prices(d, [20.0, 22.0], **{"ADJ CLOSE": 10.0})}, db, adjusted=False)
    build_db.write_data_to_db({"X": prices(d, [30.0, 33.0])}, db, source="alphavantage")

    assert build_db.read_by_date(db, "X").CLOSE.tolist() == [10, 11]
    raw = build_db.read_by_date(db, "X", adjusted=False)
    assert raw.CLOSE.tolist() == [20, 22] and raw["ADJ CLOSE"].tolist() == [10, 10]
    assert build_db.read_by_date(db, "X", source="alphavantage").CLOSE.tolist() == [30, 33]
    assert build_db.get_ticker_date_range(db, "X", source="alphavantage", adjusted=False) == (None, None)


def test_setup_reads_the_cache_for_its_own_mode(tmp_path):
    db = tmp_path / "m.db"
    d = pd.date_range("2024-01-01", periods=3)
    build_db.write_data_to_db({"X": prices(d, [10.0, 11.0, 12.0])}, db)
    build_db.write_data_to_db({"X": prices(d, [20.0, 22.0, 24.0])}, db, adjusted=False)
    for adjusted, first in ((True, 10), (False, 20)):
        setup = BaseSetup(["X"], db_name=db, start_date="2024-01-01", end_date="2024-01-03", adjusted=adjusted)
        assert setup._fetch_data(save_folder=None)["X"].CLOSE[0] == first


def test_options_keep_daily_snapshots(tmp_path, monkeypatch):
    db = tmp_path / "o.db"
    chain = pd.DataFrame({"contractSymbol": ["A"], "strike": [100.0], "lastPrice": [1.0]})
    data = {"BRK-B": {"2024-06-21": {"calls": chain}}}
    for day in ("2024-01-02", "2024-01-02", "2024-01-03"):
        monkeypatch.setattr(build_db, "pd", _FakePandas(day))
        build_db.write_options_to_db(data, db_name=db)
    conn = sqlite3.connect(db)
    try:
        rows = conn.execute('SELECT FETCH_DATE FROM "BRK-B" ORDER BY 1').fetchall()
    finally:
        conn.close()
    assert rows == [("2024-01-02",), ("2024-01-03",)]


class _FakePandas:
    """pandas with Timestamp.now() pinned to one day."""

    def __init__(self, day):
        class Timestamp:
            now = staticmethod(lambda: pd.Timestamp(day))
        self.Timestamp = Timestamp

    def __getattr__(self, name):
        return getattr(pd, name)


# ---- backtester

def make(data):
    bt = Backtester(tickers=list(data))
    bt.data = data
    return bt


def test_prices_keep_every_tickers_calendar():
    a = prices(pd.date_range("2024-01-03", periods=2), [1.0, 2.0])
    b = prices(pd.date_range("2024-01-01", periods=4), [1.0, 2.0, 3.0, 4.0])
    p = make({"A": a, "B": b}).get_price_data()
    assert len(p) == 4 and p.A.isna().sum() == 2 and p.B.notna().all()


def test_alpha_beta_measures_the_portfolio():
    d = pd.bdate_range("2023-01-02", periods=300)
    bench = 100 * np.cumprod(1 + noise(300))
    bt = make({"S": prices(d, bench), "B": prices(d, bench)})
    never = pd.DataFrame(False, index=d, columns=["S"])
    entries = never.copy()
    entries.iloc[0] = True
    px = bt.get_price_data()
    # Half the cash invested: beta is about half the asset's
    bt.get_price_data = lambda price_col="CLOSE": px[["S"]]
    bt.run_backtest(entries, never, freq="D", size=0.5, size_type="percent")
    bt.get_price_data = lambda price_col="CLOSE": px
    assert bt.calculate_alpha_beta("B", "S")["beta_full"] == pytest.approx(0.5, abs=0.1)
    assert bt.calculate_alpha_beta("B", "S", use_asset_returns=True)["beta_full"] == pytest.approx(1.0)


def test_periods_per_year():
    days = pd.bdate_range("2024-01-01", periods=40)
    intraday = pd.DatetimeIndex([t for d in days for t in pd.date_range(d + pd.Timedelta("9:30:00"), periods=78, freq="5min")])
    assert periods_per_year(days) == 252
    assert periods_per_year(pd.date_range("2024-01-01", periods=40)) == 365
    assert periods_per_year(intraday) == 252 * 78
    assert periods_per_year(pd.date_range("2024-01-01", periods=40, freq="W")) == 52
    assert periods_per_year(pd.date_range("2024-01-01", periods=40, freq="ME")) == 12


@pytest.mark.parametrize("intraday", [False, True])
def test_vectorbt_sharpe_uses_trading_time(intraday):
    days = pd.bdate_range("2024-01-01", periods=60)
    d, freq, ppy = days, "D", 252
    if intraday:
        d = pd.DatetimeIndex([t for x in days for t in pd.date_range(x + pd.Timedelta("9:30:00"), periods=78, freq="5min")])
        freq, ppy = "5min", 252 * 78
    bt = make({"S": prices(d, 100 * np.cumprod(1 + noise(len(d), 0.0005)))})
    entries = pd.DataFrame({"S": [True] + [False] * (len(d) - 1)}, index=d)
    pf = bt.run_backtest(entries, ~entries & False, freq=freq)
    r = pf.returns()["S"]
    assert pf.sharpe_ratio().iloc[0] == pytest.approx(r.mean() / r.std() * np.sqrt(ppy), rel=1e-6)


def test_last_label_is_missing_not_down():
    from models.price_prediction_xgb import prepare_data
    out = prepare_data(pd.DataFrame({"CLOSE": [100.0, 101.0, 100.5, 102.0]}))
    assert out.Target.tolist() == [1, 0, 1]
