"""Price loaders for the SNDK / MU pairs study.

Daily: the repo Backtester pipeline (yfinance, split/dividend-adjusted, SQLite cache).
Hourly: yfinance 1h bars (adjusted). Yahoo only serves the trailing 730 days of 1h
bars, so the first download is cached to data/hourly.csv for reproducibility.

SNDK (the 2025 Western Digital spin-off) began regular-way trading on 2025-02-24;
earlier rows are when-issued quotes and are dropped.
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent.parent))

from backtester import Backtester  # noqa: E402

TICKERS = ["SNDK", "MU", "SPY", "SOXX"]
START = "2025-02-24"
END = "2026-12-04"
CACHE = HERE / "data" / "hourly.csv"


def daily_prices(start=START, end=END) -> pd.DataFrame:
    bt = Backtester(tickers=TICKERS, start_date="2025-01-01", end_date=end, scraper_type="yfinance",
                    interval="1d", adjusted=True)
    bt.run_pipeline(save_folder_raw=None, save_folder_features=None)
    px = bt.get_price_data("CLOSE")
    if getattr(px.index, "tz", None) is not None:
        px.index = px.index.tz_localize(None)
    px.index = pd.to_datetime(px.index).normalize()
    return px[TICKERS].loc[start:].dropna()


def hourly_prices(start=START, refresh=False) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        px = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        raw = yf.download(TICKERS, period="730d", interval="1h", auto_adjust=True, progress=False)
        px = raw["Close"][TICKERS]
        px.index = px.index.tz_convert("US/Eastern").tz_localize(None)
        CACHE.parent.mkdir(exist_ok=True)
        px.to_csv(CACHE)
    return px.loc[start:].dropna()
