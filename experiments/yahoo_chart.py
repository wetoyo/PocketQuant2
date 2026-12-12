"""Minimal Yahoo chart-API loader (daily adjusted closes) with a CSV cache.

Used by experiments that only need daily closes and run where `yfinance` isn't
installed. Prices are split- and dividend-adjusted (`adjclose`); dates are the
exchange's calendar dates, tz-naive. Cache: `<caller>/data/<ticker>.csv`
(gitignored); pass refresh=True to re-download.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"


def daily_close(ticker: str, cache_dir: Path, start="2000-01-01", end="2026-12-12", refresh=False) -> pd.Series:
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{ticker.replace('^', '_')}.csv"
    if f.exists() and not refresh:
        s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    else:
        p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
        p2 = int(pd.Timestamp(end, tz="UTC").timestamp())
        r = requests.get(URL.format(ticker), params={"period1": p1, "period2": p2, "interval": "1d",
                                                     "events": "div,split"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
        idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
        ind = res["indicators"]
        vals = ind["adjclose"][0]["adjclose"] if "adjclose" in ind else ind["quote"][0]["close"]
        s = pd.Series(vals, index=idx, name=ticker, dtype=float).dropna()
        s = s[~s.index.duplicated(keep="last")]
        s.to_frame().to_csv(f)
    s.name = ticker
    return s


def closes(tickers, cache_dir: Path, **kw) -> pd.DataFrame:
    return pd.concat([daily_close(t, cache_dir, **kw) for t in tickers], axis=1)
