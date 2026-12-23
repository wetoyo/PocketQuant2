"""Yahoo v8 chart-API daily OHLC loader (keyless) with a per-study CSV cache.

``experiments/yahoo_chart.py`` only returns adjusted closes. This one keeps the raw quote
(open/high/low/close/volume, split-adjusted by Yahoo but NOT dividend-adjusted) plus
``adjclose`` (split- and dividend-adjusted), so a study can use raw open->close for an
intraday trade and adjusted prices for anything that spans a dividend.

Cache: ``<cache_dir>/<ticker>_ohlc.csv`` (the caller passes its own gitignored data/ dir);
pass refresh=True to re-download. Dates are exchange calendar dates, tz-naive. ``end`` is
exclusive at 00:00 UTC, so today's still-open bar is not included when end = today.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
COLS = ["open", "high", "low", "close", "volume", "adjclose"]


def parse_chart(payload: dict) -> pd.DataFrame:
    """Turn one chart-API JSON payload into a daily OHLC + adjclose frame (pure, testable)."""
    res = payload["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(q.get(k, [None] * len(idx))), errors="coerce").to_numpy(dtype=float)
                       for k in COLS[:5]}, index=idx)
    adj = res["indicators"].get("adjclose")
    df["adjclose"] = np.asarray(adj[0]["adjclose"], dtype=float) if adj else df["close"].to_numpy()
    df = df.dropna(subset=["open", "close", "adjclose"])
    df = df[(df.open > 0) & (df.close > 0)]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "date"
    return df


def daily_ohlc(ticker: str, cache_dir: Path, start="1990-01-01", end="2026-12-17", refresh=False) -> pd.DataFrame:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    f = cache_dir / f"{ticker.replace('^', '_')}_ohlc.csv"
    if f.exists() and not refresh:
        return pd.read_csv(f, index_col=0, parse_dates=True)
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end, tz="UTC").timestamp())
    r = requests.get(URL.format(ticker), params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    df = parse_chart(r.json())
    df.to_csv(f)
    return df


def adj_factor(df: pd.DataFrame) -> pd.Series:
    """Dividend adjustment factor adjclose/close; multiply a raw price on the same day by it."""
    return df["adjclose"] / df["close"]


def total_return(df: pd.DataFrame) -> pd.Series:
    """Daily close-to-close total return from adjclose."""
    return df["adjclose"].pct_change()
