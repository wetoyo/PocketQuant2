"""Daily OHLCV + adjusted close + cash dividends from Yahoo's v8 chart API, with a CSV cache.

One request per ticker (full history), cached under experiments/ideas_lib/data/yahoo/
(gitignored); pass refresh=True to re-download. Retries with exponential backoff on HTTP 429
and 5xx. Used instead of yfinance, which has been rate-limited.

Columns (tz-naive exchange calendar dates):
  open, high, low, close  split-adjusted, NOT dividend-adjusted
  volume
  adjclose                split- and dividend-adjusted close (total-return series)
  dividend                cash dividend per (split-adjusted) share on its ex-date, else 0
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).parent / "data" / "yahoo"
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
COLS = ["open", "high", "low", "close", "volume", "adjclose", "dividend"]


def parse_chart(payload: dict) -> pd.DataFrame:
    """Turn one chart-API JSON payload into the daily frame described in the module doc."""
    res = payload["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    idx = (pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz)
           .tz_localize(None).normalize())
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(q.get(k)), errors="coerce").to_numpy()
                       for k in ("open", "high", "low", "close", "volume")}, index=idx)
    adj = res["indicators"].get("adjclose")
    df["adjclose"] = pd.to_numeric(pd.Series(adj[0]["adjclose"]), errors="coerce").to_numpy() if adj else df["close"]
    div = pd.Series(0.0, index=idx)
    for ev in (res.get("events") or {}).get("dividends", {}).values():
        d = (pd.Timestamp(ev["date"], unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize())
        if d in div.index:
            div.loc[d] += float(ev["amount"])
    df["dividend"] = div.to_numpy()
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"])
    df.index.name = "date"
    return df[COLS]


def _download(ticker: str, retries: int = 5, timeout: int = 60) -> dict:
    import requests

    params = {"period1": 0, "period2": 9999999999, "interval": "1d", "events": "div,splits"}
    wait = 5.0
    for attempt in range(retries):
        r = requests.get(URL.format(ticker), params=params, headers={"User-Agent": UA}, timeout=timeout)
        if r.status_code == 429 or r.status_code >= 500:
            if attempt == retries - 1:
                r.raise_for_status()
            time.sleep(wait)
            wait *= 2
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Yahoo chart download failed for {ticker}")


def chart(ticker: str, refresh: bool = False, cache: Path = CACHE) -> pd.DataFrame:
    """Full daily history for one ticker (see module doc for columns)."""
    path = cache / f"{ticker.replace('^', '_')}.csv"
    if refresh or not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        parse_chart(_download(ticker)).to_csv(path)
        time.sleep(1.0)  # be gentle between consecutive tickers
    return pd.read_csv(path, index_col=0, parse_dates=True)[COLS]


def adj_closes(tickers, **kw) -> pd.DataFrame:
    """Adjusted (total-return) closes for several tickers, one column each."""
    return pd.concat({t: chart(t, **kw)["adjclose"] for t in tickers}, axis=1)


def cache_info(tickers) -> dict:
    out = {}
    for t in tickers:
        df = chart(t)
        out[t] = {"first": str(df.index[0].date()), "last": str(df.index[-1].date()), "n": int(len(df)),
                  "n_dividends": int((df["dividend"] > 0).sum())}
    return out
