"""Deribit public data for the BTC funding-rate contrarian study (no key).

- Funding history of BTC-PERPETUAL (``public/get_funding_rate_history``): one row per hour with
  ``interest_1h``, ``interest_8h`` and ``index_price``. Paged one calendar month per request.
  History starts 2019-04-30 18:00 UTC.
- BTC-PERPETUAL daily closes (``public/get_tradingview_chart_data``, 1D candles stamped 00:00 UTC),
  as in experiments/btc_dvol_vrp/data.py.
Cached to data/*.csv (gitignored).
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.deribit.com/api/v2/public/"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def _get(method, **params):
    for attempt in range(4):
        try:
            r = requests.get(URL + method, params=params, timeout=60)
            r.raise_for_status()
            return r.json()["result"]
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def _ms(x):
    return int(pd.Timestamp(x, tz="UTC").timestamp() * 1000)


def funding(instrument="BTC-PERPETUAL", start="2019-04-01", end="2026-12-13") -> pd.DataFrame:
    """Hourly funding rows (UTC timestamps, tz-naive): interest_1h, interest_8h, index_price."""
    f = DATA / f"funding_{instrument}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    rows = []
    for a in pd.date_range(start, end, freq="MS"):
        b = min(a + pd.offsets.MonthBegin(1), pd.Timestamp(end))
        res = _get("get_funding_rate_history", instrument_name=instrument,
                   start_timestamp=_ms(a), end_timestamp=_ms(b))
        rows += res
        time.sleep(0.2)
    df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms")
    df.index.name = "ts"
    df = df[["interest_1h", "interest_8h", "index_price"]].astype(float)
    DATA.mkdir(exist_ok=True)
    df.to_csv(f)
    return df


def perp_close(instrument="BTC-PERPETUAL", start="2019-04-01", end="2026-12-13") -> pd.Series:
    """Daily close (UTC 1D candles, stamped at the candle's 00:00 UTC open)."""
    f = DATA / f"{instrument}_daily.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    res = _get("get_tradingview_chart_data", instrument_name=instrument, start_timestamp=_ms(start),
               end_timestamp=_ms(end), resolution="1D")
    out = pd.Series(res["close"], index=pd.to_datetime(res["ticks"], unit="ms").normalize(), name="close")
    DATA.mkdir(exist_ok=True)
    out.to_frame().to_csv(f)
    return out
