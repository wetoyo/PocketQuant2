"""Deribit public data for the BTC variance-premium study (no key).

- DVOL: Deribit's 30-day implied volatility index (like VIX, from BTC options), daily candles since 2021-03.
  The same series is the `volatility_index` dataset of the `deribit` vendor in wetoyo/vendors.
- BTC-PERPETUAL daily closes (tradingview chart endpoint), used for realized volatility.
Cached to data/*.csv (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = "https://www.deribit.com/api/v2/public/"
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def _get(method, **params):
    r = requests.get(URL + method, params=params, timeout=60)
    r.raise_for_status()
    return r.json()["result"]


def _ms(x):
    return int(pd.Timestamp(x, tz="UTC").timestamp() * 1000)


def dvol(currency="BTC", start="2021-03-01", end="2026-12-12") -> pd.Series:
    f = DATA / f"dvol_{currency}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    rows, cursor, s = [], _ms(end), _ms(start)
    while cursor and cursor > s:
        res = _get("get_volatility_index_data", currency=currency, start_timestamp=s, end_timestamp=cursor,
                   resolution="1D")
        rows += res["data"]
        nxt = res.get("continuation")
        if not nxt or nxt >= cursor:
            break
        cursor = nxt
    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c"]).drop_duplicates("ts").sort_values("ts")
    out = pd.Series(df["c"].to_numpy(), index=pd.to_datetime(df["ts"], unit="ms").dt.normalize(), name="dvol")
    DATA.mkdir(exist_ok=True)
    out.to_frame().to_csv(f)
    return out


def perp_close(instrument="BTC-PERPETUAL", start="2020-06-01", end="2026-12-12") -> pd.Series:
    f = DATA / f"{instrument}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
    res = _get("get_tradingview_chart_data", instrument_name=instrument, start_timestamp=_ms(start),
               end_timestamp=_ms(end), resolution="1D")
    out = pd.Series(res["close"], index=pd.to_datetime(res["ticks"], unit="ms").normalize(), name="close")
    DATA.mkdir(exist_ok=True)
    out.to_frame().to_csv(f)
    return out
