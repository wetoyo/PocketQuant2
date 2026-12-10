"""Growth-trend timing signal: the live twin of experiments/macro_growth_trend.

Decided on the last completed month M. Hold T-bills only when BOTH hold, else SPY:
  - UNRATE for M-1 is above its 12-month average
  - SPY's month-end adjusted close is below its 10-month average
tests/test_live.py checks this against the backtest's own signal code.
"""

import csv
import io
import time
import urllib.request

RISK_ON, RISK_OFF = "SPY", "BIL"
UR_MONTHS, PX_MONTHS = 12, 10
MAX_MISSING_PRINTS = 1  # a shutdown can skip a print (Oct 2025)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE&cosd={start}-01"


class DataError(RuntimeError):
    pass


def add_months(month, n):
    """add_months("2026-01", -1) -> "2025-12" """
    year, mon = map(int, month.split("-"))
    total = year * 12 + mon - 1 + n
    return f"{total // 12}-{total % 12 + 1:02d}"


def month_ends(bars, month):
    """SPY's last close of each of the PX_MONTHS months ending at `month`."""
    by_month = {}
    for b in sorted(bars, key=lambda b: b["t"]):
        by_month.setdefault(b["t"][:7], []).append(b)
    closes = []
    for i in range(PX_MONTHS - 1, -1, -1):
        m = add_months(month, -i)
        days = by_month.get(m, [])
        if len(days) < 15 or int(days[-1]["t"][8:10]) < 24:
            raise DataError(f"incomplete SPY bars for {m}: {len(days)} days")
        closes.append(float(days[-1]["c"]))
    return closes


def known_unrate(unrate, month):
    """The UR_MONTHS readings known at the end of `month`: M-12 to M-1, gaps carried forward."""
    values, last, missing = [], None, 0
    for i in range(UR_MONTHS + 3, 0, -1):  # 3 extra months in case the first one is a gap
        value = unrate.get(add_months(month, -i))
        missing = missing + 1 if value is None else 0
        last = value if value is not None else last
        values.append(last)
    values = values[-UR_MONTHS:]
    if missing > MAX_MISSING_PRINTS or None in values:
        raise DataError(f"UNRATE is missing or stale as of {month}")
    return values


def decide(bars, unrate, month):
    closes, ur = month_ends(bars, month), known_unrate(unrate, month)
    px_avg, ur_avg = sum(closes) / len(closes), sum(ur) / len(ur)
    risk_off = ur[-1] > ur_avg + 1e-9 and closes[-1] < px_avg
    return {
        "month": month, "target": RISK_OFF if risk_off else RISK_ON,
        "spy": round(closes[-1], 2), "spy_avg": round(px_avg, 2),
        "unrate": ur[-1], "unrate_avg": round(ur_avg, 3),
    }


def parse_unrate(text):
    rows = csv.reader(io.StringIO(text))
    if next(rows, [])[1:] != ["UNRATE"]:
        raise DataError("unexpected FRED response")
    return {date[:7]: float(v) for date, v in rows if v not in ("", ".")}


def fetch_unrate(month, opener=urllib.request.urlopen, sleep=time.sleep):
    url = FRED_URL.format(start=add_months(month, -(UR_MONTHS + 4)))
    for attempt in range(3):
        try:
            with opener(url, timeout=60) as resp:
                return parse_unrate(resp.read().decode())
        except OSError as e:
            error = e
            sleep(5 * (attempt + 1))
    raise DataError(f"FRED: {error}")


def signal(client, today):
    """The decision for the last month completed before `today` (a date)."""
    month = add_months(f"{today:%Y-%m}", -1)
    bars = client.daily_bars(RISK_ON, add_months(month, -PX_MONTHS) + "-01", f"{today:%Y-%m}-01")
    return decide(bars, fetch_unrate(month), month)
