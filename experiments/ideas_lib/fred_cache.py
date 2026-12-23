"""Keyless FRED download with a local CSV cache (experiments/ideas_lib/data/fred/, gitignored).

Uses the vendors repo's ``vendors.fred.csv_observations`` (sibling checkout or $VENDORS_REPO)
and falls back to a direct fredgraph CSV request if that repo is not available. FRED data is
the current vintage: revisions are not point-in-time (see each README's caveats).
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).parent / "data" / "fred"
CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _download(series_id: str) -> pd.DataFrame:
    repo = os.environ.get("VENDORS_REPO") or next(
        (str(p / "vendors") for p in Path(__file__).resolve().parents
         if (p / "vendors" / "vendors" / "fred" / "__init__.py").exists()),
        None,
    )
    if repo:
        if repo not in sys.path:
            sys.path.append(repo)
        try:
            from vendors.fred import csv_observations

            return csv_observations(series_id)
        except ImportError:
            pass
    import requests

    r = requests.get(CSV_URL, params={"id": series_id}, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), na_values=".")
    df.columns = ["date", "value"]
    return df


def _download_retry(series_id: str, tries: int = 5, base_wait: float = 5.0) -> pd.DataFrame:
    """fredgraph is slow and sometimes times out: retry with exponential backoff."""
    import time

    for i in range(tries):
        try:
            return _download(series_id)
        except Exception as e:  # network errors, timeouts, truncated CSVs
            if i == tries - 1:
                raise
            wait = base_wait * 2**i
            print(f"FRED {series_id}: {type(e).__name__}; retrying in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)


def fred(series_id: str, refresh: bool = False) -> pd.Series:
    """Full history of one FRED series as a float Series on a DatetimeIndex (NaNs dropped)."""
    path = CACHE / f"{series_id}.csv"
    if refresh or not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        _download_retry(series_id).to_csv(path, index=False)
    df = pd.read_csv(path)
    s = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(df["date"]), name=series_id)
    return s.dropna().sort_index()


def cache_info(series_ids) -> dict:
    """First/last observation per cached series, for the results JSON."""
    out = {}
    for sid in series_ids:
        s = fred(sid)
        out[sid] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date()), "n": int(len(s))}
    return out
