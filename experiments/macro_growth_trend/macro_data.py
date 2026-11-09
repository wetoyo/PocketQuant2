"""
Macro data for the growth-trend timing experiment, read from the vendors repo's
storage (D:/Files/Code/vendors/data/<vendor>/). Each loader reads what is
stored and only downloads (and stores) when the series is missing or
``refresh=True``.

  fred         observations: UNRATE, DTB3 (keyless CSV fallback when FRED_API_KEY is unset)
  fama_french  factors: monthly Mkt-RF, RF, mkt
"""

import os
import sys
from pathlib import Path

import pandas as pd

try:
    from vendors import get_vendor
except ImportError:  # not pip-installed: use $VENDORS_REPO or the nearest sibling "vendors" checkout
    repo = os.environ.get("VENDORS_REPO") or next(
        (str(p / "vendors") for p in Path(__file__).resolve().parents if (p / "vendors" / "vendors" / "__init__.py").exists()),
        None,
    )
    if repo is None:
        raise
    sys.path.append(repo)
    from vendors import get_vendor


def fred(series_id: str, refresh: bool = False) -> pd.Series:
    """Full history of one FRED series (current vintage)."""
    v = get_vendor("fred")
    df = pd.DataFrame() if refresh else v.load("observations", series_id=series_id)
    if df.empty:
        v.collect("observations", series_ids=series_id)
        df = v.load("observations", series_id=series_id)
    s = df.set_index(pd.to_datetime(df["date"]))["value"].astype(float).sort_index()
    return s.rename(series_id)


def fama_french_monthly(refresh: bool = False) -> pd.DataFrame:
    """Monthly MKT_RF, RF and MKT as decimals, indexed by month-end."""
    v = get_vendor("fama_french")
    df = pd.DataFrame() if refresh else v.load("factors", frequency="monthly")
    if df.empty:
        v.collect("factors", frequency="monthly")
        df = v.load("factors", frequency="monthly")
    df = df.set_index(pd.to_datetime(df["date"])).sort_index()
    return df[["mkt_rf", "rf", "mkt"]].astype(float).rename(columns=str.upper)
