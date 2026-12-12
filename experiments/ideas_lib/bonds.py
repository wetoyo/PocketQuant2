"""Synthetic constant-maturity Treasury total return from FRED par yields (e.g. DGS10).

Each day you hold a par bond bought at yesterday's yield y0 (coupon y0, semiannual, maturity
M years). Today it has M - dt years left and is repriced at today's yield y1; you also earn the
accrued coupon y0 * dt. Then roll into a new par bond. Exact pricing, so duration and
convexity are both captured. No transaction costs or expense ratio inside: add them outside.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def par_bond_price(coupon, yld, years):
    """Price per 1 face of a semiannual bond (fractional periods allowed)."""
    coupon, yld, years = np.asarray(coupon, float), np.asarray(yld, float), np.asarray(years, float)
    n = 2.0 * years
    disc = (1.0 + yld / 2.0) ** (-n)
    with np.errstate(divide="ignore", invalid="ignore"):
        annuity = np.where(np.abs(yld) > 1e-10, (1.0 - disc) / yld, years)
    return coupon * annuity + disc


def bond_total_return(yields_pct: pd.Series, maturity: float = 10.0) -> pd.Series:
    """Daily total return of a rolled constant-maturity par bond, from a % yield series."""
    y = (yields_pct.dropna() / 100.0).sort_index()
    dt = y.index.to_series().diff().dt.days.to_numpy()[1:] / 365.25
    y0, y1 = y.to_numpy()[:-1], y.to_numpy()[1:]
    r = par_bond_price(y0, y1, maturity - dt) - 1.0 + y0 * dt
    return pd.Series(r, index=y.index[1:], name=f"UST{maturity:g}Y_TR")
