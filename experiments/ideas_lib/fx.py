"""G10 FX vs USD from FRED: monthly spot, short rates, carry-inclusive excess returns and
long/short weights.

Conventions
  * spot: USD per 1 unit of foreign currency (FRED series quoted the other way are inverted),
    last daily noon NY buying rate of each month.
  * rates: OECD monthly averages in % p.a. (3m interbank, call money where the 3m series is
    missing), indexed at month-end.
  * xr[t]: return in month t of being long the currency and short USD through a 1-month
    forward, approximated (covered interest parity) by spot return plus the rate differential.
    The differential accrued in month t is the previous month's average (known at the start of
    month t; a slight lag versus the actual forward points, never ahead).
  * Signals use only rates published by the decision date: at the end of month t the latest
    rate used is month t-1's average (one-month publication lag).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# currency -> (FRED daily series, True if quoted as foreign units per USD)
FX_SPEC = {
    "EUR": ("DEXUSEU", False), "JPY": ("DEXJPUS", True), "GBP": ("DEXUSUK", False),
    "CAD": ("DEXCAUS", True), "CHF": ("DEXSZUS", True), "AUD": ("DEXUSAL", False),
    "NZD": ("DEXUSNZ", False), "SEK": ("DEXSDUS", True), "NOK": ("DEXNOUS", True),
}
# currency -> FRED monthly rate series in priority order (later ones fill gaps before/after)
RATE_SPEC = {
    "USD": ["IR3TIB01USM156N", "TB3MS"],
    "EUR": ["IR3TIB01DEM156N"],  # German 3m interbank; tracks Euribor since 1999
    "JPY": ["IR3TIB01JPM156N", "IRSTCI01JPM156N"],
    "GBP": ["IR3TIB01GBM156N", "IRSTCI01GBM156N"],
    "CAD": ["IR3TIB01CAM156N"], "CHF": ["IR3TIB01CHM156N", "IRSTCI01CHM156N"],
    "AUD": ["IR3TIB01AUM156N"], "NZD": ["IR3TIB01NZM156N"],
    "SEK": ["IR3TIB01SEM156N"], "NOK": ["IR3TIB01NOM156N"],
}


def month_end_spot(daily: pd.Series, invert: bool) -> pd.Series:
    """Last observation of each month, as USD per foreign unit."""
    s = daily.dropna()
    s = 1.0 / s if invert else s
    m = s.groupby(s.index.to_period("M")).last()
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def splice_rates(series: list[pd.Series]) -> pd.Series:
    """First series wins; later ones fill dates it lacks. Indexed at month-end."""
    out = None
    for s in series:
        s = s.copy()
        s.index = (s.index + pd.offsets.MonthEnd(0)).normalize()
        out = s if out is None else out.combine_first(s)
    return out


def excess_returns(spot_m: pd.DataFrame, rates_m: pd.DataFrame, base: str = "USD") -> pd.DataFrame:
    """Monthly carry-inclusive excess return of each currency vs ``base`` (see module doc)."""
    fx = spot_m.pct_change()
    lag = rates_m.shift(1) / 100.0 / 12.0
    out = {}
    for c in spot_m.columns:
        out[c] = (1 + fx[c]) * (1 + lag[c]) / (1 + lag[base]) - 1
    return pd.DataFrame(out)


def rate_diff_signal(rates_m: pd.DataFrame, base: str = "USD", pub_lag: int = 1) -> pd.DataFrame:
    """Rate differential vs base as known at each month-end (lagged ``pub_lag`` months)."""
    d = rates_m.sub(rates_m[base], axis=0).drop(columns=base)
    return d.shift(pub_lag)


def momentum_signal(xr: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Compounded excess return over the last ``lookback`` months, known at month-end."""
    return (1 + xr).rolling(lookback, min_periods=lookback).apply(np.prod, raw=True) - 1


def xs_weights(score: pd.DataFrame, k: int = 3, include_base: bool = True) -> pd.DataFrame:
    """Long the top k / short the bottom k currencies (1/k each). The base currency (USD)
    joins the ranking with score 0 when ``include_base``; its leg has zero excess return, so it
    is simply dropped. Rows with fewer than 2k+1 ranked names get zero weights."""
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    for t, row in score.iterrows():
        s = row.dropna()
        if include_base:
            s = pd.concat([s, pd.Series({"__BASE__": 0.0})])
        if len(s) < 2 * k + 1:
            continue
        order = s.sort_values(kind="mergesort")
        for c in order.index[-k:]:
            if c != "__BASE__":
                w.at[t, c] = 1.0 / k
        for c in order.index[:k]:
            if c != "__BASE__":
                w.at[t, c] = -1.0 / k
    return w


def ts_weights(score: pd.DataFrame) -> pd.DataFrame:
    """Sign of each currency's own score, equally weighted over available currencies."""
    sgn = np.sign(score)
    n = score.notna().sum(axis=1).replace(0, np.nan)
    return sgn.div(n, axis=0).fillna(0.0)


def net_returns(weights: pd.DataFrame, xr: pd.DataFrame, cost_turnover: float, cost_roll: float) -> pd.DataFrame:
    """Weights decided at month-end t earn month t+1's excess returns.

    Costs: ``cost_turnover`` per unit of |change in weight| (spot trade) and ``cost_roll`` per
    unit of gross exposure each month (rolling the 1-month forward). Returns a frame with
    gross, cost and net columns, indexed by the holding month.
    """
    w = weights.reindex(columns=xr.columns).fillna(0.0)
    held = w.shift(1).reindex(xr.index).fillna(0.0)
    gross = (held * xr.fillna(0.0)).sum(axis=1)
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    cost = turnover * cost_turnover + held.abs().sum(axis=1) * cost_roll
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover})
