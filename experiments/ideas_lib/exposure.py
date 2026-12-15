"""Single-asset exposure overlays (vol targeting, macro on/off gates) on daily data.

Conventions
  * ``r[t]`` is the asset's return close(t-1) -> close(t); ``rf[t]`` the T-bill return over
    the same days.
  * A decision made at the close of day D (using data through D) is traded at the close of
    D + ``lag`` trading days (``lag=1``: next close), so it first earns the return of day
    D + lag + 1. ``schedule`` builds the target series indexed by the execution day.
  * ``simulate_exposure`` tracks the weight as it drifts between trades, charges costs on
    what actually trades, pays T-bill + a spread on any borrowed cash (weight > 1) and earns
    T-bills on idle cash (weight < 1).

Pure numpy/pandas. Tests: tests/test_ideas_2026_12_15.py.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def period_end_days(index: pd.DatetimeIndex, freq: str = "M") -> pd.DatetimeIndex:
    """Last trading day in ``index`` of each calendar period ("M" month, "W" week ending Friday)."""
    idx = pd.DatetimeIndex(index)
    per = idx.to_period("W-FRI" if freq == "W" else freq)
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(per).last().to_numpy())


def trailing_vol(r: pd.Series, window: int, ppy: int = 252) -> pd.Series:
    """Annualised std of the last ``window`` daily returns, known at the close of each day."""
    return r.rolling(window, min_periods=window).std() * np.sqrt(ppy)


def vol_target_weight(vol: pd.Series, target: float, cap: float, power: float = 1.0) -> pd.Series:
    """(target / vol) ** power, clipped to [0, cap]. power=2 is Moreira-Muir's inverse variance."""
    return ((target / vol) ** power).clip(lower=0.0, upper=cap)


def known_asof(series: pd.Series, dates: pd.DatetimeIndex, strictly_before: bool = True) -> pd.Series:
    """Latest observation of ``series`` dated before each date (``strictly_before``) or on/before it.

    For a daily FRED series released the next business day, ``strictly_before=True`` gives the
    t-1 value at each date t.
    """
    s = series.dropna().sort_index()
    left = pd.DataFrame({"d": pd.DatetimeIndex(dates)})
    right = pd.DataFrame({"d": s.index, "v": s.to_numpy()})
    m = pd.merge_asof(left, right, on="d", allow_exact_matches=not strictly_before)
    return pd.Series(m["v"].to_numpy(), index=pd.DatetimeIndex(dates), name=series.name)


def schedule(decisions: pd.Series, index: pd.DatetimeIndex, lag: int = 1) -> pd.Series:
    """Move decisions (indexed by decision day) to their execution day ``lag`` rows later.

    Returns a Series on ``index``: the target weight on execution days, NaN elsewhere.
    Decisions that are NaN, or whose execution day falls after the end, are dropped.
    """
    d = decisions.dropna()
    pos = index.get_indexer(d.index)
    if (pos < 0).any():
        raise ValueError("decision days must be in the daily index")
    out = pd.Series(np.nan, index=index)
    eff = pos + lag
    keep = eff < len(index)
    out.iloc[eff[keep]] = d.to_numpy()[keep]
    return out


def simulate_exposure(target: pd.Series, r: pd.Series, rf: pd.Series, cost_per_side: float,
                      borrow_spread: float = 0.0, band: float = 0.0) -> pd.DataFrame:
    """Daily NAV returns of holding a drifting weight in one asset, the rest in T-bills.

    ``target[t]`` (non-NaN) means: at the close of day t, trade to that weight, unless the
    drifted weight is already within ``band`` of it. Before the first target the book is in
    cash. Cost = |trade| * cost_per_side, charged on day t. Borrowed cash (weight > 1) pays
    rf + borrow_spread (annual, act/365 on calendar days).

    Columns: net, gross, w (weight held over day t's return), turnover, cost, borrow, traded.
    """
    idx = r.index
    R = r.to_numpy(dtype=float)
    RF = rf.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    T = target.reindex(idx).to_numpy(dtype=float)
    days = idx.to_series().diff().dt.days.fillna(1).to_numpy()
    n = len(idx)
    out = np.zeros((n, 7))
    w = 0.0
    for t in range(n):
        cash = 1.0 - w
        borrow = max(-cash, 0.0) * borrow_spread * days[t] / 365.0
        gross = w * R[t] + cash * RF[t]
        nav = 1.0 + gross - borrow
        w_drift = w * (1.0 + R[t]) / nav if nav > 0 else 0.0
        turn, traded = 0.0, 0.0
        if not np.isnan(T[t]) and abs(T[t] - w_drift) > band:
            turn = abs(T[t] - w_drift)
            traded = 1.0
            w_new = T[t]
        else:
            w_new = w_drift
        cost = turn * cost_per_side
        out[t] = gross - borrow - cost, gross, w, turn, cost, borrow, traded
        w = w_new
    return pd.DataFrame(out, index=idx, columns=["net", "gross", "w", "turnover", "cost", "borrow", "traded"])


def permuted_targets(target: pd.Series, rng) -> pd.Series:
    """Placebo: the same set of target weights, shuffled across the same execution days."""
    t = target.copy()
    m = t.notna().to_numpy()
    vals = t.to_numpy()[m]
    t.iloc[np.flatnonzero(m)] = rng.permutation(vals)
    return t


def in_minus_out(excess: pd.Series, on: pd.Series, lags: int | None = None) -> dict:
    """Mean excess return when ``on`` minus when off, with a Newey-West t.

    OLS of excess on [1, on]: the slope is the in-minus-out difference; its HAC (Bartlett)
    t-stat accounts for the persistence of ``on``.
    """
    df = pd.concat([excess, on.astype(float)], axis=1, keys=["e", "on"]).dropna()
    X = np.column_stack([np.ones(len(df)), df.on.to_numpy()])
    y = df.e.to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    n = len(df)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    Xu = X * u[:, None]
    S = Xu.T @ Xu / n
    for k in range(1, lags + 1):
        G = Xu[k:].T @ Xu[:-k] / n
        S += (1 - k / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    t = float(b[1] / np.sqrt(V[1, 1]))
    return {"mean_on": float(df.e[df.on == 1].mean()), "mean_off": float(df.e[df.on == 0].mean()),
            "diff": float(b[1]), "t": t, "p_one_sided": 0.5 * math.erfc(t / math.sqrt(2)), "n": n, "lags": lags}
