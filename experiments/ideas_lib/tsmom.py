"""Monthly time-series momentum (trend) weights on daily data, with a next-close execution lag.

Decision at the close of each month's last common trading day D uses data through D. Orders
fill at the close of D+1, so the new weights first earn the return of day D+2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_end_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month present in ``index``."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last().to_numpy())


def trailing_excess(excess: pd.DataFrame, decision_days: pd.DatetimeIndex, months: int) -> pd.DataFrame:
    """Compounded excess return over the last ``months`` months, at each decision day."""
    wealth = (1.0 + excess.fillna(0.0)).cumprod()
    w = wealth.reindex(decision_days)
    out = w / w.shift(months) - 1.0
    first_valid = excess.apply(lambda c: c.first_valid_index())
    for c in out.columns:  # need a full lookback of real data
        start_ok = decision_days.to_series().shift(months) >= first_valid[c]
        out.loc[~start_ok.to_numpy(), c] = np.nan
    return out


def realized_vol(returns: pd.DataFrame, decision_days: pd.DatetimeIndex, window: int = 63) -> pd.DataFrame:
    """Annualised std of the last ``window`` daily returns, at each decision day."""
    return (returns.rolling(window, min_periods=window).std() * np.sqrt(252)).reindex(decision_days)


def tsmom_weights(signal: pd.DataFrame, vol: pd.DataFrame, target_vol: float, cap: float,
                  long_only: bool = False) -> pd.DataFrame:
    """sign(signal) * target_vol / vol per asset, capped at ``cap``; long_only clips shorts to 0."""
    s = np.sign(signal)
    if long_only:
        s = s.clip(lower=0)
    lev = (target_vol / vol).clip(upper=cap)
    return (s * lev).fillna(0.0)


def daily_weights(decided: pd.DataFrame, index: pd.DatetimeIndex, lag_days: int = 2) -> pd.DataFrame:
    """Spread month-end decisions onto daily rows; each takes effect ``lag_days`` rows later."""
    pos = index.get_indexer(decided.index)
    if (pos < 0).any():
        raise ValueError("decision days must be in the daily index")
    w = pd.DataFrame(np.nan, index=index, columns=decided.columns)
    eff = pos + lag_days
    keep = eff < len(index)
    w.iloc[eff[keep]] = decided.to_numpy()[keep]
    return w.ffill().fillna(0.0)


def portfolio_returns(w: pd.DataFrame, asset: pd.DataFrame, rf: pd.Series, cost: dict,
                      borrow_spread: float = 0.0) -> pd.DataFrame:
    """rf + sum w_i (r_i - rf) - trading costs - borrow spread on net long exposure above 1.

    Weights are held constant between rebalances (i.e. daily-rebalanced to target; drift is
    ignored). Costs: cost[col] per unit of |change in weight| on the day the change applies.
    """
    ex = asset.sub(rf, axis=0)
    gross = rf + (w * ex).sum(axis=1)
    turn = w.diff().abs()
    turn.iloc[0] = w.iloc[0].abs()
    tc = sum(turn[c] * cost[c] for c in w.columns)
    days = w.index.to_series().diff().dt.days.fillna(1).to_numpy()
    lev = (w.clip(lower=0).sum(axis=1) - 1.0).clip(lower=0)
    borrow = lev * borrow_spread * days / 365.0
    net = gross - tc - borrow
    return pd.DataFrame({"net": net, "gross": gross, "tc": tc, "borrow": borrow})
