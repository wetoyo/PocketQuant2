"""Monthly cross-sectional (top-k) rotation helpers, e.g. sector momentum.

Conventions
  * Prices are month-end adjusted (total-return) closes; ``rets[t]`` is month t's return.
  * ``score[t]`` is known at the close of month-end t. With ``skip=1`` it uses prices only up
    to month-end t-1, so trading at the close of month-end t is not look-ahead.
  * ``weights[t]`` are decided at month-end t and held through month t+1.
  * Turnover is measured against the weights as they drifted during the month, so costs are
    charged on what actually has to trade (an equal-weight portfolio trades a little each
    month too).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_end(daily: pd.DataFrame) -> pd.DataFrame:
    """Last observation of each calendar month, indexed by the month-end date."""
    m = daily.groupby(daily.index.to_period("M")).last()
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def momentum_score(px_m: pd.DataFrame, lookback: int, skip: int = 1) -> pd.DataFrame:
    """Total return from month-end t-skip-lookback to month-end t-skip, known at month-end t."""
    return px_m.shift(skip) / px_m.shift(skip + lookback) - 1.0


def topk_weights(score: pd.DataFrame, k: int) -> pd.DataFrame:
    """Equal weight 1/k in the k highest-scoring names; rows with fewer than k scores are NaN."""
    w = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for t, row in score.iterrows():
        s = row.dropna()
        if len(s) < k:
            continue
        top = s.sort_values(ascending=False, kind="mergesort").index[:k]
        w.loc[t] = 0.0
        w.loc[t, top] = 1.0 / k
    return w


def equal_weights(rets: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(1.0 / rets.shape[1], index=rets.index, columns=rets.columns)


def rebalance_returns(weights: pd.DataFrame, rets: pd.DataFrame, cost_per_side: float) -> pd.DataFrame:
    """Monthly gross/net returns of weights decided at t and held over month t+1.

    Starts at the first row whose weights are all non-NaN. The first rebalance buys from cash
    (turnover = sum |w|). Its cost, and each later rebalance's, is charged to the holding
    month that follows the trade. Returns columns gross, cost, net, turnover, indexed by the
    holding month.
    """
    w = weights.reindex(columns=rets.columns)
    start = w.dropna(how="any").index
    if len(start) == 0:
        raise ValueError("no complete weight row")
    w = w.loc[start[0]:]
    months = rets.index[rets.index > start[0]]
    R = rets.reindex(months).fillna(0.0).to_numpy()
    W = w.reindex(rets.index).ffill().shift(1).reindex(months).to_numpy()  # held during month
    out = np.zeros((len(months), 4))
    prev_drift = np.zeros(R.shape[1])
    for i in range(len(months)):
        h = W[i]
        turn = np.abs(h - prev_drift).sum()
        gross = float(h @ R[i])
        c = turn * cost_per_side
        out[i] = gross, c, gross - c, turn
        grown = h * (1.0 + R[i])
        prev_drift = grown / grown.sum() if grown.sum() != 0 else h
    return pd.DataFrame(out, index=months, columns=["gross", "cost", "net", "turnover"])


def monthly_rf(rf_daily: pd.Series) -> pd.Series:
    """Compound a daily T-bill return series into calendar-month returns (month-end index)."""
    m = (1.0 + rf_daily).groupby(rf_daily.index.to_period("M")).prod() - 1.0
    m.index = m.index.to_timestamp(how="end").normalize()
    return m


def random_topk_gross(rets: pd.DataFrame, k: int, n_draws: int, rng) -> np.ndarray:
    """Placebo: each month hold k names picked at random (equal weight), gross.

    Returns an (n_draws, n_months) array of monthly returns.
    """
    R = rets.to_numpy()
    T, N = R.shape
    out = np.empty((n_draws, T))
    for d in range(n_draws):
        pick = np.argsort(rng.random((T, N)), axis=1)[:, :k]
        out[d] = np.take_along_axis(R, pick, axis=1).mean(axis=1)
    return out
