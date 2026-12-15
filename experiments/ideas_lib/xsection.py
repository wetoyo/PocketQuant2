"""Cross-sectional rank portfolios held between rebalance dates (e.g. weekly sector reversal).

Conventions
  * ``px`` is a daily frame of adjusted (total-return) closes, one column per asset.
  * Decision days D_p are known in advance (e.g. the last trading day of each week). The score
    at D_p uses closes up to D_p. Trades fill at the close of the execution day
    E_p = D_p + ``lag`` trading days, and are held until E_{p+1}.
  * ``period_returns`` gives each asset's return from close E_p to close E_{p+1}, indexed by
    D_p, so ``weights.loc[D_p]`` multiplies ``period_returns.loc[D_p]`` directly.
  * ``rebalance_returns`` handles long/short books: idle or short-sale cash earns T-bills,
    shorts pay ``short_fee`` (annual) on their notional, weights drift with prices between
    rebalances and costs are charged on what actually trades.

Pure numpy/pandas. Tests: tests/test_ideas_2026_12_15.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def execution_days(index: pd.DatetimeIndex, decision_days: pd.DatetimeIndex, lag: int = 1) -> pd.Series:
    """Execution day for each decision day (``lag`` rows later); decisions past the end are dropped."""
    pos = index.get_indexer(decision_days)
    if (pos < 0).any():
        raise ValueError("decision days must be in the daily index")
    keep = pos + lag < len(index)
    return pd.Series(index[pos[keep] + lag], index=decision_days[keep])


def period_returns(px: pd.DataFrame, decision_days: pd.DatetimeIndex, lag: int = 1) -> pd.DataFrame:
    """Return of each asset from close E_p to close E_{p+1}, indexed by decision day D_p.

    The last decision (no following execution day) is dropped.
    """
    ex = execution_days(px.index, decision_days, lag)
    p = px.reindex(pd.DatetimeIndex(ex.to_numpy()))
    r = p.shift(-1) / p - 1.0
    r.index = ex.index
    return r.iloc[:-1]


def period_rf(rf_daily: pd.Series, px_index: pd.DatetimeIndex, decision_days: pd.DatetimeIndex,
              lag: int = 1) -> pd.Series:
    """Compounded daily T-bill return over each holding period (E_p, E_{p+1}], indexed by D_p."""
    ex = execution_days(px_index, decision_days, lag)
    wealth = (1.0 + rf_daily.reindex(px_index).fillna(0.0)).cumprod()
    w = wealth.reindex(pd.DatetimeIndex(ex.to_numpy()))
    out = pd.Series((w.shift(-1) / w - 1.0).to_numpy(), index=ex.index)
    return out.iloc[:-1]


def trailing_return(px: pd.DataFrame, decision_days: pd.DatetimeIndex, days: int) -> pd.DataFrame:
    """Return over the last ``days`` trading days, known at the close of each decision day."""
    return (px / px.shift(days)).reindex(decision_days) - 1.0


def rank_weights(score: pd.DataFrame, k: int, mode: str) -> pd.DataFrame:
    """Weights from a cross-sectional score; rows with fewer than 2k scores are NaN.

    mode: "long_short"  +1/k in the k lowest scores, -1/k in the k highest (dollar neutral)
          "long_bottom" +1/k in the k lowest scores
          "long_top"    +1/k in the k highest scores
    Ties break by column order (stable sort).
    """
    if mode not in ("long_short", "long_bottom", "long_top"):
        raise ValueError(mode)
    w = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for t, row in score.iterrows():
        s = row.dropna()
        if len(s) < 2 * k:
            continue
        order = s.sort_values(kind="mergesort").index
        w.loc[t] = 0.0
        if mode in ("long_short", "long_bottom"):
            w.loc[t, order[:k]] = 1.0 / k
        if mode == "long_short":
            w.loc[t, order[-k:]] = -1.0 / k
        if mode == "long_top":
            w.loc[t, order[-k:]] = 1.0 / k
    return w


def rebalance_returns(weights: pd.DataFrame, rets: pd.DataFrame, rf: pd.Series, cost_per_side: float,
                      short_fee: float = 0.0, years_per_period: float = 1 / 52) -> pd.DataFrame:
    """Per-period returns of weights set at D_p and held over period p (see module doc).

    gross = sum_i w_i R_i + (1 - sum_i w_i) rf. Starts at the first complete weight row; the
    first rebalance trades from cash. Columns: gross, cost, fee, net, turnover, rf.
    """
    w = weights.reindex(index=rets.index, columns=rets.columns)
    ok = w.notna().all(axis=1).to_numpy()
    if not ok.any():
        raise ValueError("no complete weight row")
    first = int(np.argmax(ok))
    W = w.to_numpy()[first:]
    R = rets.to_numpy(dtype=float)[first:]
    RF = rf.reindex(rets.index).fillna(0.0).to_numpy()[first:]
    out = np.zeros((len(W), 6))
    prev = np.zeros(R.shape[1])
    for i in range(len(W)):
        h = W[i] if not np.isnan(W[i]).any() else prev  # missing row: keep drifted book
        turn = float(np.abs(h - prev).sum())
        cash = 1.0 - h.sum()
        gross = float(h @ R[i] + cash * RF[i])
        fee = float(np.clip(-h, 0, None).sum() * short_fee * years_per_period)
        c = turn * cost_per_side
        out[i] = gross, c, fee, gross - c - fee, turn, RF[i]
        nav = 1.0 + gross
        prev = h * (1.0 + R[i]) / nav if nav > 0 else h
    return pd.DataFrame(out, index=rets.index[first:], columns=["gross", "cost", "fee", "net", "turnover", "rf"])


def random_k_gross(rets: pd.DataFrame, k: int, n_draws: int, rng, long_short: bool = False) -> np.ndarray:
    """Placebo: each period pick names at random (k long, and k short if ``long_short``), gross.

    Returns an (n_draws, n_periods) array of period returns (excess of cash for long_short).
    """
    R = rets.to_numpy(dtype=float)
    T, N = R.shape
    out = np.empty((n_draws, T))
    for d in range(n_draws):
        order = np.argsort(rng.random((T, N)), axis=1)
        lo = np.take_along_axis(R, order[:, :k], axis=1).mean(axis=1)
        if long_short:
            hi = np.take_along_axis(R, order[:, -k:], axis=1).mean(axis=1)
            out[d] = lo - hi
        else:
            out[d] = lo
    return out
