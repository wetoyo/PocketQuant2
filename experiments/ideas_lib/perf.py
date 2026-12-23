"""Performance metrics and significance helpers (numpy/pandas only).

``repo_stats()`` loads the repo's own ``backtester/stats.py`` (p_value_test, timing_test,
monte_carlo) straight from its file, so these experiments reuse the framework's tests without
importing ``backtester/__init__`` (which pulls in vectorbt).
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd

_STATS = Path(__file__).resolve().parents[2] / "backtester" / "stats.py"
_cached = None


def repo_stats():
    """The repo's backtester/stats.py module (p_value_test, timing_test, monte_carlo, ...)."""
    global _cached
    if _cached is None:
        spec = importlib.util.spec_from_file_location("pq_backtester_stats", _STATS)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _cached = mod
    return _cached


def norm_sf(z: float) -> float:
    """One-sided upper-tail p-value of a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def max_drawdown(r: pd.Series) -> float:
    eq = np.concatenate(([1.0], np.cumprod(1.0 + np.asarray(r, dtype=float))))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def metrics(r: pd.Series, rf: pd.Series | None = None, ppy: int = 252) -> dict:
    """CAGR, vol, Sharpe of returns over rf (rf=0 if None), Sortino, MaxDD, Calmar."""
    r = r.dropna()
    rf = pd.Series(0.0, index=r.index) if rf is None else rf.reindex(r.index).fillna(0.0)
    n = len(r)
    if n < 2:
        return {}
    yrs = n / ppy
    cagr = float(np.prod(1 + r.to_numpy()) ** (1 / yrs) - 1)
    ex = r - rf
    sd = ex.std(ddof=1)
    down = ex[ex < 0]
    dd = max_drawdown(r)
    return {
        "CAGR": cagr,
        "Vol": float(r.std(ddof=1) * np.sqrt(ppy)),
        "Sharpe": float(ex.mean() / sd * np.sqrt(ppy)) if sd > 0 else 0.0,
        "Sortino": float(ex.mean() * ppy / (np.sqrt((down**2).sum() / n) * np.sqrt(ppy))) if len(down) else np.nan,
        "MaxDD": dd,
        "Calmar": cagr / abs(dd) if dd < 0 else np.nan,
        "Years": yrs,
    }


def nw_tstat(x, lags: int | None = None) -> dict:
    """Mean of x with a Newey-West (Bartlett) HAC t-stat; one-sided normal p for mean > 0."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(s, 1e-300) / n)
    t = x.mean() / se
    return {"mean": float(x.mean()), "t": float(t), "p_one_sided": norm_sf(t), "n": n, "lags": lags}


def ols_alpha(y: pd.Series, x: pd.Series, ppy: int, lags: int | None = None) -> dict:
    """Regress y on x (both excess returns); annualised alpha with a Newey-West t-stat."""
    df = pd.concat([y, x], axis=1, keys=["y", "x"]).dropna()
    X = np.column_stack([np.ones(len(df)), df.x.to_numpy()])
    Y = df.y.to_numpy()
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    u = Y - X @ b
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
    t = b[0] / math.sqrt(V[0, 0])
    return {"alpha_ann": float(b[0] * ppy), "beta": float(b[1]), "alpha_t": float(t),
            "alpha_p_one_sided": norm_sf(t), "n": n}


def bonferroni(p: float, k: int) -> float:
    return float(min(1.0, p * k))


def stationary_indices(n: int, rng, mean_block: float) -> np.ndarray:
    """One Politis-Romano stationary-bootstrap index path of length n."""
    new = rng.random(n) < 1.0 / mean_block
    new[0] = True
    pos = np.arange(n)
    block_start = np.maximum.accumulate(np.where(new, pos, 0))
    starts = rng.integers(n, size=n)
    return (starts[block_start] + pos - block_start) % n


def sharpe_diff_bootstrap(a: pd.Series, b: pd.Series, ppy: int, n_boot: int = 2000,
                          mean_block: float | None = None, seed: int = 0) -> dict:
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b) (inputs are excess returns).

    p_one_sided is the share of resampled differences <= 0 (percentile bootstrap), i.e. small
    when a's Sharpe is reliably above b's.
    """
    df = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    A, B = df.a.to_numpy(), df.b.to_numpy()
    n = len(df)
    mb = mean_block or max(n ** (1 / 3), 1.0)
    rng = np.random.default_rng(seed)

    def sh(x):
        s = x.std(ddof=1)
        return x.mean() / s * np.sqrt(ppy) if s > 0 else 0.0

    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_indices(n, rng, mb)
        d[i] = sh(A[idx]) - sh(B[idx])
    return {"diff": float(sh(A) - sh(B)), "ci90": [float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))],
            "p_one_sided": float((d <= 0).mean())}


def nw_mean_diff(x: pd.Series, flags: pd.Series, lags: int | None = None) -> dict:
    """Mean of x on flagged days minus on the other days, with a Newey-West t-stat.

    OLS of x on [1, flag]; the flag coefficient is the difference of means. HAC (Bartlett) errors
    over the full daily series, so serial correlation in x is allowed for.
    """
    df = pd.concat([x, flags.astype(float)], axis=1, keys=["y", "f"]).dropna()
    X = np.column_stack([np.ones(len(df)), df.f.to_numpy()])
    Y = df.y.to_numpy(dtype=float)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    u = Y - X @ b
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
    t = b[1] / math.sqrt(V[1, 1])
    return {"mean_in": float(b[0] + b[1]), "mean_out": float(b[0]), "diff": float(b[1]), "t": float(t),
            "p_one_sided": norm_sf(t), "n_in": int(df.f.sum()), "n": n, "lags": lags}


def circular_shift_placebo(pos: pd.Series, asset: pd.Series, n_draws: int = 2000, min_shift: int = 1,
                           ppy: int = 252, seed: int = 0) -> dict:
    """Null for "the signal's timing is worthless": roll the position series by a random offset
    in [min_shift, n - min_shift] against the asset's returns and recompute the gross Sharpe of
    pos * asset (asset should be the excess / net-of-carry return of one unit). Keeps time in
    market and the length of each spell; p = share of shifts with Sharpe >= actual.
    """
    df = pd.concat([pos.astype(float), asset], axis=1, keys=["p", "a"]).dropna()
    P, A = df.p.to_numpy(), df.a.to_numpy(dtype=float)
    n = len(df)
    rng = np.random.default_rng(seed)

    def sh(x):
        s = x.std(ddof=1)
        return x.mean() / s * np.sqrt(ppy) if s > 0 else 0.0

    actual = sh(P * A)
    lo, hi = min_shift, max(n - min_shift, min_shift + 1)
    null = np.array([sh(np.roll(P, k) * A) for k in rng.integers(lo, hi, size=n_draws)])
    return {"actual_sharpe": float(actual), "null_median": float(np.median(null)),
            "null_95pct": float(np.quantile(null, 0.95)),
            "p_value": float((np.sum(null >= actual) + 1) / (n_draws + 1)), "n_draws": n_draws,
            "min_shift": min_shift}
