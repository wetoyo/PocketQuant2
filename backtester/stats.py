"""
Statistical robustness utilities for backtest validation.

Implements the checks required by instructions/rules.md §5:
  - p_value_test          Block bootstrap: could a zero-edge strategy have done this well?
  - timing_test           Circular shift: does the signal's timing beat the same signal at random offsets?
  - monte_carlo           Block-bootstrap paths: Sharpe / drawdown / return distribution
  - sensitivity_analysis  Parameter sweep: does performance collapse on small changes?

p_value_test and monte_carlo accept a vectorbt Portfolio, a pd.Series, or a raw np.ndarray of
per-period returns as the `source` argument.
"""

import numpy as np
import pandas as pd
from itertools import product
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_returns(source) -> np.ndarray:
    """
    Normalise source to a 1-D float ndarray of per-period returns (NaNs dropped).
    Accepts: vectorbt Portfolio | pd.Series | pd.DataFrame (first column) | np.ndarray.
    """
    try:
        # vectorbt Portfolio
        rets = source.returns()
        if isinstance(rets, pd.DataFrame):
            rets = rets.iloc[:, 0]
        return rets.dropna().to_numpy(dtype=float)
    except AttributeError:
        pass

    if isinstance(source, pd.DataFrame):
        source = source.iloc[:, 0]
    if isinstance(source, pd.Series):
        return source.dropna().to_numpy(dtype=float)
    if isinstance(source, np.ndarray):
        arr = source.astype(float).ravel()
        return arr[~np.isnan(arr)]

    raise TypeError(f"Unsupported source type: {type(source)}")


def _sharpe(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (risk-free rate = 0)."""
    if len(returns) < 2:
        return 0.0
    std = np.std(returns, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(returns) / std * np.sqrt(periods_per_year))


def _max_drawdown(returns: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown (negative number, e.g. -0.25 = -25%)."""
    equity = np.concatenate(([1.0], np.cumprod(1.0 + returns)))  # start equity counts as a peak
    peak = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (equity - peak) / peak, 0.0)
    return float(dd.min())


def _total_return(returns: np.ndarray) -> float:
    """Compounded total return."""
    return float(np.prod(1.0 + returns) - 1.0)


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def _block_sample(returns: np.ndarray, rng, mean_block: float) -> np.ndarray:
    """One stationary-bootstrap path (Politis-Romano), same length as `returns`."""
    n = len(returns)
    new = rng.random(n) < 1.0 / mean_block
    new[0] = True
    pos = np.arange(n)
    block_start = np.maximum.accumulate(np.where(new, pos, 0))
    starts = rng.integers(n, size=n)
    return returns[(starts[block_start] + pos - block_start) % n]


def _mean_block(n: int, block_size: Optional[float]) -> float:
    size = n ** (1 / 3) if block_size is None else block_size
    if size < 1:
        raise ValueError("block_size must be at least 1")
    return float(size)


def _null_result(null: np.ndarray, actual: float) -> Dict[str, float]:
    # The actual path counts as one draw, so p is never exactly 0.
    beats = np.sum(null >= actual - 1e-12)
    return {
        "p_value": float((beats + 1) / (len(null) + 1)),
        "actual_metric": float(actual),
        "median_null": float(np.median(null)),
        "std_null": float(np.std(null)),
    }


def _metric_fn(metric: str, periods_per_year: int) -> Callable[[np.ndarray], float]:
    if metric == "sharpe":
        return lambda r: _sharpe(r, periods_per_year)
    if metric == "total_return":
        return _total_return
    raise ValueError(f"metric must be 'sharpe' or 'total_return', got '{metric}'")


# ---------------------------------------------------------------------------
# p_value_test
# ---------------------------------------------------------------------------

def p_value_test(
    source,
    n_permutations: int = 10_000,
    metric: str = "sharpe",
    periods_per_year: int = 252,
    random_state: Optional[int] = None,
    block_size: Optional[float] = None,
) -> Dict[str, float]:
    """
    Block-bootstrap test of the null "this strategy's mean return is zero".

    Removes the mean from the returns, resamples them in blocks (which keeps
    volatility clustering), and counts how often a zero-edge path matches the
    actual metric. Being long a rising market passes this: use `timing_test` to
    check the signal itself.

    Args:
        source:           vectorbt Portfolio, pd.Series, pd.DataFrame, or np.ndarray
                          of per-period returns.
        n_permutations:   Bootstrap paths to run (default 10 000).
        metric:           "sharpe" or "total_return".
        periods_per_year: For Sharpe annualisation: 252 (daily), 52 (weekly), 12 (monthly).
        random_state:     Integer seed for reproducibility.
        block_size:       Mean block length in bars (default n ** (1/3)).

    Returns:
        dict: p_value, actual_metric, median_null, std_null
    """
    compute = _metric_fn(metric, periods_per_year)
    rng = np.random.default_rng(random_state)
    returns = _extract_returns(source)
    if len(returns) < 2:
        raise ValueError("Need at least 2 returns")

    block = _mean_block(len(returns), block_size)
    centred = returns - returns.mean()
    null = np.array([compute(_block_sample(centred, rng, block)) for _ in range(n_permutations)])
    return _null_result(null, compute(returns))


# ---------------------------------------------------------------------------
# timing_test
# ---------------------------------------------------------------------------

def timing_test(
    positions: pd.Series,
    asset_returns: pd.Series,
    n_permutations: int = 2_000,
    metric: str = "sharpe",
    periods_per_year: int = 252,
    random_state: Optional[int] = None,
) -> Dict[str, float]:
    """
    Circular-shift test of the null "the signal's timing is worthless".

    Slides the whole position series to random offsets against the asset's
    returns. Time in market and trade lengths stay the same; only the timing
    changes. Gross of costs.

    Args:
        positions:     Position held DURING each bar (-1..1). Must already be lagged:
                       a signal from bar t's close belongs on bar t+1.
        asset_returns: The asset's return over the same bars.

    Returns:
        dict: p_value, actual_metric, median_null, std_null
    """
    compute = _metric_fn(metric, periods_per_year)
    rng = np.random.default_rng(random_state)
    both = pd.concat([positions.astype(float), asset_returns], axis=1, join="inner").dropna()
    n = len(both)
    if n < 3:
        raise ValueError("Need at least 3 overlapping bars")
    pos, rets = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy(dtype=float)
    shifts = rng.integers(1, n, size=n_permutations)
    null = np.array([compute(np.roll(pos, k) * rets) for k in shifts])
    return _null_result(null, compute(pos * rets))


# ---------------------------------------------------------------------------
# monte_carlo
# ---------------------------------------------------------------------------

def monte_carlo(
    source,
    n_simulations: int = 1_000,
    periods_per_year: int = 252,
    random_state: Optional[int] = None,
    block_size: Optional[float] = None,
) -> pd.DataFrame:
    """
    Block-bootstrap the returns into alternative histories.

    Shows how much Sharpe, drawdown and total return could have varied. This is
    a range of outcomes centred on the actual result, not a significance test.

    Args:
        source:           vectorbt Portfolio, pd.Series, pd.DataFrame, or np.ndarray.
        n_simulations:    Number of paths (default 1 000).
        periods_per_year: For Sharpe annualisation.
        random_state:     Seed for reproducibility.
        block_size:       Mean block length in bars (default n ** (1/3)).

    Returns:
        pd.DataFrame with columns simulation_id (-1 = actual path), sharpe,
        max_drawdown (negative float), total_return.
    """
    rng = np.random.default_rng(random_state)
    returns = _extract_returns(source)
    if len(returns) < 2:
        raise ValueError("Need at least 2 returns")
    block = _mean_block(len(returns), block_size)

    def row(sim_id, r):
        return {
            "simulation_id": sim_id,
            "sharpe": _sharpe(r, periods_per_year),
            "max_drawdown": _max_drawdown(r),
            "total_return": _total_return(r),
        }

    rows = [row(i, _block_sample(returns, rng, block)) for i in range(n_simulations)]
    actual = row(-1, returns)
    df = pd.DataFrame(rows + [actual])
    sims = df[df["simulation_id"] != -1]

    lo, hi = sims["sharpe"].quantile([0.05, 0.95])
    print(
        f"[monte_carlo] Sharpe {actual['sharpe']:.3f} (90% range {lo:.3f} to {hi:.3f}); "
        f"negative in {(sims['sharpe'] < 0).mean():.1%} of {n_simulations} paths.\n"
        f"[monte_carlo] MaxDD  {actual['max_drawdown']:.2%} "
        f"(worst 5% of paths: {sims['max_drawdown'].quantile(0.05):.2%} or deeper)."
    )

    return df


# ---------------------------------------------------------------------------
# sensitivity_analysis
# ---------------------------------------------------------------------------

def sensitivity_analysis(
    run_fn: Callable[[Dict[str, Any]], Dict[str, float]],
    param_grid: Dict[str, List[Any]],
) -> pd.DataFrame:
    """
    Parameter sensitivity sweep.

    Runs `run_fn` once per combination of values in `param_grid` and collects
    the returned performance metrics.  Use this to verify that the strategy
    doesn't collapse when a parameter moves by one tick (rules.md §5).

    Args:
        run_fn:     Callable(params: dict) -> dict.
                    Must return a dict with at least:
                        "sharpe"       (float)
                        "total_return" (float)
                        "max_drawdown" (float)
                    Any extra keys are preserved in the output DataFrame.
        param_grid: Dict mapping parameter name → list of values to sweep.
                    Example: {"fast_window": [8, 10, 12], "slow_window": [28, 30, 32]}

    Returns:
        pd.DataFrame where each row is one parameter combination and the metrics
        returned by run_fn. Failed runs have an "error" column with the exception
        message instead of metric columns.

    Example::

        from backtester.backtester import Backtester
        from backtester.stats import sensitivity_analysis
        import pandas as pd

        def run(params):
            bt = Backtester(
                tickers=["AAPL"],
                start_date="2023-01-01",
                end_date="2023-12-31",
                scraper_type="yfinance",
                features_options={
                    "ma_windows": [params["fast"], params["slow"]]
                }
            )
            bt.run_pipeline(save_folder_raw=None, save_folder_features=None)
            features = bt.get_ticker_features("AAPL")
            fast = features[f"MA_{params['fast']}"]
            slow = features[f"MA_{params['slow']}"]
            entries = pd.DataFrame({"AAPL": (fast > slow) & (fast.shift(1) <= slow.shift(1))})
            exits   = pd.DataFrame({"AAPL": (fast < slow) & (fast.shift(1) >= slow.shift(1))})
            pf = bt.run_backtest(entries, exits, freq="D")
            rets = pf.returns().iloc[:, 0].dropna().to_numpy()
            return {
                "sharpe":       _sharpe(rets),
                "total_return": _total_return(rets),
                "max_drawdown": _max_drawdown(rets),
            }

        results = sensitivity_analysis(run, {"fast": [8, 10, 12], "slow": [28, 30, 32]})
        print(results.sort_values("sharpe", ascending=False))
    """
    keys = list(param_grid.keys())
    combos = list(product(*[param_grid[k] for k in keys]))

    rows = []
    total = len(combos)
    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        try:
            metrics = run_fn(params)
            rows.append({**params, **metrics})
        except Exception as exc:
            rows.append({**params, "error": str(exc)})
        print(f"[sensitivity_analysis] {idx + 1}/{total} — params: {params}")

    return pd.DataFrame(rows)
