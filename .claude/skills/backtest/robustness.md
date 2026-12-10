# Robustness: Statistical Significance Tests

A strategy that passes performance thresholds but fails these tests is likely overfit or lucky. These utilities live in `backtester/stats.py` and are exported from `backtester/__init__.py`.

```python
from backtester import p_value_test, timing_test, monte_carlo, sensitivity_analysis
```

---

## A. P-Value Test (rules.md §5)

Tests whether the mean return is really above zero, by block-bootstrapping the returns with their mean removed. Any long-stocks strategy can pass, so also run `timing_test`.

```python
result = p_value_test(
    portfolio,              # vectorbt Portfolio, pd.Series, or np.ndarray of returns
    n_permutations=10_000,
    metric="sharpe",        # "sharpe" | "total_return"
    periods_per_year=252,   # 252 daily, 52 weekly, 12 monthly
    random_state=42,
)

print(f"P-value:       {result['p_value']:.4f}")
print(f"Actual Sharpe: {result['actual_metric']:.3f}")
print(f"Null median:   {result['median_null']:.3f}  ±  {result['std_null']:.3f}")
```

| Result | Meaning |
|:---|:---|
| `p_value < 0.05` | Significant at 95% confidence ✅ |
| `p_value < 0.01` | Significant at 99% confidence ✅✅ |
| `p_value > 0.10` | Cannot reject null — strategy may be a fluke ❌ |

---

## B. Timing Test

Slides the positions to random offsets against the asset's returns. A low p-value means the signal's timing adds something over being in the market just as often.

```python
result = timing_test(
    positions,        # position held during each bar, already lagged one bar behind the signal
    asset_returns,    # the asset's returns over the same bars
    random_state=42,
)
```

Same p-value thresholds as above.

---

## C. Monte Carlo Simulation (rules.md §5)

Block-bootstraps the returns to show how much the results could have varied. Prints a summary. It centres on the actual result, so it is not a significance test.

```python
mc_df = monte_carlo(portfolio, n_simulations=1_000, periods_per_year=252, random_state=42)
sims = mc_df[mc_df["simulation_id"] != -1]
print(sims[["sharpe", "max_drawdown"]].quantile([0.05, 0.5, 0.95]))
```

| Result | Meaning |
|:---|:---|
| 5th-percentile Sharpe > 0 | Holds up across resampled histories ✅ |
| Many paths with negative Sharpe | Result depends on a few lucky stretches ❌ |

---

## D. Sensitivity Analysis (rules.md §5)

Runs the strategy over a grid of parameter combinations. A robust strategy keeps Sharpe above threshold for all neighbours of the chosen parameters — a single-spike surface is overfit.

```python
def run_with_params(params):
    bt2 = Backtester(
        tickers=["AAPL"],
        start_date="2022-01-01",
        end_date="2023-12-31",
        scraper_type="yfinance",
        features_options={"ma_windows": [params["fast"], params["slow"]]}
    )
    bt2.run_pipeline(save_folder_raw=None, save_folder_features=None)
    features2 = bt2.get_ticker_features("AAPL")

    fast = features2[f"MA_{params['fast']}"]
    slow = features2[f"MA_{params['slow']}"]
    e = pd.DataFrame({"AAPL": (fast > slow) & (fast.shift(1) <= slow.shift(1))})
    x = pd.DataFrame({"AAPL": (fast < slow) & (fast.shift(1) >= slow.shift(1))})

    pf = bt2.run_backtest(e, x, freq="D", fees=0.001, slippage=0.001)
    rets = pf.returns().iloc[:, 0].dropna().to_numpy()

    from backtester.stats import _sharpe, _total_return, _max_drawdown
    return {
        "sharpe":       _sharpe(rets),
        "total_return": _total_return(rets),
        "max_drawdown": _max_drawdown(rets),
    }

results = sensitivity_analysis(
    run_with_params,
    param_grid={"fast": [8, 9, 10, 11, 12], "slow": [28, 29, 30, 31, 32]},
)
print(results.sort_values("sharpe", ascending=False).to_string())
```

| Result | Meaning |
|:---|:---|
| Sharpe stays above 1.0 across the grid | Robust ✅ |
| Sharpe collapses at any neighbour of optimal params | Overfit ❌ |
