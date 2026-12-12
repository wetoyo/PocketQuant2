# Cross-asset time-series momentum: NASDAQ + 10y Treasury

Each month, go long an asset whose trailing L-month excess return is positive, and short it (or stay flat) otherwise. Each asset is sized to a 10% volatility target. The benchmark is a monthly-rebalanced 60/40 NASDAQ / 10y Treasury mix.

Run: `python experiments/cross_asset_tsmom/backtest.py` (about 25 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: FRED NASDAQCOM, DGS10 and DTB3, keyless. They are cached under `experiments/ideas_lib/data/fred/`. Code is in `experiments/ideas_lib/{bonds,tsmom}.py` and is tested by `tests/test_ideas_lib.py`.

## Method

- **Assets:**
  - NASDAQ Composite, with an assumed 1%/yr dividend added.
  - A synthetic constant-maturity 10y Treasury total return built from DGS10. Each day it reprices a par bond exactly, so duration and convexity are included, and adds the coupon accrual. A 0.10%/yr wrapper fee is subtracted. Sanity checks: 2008 +20.5%, 2022 −16.4%, 1994 −7.2%.
- **WTI is excluded.** FRED only has spot oil, and spot returns leave out the futures roll that dominated what an investor actually earned.
- **Signal.** At each month's last trading day D, take the sign of the trailing L-month excess return over T-bills. Size each asset at 10% divided by its 63-day realized volatility, capped at 2×. Orders fill at the close of D+1, so new weights first earn day D+2. I tested a long/short and a long/flat version.
- **Lookback choice, in-sample only (1972-03 to 1999-12).** L was chosen from {1, 3, 6, 9, 12} by the long/short net Sharpe. **L = 1** won, and the long/flat version uses the same L. **Out of sample: 2000-01 to 2026-11.**
- **Costs and financing.** Trading costs are 5 bp for NASDAQ and 2 bp for bonds per unit of weight change. Financing is at the T-bill rate, as with futures, plus 0.25%/yr on any net long exposure above 100%.
- **Significance tests:**
  - Newey-West t-stat of excess returns.
  - The repo's `p_value_test`.
  - Alpha versus 60/40 (Newey-West t).
  - Paired bootstrap of the Sharpe difference versus 60/40.
  - Out-of-sample circular-shift placebo of the monthly signs (1000 draws, volatility sizing kept).

## Results (net; Sharpe in excess of T-bills)

| Strategy | IS 1972-1999 Sharpe / CAGR / MaxDD | OOS 2000-2026 Sharpe / CAGR / MaxDD | OOS alpha vs 60/40 (t) | OOS Sharpe − 60/40 (boot p) | OOS shift-placebo p |
|---|---|---|---|---|---|
| TSMOM long/short, L=1 | 0.82 / 20.7% / −37.3% | **−0.12 / −1.2% / −56.2%** | −0.9% (−0.33) | −0.54 (0.97) | 0.77 |
| TSMOM long/flat, L=1 | 0.80 / 16.7% / −22.6% | **0.29 / 4.6% / −26.3%** | +1.5% (0.86) | −0.13 (0.75) | 0.78 |
| 60/40 NASDAQ/UST10 (benchmark) | 0.53 / 12.4% / −41.1% | 0.42 / 7.3% / −49.7% | – | – | – |
| Buy & hold NASDAQ | 0.52 / 14.6% / −59.2% | 0.35 / 8.0% / −77.4% | – | – | – |
| Buy & hold 10y UST | 0.20 / 8.5% / −20.2% | 0.25 / 3.7% / −27.3% | – | – | – |

- **In-sample** the long/short version had alpha of 13.9%/yr against 60/40 (t = 3.7). **Out of sample** it disappeared: NW t = −0.67, repo p = 0.75.
- **The long/flat version, out of sample,** had NW t = 1.64 and repo `p_value_test` p = 0.048, but that test only asks whether the mean is above zero. Its timing did not beat randomly shifted signals (p = 0.78), and its Sharpe was below 60/40.
- **Other lookbacks, out of sample (information only, not used for any choice).** Long/short Sharpe ranged from 0.10 to 0.33 and long/flat from 0.41 to 0.57. The usual 12-month lookback from the literature gave 0.24 long/short and 0.49 long/flat, against 0.42 for 60/40. Even with hindsight, no lookback clearly beats 60/40.

## Verdict: binned

- **Choosing L = 1 in-sample picked up a data artifact, not trend.** NASDAQ Composite returns in the 1970s and 80s are strongly autocorrelated because of stale prices (daily lag-1 autocorrelation of 0.30 in 1971-1989). That makes one-month "momentum" look excellent in-sample, and it was not tradable.
- **Out of sample, the long/short version lost money, and the long/flat version trailed 60/40 on Sharpe and CAGR.** Its only real benefit was a smaller drawdown (−26% vs −50%).
- **With only two assets, time-series momentum is too thin to diversify.** Published trend-following results rely on 50 or more futures markets.
- **A fair retest would need a broader futures universe, which FRED does not have.** Pre-registering the 12-month lookback on new data would also be needed.

## Caveats

- The bond series is a model of a rolled 10y par bond, not a traded instrument. IEF or ZN futures differ slightly.
- NASDAQ dividends are assumed at 1%/yr.
- Weights are held constant between monthly rebalances, which is the same as rebalancing daily to target, so drift is ignored.
- Shorting and leverage are financed at T-bills plus 25 bp.
