# Macro Growth-Trend Timing

Monthly SPY / T-bill switch. Leave equities only when **both** hold at month-end:

- the latest published unemployment rate (UNRATE for M-1) is above its 12-month average, and
- SPY's total-return close is below its 10-month average.

Otherwise hold 100% SPY. Trades execute at the next trading day's close with 0.1% fees + 0.1% slippage per side.
Both parameters are literature defaults, not tuned. About 0.6 switches a year.

Run: `.venv/Scripts/python experiments/macro_growth_trend/backtest.py` (writes CSVs to `results/`).
Macro data (FRED UNRATE and DTB3, Fama-French monthly factors) is read from the vendors repo storage (`vendors/data/fred`, `vendors/data/fama_french`) and only downloaded if missing. Set `VENDORS_REPO` if the vendors checkout is not a sibling folder.

## Results

| Period | Strategy CAGR / Sharpe / MaxDD | SPY buy & hold |
|---|---|---|
| SPY 1994-2026 | 11.6% / 0.79 / -33.7% | 10.6% / 0.63 / -55.2% |
| IS 1994-2009 | 11.7% / 0.87 / -25.0% | 7.3% / 0.45 / -55.2% |
| OOS 2010-2026 | 11.4% / 0.73 / -33.7% | 13.9% / 0.85 / -33.7% |
| Fama-French market 1950-2026 (monthly) | 12.0% / 0.94 / -29.9% | 11.7% / 0.82 / -50.3% |

- Random-timing null (circular shift of the signal): p = 0.000 for 1994-2026, p = 0.002 for 1950-2026, p = 1.00 for OOS 2010-2026.
- Sensitivity (UNRATE MA 6-18 × SMA 6-14 months): Sharpe 0.78-0.89 on SPY, 0.90-0.95 on 1950-2026. The surface is flat.
- The edge comes from avoiding long recession bear markets (1970s, 2001-02, 2008). In quick V-shaped crashes (2020, Apr 2025) it exits late and gives up return.

## Caveats

- UNRATE is the current vintage. Revisions are small (mostly seasonal factors), but this is not a true point-in-time test. ALFRED vintages need a FRED API key.
- The repo's `p_value_test` and `monte_carlo` shuffle the return series. Shuffling leaves mean and std unchanged, so the Sharpe is identical on every path, and neither test can judge a timing strategy. The circular-shift null replaces them here.
- It fails the repo's Sharpe > 1.0 gate. It is a drawdown-reduction overlay, not an alpha source in bull-market decades.
