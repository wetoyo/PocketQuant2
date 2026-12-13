# BTC variance risk premium from Deribit DVOL

**Question:** BTC options usually price more volatility than BTC then delivers. Does selling 30-day
volatility at DVOL (Deribit's 30-day implied vol index) pay after costs, and does selling only when
implied is above trailing realized vol help?

**Answer: the premium was large in 2021-2024 and has nearly gone.** Selling every day earned +10.2 vol
points per trade in sample (Newey-West t 5.3), but only +1.9 out of sample (t 0.9, p = 0.18), and −1.0
for trades opened in 2026. The variance-swap version (short convexity) is slightly negative out of
sample (−0.4 pts) with a −78-point worst trade. The gate made things worse out of sample (−1.4 pts,
NW t of the gate's value −2.3). Shelved: no out-of-sample edge, and the trend is down.

Run: `python experiments/btc_dvol_vrp/backtest.py` (numpy/pandas only; Deribit public API, cached to
`data/`). Output: `run_output.txt`, `results.json`. DVOL is also now the `volatility_index` dataset of
the `deribit` vendor in wetoyo/vendors.

## Method

- Each UTC day t, open a 30-day short-vol trade at strike K = DVOL_t − 2 vol points. The 2 points stand for
  the bid/ask and delta-hedging cost of selling Deribit options; fixed before any result.
- Realized vol RV = √(365/30 · Σ r²) over days t+1..t+30 of BTC-PERPETUAL daily log returns (no mean removed).
- Two payoffs: vol swap K − RV (close to a delta-hedged ATM straddle) and variance swap (K² − RV²)/2K.
- Gate: open only if DVOL_t − trailing 30-day RV > g, g from {always, 0, 5, 10}, picked on trades opened
  2021-04..2024-06 by Sharpe; judged on trades opened 2024-07..2026-11.
- Trades overlap (one per day), so t-stats are Newey-West with 30 lags; Sharpe is the average over the
  30 non-overlapping monthly series.

## Results (vol points per trade, after the 2-point cost)

| Period | Rule | Payoff | Trades | Mean | NW t | p | Hit rate | Worst | Monthly Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| IS 2021-04..2024-06 | always | vol swap | 1166 | +10.15 | 5.29 | <0.001 | 73% | −30.0 | 2.12 |
| IS 2021-04..2024-06 | always | var swap | 1166 | +7.54 | 4.35 | <0.001 | 73% | −39.6 | 1.78 |
| IS 2021-04..2024-06 | VRP > 5 | vol swap | 812 | +10.05 | 4.82 | <0.001 | 73% | −30.0 | 2.13 |
| OOS 2024-07..2026-11 | always | vol swap | 863 | +1.86 | 0.93 | 0.18 | 64% | −47.8 | 0.46 |
| OOS 2024-07..2026-11 | always | var swap | 863 | −0.38 | −0.17 | 0.57 | 64% | −78.3 | −0.07 |
| OOS 2024-07..2026-11 | VRP > 5 | vol swap | 460 | −1.35 | −0.49 | 0.69 | 51% | −47.8 | −0.31 |
| OOS 2024-07..2026-11 | VRP > 5 | var swap | 460 | −4.16 | −1.31 | 0.90 | 51% | −78.3 | −0.80 |

Vol-swap P&L by year opened (always sell): 2021 +18.7, 2022 +10.8, 2023 +4.7, 2024 +6.5, 2025 +2.6,
2026 −1.0. The in-sample gate scan was flat (Sharpe 2.09 to 2.13 for every gate), so picking 5 was noise.

## Caveats

- DVOL is a model-free index from the whole option surface; selling an ATM straddle captures a little
  less (skew, discrete hedging). Real costs on BTC options can be above 2 points in stress.
- Funding on the perpetual and margin are ignored; a short-vol book on Deribit needs large collateral
  buffers for the −48 to −78 point tails seen here.
