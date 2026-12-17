# Low-volatility anomaly across the 9 original sector SPDRs

## Verdict: Binned

- **The rule chosen in sample was "hold XLP."** It holds the single lowest-volatility sector over a 252-day lookback, and out of sample that was Consumer Staples (XLP) in 93% of months. This was the best rule in sample (Sharpe 0.35 against 0.08 for SPY over 2000-2012, a lost decade for the index).
- **Out of sample, 2013-2026, it lost to both benchmarks.** Its Sharpe was 0.57, against 0.74 for equal-weight sectors and 0.77 for SPY. Its CAGR was 9.4%, against 13.2% and 14.4%. The bootstrap p that it beats SPY on Sharpe is 0.83.
- **Adjusted for beta, it does not add anything.** Against SPY its beta is 0.56, and its alpha is +0.9%/yr with a Newey-West t of 0.32 (p = 0.37). A passive 0.56 × SPY + 0.44 × T-bills mix has a higher Sharpe (0.77) and a smaller drawdown (−20% against −25%).
- **It is no better than picking a sector at random.** Across 1,000 draws of a random sector each month, its out-of-sample Sharpe sits at the median (p = 0.49), and its alpha has p = 0.36.
- **Holding more sectors did better out of sample, but only in hindsight.** The 252-day, k = 4 cell had a Sharpe of 0.87 against SPY's 0.77. Even that cell has an alpha t of only 1.44 (p = 0.07) and a Sharpe-difference p of 0.26, so it would not have rescued the idea either.

Run: `python experiments/low_vol_sectors/backtest.py` (about 2 minutes, mostly the placebo). It prints `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart API (keyless) daily `adjclose` (total return) for XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY and SPY, cached in `data/` (gitignored), plus FRED DTB3. Data runs from 1998-12-23 to 2026-11-30 (complete months only).

## Method

- **Signal.** At each month's last close, compute the realised volatility of daily total returns over the previous L days. Hold the k lowest-volatility sectors at equal weight from the next day, and let the weights drift through the month.
- **Parameters, chosen on 2000-2012 only** (the in-sample period is 1999-2012, but 2000 is the first month with a 252-day history).
  - Grid: L ∈ {21, 63, 126, 252} days and k ∈ {1, 2, 3, 4}, 16 cells, ranked by in-sample net Sharpe over T-bills.
  - The choice was **L = 252, k = 1**.
- **Out of sample: 2013-01 to 2026-11.**
- **Benchmarks.** Equal-weight 9 sectors, rebalanced monthly with the same cost model, and SPY.
- **Costs.** 2 bp per side on turnover (the sum of |target − drifted weight| at each rebalance). Turnover was 0.3 per year in sample and 1.0 out of sample, so costs do not drive the result.
- **Tests.**
  - A paired stationary block bootstrap of the Sharpe difference against SPY and against EW.
  - CAPM alpha against SPY, using daily excess returns with a Newey-West t (10 lags). This is the beta-adjusted comparison.
  - A placebo that picks k random sectors on the same rebalance dates, 1,000 draws.
  - A variant that ranks by trailing beta instead of volatility.

## Results (net of costs; Sharpe over T-bills)

| Period | Low-vol (L=252, k=1) CAGR / Sharpe / MaxDD | EW sectors | SPY | Alpha vs SPY (beta), NW t (p) | Sharpe diff vs SPY (boot p) |
|---|---|---|---|---|---|
| IS 2000-2012 | 6.5% / 0.35 / −32% | 4.4% / 0.21 / −54% | 1.6% / 0.08 / −55% | +4.5%/yr (0.50), 1.77 (0.04) | +0.26 (0.07) |
| **OOS 2013-2026** | **9.4% / 0.57 / −25%** | 13.2% / 0.74 / −37% | **14.4% / 0.77 / −34%** | **+0.9%/yr (0.56), 0.32 (0.37)** | **−0.20 (0.83)** |
| OOS 2013-2019 | Sharpe 0.87 | – | Sharpe 1.07 | +1.3% (0.65), t 0.41 | – |
| OOS 2020-2026 | Sharpe 0.37 | – | Sharpe 0.62 | −0.3% (0.52), t −0.07 | – |

- **Other comparisons.**
  - Out of sample, the Sharpe difference against EW is −0.17 (p = 0.82). EW sectors' own alpha against SPY is +0.05% (t 0.04).
  - Ranking by lowest beta instead of volatility (k = 1, 252 days) gives an out-of-sample Sharpe of 0.49, with alpha +1.45% (t 0.37) and beta 0.52.
- **Placebo, random sector each month (out of sample).** The median Sharpe is 0.57 and the 95th percentile 0.84. The median alpha is −0.33% and the 95th percentile +5.25%.
- **The full grid, out of sample, for information only:**
  - Sharpe ranges from 0.27 (L = 21, k = 1) to 0.87 (L = 252, k = 4).
  - The in-sample/out-of-sample rank correlation is 0.45.
  - Larger k and longer L did better. The in-sample choice of k = 1 was the most concentrated cell in the grid.

## Caveats

- **Nine sectors is a very small cross-section.** With k = 1 this is a bet on one or two sectors, not a low-volatility factor. The published anomaly is documented mainly across large cross-sections of individual stocks.
- **The in-sample period flattered low volatility.** 2000-2012 contained two equity bear markets, during which staples and utilities held up. That is the low-beta payoff, not alpha: even in sample, the strategy's alpha t was only 1.77.
- **The 2013-2026 bull market is a hard test for any beta-0.5 portfolio.** The fair comparison is the CAPM alpha and the beta-matched SPY/T-bill mix, and both say there is no edge.
- **Survivorship is not an issue here.** All nine ETFs trade throughout the sample. XLRE and XLC were left out because they were added later. Yahoo's `adjclose` is the current vintage of dividend adjustments.
