# Turn-of-the-month seasonality on the NASDAQ Composite

Hold the NASDAQ Composite only over the last N trading days of each month plus the first M of the next month. Hold 3-month T-bills (FRED DTB3) the rest of the time.

Run: `python experiments/tom_nasdaq_seasonality/backtest.py` (about 10 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: FRED NASDAQCOM and DTB3, keyless. They are cached under `experiments/ideas_lib/data/fred/` (gitignored). Shared code is in `experiments/ideas_lib/` and is tested by `tests/test_ideas_lib.py`.

## Method

- **Window choice, in-sample only (1971-03 to 1999-12).** The grid was N and M from 0 to 5 (35 windows). The window with the best in-sample excess Sharpe after costs won: **last 2 + first 3 trading days**, about 24% of days in the market. Nothing from 2000 onward was used to choose it.
- **Out of sample: 2000-01 to 2026-11.**
- **Execution.** Buy at the close before the window's first day and sell at the close of its last day. Trading calendars are published ahead of time, so knowing which day is the second-to-last of the month is not look-ahead. Base cost is 10 bp per round trip, with a 0 to 40 bp sweep.
- **Dividends.** NASDAQCOM is a price index. I add an assumed 1%/yr dividend to both TOM and buy-and-hold. Price-only results are also in the output.
- **Significance tests:**
  - Newey-West t-stat of monthly (in-window minus out-of-window) mean excess return.
  - Random-window placebo: 5 contiguous days at a random spot in each month, 2000 draws, before costs.
  - The repo's `timing_test` (circular shift) and `p_value_test`.
  - Paired block bootstrap of the Sharpe difference versus buy-and-hold.

## Results (net of 10 bp round trips; Sharpe is in excess of T-bills)

| Period | TOM CAGR / Sharpe / MaxDD | Buy & hold CAGR / Sharpe / MaxDD | In-minus-out t (p) | Placebo p | Sharpe TOM − B&H (boot p) |
|---|---|---|---|---|---|
| IS 1971-1999 | 13.6% / 0.88 / −23.0% | 14.8% / 0.55 / −59.2% | 3.96 (<0.001; Bonferroni ×35 still <0.01) | – | +0.32 (0.105) |
| **OOS 2000-2026** | **5.2% / 0.31 / −27.7%** | **8.0% / 0.35 / −77.4%** | **1.68 (0.046)** | **0.026** | **−0.04 (0.62)** |
| OOS 2000-2012 | 4.1% / 0.20 | −1.3% / 0.03 | 1.45 | – | – |
| OOS 2013-2026 | 6.2% / 0.47 | 17.4% / 0.79 | 0.87 | – | – |

- **Out-of-sample p-values for the timing:**
  - Repo `timing_test`: p = 0.040.
  - Repo `p_value_test` on TOM excess returns: p = 0.041.
- **Average daily excess return, out of sample:** 8.4 bp inside the window vs 2.0 bp outside. In-sample it was 12.4 bp vs 0.3 bp.
- **Cost sensitivity, out of sample:** Sharpe is 0.41 at 0 bp, 0.31 at 10 bp, 0.21 at 20 bp and 0.02 at 40 bp.
- **Grid ranks.** The chosen window ranks 11th of 35 out of sample. The Spearman correlation between in-sample and out-of-sample grid ranks is only 0.23. Out of sample, windows starting 4 to 5 days before month end did better (Sharpe about 0.4), but that was not knowable in 1999.

## Verdict: weak

- **The turn-of-the-month effect is still there out of sample, but only at about the 5% level.** Excess returns are 4× higher inside the window than outside. The placebo and the timing test both give p ≈ 0.03 to 0.04 on a single pre-chosen window.
- **It is not a better investment than holding the index.** Out of sample, its Sharpe is the same as buy-and-hold (0.31 vs 0.35) and it earns about 3 points less CAGR.
- **What it does offer is a much smaller drawdown:** −28% vs −77%.
- **The effect is decaying.** In 2013-2026 the in-minus-out t-stat is 0.87, and buy-and-hold had twice its Sharpe.
- **Costs above about 25 bp per round trip erase it.**
- **The in-sample period overstates the effect.** NASDAQ Composite daily returns had lag-1 autocorrelation of 0.30 over 1971-1989, falling to −0.05 to −0.11 after 2000. That is the stale-pricing signature of a non-tradable index. The 1970s-80s index could not have been traded at its closes, and only the 2000+ numbers resemble something tradable (ONEQ since 2003, or futures).

## Caveats

- FRED NASDAQCOM is the Composite. QQQ and NQ futures track the Nasdaq-100, so the 2000+ numbers are a proxy.
- The 1%/yr dividend is an assumption. Price-only figures change CAGR by about 0.3 points and do not change the verdict.
- T-bill interest is from DTB3 on a discount basis (act/360), with no cash drag modeled.
