# Credit-spread gate on the NASDAQ Composite

Hold the NASDAQ Composite only while the Moody's Baa corporate yield minus the 10-year Treasury yield (FRED BAA10Y) is below its own N-day moving average, i.e. while credit spreads are tightening or stable. Hold 3-month T-bills (FRED DTB3) otherwise. The idea is that big equity drawdowns come with widening credit spreads, so stepping aside when spreads widen should cut the drawdowns without giving up much return.

Run: `python experiments/credit_spread_gate/backtest.py` (about 1 s). It prints the output saved in `run_output.txt` and writes `results.json`.
Data: FRED NASDAQCOM, BAA10Y (daily from 1986-01-02) and DTB3, keyless. They are cached under `experiments/ideas_lib/data/fred/` (gitignored). Shared code is in `experiments/ideas_lib/` (`gates.py`, `perf.py`, `seasonality.py`) and is tested by `tests/test_ideas_2026_12_13.py`.

## Method

- **Rules (fixed before running anything):** `MA63`, `MA126`, `MA252` = in the market while spread_t < mean of its last N daily observations; `CHG21` = in while the spread's 1-month change (spread_t − spread_{t−21}) ≤ 0.
- **Rule choice, in-sample only (1987-02 to 2005-12).** The rule with the best in-sample excess Sharpe after costs won: **MA252** (0.39, vs 0.14 to 0.22 for the others). The in-sample start is the first full month with a 252-day average.
- **Out of sample: 2006-01 to 2026-12-10.**
- **Execution.** The spread at close t (bond-market calendar, carried forward over days when stocks trade and bonds don't, such as Columbus Day) sets the position for day t+1, close t to close t+1. Cost is 10 bp per round trip, half on entry and half on exit.
- **Dividends.** As in the TOM study, an assumed 1%/yr is added to the index for both the gate and buy-and-hold. Price-only figures are in the output.
- **Significance tests (OOS):**
  - Newey-West t of daily (gate − buy-and-hold) returns.
  - Newey-West t of NASDAQ excess return on in-days minus out-days (OLS on a dummy with HAC errors).
  - Circular-shift placebo: the whole position series is rolled by a random offset of at least one year against the returns (2000 draws, before costs). This keeps time in market and spell lengths and only scrambles the timing. The repo's `timing_test` is the same idea with any offset.
  - Paired block bootstrap of the Sharpe difference.

## Results (net of 10 bp round trips; Sharpe is in excess of T-bills)

| Period | Gate MA252 CAGR / Sharpe / MaxDD | Buy & hold CAGR / Sharpe / MaxDD | Switches | Gate − B&H daily, NW t (p) | In − out days, NW t (p) | Shift placebo p | Sharpe diff (boot p) |
|---|---|---|---|---|---|---|---|
| IS 1987-2005 | 9.2% / 0.39 / −31.9% | 10.6% / 0.35 / −77.4% | 175 (9.2/yr) | −0.74 (0.77) | 0.40 (0.35) | 0.125 | +0.03 (0.47) |
| **OOS 2006-2026** | **7.5% / 0.50 / −29.7%** | **13.1% / 0.59 / −55.0%** | 87 (4.2/yr) | **−1.99 (0.98)** | **−0.40 (0.66)** | **0.37** | **−0.08 (0.70)** |

- In the market 57% of out-of-sample days. NASDAQ excess return averaged +4.5 bp/day when the gate was on and +6.0 bp/day when it was off: the gate stood aside on days that were, if anything, slightly better.
- The repo's `timing_test`: p = 0.16 in sample, 0.36 out of sample.
- Out of sample, every rule landed at Sharpe 0.41 to 0.51, all below buy-and-hold (0.59). MA252 had the smallest drawdown (−30%).
- **Sub-periods (OOS):** 2006-2012 gate Sharpe 0.12 vs 0.28 for buy-and-hold; 2013-2019 1.23 vs 1.10; 2020-2026 0.31 vs 0.60. The gate was fully out in 2008 (NASDAQ −41%), which is where the drawdown saving comes from. But it was only 61% invested in 2009 (+44%), 28% in 2019 (+35%), 38% in 2020 (+44%) and 17% in 2025 (+20%).
- **Costs barely matter** (4 switches a year): the Sharpe is 0.52 at 0 bp and 0.45 at 40 bp per round trip.
- An extra day of lag, in case BAA10Y (H.15) is published the next day, gave a slightly *better* OOS Sharpe (0.57). That is noise, not something to tune on.

## Verdict: binned (as a return enhancer)

- **No timing skill, in or out of sample.** The in-minus-out t-stat is 0.40 in sample and −0.40 out of sample. The circular-shift placebo puts the real timing at about the 88th (IS) and 63rd (OOS) percentile of random timings (p = 0.125 and 0.37).
- **What it does is cut exposure by about 45% and roughly halve the max drawdown** (−30% vs −55% OOS). Any 55%-invested rule would do much of that. Its Sharpe is a bit *below* buy-and-hold's, and it lost 5.6 points of CAGR a year.
- If the goal is less risk, a static mix of about 55% NASDAQ and 45% T-bills, rebalanced daily, has buy-and-hold's excess Sharpe (0.59, above the gate's 0.50) at about 55% of its volatility, with no model. Its drawdown is not computed here.

## Caveats

- FRED BAA10Y is Moody's seasoned Baa index minus the constant-maturity 10-year yield. Its current vintage is used; it is not point-in-time, but these series are rarely revised.
- NASDAQ Composite is not directly tradable before ONEQ (2003); QQQ and NQ futures track the Nasdaq-100. The in-sample 1987-1999 index also has stale-price autocorrelation (see the TOM README).
- The 1%/yr dividend is an assumption. Price-only figures change CAGR by about 0.6 points and do not change the verdict.
