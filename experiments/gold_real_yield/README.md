# Gold timed by the 10-year TIPS real yield

## Verdict: binned

Hold GLD only when the 10-year TIPS real yield (FRED DFII10) has fallen over the trailing N weeks, and hold T-bills otherwise. Out of sample (2015-01 to 2026-11), the in-sample pick (N = 8 weeks) earned **7.0% CAGR, Sharpe 0.48, max drawdown −21.1%** while in gold 46% of the time. GLD buy-and-hold earned **9.4%, Sharpe 0.50, max drawdown −34.9%**.

- The Sharpe difference was −0.02 (bootstrap p = 0.57).
- **Timing.** GLD earned 21.6 bp a week in excess of T-bills in weeks the rule held it, against 10.3 bp when it did not. That difference has a Newey-West t of only 0.67 (p = 0.25). The repo's timing test gives p = 0.24.
- **Constant exposure did as well.** GLD held at a constant 0.46× matched the timing rule: Sharpe 0.49, max drawdown −16%. So the smaller drawdown comes from holding less gold, not from timing.
- **Gold and real yields still move together.** In the same week, a 10 bp rise in the real yield goes with a 0.8% fall in GLD out of sample (correlation −0.39). But the trailing change does not predict next week's gold return.

Run: `python experiments/gold_real_yield/backtest.py` (about 1 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart adjusted closes for GLD (`experiments/ideas_lib/yahoo_chart.py`), plus FRED DFII10 and DTB3. All are cached under `experiments/ideas_lib/data/` (gitignored). Helpers are in `experiments/ideas_lib/exposure.py` and are tested by `tests/test_ideas_2026_12_15.py`.

## Method

- **Signal.**
  - Decisions are made at the close of the last trading day of each week (D).
  - DFII10 for day t comes out in the Fed's H.15 after the close of t+1. So at D only values dated D−1 or earlier are used, and the trade fills at the close of D+1, one extra day for safety.
  - The rule is in gold if DFII10 (known at D) minus DFII10 (known N weeks earlier) is below 0.
- **Grid, chosen in-sample only (2004-12 to 2014-12).** N was 4, 8, 13, 26 or 52 weeks. The pick was the best net excess Sharpe: **N = 8** (in-sample Sharpe 0.55; the other lookbacks scored 0.31 to 0.49).
- **Out of sample: 2015-01 to 2026-11.** Nothing from this period was used for any choice.
- **Costs and cash.** 2 bp per side on each switch, about 8 switches a year. Cash earns DTB3.
- **Benchmarks:** GLD buy-and-hold, and GLD at a constant weight equal to the rule's own average exposure, rebalanced monthly.
- **Significance tests:**
  - Newey-West t of the weekly in-gold minus out-of-gold excess return.
  - Paired bootstrap of the Sharpe difference.
  - The repo's `timing_test`: circular shift of the daily position, 2000 draws, gross.

## Results (net; Sharpe is in excess of T-bills)

| Period | Timed CAGR / Sharpe / MaxDD | GLD B&H | GLD at same exposure | In − out weekly excess (NW t) | Sharpe − B&H (boot p) | Timing test p |
|---|---|---|---|---|---|---|
| IS 2004-12 to 2014 | 8.6% / 0.55 / −30.7% (55% in) | 9.6% / 0.48 / −40.5% | 6.3% / 0.47 / −23.8% | +18 bp (0.83) | +0.07 (0.39) | 0.14 |
| **OOS 2015 to 2026-11** | **7.0% / 0.48 / −21.1% (46% in)** | **9.4% / 0.50 / −34.9%** | **5.8% / 0.49 / −16.3%** | **+11 bp (0.67)** | **−0.02 (0.57)** | **0.24** |

- **Contemporaneous link, same-week GLD return per +10 bp of real yield:**

  | Period | GLD move | Correlation |
  |---|---|---|
  | IS | −0.42% | −0.18 |
  | OOS 2015-2021 | −1.26% | −0.59 |
  | OOS 2022-2026 | −0.47% | −0.23 |

  From 2023 the real yield mostly stayed between 1.5% and 2.9%, yet GLD's price roughly doubled from 2022-01 to 2026-11, a move usually put down to central-bank buying. The level relationship broke down.
- **Subperiods, out of sample:**
  - 2015-2021: Sharpe 0.26 vs 0.43 for buy-and-hold.
  - 2022-2026: Sharpe 0.82 vs 0.59.

  The second is information only. It is driven by sitting out the 2022 rate shock.
- **Every lookback, out of sample (information only, not used for any choice).** Sharpe was 0.42 for N = 4, 0.48 for 8, 0.32 for 13, 0.60 for 26 and 0.22 for 52. The pattern is noisy and has no monotone shape.
- **Costs.** Sharpe is 0.50 at 0 bp, 0.48 at 2 bp and 0.42 at 10 bp. Costs do not explain the result.

## Caveats

- **Short history.** GLD starts in 2004-11 and DFII10 in 2003, so the in-sample period is only 10 years and sits mostly in one gold bull market.
- **Data.** FRED DFII10 is market data and is not revised. The H.15 publication lag is handled by using t−1 values and a next-close trade.
- **Costs.** GLD's 0.40% expense ratio is inside its price, for both the strategy and buy-and-hold. The 2 bp per side switch cost is realistic for GLD, whose spread is about 1 bp.
