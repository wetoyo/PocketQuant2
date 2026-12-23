# Sector momentum rotation (nine Select Sector SPDRs)

## Verdict: binned

Out of sample (2013-01 to 2026-11), the in-sample pick (top 4 sectors by 3-month return, skipping the latest month) earned **10.3% CAGR, Sharpe 0.65** net of 10 bp per side. The equal-weight portfolio of all nine earned **13.1%, Sharpe 0.83**, and SPY earned **14.4%, Sharpe 0.90**.

- Sharpe versus equal weight was **−0.19**, with bootstrap p = 0.96 for "momentum is better".
- Alpha versus SPY was **−1.6%/yr** (Newey-West t = −0.87).
- Picking 4 sectors at random each month did better than the momentum pick (placebo p = 0.84).
- It has no gross edge over equal weight out of sample, so there is no break-even cost.
- In-sample it only tied equal weight (Sharpe 0.25 vs 0.25), so it never showed an edge to begin with.

Run: `python experiments/sector_momentum/backtest.py` (about 5 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart adjusted closes for the nine sector SPDRs and SPY (`experiments/ideas_lib/yahoo_chart.py`), plus FRED DTB3. Both are cached under `experiments/ideas_lib/data/` (gitignored). Helpers are in `experiments/ideas_lib/rotation.py` and are tested by `tests/test_ideas_lib_rotation_overnight.py`.

## Method

- **Universe:** XLB XLE XLF XLI XLK XLP XLU XLV XLY. All nine start trading on 1998-12-22. The data uses month-end adjusted closes (total return) and runs through 2026-11, complete months only.
- **Signal.** At month-end t, rank sectors by their total return from month-end t−1−L to t−1, skipping the latest month. Hold the top k at equal weight through month t+1. The signal is known a month ahead, so trading at the close of month-end t is not look-ahead.
- **Choice, in-sample only.** L was chosen from {3, 6, 12} and k from {2, 3, 4} by net excess Sharpe over holding months 2000-02 to 2012-12. That is the first window in which every grid point is live, so all nine combinations are compared on the same months. **L = 3, k = 4** won. **Out of sample: holding months 2013-01 to 2026-11.**
- **Costs.** 10 bp per side on turnover, measured against the weights as they drifted during the month. The equal-weight benchmark pays the same on its monthly rebalance. SPY buy-and-hold pays nothing.
- **Significance tests:**
  - Paired stationary bootstrap of the Sharpe difference versus equal weight.
  - Alpha versus SPY and versus equal weight, both with a Newey-West t.
  - The repo's `p_value_test`.
  - Random-sector placebo: k random sectors each month, 2000 draws, gross against gross.

## Results (net; Sharpe is in excess of T-bills, monthly)

| Period | Momentum CAGR / Sharpe / MaxDD | Equal weight 9 | SPY | Sharpe − EW (boot p) | Alpha vs SPY (NW t) | Placebo p |
|---|---|---|---|---|---|---|
| IS 2000-02 to 2012 | 4.9% / 0.25 / −42.6% | 4.8% / 0.25 / −49.2% | 2.0% / 0.07 / −50.8% | +0.01 (0.51) | +2.8% (1.38) | – |
| **OOS 2013 to 2026-11** | **10.3% / 0.65 / −18.9%** | **13.1% / 0.83 / −23.6%** | **14.4% / 0.90 / −23.9%** | **−0.19 (0.96)** | **−1.6% (−0.87)** | **0.84** |

- **Turnover.** About 7.6×/yr, against 0.3×/yr for equal weight. Out of sample the Sharpe is 0.70 gross, 0.65 at 10 bp, 0.56 at 25 bp and 0.43 at 50 bp.
- **The repo's `p_value_test` gives p = 0.003 out of sample,** but it only asks whether the mean return is above zero, and being long equities passes that.
- **Every grid point, out of sample (information only, not used for any choice):**
  - The Sharpe ranges from 0.54 to 0.88.
  - The 12-month lookbacks with k = 3 or 4 matched equal weight at 0.88 against 0.83.
  - The IS-vs-OOS grid rank correlation is −0.28, so in-sample ranks told you nothing.
- **Subperiods.** In 2013-2019 the Sharpe was 0.98, against 1.14 for equal weight. In 2020-2026 it was 0.43, against 0.65.

## Caveats

- Nine sectors is a narrow cross-section. Published industry momentum uses 20 to 50 industries and long/short portfolios.
- XLK was held 63% of OOS months, so the result partly reflects tech concentration rather than rotation skill.
- The in-sample window is short (13 years, starting in the 2000-02 bubble top).
- Yahoo adjusted closes reflect today's dividend adjustment. Distributions are assumed reinvested on the ex-date.
