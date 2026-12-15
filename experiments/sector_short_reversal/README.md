# Weekly short-term reversal across the nine sector SPDRs

## Verdict: binned

Each week, go long last week's worst sectors and short last week's best (dollar neutral). Out of sample (2013 to 2026-11), the in-sample pick (5-day formation, k = 3) **lost 7.6 bp a week net, Sharpe −0.29**, CAGR −3.0% including T-bill interest on the collateral, and max drawdown −46%.

- The Newey-West t was −1.14, so one-sided p = 0.87.
- The long-only version (hold the 3 worst) earned **9.7% CAGR, Sharpe 0.49**. The equal-weight portfolio of all nine earned **13.0%, Sharpe 0.74**, and SPY earned **14.2%, Sharpe 0.79**.
- Long-only minus equal weight had a Sharpe difference of −0.25 (bootstrap p = 0.99).
- Random sector picks did as well or better (placebo p = 0.61 long-short, 0.90 long-only).
- **Even in-sample the effect was not significant** (t = 0.83), and the monthly sector momentum study at the opposite horizon was binned too. Nine sector ETFs show no usable short- or medium-term cross-sectional predictability.

Run: `python experiments/sector_short_reversal/backtest.py` (about 20 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart adjusted closes for XLB XLE XLF XLI XLK XLP XLU XLV XLY and SPY (`experiments/ideas_lib/yahoo_chart.py`), plus FRED DTB3. Both are cached under `experiments/ideas_lib/data/` (gitignored). Helpers are in `experiments/ideas_lib/xsection.py` and are tested by `tests/test_ideas_2026_12_15.py`.

## Method

- **Timing.**
  - The decision is made at the close of the last trading day of each week (D).
  - The score is each sector's total return over the last L trading days, through D's close.
  - Trades fill at the close of the next trading day (D+1) and are held until the following week's D+1 close.
  - A same-close (lag 0) version is shown gross, for information only.
- **Portfolios:**
  - Long-short: +1/k in the k worst sectors and −1/k in the k best. The collateral earns T-bills, and shorts pay 25 bp/yr.
  - Long-only: the k worst sectors at equal weight, compared with equal weight of all nine, rebalanced weekly.
- **Grid, chosen in-sample only (decisions 1999-02 to 2012-12).** L was 5 or 10 days and k was 1, 2 or 3, six combinations. The pick was the best net excess Sharpe of the long-short book: **L = 5, k = 3**.
- **Out of sample: decisions 2013-01 to 2026-11.** Nothing from this period was used for any choice.
- **Costs.** 2 bp per side on what actually trades, with weights drifting between rebalances. Turnover is about 135×/yr for the long-short book. The cost sweep runs from 0 to 10 bp.
- **Significance tests:**
  - Newey-West t of the weekly net long-short return, and of long-only minus equal weight.
  - Paired bootstrap of the Sharpe difference.
  - Random-sector placebo: k random longs (and k random shorts) each week, 2000 draws, gross.
  - The repo's `p_value_test`.

## Results (net of 2 bp/side; weekly; Sharpe is in excess of T-bills)

| Period | Long-short CAGR / Sharpe / MaxDD | Long worst-3 | Equal weight 9 | SPY | L/S NW t (p) | Long-only − EW Sharpe (boot p) | Placebo p (L/S) |
|---|---|---|---|---|---|---|---|
| IS 1999-2012 | 4.9% / 0.23 / −33.4% | 7.2% / 0.32 / −44.6% | 5.6% / 0.26 / −52.5% | 3.0% / 0.13 / −54.8% | 0.83 (0.20) | +0.06 (0.32) | 0.06 |
| **OOS 2013-2026-11** | **−3.0% / −0.29 / −46.3%** | **9.7% / 0.49 / −47.1%** | **13.0% / 0.74 / −36.7%** | **14.2% / 0.79 / −33.4%** | **−1.14 (0.87)** | **−0.25 (0.99)** | **0.61** |

- **Costs.** Before costs the out-of-sample long-short Sharpe is −0.09. It falls to −0.29 at 2 bp, −0.58 at 5 bp and −1.07 at 10 bp. With weekly trading at about 135×/yr, each bp per side costs about 1.35%/yr.
- **Same-close execution** (trading at D's own close, gross, which is only feasible with a market-on-close order placed just before the close): out-of-sample Sharpe +0.04. Waiting a day loses almost nothing because there is nothing to lose.
- **Subperiods, out of sample.** Sharpe was −0.20 in 2013-2019 and −0.35 in 2020-2026. Both are negative.
- **Every grid point, out of sample (information only, not used for any choice).** Sharpe ranges from −0.29 to +0.01. The 10-day formations are about flat and the 5-day ones are negative.
- **Interesting but not usable:** in-sample, last week's 3 best sectors returned only 0.4%/yr, against 7.2% for the 3 worst. That spread did not survive out of sample: the best 3 returned 11.3% and the worst 3 returned 9.7%.

## Caveats

- **Narrow universe.** Nine sectors is a very narrow cross-section. Published short-term reversal is a single-stock effect and is concentrated in small, illiquid names. Industry-level returns tend to show short-term momentum (Moskowitz-Grinblatt), not reversal. That is consistent with the negative result here.
- **Costs.** Sector SPDR spreads are about 1 to 3 bp. The 2 bp per side base is realistic for small size only.
- **Data.** Yahoo adjusted closes assume distributions are reinvested on the ex-date. The short fee assumes general-collateral borrow.
