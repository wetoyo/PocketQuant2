# Volatility-managed SPY (Moreira-Muir)

## Verdict: binned

Scale SPY exposure by target vol / trailing realized vol (capped at 1.5×, the rest in T-bills). It worked in-sample, but out of sample (2010-01 to 2026-11) the in-sample pick earned **10.2% CAGR, Sharpe 0.53, max drawdown −41.8%**. SPY buy-and-hold earned **13.8%, Sharpe 0.75, −33.7%**.

- The Moreira-Muir alpha out of sample was **−1.6%/yr** (Newey-West t = −0.82).
- The Sharpe difference versus buy-and-hold was **−0.22**, with bootstrap p = 0.99 for "vol management is better". Against SPY held at the same average weight (1.08×) the gap is the same.
- Random timing did better than the vol signal. Circular-shift placebo p = 0.995; shuffled-months placebo p = 0.95.
- The in-sample pick ranked **last of 12** grid points out of sample. No grid point beat buy-and-hold's 0.75 out of sample: the best was 0.75.

Run: `python experiments/vol_managed_spy/backtest.py` (about 2 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart adjusted closes for SPY (`experiments/ideas_lib/yahoo_chart.py`) and FRED DTB3. Both are cached under `experiments/ideas_lib/data/` (gitignored). Helpers are in `experiments/ideas_lib/exposure.py` and are tested by `tests/test_ideas_2026_12_15.py`.

## Method

- **Weight** = (15% / trailing annualized vol) ^ power, clipped to [0, 1.5]. The rest sits in T-bills (DTB3). Any weight above 1 borrows at T-bill + 50 bp/yr.
  - The 15% target is fixed ex ante, roughly the S&P 500's long-run vol before 1993. It was not tuned.
- **Execution.** Vol is measured through the close of day D, and the trade fills at the close of D+1. The weight drifts between trades. Costs are 2 bp per side on what actually trades.
- **Grid, chosen in-sample only (1994-01 to 2009-12).** 12 combinations:
  - vol window of 21, 63 or 126 days;
  - power 1 (inverse vol) or 2 (inverse variance, as in Moreira-Muir);
  - rebalancing monthly, or daily with a 0.10 no-trade band.

  The pick was the best in-sample net excess Sharpe: **126-day window, inverse variance, monthly**.
- **Out of sample: 2010-01 to 2026-11.** Nothing from this period was used for any choice.
- **Benchmarks:**
  - SPY buy-and-hold.
  - SPY at a constant weight equal to the strategy's own average weight over the same period, rebalanced monthly ("same average exposure").
- **Significance tests:**
  - Moreira-Muir alpha: monthly strategy excess returns regressed on SPY excess returns, with a Newey-West t.
  - Paired stationary bootstrap of the Sharpe difference.
  - Random-timing placebos, 2000 draws each, gross: the repo's `timing_test` (circular shift of the daily weight), and a shuffle of the monthly average weights across months.

## Results (net; Sharpe is in excess of T-bills)

| Period | Vol-managed CAGR / Sharpe / MaxDD | SPY B&H | SPY at same avg weight | MM alpha (NW t) | Sharpe − B&H (boot p) | Placebo p (shift / shuffle) |
|---|---|---|---|---|---|---|
| IS 1994-2009 | 9.2% / 0.44 / −27.3% (avg w 0.93) | 7.5% / 0.28 / −55.2% | 7.3% / 0.28 / −52.5% | +2.9%/yr (1.63) | +0.16 (0.11) | 0.16 / 0.02 |
| **OOS 2010-2026-11** | **10.2% / 0.53 / −41.8% (avg w 1.08)** | **13.8% / 0.75 / −33.7%** | **14.6% / 0.74 / −36.2%** | **−1.6%/yr (−0.82)** | **−0.22 (0.99)** | **0.995 / 0.95** |

- **Exposure out of sample.** The strategy was levered above 1× on 62% of days. Turnover was 1.3×/yr, so costs and borrowing are small: at 10 bp per side plus a 300 bp borrow spread the Sharpe is 0.49.
- **Subperiods, out of sample:**
  - 2010-2019: Sharpe 0.74 vs 0.89 for buy-and-hold.
  - 2020-2026: Sharpe 0.29 vs 0.62.
- **Why it failed: the 2020 crash.** February 2020 was calm, so the monthly rebalance carried about 1.3× into the March crash. The −41.8% drawdown ran from 2020-02-19 to 2020-03-23. The April rebalance then cut the weight to 0.16× for the V-shaped rebound. The same thing happened in late 2018 and in the 2025 sell-off. In Q4 2018 it was at 1.44× and lost 17.1%, against −13.0% for buy-and-hold. In the first half of 2025 it lost 2.2%, against +6.1%. The slow 2022 bear market is where it helped: −14.5% against −18.2%.
- **Every grid point, out of sample (information only, not used for any choice):**
  - The 21-day windows did best: Sharpe 0.71 to 0.75, with alpha t up to +0.9.
  - Every 63- and 126-day variant had a Sharpe of 0.53 to 0.70.
  - The IS-vs-OOS grid rank correlation was −0.52.
- **In-sample** the idea looked good. Drawdown was halved (−27% vs −55%) and the shuffled-months placebo gave p = 0.02. But even then the alpha t was only 1.6.

## Caveats

- **This study's evidence:**
  - It is one market (SPY) with 17 years out of sample, a period dominated by fast crashes and fast recoveries (2020, 2025). That is the regime where slow vol estimates fail.
  - The 1.5× cap and the 15% target were fixed, not tested.
  - The "same average exposure" benchmark uses the strategy's own average weight over the period, so it is an after-the-fact benchmark. It is shown for comparison, not as a tradable rule.
- **Published evidence:**
  - Moreira-Muir's results use 1926-2015 US data with monthly realized variance.
  - Cederburg, O'Doherty, Wang and Yan (2020) find that the gains mostly disappear when the scaling has to be implemented in real time, out of sample. This study agrees.
- **Data.** Yahoo adjusted closes reflect today's dividend adjustment. Borrowing at T-bill + 50 bp assumes broker-style margin financing.
