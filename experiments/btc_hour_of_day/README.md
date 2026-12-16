# Hour-of-day seasonality in BTC (Deribit BTC-PERPETUAL)

## Verdict: Binned

- **The in-sample hourly pattern does not persist.** The Spearman correlation between the 24 in-sample hourly means and the 24 out-of-sample means is **−0.03**, with a permutation p of 0.57. Each calendar year's correlation with the in-sample pattern is about +0.6 in 2019-2021, which is high by construction because those years are in sample. In 2022 it is +0.10, and from 2023 on it is between −0.18 and +0.15.
- **The rule chosen in sample is to hold BTC only during 21:00-22:00 UTC.** Out of sample, that hour earns a gross Sharpe of 0.95, against 0.64 for buy-and-hold net of funding.
- **That is not significant against the other hours.** The OOS permutation over all 24 single hours gives p = 0.16 gross and p = 0.24 net.
- **Taker fees destroy it.** One round trip a day at 10 bp costs about 36% a year, against a gross edge of about 2.5 bp per held hour. Out of sample the **net Sharpe is −2.83** (−27.5%/yr). It breaks even only at about 1 bp per side.
- **Every k from 1 to 12 has a deeply negative net Sharpe, both in and out of sample.** The best contiguous block chosen in sample (13:00-23:00 UTC, one trade a day) earns a net Sharpe of −0.48 out of sample.

Run: `python experiments/btc_hour_of_day/backtest.py` (about 2 s once cached). It prints `run_output.txt` and writes `results/results.json`.
Data: Deribit public API, keyless:
- `get_tradingview_chart_data`: BTC-PERPETUAL hourly candles from 2018-08-14.
- `get_funding_rate_history`: hourly `interest_1h`, from 2019-04-30.

Both are cached as CSVs under `data/`, which is gitignored. Delete `data/` to refresh.

## Method

- **Sample.** 2019-05-01 01:00 to 2026-12-16 00:00 UTC, 66,864 hours. It starts at the first day with published funding. Only 0.02% of hours have no trade, and those get a zero return.
- **Return convention.** Hour h's return is close(h) / close(h−1) − 1. That is the candle starting at h:00 UTC, bought at h:00 and sold at h+1:00.
- **In sample: 2019-05 to 2022-12.** I ranked the 24 UTC hours by mean return. Holding the top-k hours, I picked k from 1 to 12 by in-sample **net** Sharpe. The result was **k = 1, hour 21 UTC**. Every k is net-negative even in sample, so k = 1 is just the least bad.
- **Out of sample: 2023-01-01 onward**, untouched.
- **Costs.** The Deribit taker fee is 5 bp per side. A run of contiguous held hours, including runs that wrap across midnight, counts as one round trip.
- **Funding.** Deribit perp funding accrues continuously. A long pays `interest_1h` for every held hour, using the funding stamped at the end of that hour. Funding averaged 0.10 bp/h in sample and 0.07 bp/h out of sample, about 9% and 6% a year. It barely matters for a 4%-exposure strategy.
- **Significance tests:**
  - Newey-West t of the daily difference between the held hour's return and the other hours' mean.
  - Exhaustive permutation over all C(24, k) hour sets, out of sample.
  - Spearman correlation of in-sample and out-of-sample hourly means, with a permutation p.

## Results

| Period | Strategy gross Sharpe | Net Sharpe (fees + funding) | Net ann. return | Hit rate (trades) | Buy & hold Sharpe (net funding) | Held − other hours (bp/h), NW t |
|---|---|---|---|---|---|---|
| IS 2019-05 to 2022 | 1.71 | −0.51 | −8.5% | 46% net / 56% gross | 0.67 | 7.4, t = 2.72 |
| **OOS 2023 to 2026-12** | **0.95** | **−2.83** | **−27.5%** | **37% net / 54% gross** | **0.64** | **2.2, t = 1.60 (p = 0.055)** |

- **Exposure and drawdown.** Exposure is 4% of hours, one round trip a day. Out of sample, the gross MaxDD is −11% and the net MaxDD is −67%. Buy-and-hold's MaxDD was −68%, at about 12 times the strategy's volatility.
- **Permutation, out of sample.** The gross Sharpe of 0.95 compares with a median of 0.25 across the 24 single hours (95th percentile 1.15), so p = 0.16. Net, the p is 0.24.
- **Out-of-sample Sharpe by k (gross / net):** k=1 0.95/−2.83, k=4 0.73/−4.08, k=5 0.86/−3.55, k=12 0.22/−5.11. All are net-negative.
- **Cost sensitivity, out-of-sample net Sharpe:**

  | Cost per side | Net Sharpe |
  |---|---|
  | 0 bp | 0.93 |
  | 1 bp | 0.18 |
  | 2.5 bp | −0.96 |
  | 5 bp | −2.83 |

- **In-sample top hours were 21, 13, 15, 22 and 20 UTC (US afternoon).** Out of sample, 13 UTC is the worst hour (rank 24/24), while 21 and 22 UTC stay in the top 4.

## Caveats

- **The 21-22 UTC hour around the US equity close stayed above average out of sample.** It earned 2.5 bp against an all-hours average of 0.4 bp. That is one data point among 24 hours, it is not significant, and it is far below any taker cost.
- **A maker-only execution (Deribit perp maker fee about 0) could in principle capture the gross edge.** It would face fill risk and adverse selection, which I did not model.
- **Weekday/weekend splits were looked at descriptively only** (in-sample all-hour mean: 0.87 bp weekdays vs 0.25 bp weekends) and not traded, to avoid multiplying tests.
- **Deribit perp prices are not BTC spot.** Funding shows the perp has run rich on average, and early-sample liquidity was thin.
