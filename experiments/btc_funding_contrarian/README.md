# BTC perpetual funding-rate contrarian timing (Deribit)

**Question:** a high funding rate on the BTC perpetual means the crowd is leveraged long and paying for it. Does it pay to be long only when the trailing funding rate is low, and flat (or short) when it is high?

**Answer: no.** In sample (2019-06 to 2022-12) the best long-only threshold had a higher Sharpe than buy-and-hold (0.69 vs 0.50), but even there its daily edge over buy-and-hold was zero (NW t −0.04). Out of sample (2023-01 to 2026-11) it earned 7.2% a year against 30.9% for buy-and-hold, with Sharpe 0.39 vs 0.82, and the timing ranked below the median of random circular shifts (p = 0.61). The short leg never fired out of sample. Binned.

Run: `python experiments/btc_funding_contrarian/backtest.py` (about 1 s once cached; the first run downloads about 67k hourly funding rows in monthly pages, about 2 minutes). Output: `run_output.txt`, `results.json`. Data: Deribit public API, no key (`data.py`), cached to `data/` (gitignored). Helpers: `experiments/ideas_lib/funding.py`, tested in `tests/test_ideas_2026_12_13.py`.

## Data and field check

- `public/get_funding_rate_history?instrument_name=BTC-PERPETUAL`: one row per hour from 2019-04-30 10:00 UTC to 2026-12-13, 66,805 rows. There is one 3-hour gap, and 2 days have fewer than 24 rows.
- **What the fields mean, checked in the data.** `interest_8h` equals the rolling sum of the last eight `interest_1h` values: correlation 0.999, median ratio 1.000. It is *not* 8 × `interest_1h` (correlation 0.85, median ratio 0.71). So `interest_1h` is the funding accrued in the hour ending at the timestamp, as a fraction of notional (positive = longs pay), and `interest_8h` is its trailing 8-hour total. Mean funding was 7.5%/yr.
- Daily closes come from `public/get_tradingview_chart_data` (1D candles labelled by their 00:00 UTC open). Day D runs from D 00:00 to D+1 00:00, and day D's funding is the sum of `interest_1h` for hours ending D 01:00 to D+1 00:00.

## Method

- **Signal at day D's close:** the mean 8h funding rate over the 7 UTC days ending at that close (7-day sum of hourly funding / 21).
- **Long-only:** long 1× the perp when signal < q_lo, flat otherwise, with q_lo in {50th, 67th, 80th} percentile of the in-sample signal.
- **Long/short:** also short 1× when signal > q_hi, with q_hi in {80th, 90th, 95th} and q_hi > q_lo (8 pairs).
- **Choice by in-sample Sharpe after costs and funding:** long-only **p50** (0.21 bp per 8h); long/short **p50 / p95** (0.21 / 4.80 bp per 8h). Threshold values are frozen from the in-sample period.
- **Execution:** the target known at D's close is held over D+1. Daily P&L = pos × (price return − that day's funding) − 5 bp × |change in position|. A long pays positive funding and a short receives it.
- **Benchmark:** buy-and-hold the perp, net of funding (a drag of 8.7%/yr in sample and 6.3%/yr out of sample).
- Sharpe is annualised with 365 days, rf = 0.
- **Tests:** Newey-West t of daily (strategy − buy-and-hold); NW t of the perp's net return on long days vs other days; circular-shift placebo (positions rolled ≥ 30 days, 2000 draws, net of funding, before trading costs); the repo's `timing_test`; paired bootstrap of the Sharpe difference.

## Results (after funding and 5 bp per side)

| Period | Strategy | CAGR | Sharpe | MaxDD | Long / short time | Strategy − B&H NW t (p) | Shift placebo p | Sharpe diff (boot p) |
|---|---|---|---|---|---|---|---|---|
| IS 2019-06..2022-12 | Buy & hold perp | 10.2% | 0.50 | −76.6% | 100% / 0% | – | – | – |
| IS | Long-only p50 | 24.9% | 0.69 | −53.7% | 50% / 0% | −0.04 (0.52) | 0.21 | +0.19 (0.31) |
| IS | Long/short p50/p95 | 31.2% | 0.76 | −53.7% | 50% / 5% | 0.20 (0.42) | 0.13 | +0.26 (0.26) |
| **OOS 2023-01..2026-11** | **Buy & hold perp** | **30.9%** | **0.82** | **−55.2%** | 100% / 0% | – | – | – |
| **OOS** | **Long-only p50** | **7.2%** | **0.39** | **−41.5%** | 39% / 0% | **−1.38 (0.92)** | **0.61** | **−0.43 (0.83)** |
| OOS | Long/short p50/p95 | 7.2% | 0.39 | −41.5% | 39% / 0% | −1.38 (0.92) | 0.61 | −0.43 (0.83) |

- **The long/short version is identical out of sample.** Funding never got as high again: the trailing rate stayed below the in-sample 95th percentile (4.8 bp per 8h) on 100% of out-of-sample days and below the 90th on 99%.
- **Out of sample the perp did *worse* on "long" days** (+8.4 bp/day) than on the other days (+11.4 bp/day). The repo's `timing_test` gives p = 0.59.
- **The thresholds moved.** 72% of out-of-sample days were below the in-sample 67th percentile and 93% below the 80th. With hindsight the p80 rule (almost always long) did best out of sample (Sharpe 0.85), because it was nearly buy-and-hold.
- **By calendar year (long-only vs buy-and-hold):** 2023 +67% vs +140%; 2024 +1% vs +99%; 2025 +5% vs −11%; 2026 −42% vs −47%. Its in-sample advantage came almost entirely from sitting out part of 2022 (−31% vs −64%) and 2019.

## Verdict: binned

Contrarian funding timing had no edge even in sample (daily difference vs buy-and-hold ≈ 0, placebo p 0.13 to 0.21). Out of sample it lost three-quarters of buy-and-hold's return, and its timing was worse than random shifts. Low funding did not mark good days to be long.

## Caveats

- BTC-PERPETUAL is an inverse contract (USD face value, BTC margin). P&L here is treated as linear USD exposure, which ignores the inverse convexity and the BTC value of the margin.
- Deribit funding is accrued continuously and these rows are hourly. Paying the day's funding pro rata to a position held from close to close is a close approximation.
- Closes are 00:00 UTC candles of the perp, not the index. Liquidity, margin and liquidation risk are not modelled. The thresholds sit near zero funding (0.2 bp per 8h), so small venue-to-venue differences in funding would change the in/out days.
