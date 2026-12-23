# 2s5s10s Treasury butterfly mean reversion (FRED constant-maturity yields)

## Verdict: Binned

- **The z-score rule's timing does contain information.** Out of sample its gross Sharpe is 0.92, with a Newey-West t of 4.6. Against random entries with the same holding times, the placebo p is 0.0002.
- **It does not survive costs.** The rule chosen in sample (N = 20 days, enter at |z| > 1, exit at z = 0) makes 443 trades over 2005-2026. At 0.25 bp of yield per leg per side, its **net Sharpe is −0.02**, with a Newey-West t of −0.12 and p = 0.55. A static long-belly position, the benchmark for a market-neutral trade, has a Sharpe of 0.02.
- **The edge is mostly a one-day bounce in the fitted CMT curve, which cannot be traded.** Delaying execution by one extra day cuts the in-sample net Sharpe from 0.95 to 0.11 and the out-of-sample one from −0.02 to −0.60. Daily changes in the fly have lag-1 autocorrelation of −0.19 in sample and −0.11 out of sample. That is what curve-fitting noise in the FRED par yields looks like, not a reversion a cash trader could capture.
- **Slower cells of the grid do better out of sample, but that pattern is only visible in the out-of-sample data and is not a result.** Cells with N = 250 days have out-of-sample net Sharpes of 0.3-0.37 that partly survive the lag (0.1-0.2). The in-sample and out-of-sample grid ranks are negatively correlated (−0.23), and the rule chosen in sample ranks 23rd of 24 out of sample.

Run: `python experiments/ust_butterfly/backtest.py` (about 20 s). It prints `run_output.txt` and writes `results/results.json`.
Data: FRED DGS2, DGS5, DGS10 and DTB3, keyless. They are cached under `experiments/ideas_lib/data/fred/`, which is gitignored. The data covers 1976-06 to 2026-12 (12,630 days).

## Method

- **Fly.** fly = 2·y5 − y2 − y10, in bp. Its mean is 2.9 bp and its standard deviation 29 bp.
- **Trade (primary): a 50:50 DV01-weighted fly.**
  - Long 1 unit of 5-year notional. The 2-year and 10-year notionals are set so that each wing carries half the belly's DV01: h2·D2 = h10·D10 = D5/2. Median hedge: h2 = 1.16, h10 = 0.28.
  - The trade is duration-neutral, and its P&L is exactly −(D5/2)·Δfly to first order, so it trades the same spread the signal measures.
  - It is not cash-neutral. The 0.44 of extra notional is financed at the T-bill rate, which only matters for carry.
- **Variant: cash-and-duration-neutral weights** (h2 + h10 = 1, h2·D2 + h10·D10 = D5). This version trades a differently weighted spread, roughly y5 − 0.24·y2 − 0.76·y10.
- **Durations.** I used the modified duration of a par bond at each yield, D = (1 − (1 + y/2)^(−2M)) / y (semiannual compounding). The tests check this against a numerical derivative of the par-bond price.
  - Hedge ratios use the previous close's yields and are reset daily. Those small rebalancing trades are not charged.
  - Convexity and roll-down are ignored.
- **Carry.** I estimated carry as pos·[(y5 − r) − h2(y2 − r) − h10(y10 − r)]·days/365, with r = DTB3. Rows marked "with carry" include it. It changes the Sharpe by at most 0.02, so the result does not depend on it.
- **Signal.** At each close, z = (fly − trailing N-day mean) / trailing N-day standard deviation.
  - Go long the belly when z > a, and short the belly when z < −a.
  - Exit a long when z < b, and a short when z > −b.
  - The position is held from the next day.
- **Costs.** Each unit change in position costs 0.25 bp of yield on each leg's DV01. That is 2 × D5 × 0.25 bp, about 2.2 bp of belly notional per side. Since P&L is −(D5/2) per bp of fly, that is 1 bp of fly per side and 2 bp of fly per round trip.
- **Parameters.** I picked N ∈ {20, 60, 120, 250}, a ∈ {1, 1.5, 2} and b ∈ {0, 0.5} on 1977-2004 by in-sample net Sharpe without carry. The choice was **N = 20, a = 1.0, b = 0**. Out of sample is 2005-2026.
- **Significance tests:**
  - Newey-West t on daily P&L.
  - t over per-trade P&L.
  - Placebo with the same trade lengths and flat-gap lengths, in shuffled order and with random direction (5,000 draws).
  - One-extra-day execution lag.
  - Out-of-sample Sharpe for the full grid.

## Results (per unit of belly notional; Sharpe = mean / sd of daily P&L × √252)

| Period | Gross Sharpe | **Net Sharpe** | Net ret / vol | NW t (p) | Trades | Hit rate | Net, with carry | Net, cash+duration neutral | Net, +1 day lag | Static long belly |
|---|---|---|---|---|---|---|---|---|---|---|
| IS 1977-2004 | 1.62 | 0.95 | 1.27% / 1.34% | 5.79 (<0.001) | 612 | 81% | 0.96 | 1.00 | 0.11 | −0.12 |
| **OOS 2005-2026** | **0.92** | **−0.02** | **−0.02% / 1.01%** | **−0.12 (0.55)** | **443** | **74%** | **−0.01** | **0.18 (t 0.94)** | **−0.60** | **0.02** |

- **Placebo, out of sample (442 trades).**
  - Gross: the strategy's Sharpe is 0.92, against a placebo median of 0.00 and a 95th percentile of 0.28, so p = 0.0002.
  - Net: its Sharpe is −0.02, against a placebo median of −0.88, so again p = 0.0002.
  - The placebo pays the same costs. So it shows the entries beat random timing, not that they beat costs.
- **Out-of-sample sub-periods:** 2005-2015 net Sharpe −0.13; 2016-2026 net Sharpe 0.12.
- **Cost sensitivity, out of sample (cost per leg per side):**

  | Cost | Net Sharpe |
  |---|---|
  | 0 bp | 0.92 |
  | 0.25 bp | −0.02 |
  | 0.5 bp | −0.93 |
  | 1 bp | −2.49 |

- **Grid sensitivity, out-of-sample net Sharpe** (full table in `run_output.txt`):
  - 22 of 24 cells are above 0, with a median of 0.16.
  - The fast cells (N = 20) are around 0, and the slow cells (N = 250) are at 0.07-0.37.
  - With the extra day of lag, only the cells with N ≥ 60 and a = 2, or N ≥ 120, stay at or above about 0.

## Caveats

- **FRED CMT yields are points on Treasury's fitted par curve, not executable prices.** Fitting noise at the 5-year point creates mean reversion that cannot be traded. The lag test suggests this is most of the fast signal.
  - The 0.25 bp cost assumes on-the-run liquidity. Off-the-run issues, roll dates and repo specials are not modeled.
- **Convexity, roll-down and daily hedge rebalancing costs are ignored.** They are small next to a trade of this size, and their omission flatters the strategy slightly.
- **A slow version (N around 250) could be studied as a new hypothesis,** but only on data it was not picked from: a different market (Bunds, gilts) or executable quotes.
