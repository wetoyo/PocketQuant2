# Month-end stock/bond rebalancing reversal (SPY vs TLT)

## Verdict: Promising

- **Over 2014-2026, out of sample, the month-end reversal made money after costs.** Over the last 4 trading days of the month the rule holds $1 long the month's laggard and $1 short its leader. Its net Sharpe is 0.46, with a Newey-West t of 1.90 (p = 0.03) and a sign-flip p of 0.04. It traded in 102 of 155 months and won 61% of them.
- **The unwind in the next month is the stronger leg.** For the first 3 trading days of the next month, it holds the month's leader long and the laggard short. Its out-of-sample Sharpe is 0.70 (t 2.53, p = 0.006). **Both legs together have a net Sharpe of 0.82, a t of 3.06 and p = 0.001.** Break-even cost is about 17 bp per side per leg, against the 2 bp charged.
- **The effect is a reversal, not a calendar drift in one asset.** Out of sample, trades that were long SPY and trades that were long TLT both made money, in both legs. Running the same rule mid-month loses: the out-of-sample Sharpe at 4 to 12 days before month end runs from −0.52 to +0.25.
- **The long-only version is a small gain.** A 60/40 portfolio that tilts 30 points toward the laggard over those 4 days has an out-of-sample Sharpe of 0.74, against 0.66 for static 60/40. Its CAGR is 10.1% against 8.9%. The bootstrap p is 0.09.
- **The edge is smaller out of sample than in sample.** The month-end leg's average trade fell from 117 bp to 48 bp, and its Sharpe from 0.88 to 0.46. It is about the same in 2014-2019 and in 2020-2026, but neither half is significant alone (t of 1.4 and 1.2).

Run: `python experiments/pension_rebalance/backtest.py` (about 2 s). It prints `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart API (keyless) daily `adjclose` for SPY, TLT and IEF, cached in `data/` (gitignored), plus FRED DTB3. Data runs from 2002-09 to 2026-11. December 2026 is excluded because the month is not finished, so its month-end days are unknown.

## Method

- **Signal.** s = cumulative SPY total return minus cumulative TLT total return, from the month's first trading day through a cutoff close. The cutoff is k + 1 + gap trading days before the month's last day. TLT is used rather than IEF because its volatility is closer to SPY's. IEF is shown as a check.
- **Month-end leg.** If |s| > threshold, enter at the close gap days after the cutoff. Hold $1 long the laggard and $1 short the leader over the last k trading days of the month.
- **Next-month leg.** Trade the same month's s over the first j trading days of the next month. The direction (long the leader or long the laggard) was chosen in sample.
- **Parameters, chosen on 2003-2013 only.**
  - Grid for the month-end leg: k ∈ {1..5}, gap ∈ {0, 2} and threshold ∈ {0, 1%, 2%}, 30 configs in all, ranked by in-sample net Sharpe of daily P&L. The choice was **k = 4, gap = 2, threshold = 2%** (in-sample Sharpe 0.88).
  - The next-month leg was then chosen from j ∈ {1, 2, 3} × direction: **j = 3, long the leader**. Every "long the laggard" option lost in sample, with Sharpe from −0.74 to −0.80.
- **Costs.** 2 bp per side per leg. One L/S event is 4 sides, or 8 bp. The 30-point tilt costs 2.4 bp per event. Short borrow on SPY or TLT is not charged; for 4-day holds it is small.
- **Long-only.** Static 60/40 SPY/TLT with fixed daily weights (no rebalancing cost) is the benchmark. The tilt variant adds 0.3 × the L/S P&L over the month-end window, which takes it to 90/10 or 30/70.
- **Tests.**
  - Newey-West t (3 lags) on monthly P&L, including the months with no trade.
  - A sign-flip permutation of each traded month's direction, 20k draws.
  - A placebo that moves the window and cutoff 1-12 days before month end. For the combined rule, the "month end" itself is moved 3-12 days early.
  - A paired stationary-bootstrap Sharpe difference for the long-only tilt.

## Results (OOS 2014-01 to 2026-11 unless marked; net of costs)

| Strategy | Sharpe | Ann. return | Trades (months) | Hit | Mean/trade | NW t (p) | Sign-flip p |
|---|---|---|---|---|---|---|---|
| Month-end reversal, IS 2003-13 | 0.88 | 9.5% | 90 | 63% | 117 bp | 2.90 (0.002) | 0.001 |
| **Month-end reversal** | **0.46** | 3.8% | 102 | 61% | 48 bp | **1.90 (0.029)** | 0.041 |
| **Next-month unwind (3 days)** | **0.70** | 5.8% | 101 | 60% | 74 bp | **2.53 (0.006)** | 0.004 |
| **Both legs** | **0.82** | 9.6% | 139 | 64% | 89 bp | **3.06 (0.001)** | 0.001 |
| 60/40 tilted, vs static 60/40 | 0.74 vs 0.66 | 10.1% vs 8.9% CAGR | – | – | – | boot p 0.086 | – |

- **Placebo, month-end leg moved earlier** (out-of-sample Sharpe by days moved): 0: 0.46, 1: 0.53, 2: 0.54, 3: 0.31, 4: 0.03, 5: 0.01, then −0.38 to +0.09 for 6-12. The actual rule beats all ten placebos at 3-12 days. With only ten placebos, the smallest possible p is 0.09.
- **Placebo, both legs at a pseudo month end moved earlier:** for 5-12 days, the out-of-sample Sharpe runs from −0.52 to +0.25, against 0.82 for the real rule. The rule beats all eight, and the smallest possible p is 0.11.
- **Direction split, out of sample:**
  - Month-end leg: 33 trades long SPY averaged 78 bp, and 69 trades long TLT averaged 33 bp.
  - Next-month leg: 69 trades long SPY averaged 77 bp, and 32 trades long TLT averaged 68 bp.
- **Grid check (information only).** Out-of-sample Sharpe across all 30 in-sample configs has a median of 0.49 and a range of 0.14-0.72. All are positive, and the in-sample/out-of-sample rank correlation is 0.37.
- **Other checks.** SPY vs IEF with the same rule has an out-of-sample Sharpe of 0.34 (t 1.34, p = 0.09). The momentum mirror (long the leader at month end) has an out-of-sample Sharpe of −0.61.

## Caveats

- **The month-end leg alone is only borderline.** Its t is 1.90, and the placebo p is capped near 0.1 by how few windows there are. The case rests on the next-month leg and on the two legs together.
- **The thresholds were picked from 30 configs plus 6 next-month variants.** The out-of-sample test is clean, but the in-sample Sharpe overstates the edge, which roughly halved out of sample.
- **The leg sizing is simple.** It is $1 per leg with no volatility matching. Out of sample, SPY and TLT volatilities are 17% and 14%, so the TLT version is roughly balanced, but with IEF most of the risk is SPY.
- **The years are uneven, and the most recent ones are weak.** Both legs together were positive in 10 of 13 out-of-sample years. The worst was 2019 at −23%, and 2025 and 2026 were also negative, at −1% and −5%. Without the two best years, 2022 and 2024, the Sharpe is 0.60 and the t is 2.05.
- **Execution is assumed at the close.** Trading at the close on the cutoff day, and borrowing TLT/SPY for a few days, is realistic for ETFs. Large size would face the same month-end flow it is trading against.
- **The direction is consistent with the paper.** Pressure against the month's winner happens before the month ends, and unwinds over the next days. This is a single stock/bond pair over 24 years, not a broad test.
