# Term-spread duration timing: 10y Treasury only when the curve is steep

## Verdict: weak

Out of sample (2000-01 to 2026-11), the in-sample pick was to hold the 10y Treasury only while 10y − 3m is above 1.5 points, and T-bills otherwise. It earned **4.06% CAGR, Sharpe 0.36, MaxDD −14%**, net of 5 bp per switch. Always holding the 10y earned **3.66%, Sharpe 0.25, MaxDD −27%**.

- **The Sharpe gain was +0.12, but not significant.** Bootstrap p = 0.19. Alpha versus always-long was +1.0%/yr (NW t = 1.47, p = 0.07).
- **A random-timing placebo with the same time in market gave p = 0.08.**
- **Costs barely matter.** The rule switches about 3 times a year, and break-even versus always-long's return is about 13 bp per switch.
- **The gain comes almost entirely from 2022.** The rule was out of bonds for about half of that year and lost 6.9%, against 16.4% for always-long.
  - In 2000-2012 it trailed always-long (Sharpe 0.55 vs 0.60).
- **Out of sample, the other thresholds did no better than always-long** (Sharpe 0.17 to 0.25 vs 0.25).
- **Conclusion:** it halves the drawdown, but the evidence is borderline and rests on one episode.

Run: `python experiments/term_spread_duration/backtest.py` (about 3 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: FRED DGS10 and DTB3, keyless. They are cached under `experiments/ideas_lib/data/fred/` (gitignored). The bond model is `experiments/ideas_lib/bonds.py`.

## Method

- **Asset.** A synthetic constant-maturity 10y par-bond total return from DGS10, with exact repricing plus coupon accrual (`bonds.py`). A 0.10%/yr wrapper fee is charged while it is held. Cash is DTB3 accrued act/360 on the prior day's rate.
- **Signal.** The spread is DGS10 − DTB3. The position for return day t is set at the close of t−1, using the spread through day t−2. H.15 yields for a day are published the next afternoon, so t−2 is the latest value known on t−1. A version using one less day of lag is shown for information only.
- **Rule choice, in-sample only.** The candidates were spread > 0, 0.5, 1.0 or 1.5 points, or spread above its trailing 5-year (1260-observation) median.
  - Rules were ranked by net excess Sharpe over 1967-01 to 1999-12. The median rule needs 5 years of warm-up, so all five are compared on the same window.
  - **Spread > 1.5** won, with Sharpe 0.45. Using 1962-1999 instead also picks it.
  - **Out of sample: 2000-01 to 2026-11.**
- **Costs.** 5 bp per switch, charged on each move into or out of the bond.
- **Significance tests:**
  - Paired stationary bootstrap of the Sharpe difference versus always-long, with a mean block of 63 days.
  - Circular-shift placebo of the position series: same time in market and spell lengths, net of costs, 2000 draws.
  - The repo's `timing_test` (gross).
  - Newey-West alpha versus always-long.

## Results (net; Sharpe in excess of T-bills, daily)

| Period | Timed (spread > 1.5) CAGR / Sharpe / MaxDD | Always-long 10y | Sharpe diff (boot p) | Alpha vs long (NW t) | Placebo p | Time in market |
|---|---|---|---|---|---|---|
| IS 1967-1999 | 9.39% / 0.45 / −14.3% | 7.79% / 0.14 / −20.2% | +0.31 (0.02) | +1.9% (2.57) | timing_test 0.006 | 52% |
| **OOS 2000-2026** | **4.06% / 0.36 / −14.1%** | **3.66% / 0.25 / −27.3%** | **+0.12 (0.19)** | **+1.0% (1.47)** | **0.08** (timing_test 0.09) | 49% |
| OOS 2000-2012 | 6.16% / 0.55 | 7.00% / 0.60 | – | – | – | – |
| OOS 2013-2026 | 2.14% / 0.08 | 0.63% / −0.14 | – | – | – | – |

- **In-sample grid:**

  | Rule | IS Sharpe |
  |---|---|
  | Spread > 0 | 0.30 |
  | Spread > 0.5 | 0.33 |
  | Spread > 1.0 | 0.42 |
  | Spread > 1.5 | 0.45 |
  | Above 5-year median | 0.35 |
  | Always-long | 0.14 |

- **Out-of-sample Sharpe for the other rules (information only):** 0.24, 0.22, 0.25 and 0.17 respectively. The one-day-lag signal gives similar numbers: 0.38 for the chosen rule.
- **Cost sweep, OOS:** Sharpe is 0.39 at 0 bp, 0.36 at 5 bp, 0.28 at 20 bp and 0.11 at 50 bp per switch.
- **Calendar years:**

  | Year | Timed | Always-long | Time in market |
  |---|---|---|---|
  | 2008 | +19.0% | +20.4% | 89% |
  | 2022 | −6.9% | −16.4% | 45% |
  | 2023 | +5.2% (T-bills) | +3.7% | 0% |

## Caveats

- The bond is a model of a rolled 10y par bond, not IEF or ZN futures, and it ignores the bid/ask on the bonds themselves beyond the 5 bp switch cost.
- FRED yields are the current vintage. H.15 Treasury yields are rarely revised, so this matters little.
- DTB3 is quoted on a discount basis and DGS10 on a bond-equivalent basis, so the spread mixes the two conventions. The difference is a few bp, which is small next to the 1.5-point threshold.
- The chosen threshold sits at the edge of the grid, and in-sample Sharpe was still rising with the threshold. A finer or wider grid could have picked something else.
