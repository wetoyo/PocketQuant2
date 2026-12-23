# "Sell in May" / Halloween effect on the NASDAQ Composite

## Verdict: Binned

- **The effect was strong in 1971-1999 and is gone after 2000.** Out of sample the winter months beat the summer months by 1.0 bp/day, with t = 0.56 over 27 years and a sign-flip p of 0.29. Winter was the better half in only 12 of 27 years.
- **The strategy loses to buy-and-hold out of sample.** Its Sharpe is 0.28 against 0.35, and its CAGR is 5.8% against 8.0%. The bootstrap p that it beats buy-and-hold is 0.73.
- **The one remaining advantage is a smaller drawdown, −66% against −77%.** A constant 50/50 index/T-bill mix does better on every count: Sharpe 0.35 and MaxDD −47%, at the same CAGR of 5.8%.
- **The placebo shows nothing special about the winter window.** Out of sample, the Nov–Apr window ranks 7th of 12 six-month windows, with a difference of −0.03 bp/day. The best one is Mar–Aug, which goes against the hypothesis.
- **Without a few years, the OOS winter edge turns negative.** Most of what is left comes from 2008, 2002 and 2026. Dropping those three years gives −1.0 bp/day.
- **The S&P 500 check agrees.** On FRED SP500, 2016-12 to 2026-11, the strategy's Sharpe is 0.48 against 0.68 for buy-and-hold, with a yearly t of 0.46 and p = 0.33.

Run: `python experiments/halloween_nasdaq/backtest.py` (about 2 s). It prints `run_output.txt` and writes `results/results.json`.
Data: FRED NASDAQCOM, DTB3 and SP500, keyless. They are cached under `experiments/ideas_lib/data/fred/`, which is gitignored. The shared FRED cache now retries with backoff.

## Method

- **Strategy.** Hold the index in the "winter" months and 3-month T-bills (DTB3) the rest of the year. Each switch happens at the close of the last trading day before the month starts.
- **Window chosen on in-sample data only (1971-02 to 1999-12).** The grid had start months Oct/Nov/Dec and end months Mar/Apr/May, 9 windows in all. I picked the one with the best in-sample excess Sharpe after costs: **Nov–May**, at 0.935. Nov–Apr was second at 0.909.
- **Out of sample: 2000-01 to 2026-11.**
- **Costs.** Each switch sells one asset and buys the other at 2 bp per side, so 4 bp per switch and 8 bp a year. Costs make no difference to the result.
- **Dividends.** NASDAQCOM is a **price index without dividends**. The main rows add an assumed 1%/yr dividend on days spent in the index. Price-only rows are also shown. Either way, adding dividends helps buy-and-hold, which is in the index all year, more than the strategy.
- **Significance tests:**
  - Winter-minus-summer mean daily excess return, as a Welch t on days.
  - The same difference per season-year (Nov y−1 to Oct y), with a t-stat, a sign-flip permutation (20k draws) and a bootstrap over years.
  - A placebo that tests every 6-month window start month.
  - A paired stationary block bootstrap of the Sharpe difference against buy-and-hold.

## Results (net of costs, +1%/yr assumed dividend; Sharpe is in excess of T-bills)

| Period | Halloween CAGR / Sharpe / MaxDD | Buy & hold CAGR / Sharpe / MaxDD | Winter − summer (bp/day) | Yearly t, sign-flip p | Sharpe diff (boot p) |
|---|---|---|---|---|---|
| IS 1971-1999 | 17.2% / 0.94 / −47.7% | 14.8% / 0.56 / −59.2% | 6.7 vs −1.5 (daily t 3.70) | 2.49, p = 0.011 (21/29 yrs) | +0.38 (0.024) |
| **OOS 2000-2026** | **5.8% / 0.28 / −66.2%** | **8.0% / 0.35 / −77.4%** | **3.9 vs 2.9 (daily t 0.27)** | **0.56, p = 0.29 (12/27 yrs)** | **−0.07 (0.73)** |
| OOS 2000-2012 | 0.5% / 0.04 / −66% | −1.3% / 0.03 / −77% | – | 0.18 | – |
| OOS 2013-2026 | 11.0% / 0.59 / −30% | 17.4% / 0.79 / −36% | – | 0.70 | – |
| S&P 500 2016-2026 (+1.5% div) | 9.2% / 0.48 / −34% | 14.3% / 0.68 / −34% | 5.3 vs 4.6 | 0.46, p = 0.33 | – |

- **Placebo across the 12 six-month windows** (in-minus-out mean daily excess return):
  - In sample, Nov–Apr is the best window (+7.9 bp, yearly t 2.60) and May–Oct the worst.
  - Out of sample, the spread across all 12 windows is within ±3.3 bp. No window has |yearly t| > 1.21, and Nov–Apr ranks 7th.
- **Out-of-sample Sharpe for every in-sample grid window** ranges from 0.06 (Dec–Mar) to 0.34 (Oct–May). All are at or below buy-and-hold's 0.35, so a different window choice would not have saved it.

## Caveats

- **The 1970s-80s NASDAQ Composite had stale pricing.** Its daily returns were strongly autocorrelated then, so the in-sample period was not a tradable index. Even so, the in-sample seasonal pattern is monthly, so stale pricing should not explain it.
- **The 1% dividend is an assumption.** Price-only figures move CAGR by about 0.6 points and do not change the ranking.
- **FRED SP500 only covers about 10 years.** The S&P check is therefore short and has low power. It agrees with the NASDAQ result but cannot prove it on its own.
- **This is distinct from the turn-of-month and pre-holiday studies in this repo,** although calendar effects tend to share the same 1980s-heavy history.
