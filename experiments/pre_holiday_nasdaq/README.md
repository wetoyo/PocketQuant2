# Pre-holiday effect on the NASDAQ Composite

Hold the NASDAQ Composite only on the last trading day before each scheduled US market holiday (earning close(t−1) → close(t)), and 3-month T-bills (FRED DTB3) on every other day. A variant also holds the first trading day after the holiday. The pre-holiday effect (Ariel 1990; Lakonishok-Smidt 1988; Kim-Park 1994) says those days return several times an average day.

Run: `python experiments/pre_holiday_nasdaq/backtest.py` (about 5 s). It prints the output saved in `run_output.txt` and writes `results.json`.
Data: FRED NASDAQCOM and DTB3, keyless, cached under `experiments/ideas_lib/data/fred/` (gitignored). The holiday calendar is `experiments/ideas_lib/market_calendar.py`, tested in `tests/test_ideas_2026_12_13.py`.

## Which closures count as holidays

A no-trade weekday counts only if it is **also** a scheduled NYSE holiday computed from the rules alone, because only those were known in advance:

- New Year's Day (Sunday → Monday; a Saturday New Year is not observed on Friday Dec 31)
- MLK Day (3rd Monday of January, from 1998)
- Washington's Birthday (3rd Monday of February)
- Good Friday (Easter computus)
- Memorial Day (last Monday of May)
- Juneteenth (from 2022)
- July 4, Labor Day, Thanksgiving, Christmas (Saturday → Friday, Sunday → Monday)
- **Added beyond the brief:** presidential Election Day up to 1980. The NYSE closed for it by rule, and NASDAQCOM is NaN on 1972-11-07, 1976-11-02 and 1980-11-04. These are 3 in-sample days.

All 474 rule-based holidays inside the sample were found as closures in the data. Data problems found and handled:

- **Two 2026 holidays have no row at all in the fredgraph CSV** (2026-09-07 Labor Day, 2026-11-26 Thanksgiving), rather than a `.` row. So "no-trade weekday" means a NaN row *or* a missing row.
- **Good Friday 2019-04-19 has a price** (7998.063 vs 7998.06 the day before) although the market was shut. A scheduled holiday whose price moved by less than 1e-4 is treated as closed.

**Excluded no-trade weekdays (unscheduled, not known in advance):**

| Date | Reason |
|---|---|
| 1972-12-28 | Truman funeral |
| 1973-01-25 | L. B. Johnson funeral |
| 1977-07-14 | New York City blackout |
| 1985-09-27 | Hurricane Gloria |
| 1994-04-27 | Nixon funeral |
| 2001-09-11 to 09-14 | September 11 |
| 2004-06-11 | Reagan funeral |
| 2007-01-02 | Ford funeral |
| 2012-10-29, 10-30 | Hurricane Sandy |
| 2018-12-05 | G. H. W. Bush funeral |
| 2025-01-09 | Carter funeral |

## Method

- **Pre-holiday day** = last trading day before a scheduled holiday. **Post** = first trading day after it. The exchange calendar is published in advance, so buying at the close of t−1 is not look-ahead.
- **Cost:** 10 bp per round trip. A pre+post pair around one holiday is one round trip.
- **Variant choice, in-sample only (1971-03 to 1999-12):** "pre" vs "pre+post" by excess Sharpe after costs. **pre** won (0.75 vs 0.27). Out of sample: 2000-01 to 2026-11.
- **Dividends:** 1%/yr assumed on the index for both the strategy and buy-and-hold (as in the TOM study).
- **Tests:**
  - Newey-West t of mean daily excess return on pre-holiday days minus all other days (OLS on a dummy with HAC errors).
  - Hit rate.
  - Random-day placebo: the same number of days per calendar year drawn at random, 5000 draws, before costs, comparing the mean excess return on the drawn days.
  - The repo's `timing_test`.

## Results

| Period | Pre-holiday days | Mean excess, pre vs other days | NW t (p) | Hit rate, pre vs others | Random-day placebo p | timing_test p |
|---|---|---|---|---|---|---|
| IS 1971-1999 | 231 | +29.4 bp vs +2.4 bp | 5.60 (<0.0001) | 73% vs 55% | 0.0002 | 0.0005 |
| **OOS 2000-2026** | **243** | **+10.6 bp vs +3.2 bp** | **0.90 (0.18)** | **59% vs 54%** | **0.24** | **0.17** |
| OOS 2000-2012 | | +4.7 bp vs +0.1 bp | 0.30 | | | |
| OOS 2013-2026 | | +16.0 bp vs +6.1 bp | 1.32 | | | |

Post-holiday days had no effect in either period: −7.4 bp in sample (t −1.6) and +0.8 bp out of sample.

| Period | Pre-holiday strategy CAGR / Sharpe / MaxDD | Buy & hold CAGR / Sharpe / MaxDD |
|---|---|---|
| IS 1971-1999 | 8.6% / 0.75 / −3.6% (8 days/yr) | 14.8% / 0.55 / −59.2% |
| **OOS 2000-2026** | **2.0% / 0.01 / −12.6%** (9 days/yr) | **8.0% / 0.35 / −77.4%** |

- **Costs eat what is left out of sample.** Sharpe is 0.24 at 0 bp, 0.01 at 10 bp and −0.21 at 20 bp per round trip.
- **By holiday (OOS, mean excess bp on the day before; information only):** Good Friday +58, Christmas +38, Thanksgiving +27, Memorial Day +21, July 4 +18, MLK +3, Labor Day −13, Washington's Birthday −28, New Year −43. Cherry-picking holidays from this table would be fitting the out-of-sample period.

## Verdict: binned

- **The pre-holiday effect was very strong on the 1971-1999 NASDAQ** (t 5.6, placebo p 0.0002). From 2000 it shrank by two-thirds and is no longer significant (t 0.9, placebo p 0.24).
- **As a strategy it earned roughly T-bills** (Sharpe 0.01 after 10 bp) and is not worth trading.
- The 2013-2026 half looks a little better (t 1.3), but that is a sub-period of the out-of-sample data, not something chosen in advance.

## Caveats

- **Stale prices inflate the in-sample result.** NASDAQ Composite daily returns had lag-1 autocorrelation of +0.30 over 1971-1989 and +0.11 over 1990-1999, falling to −0.05 and −0.11 after 2000. Index levels in the 1970s and 80s lagged true values, and that index could not have been traded at its closes. Only the 2000+ numbers resemble something tradable (ONEQ since 2003, or futures).
- FRED NASDAQCOM is the Composite. QQQ and NQ track the Nasdaq-100.
- The 1%/yr dividend is an assumption that hardly matters at 9 days a year in the market.
- Half-day sessions (day after Thanksgiving, Christmas Eve, July 3) are not modelled specially. Some pre-holiday days are half days with thin volume, so a real close-to-close fill may be worse than the index close.
