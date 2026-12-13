# Three textbook pairs out of sample: EWA/EWC, GLD/GDX, KO/PEP

**Question:** these are the pairs most often quoted as cointegrated. Does a plain, untuned z-score rule
still make money on them in 2016-2026 after costs?

**Answer: no.** All three lose money out of sample, before and after costs (net Sharpe −0.49, −0.23,
−0.42; equal-weight book −0.63, p = 0.99), and their timing is no better than random (timing-test p 0.66
to 0.97). They didn't work in 2006-2015 either (net Sharpe −0.03, +0.15, −0.59). Shelved.

Run: `python experiments/classic_pairs/backtest.py` (numpy/pandas only; Yahoo chart API, cached to
`data/`). Output: `run_output.txt`, `results.json`.

## Method (all settings fixed in advance, nothing tuned)

- Hedge ratio: OLS of ln A on ln B over the trailing 252 days, ending t−1.
- Spread z-score over the trailing 60 days; enter at |z| > 2, exit at |z| < 0.5.
- Signal at close t trades at close t+1; $1 gross per pair, weights refreshed daily.
- 10 bp per $ traded (including the daily hedge refresh) and 0.5%/yr borrow on the short leg.
- Significance: the repo's `timing_test` (circular shift of the position against the hedged spread
  return) and `p_value_test` on net returns. The pair list was chosen from the literature, not from
  this data.

## Results

| Pair | Period | Trades | In market | Gross Sharpe | Net Sharpe | Net CAGR | Max DD | Timing p | Net p |
|---|---|---|---|---|---|---|---|---|---|
| EWA/EWC | IS 2006-2015 | 28 | 72% | 0.07 | −0.03 | −0.6% | −30% | | |
| EWA/EWC | OOS 2016-2026 | 21 | 70% | −0.39 | −0.49 | −3.0% | −33% | 0.97 | 0.97 |
| GLD/GDX | IS 2006-2015 | 21 | 68% | 0.23 | 0.15 | 1.0% | −20% | | |
| GLD/GDX | OOS 2016-2026 | 33 | 71% | −0.10 | −0.23 | −1.6% | −29% | 0.66 | 0.76 |
| KO/PEP | IS 2006-2015 | 23 | 70% | −0.48 | −0.59 | −4.3% | −43% | | |
| KO/PEP | OOS 2016-2026 | 21 | 75% | −0.34 | −0.42 | −3.8% | −47% | 0.86 | 0.94 |

Equal-weight book OOS: Sharpe −0.63, CAGR −2.7%, max DD −30%.

## Why it fails

The trades last about three months on average (in the market about 70% of the time with two or three
trades a year), so the "reversion" being bet on is slow drift between two economies or two companies,
and it often keeps going. Rolling the hedge ratio also lets the spread absorb the move it should trade.
This agrees with the repo's SNDK/MU study: price spreads of related assets here behave like random
walks, not mean-reverting series.
