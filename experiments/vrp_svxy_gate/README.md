# SVXY gated by the variance risk premium

**Question:** short-VIX-futures ETFs earn the volatility risk premium and give it back in spikes. If you
hold SVXY only while VIX is above SPY's realized volatility (a positive premium), do you keep the carry
and dodge the crashes?

**Answer: no.** The gate is in the market 90% of the time and was long SVXY on all five of its worst
out-of-sample days (2024-08-05 −21%, 2020-03-16 −20%, 2020-06-11 −17%, 2026-11-05 −15%,
2021-11-26 −13%). Out of sample it trails buy-and-hold (Sharpe 0.24 vs 0.37) and its timing is no better
than the same exposure at random dates (p = 0.80). Shelved.

Run: `python experiments/vrp_svxy_gate/backtest.py` (numpy/pandas only; data from Yahoo's chart API,
cached to `data/`). Output: `run_output.txt`, `results.json`.

## Method

- VRP_t = VIX close − 21-day realized SPY volatility (log returns, ×√252, in vol points).
- Hold SVXY when VRP_t > threshold. The signal from close t is held from close t+1 to close t+2 (a full
  day of delay; no trading at the close the signal is read).
- 10 bp per side on every switch; idle cash earns nothing.
- Threshold picked on 2011-10..2019 from {−2, 0, 2, 4, 6} by net Sharpe, judged on 2020..2026-12-11.
  SVXY went from −1x to −0.5x VIX futures on 2018-02-28, so the OOS period is all −0.5x.
- Significance: the repo's `timing_test` (circular shift of positions against SVXY returns),
  `p_value_test` on net returns, and a bootstrap of the daily gated-minus-buy-and-hold difference.

## Results

In-sample scan (net Sharpe): −2: 0.53, 0: 0.50, +2: 0.25, +4: −0.07, +6: 0.44. No threshold beat
buy-and-hold (0.65) even in sample; −2 was picked.

| Period | Gated CAGR | Gated Sharpe | Gated max DD | B&H CAGR | B&H Sharpe | B&H max DD | In market |
|---|---|---|---|---|---|---|---|
| IS 2011-10..2019 | 5.9% | 0.53 | −93% | 14.1% | 0.65 | −93% | 93% |
| OOS 2020..2026 | 1.7% | 0.24 | −67% | 6.8% | 0.37 | −62% | 91% |
| OOS 2022..2026 | 9.8% | 0.45 | −42% | 11.1% | 0.48 | −46% | 90% |

OOS tests: timing p = 0.80, net-return p = 0.30, gated beats buy-and-hold p = 0.89. Trading at the
signal's own close (optimistic, lag 1) only brings OOS Sharpe to 0.37, level with buy-and-hold.

## Why it fails

The spikes that hurt SVXY arrive from low realized vol: VIX and realized vol are both calm the day
before, so the premium looks positive right up to the gap. A trailing 21-day realized vol reacts after
the loss, which is when the gate switches off and then misses the rebound.

## What might still work (not tested here)

A gate on something that moves before SPY realized vol does: the VIX futures curve slope or overnight
VIX futures moves. The existing `box_spread_svol` and `svol_vixy_tailhedge` studies cover carry and tail
hedging, not timing.
