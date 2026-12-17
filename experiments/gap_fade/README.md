# Opening-gap fade on SPY, QQQ and IWM

## Verdict: Binned

- **Fading small and medium gaps lost money in sample, even before costs.** All five gap thresholds from 0.25% to 1.5%, and every volatility threshold up to 1 sd, had a negative gross Sharpe over 2005-2014. On these ETFs, gaps tended to run on slightly into the close, rather than reverse.
- **The rule chosen in sample was the most extreme one, and it failed out of sample.** It fades gaps larger than 2 sd of trailing 20-day volatility. In sample it made 56 trades in 10 years, with a book Sharpe of 0.33 and t = 0.92, which was not significant even then. **Out of sample, 2015-2026, the book's net Sharpe is −0.13, with NW t −0.38 and p = 0.65.** SPY, QQQ and IWM are each negative.
- **Break-even cost is below zero out of sample.** The pooled gross return was −5.2 bp per trade over 115 trades, so no cost level makes it pay. In sample, break-even was about 21 bp per side.
- **Fading is no better than picking a random side.** The out-of-sample sign-flip p is 0.47-0.67 by ETF. Placing the same sides on random non-gap days gives a placebo p of 0.49-0.78.
- **Following the gap does not work either.** The mirror strategy's out-of-sample book Sharpe is 0.01.

Run: `python experiments/gap_fade/backtest.py` (about 1 s). It prints `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart API (keyless), daily raw open/close plus `adjclose`, cached in `data/` (gitignored). The loader is `experiments/ideas_lib/yahoo_ohlc.py`. Data runs to 2026-12-16.

## Method

- **Gap.** gap = open × (adjclose / close) ÷ previous adjclose − 1, so both prices are dividend-adjusted. Without this, ex-dividend days would show up as gap-downs.
- **Trade.** The trade return is the raw close/open − 1 of the same day.
  - After a gap up beyond the threshold, short at the open. After a gap down, buy at the open.
  - Exit at the close.
- **Thresholds.**
  - Fixed: 0.25%, 0.5%, 0.75%, 1%, 1.5% or 2%.
  - Volatility-scaled: 0.25, 0.5, 0.75, 1, 1.5 or 2 sd of trailing 20-day close-to-close returns, known at the prior close.
  - One rule for all three ETFs was chosen on **2005-2014** by in-sample net Sharpe of the equal-weight book. The choice was **2.0 sd**. 2000-2004, when open prints were thinner, is shown only as a pre-sample check.
- **Out of sample: 2015-01 to 2026-12-16.**
- **Book.** Each ETF gets 1/3 of capital. Days with no trade are flat, with no T-bill interest added.
- **Costs per side.** SPY and QQQ: 1 bp fee + 1 bp slippage = 2 bp. IWM: 1 bp + 2 bp = 3 bp. Break-even per side is the gross mean per trade ÷ 2.
- **Tests.**
  - Newey-West t (5 lags) on daily P&L.
  - A sign-flip permutation of gross trade returns, 20k draws.
  - A random-day placebo that keeps the strategy's sides but moves them to random non-signal days, 2,000 draws.
  - A split of gap-ups against gap-downs.
  - The follow-the-gap mirror.

## Results (chosen rule: fade |gap| > 2 sd; net of costs)

| Period | ETF | Trades | Hit | Gross/trade | Break-even/side | Sharpe | NW t (p) | Sign-flip p |
|---|---|---|---|---|---|---|---|---|
| IS 2005-14 | SPY | 24 | 46% | 31.1 bp | 15.6 bp | 0.26 | 0.72 (0.24) | 0.18 |
| IS 2005-14 | QQQ | 17 | 59% | 57.1 bp | 28.5 bp | 0.43 | 1.16 (0.12) | 0.07 |
| IS 2005-14 | IWM | 15 | 47% | 40.7 bp | 20.3 bp | 0.21 | 0.72 (0.24) | 0.23 |
| IS 2005-14 | **Book** | 56 | – | 41.6 bp | 20.8 bp | **0.33** | 0.92 (0.18) | – |
| **OOS 2015-26** | SPY | 37 | 46% | 1.6 bp | 0.8 bp | −0.03 | −0.11 (0.54) | 0.47 |
| **OOS 2015-26** | QQQ | 43 | 40% | −3.9 bp | −1.9 bp | −0.10 | −0.29 (0.62) | 0.57 |
| **OOS 2015-26** | IWM | 35 | 49% | −14.0 bp | −7.0 bp | −0.19 | −0.55 (0.71) | 0.67 |
| **OOS 2015-26** | **Book** | 115 | – | −5.2 bp | −2.6 bp | **−0.13** | **−0.38 (0.65)** | – |

- **In-sample grid, book net Sharpe:**
  - Fixed thresholds of 0.25% to 1.5%: −0.47 to −0.60. At 2%: −0.11.
  - Volatility thresholds of 0.25 to 1 sd: −0.26 to −0.60. At 1.5 sd: 0.02. At 2 sd: 0.33.
  - Gross Sharpe is also negative for 10 of the 12 rules.
- **Every rule out of sample (information only).** The median book net Sharpe is −0.16 and the best is 0.08. By sub-period, the chosen rule's Sharpe is 0.13 for 2015-2019 and −0.30 for 2020-2026.
- **Gap-up and gap-down split, out of sample (post hoc, small n).**
  - Fading gap-ups (going short) gained 11-57 bp per trade, on 12-17 trades per ETF.
  - Fading gap-downs (going long) lost 14-54 bp per trade.
  - Together, this is "be short after big gaps", which looks like negative intraday drift in volatile weeks rather than gap reversal. I did not test it as a rule.

## Caveats

- **Yahoo's daily "open" is the consolidated first print.** That is not always a fill you could get with a market-on-open order. In 2000-2004 some IWM opens equal the prior close, which is why those years are excluded from the in-sample period. After 2014, opens equal the prior close on under 2% of days in most years, and at most about 5% (SPY in 2016-2017).
- **There are few trades at the chosen threshold, so power is low.** That cuts both ways: the in-sample "edge" was never significant. The 0.25% rule makes about 1,400-1,550 in-sample trades per ETF, and it shows the fade losing even before costs.
- **This tests only open-to-close holds.** Fading to the first 30-60 minutes, where gap reversal is usually claimed, needs intraday data, which this keyless daily source does not have.
