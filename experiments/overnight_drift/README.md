# Overnight drift: SPY close-to-open vs open-to-close vs buy & hold

## Verdict: binned (as a strategy; the effect itself is real)

- **Out of sample (2010-01 to 2026-11), SPY's overnight leg earned the equity premium before costs:**
  - **9.1% CAGR, Sharpe 0.71** for the overnight leg.
  - 5.9% (Sharpe 0.39) for the intraday leg, including the T-bill interest it earns on cash held overnight.
  - The overnight net excess return has a Newey-West t of 3.1.
- **It was never better than just holding SPY (13.8%, Sharpe 0.75):**
  - Gross, the Sharpe difference is −0.04 (bootstrap p = 0.59).
  - At **1 bp per side** it falls to **3.7% CAGR, Sharpe 0.25**, with NW t = 1.10 (p = 0.14) and a Sharpe difference of −0.50 (p = 0.997).
  - At 2 bp it loses money. At 5 bp it loses about 15% a year.
- **Break-even cost per side (OOS):** 1.5 bp versus cash, and about 0 bp (−0.08) versus buy-and-hold's Sharpe.
- **QQQ and IWM have a larger overnight edge,** with gross Sharpe of 0.90 and 0.89. At 1 bp per side they still only reach Sharpe 0.50 and 0.51, against buy-and-hold at 0.83 and 0.50. Their break-even is 2.3 bp per side versus cash, and 0.2 to 1.0 bp versus buy-and-hold.
- **Conclusion:** the overnight effect is useful for timing when to trade (buy at the close, not the open), but it is not worth running as a strategy.

Run: `python experiments/overnight_drift/backtest.py` (about 2 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: Yahoo v8 chart OHLC, cash dividends and adjusted close for SPY, QQQ and IWM (`experiments/ideas_lib/yahoo_chart.py`), plus FRED DTB3. Both are cached under `experiments/ideas_lib/data/` (gitignored). Helpers are in `experiments/ideas_lib/overnight.py` and are tested by `tests/test_ideas_lib_rotation_overnight.py`.

## Method

- **Legs.** The overnight leg is `(open_t + div_t) / close_{t−1} − 1` and the intraday leg is `close_t / open_t − 1`. Buy-and-hold is the adjusted-close return.
- **Dividends.** Yahoo's open and close are split-adjusted but not dividend-adjusted, so the price drops by about the dividend at the ex-date open. Someone holding from the prior close receives that dividend, so I add the cash dividend (from Yahoo's dividend events) to the overnight leg on its ex-date.
  - With that, the two legs compound to the adjusted-close return within a median of 1.6e−7 a day, and at most 3.5e−4 (SPY).
- **Cash.** Brokers credit interest on balances held overnight.
  - The overnight strategy holds the ETF overnight, so it earns no T-bill interest.
  - The intraday strategy holds cash overnight, so it earns the full daily DTB3 accrual (act/360, prior day's rate).
  - Sharpe is in excess of DTB3 for all three.
- **Costs.** There are two trades a day: buy at the close (MOC) and sell at the open (MOO). I show 0, 1, 2 and 5 bp per side.
  - Break-even versus cash is the cost at which the net excess mean reaches zero.
  - Break-even versus buy-and-hold is the cost at which the overnight excess Sharpe equals buy-and-hold's.
  - The cost is a constant daily drag, so both break-evens have closed-form answers.
- **No free parameters.** In-sample (1994-2009) is where the hypothesis is checked. 2010-2026 is out of sample.
- **Significance tests:**
  - Newey-West t of the daily overnight net excess return at each cost.
  - Paired stationary bootstrap of the Sharpe difference versus buy-and-hold, gross and at 1 bp.
  - NW t of the overnight minus intraday difference.

## Results (Sharpe in excess of T-bills)

| | SPY IS 1994-2009 | **SPY OOS 2010-2026** | QQQ OOS | IWM OOS |
|---|---|---|---|---|
| Buy & hold CAGR / Sharpe | 7.5% / 0.28 | **13.8% / 0.75** | 18.1% / 0.83 | 10.6% / 0.50 |
| Overnight gross CAGR / Sharpe | 11.0% / 0.71 | **9.1% / 0.71** | 13.0% / 0.90 | 13.4% / 0.89 |
| Overnight 1 bp/side | 5.6% / 0.23 | **3.7% / 0.25** | 7.4% / 0.50 | 7.8% / 0.51 |
| Overnight 2 bp/side | 0.4% / −0.25 | −1.4% / −0.21 | 2.2% / 0.11 | 2.5% / 0.14 |
| Overnight 5 bp/side | −13.7% / −1.68 | −15.2% / −1.60 | −12.2% / −1.07 | −11.9% / −1.00 |
| Intraday gross (incl. overnight interest) | 0.3% / −0.10 | 5.9% / 0.39 | 6.2% / 0.35 | −0.9% / −0.05 |
| NW t, overnight net excess: gross / 1 bp | 3.36 / 1.09 | **3.13 / 1.10** | 4.18 / 2.35 | 3.81 / 2.20 |
| Sharpe overnight − B&H: gross (p) | +0.43 (0.03) | −0.04 (0.59) | +0.07 (0.37) | +0.39 (0.02) |
| Sharpe overnight − B&H: 1 bp (p) | −0.05 (0.59) | **−0.50 (0.997)** | −0.33 (0.96) | +0.02 (0.46) |
| Break-even bp/side, vs cash / vs B&H | 1.48 / 0.89 | **1.54 / −0.08** | 2.28 / 0.17 | 2.36 / 1.04 |
| Overnight − intraday, gross daily (NW t) | +5.1 bp (2.71) | +1.7 bp (1.13) | +2.9 bp (1.61) | +5.7 bp (3.00) |

- **The overnight gap shrank for SPY after 2009.** In-sample, the intraday leg lost 3.2%/yr gross and the overnight leg made 11.0%. Out of sample, both legs made money (9.1% and 4.3% price legs), and overnight beat intraday in 11 of 17 calendar years. For QQQ it was 13 of 17 and for IWM 14 of 17.
- **QQQ and IWM in-sample** start at their listing dates, 1999-03 and 2000-05. Their in-sample numbers are in `run_output.txt`.

## Caveats

- **Execution.** The strategy assumes you trade exactly at Yahoo's open and close, which are the opening and closing auction prints.
  - At small size, the spread cost on SPY auctions is near zero. Real costs are commissions, exchange auction fees and the SEC fee on sells (about 0.3 bp today).
  - That puts realistic per-side costs at roughly 0.3 to 1 bp, which is right at the break-even.
  - At any realistic size, the strategy captures only part of the premium, with twice-daily operational risk and no tax deferral.
- **Data quality.** In 1993-94, about 10-14% of SPY's Yahoo opens equal the prior close. That is a stale-open artifact, and it understates overnight returns on those days. It is negligible after 1998.
- **Dividends** are credited at the open on the ex-date rather than reinvested at the close. The difference is no more than a few 1e−5 a day.
