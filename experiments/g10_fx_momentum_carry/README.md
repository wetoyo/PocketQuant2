# G10 FX carry and momentum vs USD

Monthly long/short strategies across USD and 9 G10 currencies (EUR, JPY, GBP, CAD, CHF, AUD, NZD, SEK, NOK). All data comes from FRED.

Run: `python experiments/g10_fx_momentum_carry/backtest.py` (about 15 s). It prints the output saved in `run_output.txt` and writes `results/results.json`.
Data: FRED daily FX (H.10 noon rates) and OECD monthly 3-month interbank rates, keyless. They are cached under `experiments/ideas_lib/data/fred/`. Code is in `experiments/ideas_lib/fx.py` and is tested by `tests/test_ideas_lib.py`.

## Method

- **Returns.** Monthly spot is the last daily rate of the month, as USD per unit of foreign currency. The return from being long a currency and short USD through a 1-month forward is the spot return plus the rate differential (covered interest parity). The previous month's average rate differential accrues each month.
- **Rates.** OECD IR3TIB01 3-month interbank rates.
  - For JPY before 2002, CHF before 1999 and GBP after Jan 2026, I fill in OECD call-money rates (IRSTCI01).
  - EUR uses the German 3-month interbank rate.
  - A missing print is carried forward for at most 2 months.
- **Universe.** USD plus 8 currencies from 1987. EUR joins in 1999. I did not use DEM before 1999 because FRED's DEM series (EXGEUS) is a monthly average, and averaged prices create fake momentum.
- **Signals.** The decision at the end of month t uses spot through t and rates through month t−1, which builds in a one-month publication lag. Positions are held over month t+1.
- **Strategies:**
  - XS carry: the top 3 / bottom 3 of the 10 currencies by rate differential, with USD ranked at 0. This is the convention and was not tuned.
  - XS momentum: top 3 / bottom 3 by trailing L-month carry-inclusive return.
  - TS momentum: the sign of each currency's own trailing return, 1/N weight each.
  - A 50/50 mix of carry and XS momentum.
- **Lookback choice, in-sample only (1987-01 to 2009-12).** L was chosen from {1, 3, 6, 12} by net Sharpe: L = 3 for XS momentum and L = 1 for TS momentum. **Out of sample: 2010-01 to 2026-11.** In total, 10 configurations were looked at in-sample and 4 were carried out of sample.
- **Costs.** 5 bp per unit of spot turnover, plus 1 bp per month per unit of gross exposure for rolling the forward.
- **Significance tests:**
  - Newey-West t-stat of the mean monthly net return.
  - The repo's `p_value_test`.
  - A random 3-long/3-short placebo over the same available currencies (2000 draws, before costs).
  - Alpha versus an equal-weight long-G10/short-USD basket.
  - Bonferroni correction across the 4 out-of-sample strategies.

## Results (net excess returns; Sharpe of excess returns; no T-bill income on collateral)

| Strategy | IS 1987-2009 Sharpe / CAGR / MaxDD | OOS 2010-2026 Sharpe / CAGR / MaxDD | OOS NW t (one-sided p) | OOS placebo p | OOS alpha vs short-USD (t) |
|---|---|---|---|---|---|
| XS carry | 0.73 / 5.8% / −30.6% | **0.16 / 0.8% / −19.4%** | 0.76 (0.22; Bonferroni 0.89) | 0.26 | 1.4% (1.08) |
| XS momentum L=3 | 0.34 / 2.5% / −21.3% | **−0.60 / −4.2% / −59.1%** | −2.63 (1.00) | 0.95 | −4.2% (−2.63) |
| TS momentum L=1 | 0.61 / 3.4% / −13.5% | **−0.39 / −2.4% / −33.7%** | −1.69 (0.96) | – | −2.2% (−1.63) |
| 50/50 carry + XS mom | 0.71 / 4.4% / −19.1% | **−0.34 / −1.5% / −33.9%** | −1.44 (0.93) | – | −1.3% (−1.27) |
| Short-USD basket (benchmark) | 0.37 / 2.5% / −32.7% | −0.20 / −1.8% / −38.4% | −0.91 | – | – |

- **In-sample significance.** Carry was significant in-sample: NW t = 2.81, placebo p = 0.005, repo p = 0.005.
- **Other lookbacks, out of sample (information only).** Every momentum lookback was negative out of sample: XS Sharpe from −0.29 to −0.65, TS Sharpe from −0.17 to −0.39. Choosing L in-sample did not cause the failure.
- **Sub-periods.** Carry's out-of-sample Sharpe was 0.02 in 2010-2017 and 0.35 in 2018-2026. Momentum lost money in both halves.
- **Costs.** With zero spot cost, out-of-sample Sharpe is 0.17 for carry and −0.46 for XS momentum. Costs are not what killed momentum, even though it pays about 1.1%/yr in costs.

## Verdict: binned

- **G10 FX momentum, cross-sectional or time-series, has not worked since 2010.** It had a modest in-sample edge and is clearly negative out of sample: the XS momentum t-stat is −2.6.
- **G10 carry survived only barely.** Out of sample it had a Sharpe of 0.16, which is not significant, a 2008-style crash risk in-sample (−31% drawdown), and very little alpha over simply being short the dollar.
- **Nothing here is worth trading as a standalone sleeve.** This matches the published post-GFC decay of G10 FX premia.

## Caveats

- OECD rates are monthly averages, not month-end forward points, so the carry accrual is an approximation. The interbank fixings are also not exactly what dealers would quote.
- FRED shows current-vintage data. Interbank rates are market prices and are almost never revised.
- FX noon buying rates are not tradable closes.
- There is no short-USD leg cost beyond the stated bp, and no margin or collateral income. Add the T-bill rate to get a total return.
