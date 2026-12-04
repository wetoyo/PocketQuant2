# Beta-Hedged Pairs: SNDK / MU

**Question:** when SNDK strays from its beta-adjusted relation to MU, does it revert strongly enough to trade
profitably out of sample after costs?

**Answer: no for the hypothesis as stated.** The cumulative residual is not stationary, today's deviation does
not predict the next move, and the strategy loses money (net Sharpe −0.99 daily, −1.58 hourly; placebo p = 0.56
and 0.84). One side result, daily residual reversal, passes its placebo (p = 0.01) but not a multiple-testing
correction, so it is a lead to retest, not an edge.

Run: `.venv/Scripts/python experiments/sndk_mu_pairs/backtest.py`. Console output is saved in `run_output.txt`,
tables and plots in `results/`.

## Data

- SNDK has only traded regular-way since its spin-off from Western Digital on 2025-02-24, so the sample is short:
  448 daily bars (to 2026-12-03) and 3,114 hourly bars (to 2026-12-04).
- Daily prices come from the repo `Backtester` (yfinance, adjusted). Hourly prices come from yfinance 1h bars
  (adjusted), cached to `data/hourly.csv` because Yahoo only serves the trailing 730 days.
- The last hourly bar of each day is within −2.6% / +5.7% of the official daily close, because it is the last
  trade, not the closing auction. SPY and SOXX are used for the exposure checks.

## Method

- **Model:** rolling OLS on simple returns, `r_SNDK = a + b·r_MU + eps`. Parameters come from the window ending at
  t−1, so eps(t) is out of sample. `X(t) = Σ eps` is the cumulative residual.
- **Signals**, all computed from data up to bar t:
  - **cumres:** z of X over the trailing W bars (the hypothesis).
  - **reversal:** today's residual ÷ trailing residual std (short-term residual reversal).
  - **price:** z of the log-price spread `ln P_SNDK − c − h·ln P_MU` (conventional price pairs).
- **Book:** short SNDK and long b× in MU (or the reverse), scaled to $1 gross. Enter at |z| > entry, exit at
  |z| < exit.
- **Execution:** a signal at close t trades at close t+1, using the hedge ratio known at t. The hedge is rebalanced
  every bar.
- **Costs:** 10 bp per side per $ traded (5 bp fee + 5 bp slippage) on entries, exits, flips, hedge rebalancing and
  drift. Short borrow is 2%/yr on SNDK and 0.5%/yr on MU. Returns are per $1 gross; financing is ignored.
- **Fixed config:** W = 60 days, entry 2.0, exit 0.5, chosen before any results.
- **Walk-forward:** a grid of W ∈ {20, 40, 60, 90} days × entry ∈ {1, 1.5, 2, 2.5} × exit ∈ {0, 0.5}. It is
  re-selected each quarter on an expanding IS window by net Sharpe and traded the next quarter. OOS is 2026; costs
  of switching configs are charged.
- **Significance test (placebo):** shuffle the time order of SNDK's out-of-sample residuals, rebuild its price
  path, and rerun the whole pipeline (including the walk-forward grid search). This keeps MU, the beta path, the
  residual distribution and SNDK's drift, and removes only serial predictability.
  - The repo's `p_value_test` / `monte_carlo` shuffle the strategy's own returns, which leaves mean and std, and so
    Sharpe, unchanged. They cannot judge timing and are reported only for completeness.

## Results

### 1. The relation

| | Daily | Hourly |
|---|---|---|
| Full-sample beta | **1.06** (SE 0.06) | 1.03 |
| Correlation / R² | 0.78 / 0.61 | 0.76 / 0.58 |
| Annualised alpha (SNDK over b·MU) | +58% | |

- **Beta is about 1.06, not 1.2,** and it moves a lot:
  - 60-day rolling beta: 0.52–1.44.
  - Quarterly beta: 0.36 (2025Q1), 1.00, 1.08, 1.20, 1.23, 0.85, 1.35, 1.08.
  - 1.2 only describes late 2025 to early 2026 (`results/beta_stability.png`).
- Quarterly R² rose from 0.09 to 0.86 as SNDK became a memory-cycle stock.
- SNDK rose about 17× against about 8× for MU, so the residual has a large positive drift.

### 2. Stationarity of the raw cumulative residual (no rolling normalisation)

| Series | ADF p | KPSS p | AR(1) half-life |
|---|---|---|---|
| X, rolling OOS residual, daily | 0.46 | <0.01 (rejects stationarity) | 46 days |
| X, rolling OOS residual, hourly | 0.40 | <0.01 | 311 bars (~44 days) |
| X, full-sample static beta (in-sample) | 0.76 | <0.01 | 159 days |
| Log-price spread (in-sample) | 0.52 | 0.06 | 44 days |

Both tests agree that X is a random walk with drift, not a mean-reverting process. A 46-day "half-life" on a series
that fails ADF means nothing.

### 3. Does a deviation predict a reversal?

The test regresses the forward residual (t+2 … t+1+h) on z_t, with HAC t-stats. A reversal shows up as a negative
slope.

- **cumres:** the full-sample t-stat is +0.2 / +0.9 / +0.2 at 1 / 5 / 20 days, so there is no reversal. In the top
  z decile, SNDK keeps outperforming over the next 5 days (+4.4%, CI excludes 0; `results/predictive_deciles.png`).
  That is continuation, the opposite of the hypothesis.
- **reversal (daily):** residual autocorrelation is −0.02 at lag 1 and −0.10 / −0.07 / −0.09 at lags 2 / 3 / 5
  (Ljung-Box p = 0.044 at 5 lags). The 1-day slope has t = −1.8. This is weak short-horizon reversal.
- **reversal (hourly):** no autocorrelation (Ljung-Box p = 0.40–0.92).

### 4. Backtests (net of all costs)

| Strategy | Fixed config, full period: Sharpe | Max DD | Trades | Fixed, OOS 2026: Sharpe | Walk-forward OOS 2026: Sharpe (ann. net) | WF placebo p |
|---|---|---|---|---|---|---|
| Daily cumres (hypothesis) | **−0.99** | −45% | 5 | 0.70 | 0.36 (+9.7%) | 0.30 |
| Hourly cumres | **−1.58** | −56% | 4 | 0.01 | 0.20 (+5.0%) | – |
| Daily reversal | 0.37 | −7% | 25 | 0.75 | **1.65 (+28.6%)** | **0.01** |
| Hourly reversal | −3.45 | −28% | 110 | −3.61 | −4.39 | – |
| Daily price spread | −0.25 | −12% | 8 | −0.51 | 0.15 | – |
| Hourly price spread | 0.96 | −7% | 10 | 1.22 | 1.53 (+28.7%) | 0.075 |

Placebo p-values for the fixed configs (full period) are: daily cumres 0.56, hourly cumres 0.84, daily reversal
0.14, hourly reversal 0.98, daily price 0.59, hourly price 0.06.

- **Cumulative residual:**
  - In late 2025 it shorted SNDK into its rally and lost 45%. It held each trade 31 days on average and won 3 of
    5 trades.
  - It is mildly positive in 2026, but the placebo null does as well, and its own grid is positive in only 25% of
    configs.
  - Costs are not the problem: the gross Sharpe is −0.95.
- **Daily residual reversal:**
  - Holds about 1.7 days, is in the market 28% of the time and turns over about 80× a year (about 8%/yr in costs).
  - Net Sharpe is positive in 31 of 32 grid configs (`results/sensitivity_daily_reversal.csv`).
  - Against that:
    - The fixed config alone is not significant (p = 0.14).
    - The walk-forward always picks the grid edge (W = 90, entry 1.0).
    - 2025 IS was flat (−0.19 Sharpe).
    - The walk-forward p of 0.01 does not survive a correction for the 9 placebo tests (Bonferroni 0.0056).
- **Hourly reversal:** the gross Sharpe is already negative (−1.07). At 125× turnover, costs push it to −3.45.
- **Hourly price spread:**
  - It made almost all its money in the last two months (`results/equity_curves.png`) from 10 trades, and the 2025
    IS had 1 trade.
  - The placebo p is 0.06–0.075.
  - The daily version of the same idea loses.

### 5. Exposure (daily returns, HAC)

- The always-on hedged spread has SPY beta 0.09 (t 0.9) and SOXX beta 0.05 (t 1.1), with R² 0.005. Over this sample
  the MU hedge left little market or semiconductor-sector exposure.
- The strategies' factor betas are all |β| < 0.12 with t < 1.4 for SPY and SOXX alone. Their returns are not
  explained by SPY or SOXX.
- None of this guarantees neutrality later: the hedge targets MU, not the market, and beta swings of ±0.4 make the
  realised hedge noisy.

### 6. Costs, borrow and hedge rebalancing

For the daily cumres strategy, the net Sharpe moves from −0.95 with no costs to −1.01 at 20 bp/side, and to −1.01
with 10% SNDK borrow. Holding the entry hedge instead of rebalancing daily makes it worse (−1.39, max DD −69%).

## Verdict against the repo gates

| Gate | Daily cumres (hypothesis) | Daily reversal WF | Hourly price WF |
|---|---|---|---|
| OOS Sharpe > 1.0 | ✗ 0.36 | ✓ 1.65 | ✓ 1.53 |
| Significance (residual placebo) < 0.05 | ✗ 0.30 | ✓ 0.01 (✗ after multiple-test correction) | ✗ 0.075 |
| Sensitivity surface smooth / positive | ✗ 25% of configs > 0 | ✓ 97% > 0 | ✗ 47% > 0 |
| Walk-forward run | ✓ | ✓ | ✓ |

The primary hypothesis fails. Do not trade it. Daily residual reversal is the only thing worth a retest. It needs
the 2027 data as a true holdout and a fixed W = 90 / entry 1.0 rule chosen now, and it is fragile to costs
(about 8%/yr at 10 bp/side).

## 2026 only (exploratory)

`y2026.py` scores only 2026 bars (signals still warm up on late-2025 data). The cut was chosen after seeing the
results, so treat every p-value here as optimistic. The run also tests the original "SNDK ≈ 1.2 × MU" idea as a fixed
hedge with no alpha.

- **Relation:** beta 1.09 (SE 0.07), R² 0.69, correlation 0.83. The 60-day beta ranged 0.76–1.38. SNDK +241% vs
  MU +167%.
- **Stationarity:** the rolling-beta X is still a random walk (ADF p 0.86, KPSS rejects). The fixed b = 1.2 spread is
  the closest to stationary (ADF p 0.10 daily / 0.08 hourly, half-life about 17 days), but KPSS still rejects.

| Fixed config, 2026 only | Net Sharpe | Max DD | Trades | Placebo p | Grid configs > 0 (median Sharpe) |
|---|---|---|---|---|---|
| Daily cumres | 0.70 | −12% | 4 | 0.23 | 81% (0.36) |
| Daily cumres, b = 1.2 | −0.64 | −28% | 4 | 0.64 | 6% (−0.93) |
| Daily reversal | 0.75 | −5% | 15 | 0.18 | 97% (1.26) |
| Daily price spread | −0.51 | −12% | 7 | 0.67 | 28% (−0.38) |
| Hourly cumres | 0.01 | −22% | 3 | 0.49 | 88% (0.40) |
| Hourly cumres, b = 1.2 | −0.77 | −28% | 4 | 0.68 | 3% (−0.99) |
| Hourly reversal | −3.61 | −16% | 71 | 0.89 | 0% (−3.72) |
| Hourly price spread | 1.22 | −7% | 9 | 0.07 | 75% (0.76) |

- In 2026, cumulative-residual fading turns mildly positive across most settings, but no setting beats the
  shuffled-residual placebo at 5%. With 3–4 trades a year, it can't be told apart from luck.
- The fixed 1.2 hedge loses in almost every setting. With no alpha term, its spread carries SNDK's outperformance,
  so the rule keeps fading a trend. The fitted 2026 beta (1.09) is also below 1.2.
- Daily residual reversal and the hourly price spread stay the most consistent across settings, which matches the
  full-period results. Neither clears the placebo on its own.

## Caveats

- **Short sample:** under two years and one regime (the 2025–26 memory up-cycle and its Q4 2026 reversal). A 9-month
  IS window gives few trades, and every Sharpe here has a standard error of about 0.75.
- **Hourly execution:** next-bar-close execution on the last trade of the hour, with the same 10 bp cost as daily.
  Intraday spreads on SNDK may be wider.
- **Grid edge:** the walk-forward picks of W = 90 sit at the edge of the grid. Longer windows were not tested,
  because SNDK's history would leave almost no IS period.
- **No financing:** cash interest on short proceeds and margin is not modelled.
- **Placebo size:** the walk-forward placebos use 40–100 shuffles because of runtime. The smallest reportable p is
  0.01 to 0.025.
