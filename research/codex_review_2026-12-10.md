# Codex review, 2026-12-10

**Nothing currently qualifies as a LIVE CANDIDATE.** The best next steps are to repair the research accounting, preserve reproducible evidence, and build a small paper-trading runtime around a frozen monthly SPY rule.

Read-only review completed; `.env` was untouched. Four existing VIX tests passed through isolated, in-memory execution. Targeted reproductions below exposed failures those tests miss. I avoided the full suite because it writes databases and CSVs ([example](../tests/test_real_aapl.py:24)).

**1. Correctness bugs**

“VERIFIED” means demonstrated in memory or directly established by code inspection; it does not imply every saved result was recomputed.

| Severity/status | Finding and concrete effect |
|---|---|
| **Critical — VERIFIED, inspection** | **VIX strategies use the completed signal-day close as their entry price.** Signals incorporate that close, then entries execute at it without delay. This assumes unavailable execution information and distorts attainable returns. [Signal](../research/vix_mean_reversion/analyzer.py:27), [execution](../research/vix_mean_reversion/backtest_engine.py:229). |
| **Critical — VERIFIED** | **Spot VIX returns are not executable instrument returns.** The engine shorts `CLOSE` directly; VIX itself is untradable. Futures/ETFs introduce materially different returns. [Caller](../research/vix_mean_reversion/agent_strategy_backtests.py:43), [Cboe](https://www.cboe.com/tradable-products/volatility-trading/). |
| **High — VERIFIED, reproduction** | **Cooldown D is broken.** With H=3 and cooldown=10, signals at indices 0 and 4 both enter. Once flat, the engine forgets the cooldown. Saved “D” results therefore implement a different strategy from the demo. [Engine](../research/vix_mean_reversion/backtest_engine.py:74), [demo filter](../research/vix_mean_reversion/demo_strategy.py:49). |
| **High — VERIFIED, reproduction** | **Significance gates are mathematically degenerate.** Return permutations preserve Sharpe and compounded return. My 500-shuffle run produced null SD **4.32×10⁻¹⁶**; reported p-values/rankings measure floating-point differences, not edge. [Permutation](../backtester/stats.py:123), [Monte Carlo](../backtester/stats.py:177). |
| **High — VERIFIED, inspection** | **Macro vintage leakage.** `fred()` explicitly loads current-vintage history; shifting observations one month cannot recover historical releases or publication delays. Signal changes can use revisions unavailable then. [Loader](../experiments/macro_growth_trend/macro_data.py:30), [lag](../experiments/macro_growth_trend/backtest.py:55). Use [ALFRED vintages](https://fred.stlouisfed.org/docs/api/fred/alfred.html). |
| **High — VERIFIED, inspection** | **Tail-hedge accounting is invalid.** Dividend-generated orders receive no dividend cash credit; the initial SVOL purchase consumes its cash. Cash sharing is omitted, creating separate column budgets. VIXY dividends also use the wrong `buy_shares` variable. [Loop](../experiments/svol_vixy_tailhedge.py:69), [portfolio](../experiments/svol_vixy_tailhedge.py:109), [default](../.venv/Lib/site-packages/vectorbt/_settings.py:511). |
| **High — VERIFIED design; contamination SUSPECTED** | **Cache identity omits vendor and adjustment mode.** Adjusted/raw requests share ticker/date/interval records, so results can depend on previous runs. [Lookup](../scraper/setup.py:99), [key](../scraper/utils/build_db.py:66). |
| **High — VERIFIED, reproduction** | **Missing prices borrow future information.** Interpolation/backfill transformed `[100, missing, 120]` into `[100,110,120]`. This invents tradable observations. [Yahoo cleaner](../scraper/api_clients/YFinance.py:89). |
| **High — VERIFIED, inspection/calculation** | **Pairs accounting normalizes drift by gross exposure instead of equity.** If both legs rise 10%, a +0.5/−0.5 book appears unchanged, omitting 10% rebalance turnover. Net costs and compounded equity require an actual cash/share ledger. [PnL](../experiments/sndk_mu_pairs/backtest.py:166). |
| **High — VERIFIED, source/calculation** | **Vectorbt annualization overstates equity Sharpe.** Default year length is 365 days: daily trading-row Sharpe is inflated **20.35%** versus 252; five-minute regular-session Sharpe approximately **131%**. Macro/pairs custom 252-based metrics avoid this particular bug. [Default](../.venv/Lib/site-packages/vectorbt/_settings.py:401), [intraday caller](../models/daily_model/daily_base.py:66). |
| **Medium — VERIFIED** | **Labels/boundaries:** final next-bar label becomes false/0 instead of missing; reproduced on `[100,101,102]`. Splits lack label-horizon purging; VIX ML’s ten-day targets can cross its training cutoff. Actual affected VIX events remain **SUSPECTED**. [Stock labels/split](../models/daily_model/xgboost/xgboost_model.py:35), [VIX targets/split](../research/vix_mean_reversion/ml_extension.py:45). |
| **Medium — VERIFIED** | **Metrics/alignment:** alpha/beta uses underlying prices rather than portfolio returns; multi-ticker prices retain the first ticker’s calendar, reproduced with staggered histories. Drawdown `[-10%,+1%]` incorrectly returned **0%**. [Alpha](../backtester/backtester.py:242), [alignment](../backtester/backtester.py:50), [drawdown](../backtester/stats.py:61). |

Additional verified defects: raw-price SQL fails on unquoted `ADJ CLOSE`—reproduced with in-memory SQLite ([insert](../scraper/utils/build_db.py:77)); options deduplication excludes `FETCH_DATE`, discarding subsequent daily snapshots ([key](../scraper/utils/build_db.py:220)). **Survivorship is SUSPECTED** for historical universe studies using today’s scraped S&P constituents; I found no demonstrated affected portfolio ([universe](../experiments/getsnp500.py:18)).

**2. Strategy verdicts**

Saved figures below are evidence artifacts, subject to the defects above.

| Strategy | Verdict and evidence |
|---|---|
| Macro growth–trend AND | **NEEDS WORK.** After-cost OOS CAGR **11.37%**, Sharpe **0.735**, drawdown **−33.72%**, versus SPY **13.85% / 0.846 / −33.72%**. OOS timing-null **p=1.0**. [Results](../experiments/macro_growth_trend/results/table_spy.csv:10), [null](../experiments/macro_growth_trend/results/robustness.json:9). |
| Trend-only / growth-only | **NEEDS WORK / DROP.** OOS CAGR **6.86% / 7.75%**, Sharpe **0.574 / 0.572**; both trail SPY substantially. [Results](../experiments/macro_growth_trend/results/table_spy.csv:11). |
| SNDK/MU daily reversal | **NEEDS WORK; strongest research lead.** Walk-forward OOS arithmetic annual net **28.6%**, Sharpe **1.645**, drawdown **−10.0%**, **37 trades**; selection-inclusive placebo p=.01, only 100 simulations. Requires shorting and accounting repair. [Output](../experiments/sndk_mu_pairs/run_output.txt:87), [placebo](../experiments/sndk_mu_pairs/results/summary.json:74). |
| Other pairs variants | **Hourly price: NEEDS WORK**, WF Sharpe **1.534**, nine trades, p=.075. **DROP** daily/hourly cumulative-residual, daily price, hourly reversal: WF Sharpes **.363/.196/.154/−4.393**. Fixed-beta cumulative-residual OOS Sharpes **−.644/−.769**. [WF](../experiments/sndk_mu_pairs/run_output.txt:89), [fixed beta](../experiments/sndk_mu_pairs/run_output_2026.txt:13). |
| Box-financed SVOL | **DROP.** OOS return **1.06%**, Sharpe **.35**. Full drawdown **−65.59%**; full CAGR **11.31%**, below SPY’s **12.60%**, even though SPY excludes dividends. Financing is modeled, not historical executable boxes. [Output](../experiments/box_spread_svol/run_output.txt:14), [OOS](../experiments/box_spread_svol/run_output.txt:66), [benchmark](../experiments/box_spread_svol/box_spread_svol_backtest.py:262). |
| VIX-spike short VIX / long SPY / short SPY | **DROP all three.** Costed test returns **−40.53% / −6.33% / −17.09%**. The report’s favorable long-SPY conclusion contradicts its results. [JSON](../research/vix_mean_reversion/results/strategy_backtests.json:19), [claim](../research/vix_mean_reversion/research_report.md:240). |
| VIX ML | **DROP current models.** OOS R²: Ridge **−.0225**, RF **−.1318**, XGB **−.0559**, 150 test events; no trading evidence. [Results](../research/vix_mean_reversion/results/ml_predictions.json:2). |
| SVOL/VIXY tail hedge | **NEEDS WORK:** broken accounting; no saved validated OOS performance. [Implementation](../experiments/svol_vixy_tailhedge.py:109). |
| MA demos, stock XGB, feature bins | **NEEDS WORK:** no saved after-cost OOS portfolio evidence. MA examples omit costs; XGB reports classification scores; quantile bins use the entire sample. [MA](../experiments/test_aapl_backtest.py:73), [XGB](../models/daily_model/xgboost/xgboost_model.py:72), [bins](../research/evaluate_features.py:52). |
| “VIX contango/backwardation” | **DROP placeholder:** actually AAPL/MSFT MA crossover; no term-structure strategy. [Code](../experiments/vix_contago_backwardation.py:21). |
| Silver opening spike / conversion-rate scanner | **NEEDS WORK:** saved artifacts contain **34 observations / 2,584 quote calculations**, verified by parsing; neither establishes executable after-cost OOS returns. Silver measures hindsight maximum highs; conversions use mids/stale lasts. [Silver](../experiments/silver_trade/futures.py:105), [conversion](../experiments/find_implied_intrest.py:117). |

Multiple testing is substantial: **192** basic pairs configurations, **24** VIX configurations per asset, and **70** initial event-study comparisons, before additional variants. Counts follow the code grids. Family selection remains uncorrected; pairs results do not establish matched buy-and-hold superiority. [Pairs grid](../experiments/sndk_mu_pairs/backtest.py:68), [VIX grid](../research/vix_mean_reversion/backtest_engine.py:276), [events](../research/vix_mean_reversion/agent_event_study.py:38).

**3. Live fit**

For **paper engineering**, use the macro experiment’s **trend-only SPY/cash** variant: after each completed month, hold SPY when its adjusted month-end close is at least its trailing ten-month average; otherwise cash. Existing execution assumes the next trading day’s close ([rule](../experiments/macro_growth_trend/backtest.py:62), [execution](../experiments/macro_growth_trend/backtest.py:90)). Ten monthly closes fit easily in stdlib memory.

Use historical daily **SIP** bars after the delay, explicitly adjusted; reconstruct completed months. Free realtime **IEX is one exchange**, so its close can change signals. Historical SIP is available with `end` at least 15 minutes old. [Feed FAQ](https://docs.alpaca.markets/us/docs/market-data-faq), [adjustments](https://docs.alpaca.markets/us/reference/stockbars).

The AND variant additionally needs actual published unemployment releases from outside Alpaca. Cash also differs from the backtest’s synthetic T-bill return; fractional `day` execution differs from next-close fills. These changes require retesting.

**4. Alpaca facts — checked December 10, 2026**

- **Authentication:** `APCA-API-KEY-ID` and `APCA-API-SECRET-KEY`. Separate credentials for paper/live; bases `https://paper-api.alpaca.markets` and `https://api.alpaca.markets`; data uses `https://data.alpaca.markets`. [Authentication](https://docs.alpaca.markets/us/docs/authentication).
- **Endpoints:** GET `/v2/account`, `/v2/positions`, `/v2/orders`; POST `/v2/orders`; GET `/v2/clock`, `/v2/calendar?start=…&end=…`. Calendar includes early closures. [Account/orders](https://docs.alpaca.markets/us/changelog/2026-10-09-schema-types-671f3d4), [positions](https://docs.alpaca.markets/us/reference/getallopenpositions), [clock](https://docs.alpaca.markets/us/v1.4.2/reference/getclock-1), [calendar](https://docs.alpaca.markets/us/v1.4.2/reference/getcalendar-1).
- **Idempotency:** duplicate `client_order_id` submissions are rejected; query `/v2/orders:by_client_order_id?client_order_id=…`. Persist deterministic IDs before submission. A timeout means uncertain submission, requiring reconciliation. [Duplicate behavior](https://docs.alpaca.markets/us/docs/alpacas-cli), [timeout guidance](https://docs.alpaca.markets/us/docs/working-with-orders).
- **Fractional/notional:** eligible assets start at $1; check `fractionable`; specify `qty` **or** `notional`. USD notional supports two decimals, quantity nine; fractional short sales unsupported. Use market/`day` initially: fractional guide and order reference disagree about broader type support. [Fractional guide](https://docs.alpaca.markets/us/docs/fractional-trading), [order reference](https://docs.alpaca.markets/us/reference/postorder).
- **TIF:** fractional orders support `day`, not `opg`/`cls`. Whole-share auction orders have documented rejection windows after **09:28 / 15:50 ET** until 19:00; current tables mark auction access as requiring sales contact. Confirm entitlement. [Order/TIF documentation](https://docs.alpaca.markets/us/docs/orders-at-alpaca).
- **PDT:** Alpaca says PDT designation, trade counts and $25,000 restriction were removed **June 4, 2026**. Intraday margin/buying-power checks replace them; $2,000 remains the leverage threshold. Avoid obsolete PDT fields. [Alpaca migration](https://alpaca.markets/blog/finra-retires-the-pdt-rule-introducing-alpacas-new-intraday-margin-framework/).
- **Limits:** published retail trading limit **200 requests/minute/account**, with 429 throttling. Basic data: **200 historical calls/minute**, **30 equity streaming symbols**, history since 2016; generally one streaming connection. [Trading limit](https://alpaca.markets/support/usage-limit-api-calls), [data plans](https://docs.alpaca.markets/us/docs/about-market-data-api), [connections](https://docs.alpaca.markets/us/v1.4.2/docs/streaming-market-data).
- **Paper limitations:** dividends, borrow fees, regulatory fees and realistic execution frictions are not fully simulated. SVOL paper returns especially need independent accounting. [Paper specification](https://docs.alpaca.markets/us/docs/paper-trading).

**5–6. Top ten roadmap, ordered by value/effort**

1. **High/low:** replace contradictory report conclusions with result-derived verdicts.
2. **High/medium:** repair cooldown, timing, cash/share accounting, annualization and metric baselines.
3. **High/medium:** version immutable datasets by vendor/feed/adjustment; prohibit future fills; preserve option snapshots.
4. **High/medium:** rerun frozen rules with matched total-return benchmarks, realistic cash returns and costs.
5. **High/medium:** use ALFRED, purged splits, block resampling and a complete trial ledger; reserve fresh evaluation data.
6. **High/low:** create `live/` with pure stdlib signal functions and REST transport; exclude research imports and heavy dependencies.
7. **High/medium:** persist order intents in SQLite; reconcile positions/open orders/fills after restarts and timeouts.
8. **High/low:** enforce paper default, symbol allowlist, no shorts/leverage, exposure caps and stale-data rejection.
9. **High/medium:** add offline regression fixtures for the reproduced bugs plus partial fills, duplicate runs, holidays and corporate actions. Existing CI only fetches options ([workflow](../.github/workflows/fetch-options.yml:33)).
10. **High/medium:** deploy the minimal paper service under systemd with bounded logs, health reporting and research/live signal-parity checks; require a fresh evidence review before live funding.