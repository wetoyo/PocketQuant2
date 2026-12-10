# Graph Report - PocketQuant2  (2026-12-10)

## Corpus Check
- 109 files · ~55,716 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .csv 1, .example 1)

## Summary
- 799 nodes · 2192 edges · 29 communities (23 shown, 6 thin omitted)
- Extraction: 91% EXTRACTED · 9% INFERRED · 0% AMBIGUOUS · INFERRED: 195 edges (avg confidence: 0.89)
- Token cost: 224,816 input · 0 output

## Community Hubs (Navigation)
- VIX Mean-Reversion Research
- SNDK/MU Pairs Study
- Codex Review & Growth-Trend Study
- Significance Tests & Box-Spread Study
- Backtester Core
- Options Data Fetch & DynamoDB
- Framework Regression Tests
- Feature Evaluation
- Technical Indicators
- Live Trading Runner
- Live Trading Tests
- SQLite Price Cache
- Lookahead & Leakage Rules
- Data Pipeline Setup
- Price Scrapers & Cleaning
- Yahoo Client & Options Scan
- XGBoost Direction Models
- Robustness Rules & Checklist
- Agent Guides & Docs Index
- Growth-Trend Live Signal
- AlphaVantage Client
- Alpaca Order API
- XGBoost Test Fixtures
- Live Signal Tests
- Alpaca HTTP Client
- S&P 500 Ticker List
- Raw Table Readers

## God Nodes (most connected - your core abstractions)
1. `Backtester` - 40 edges
2. `Codex Review 2026-12-10 (bugs, verdicts, roadmap)` - 32 edges
3. `BaseSetup` - 27 edges
4. `main()` - 23 edges
5. `StockScraper` - 23 edges
6. `p_value_test()` - 22 edges
7. `compute_signals()` - 22 edges
8. `Backtest skill (SKILL.md)` - 22 edges
9. `monte_carlo()` - 20 edges
10. `build_features()` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Circular-shift random-timing null test` --semantically_similar_to--> `timing_test()`  [INFERRED] [semantically similar]
  experiments/macro_growth_trend/README.md → backtester/stats.py
- `shift_null()` --semantically_similar_to--> `Timing test (position shift null)`  [INFERRED] [semantically similar]
  experiments/macro_growth_trend/backtest.py → .claude/skills/backtest/robustness.md
- `placebo()` --semantically_similar_to--> `Timing test (position shift null)`  [INFERRED] [semantically similar]
  experiments/sndk_mu_pairs/backtest.py → .claude/skills/backtest/robustness.md
- `Feature regime analysis (time of day, volatility)` --semantically_similar_to--> `split_regimes()`  [INFERRED] [semantically similar]
  instructions/evaluation_metrics.md → research/vix_mean_reversion/analyzer.py
- `bootstrap_confidence_interval()` --semantically_similar_to--> `Monte Carlo block bootstrap`  [INFERRED] [semantically similar]
  research/vix_mean_reversion/analyzer.py → .claude/skills/backtest/robustness.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Backtest skill end-to-end workflow** — claude_skills_backtest_preflight, claude_skills_backtest_setup, claude_skills_backtest_signals, claude_skills_backtest_execution, claude_skills_backtest_evaluation, claude_skills_backtest_robustness, claude_skills_backtest_walk_forward, claude_skills_backtest_checklist [EXTRACTED 1.00]
- **Lookahead-bias prevention system** — instructions_rules_look_ahead_rule, instructions_gotchas_feature_shift, instructions_gotchas_structural_leakage_test, instructions_data_pipeline_gap_filling_rule, instructions_machine_learning_chronological_split, scraper_utils_feature_builder_build_features, models_daily_model_xgboost_tests_test_leakage_test_no_future_leakage [EXTRACTED 1.00]
- **Live trading flow on the Pi** — live_readme_pi_deployment, live_run, live_growth_trend_signal, live_alpaca_alpaca, live_readme_live_controls, live_readme_dedicated_account_rule [EXTRACTED 1.00]
- **Researched strategies and their verdicts** — experiments_box_spread_svol_readme_verdict, experiments_macro_growth_trend_readme_verdict, experiments_sndk_mu_pairs_readme_verdict, research_codex_review_2026_12_10_verdict_vix_spike, research_codex_review_2026_12_10_verdict_vix_ml, research_codex_review_2026_12_10_verdict_svol_vixy [INFERRED 0.95]
- **Valid timing significance tests vs the degenerate permutation bug** — research_codex_review_2026_12_10_degenerate_significance_tests, experiments_macro_growth_trend_readme_circular_shift_null, experiments_sndk_mu_pairs_readme_residual_placebo, backtester_stats_timing_test [INFERRED 0.95]
- **Open defects invalidating VIX strategy backtests** — research_codex_review_2026_12_10_vix_same_close_entry, research_codex_review_2026_12_10_spot_vix_untradable, research_codex_review_2026_12_10_cooldown_d_broken, research_codex_review_2026_12_10_vix_ml_unpurged_split, research_vix_mean_reversion_research_report_long_spy_post_spike, research_vix_mean_reversion_research_report_short_vix [INFERRED 0.95]

## Communities (29 total, 6 thin omitted)

### Community 0 - "VIX Mean-Reversion Research"
Cohesion: 0.08
Nodes (39): Bug: VIX cooldown treatment D forgets cooldown once flat (open), Codex verdict: drop VIX ML, Codex verdict: drop all VIX-spike strategies; report's long-SPY claim contradicts its results, Bug: VIX ML 10-day targets can cross the train cutoff (no purging) (open), Bug: VIX strategies enter at the same close that generates the signal (open), main(), engineer_features_local(), main() (+31 more)

### Community 1 - "SNDK/MU Pairs Study"
Cohesion: 0.06
Nodes (49): exposure(), main(), metrics(), placebo(), placebo_wf(), pnl(), predictive(), residuals() (+41 more)

### Community 2 - "Codex Review & Growth-Trend Study"
Cohesion: 0.05
Nodes (38): monte_carlo(), alpha_beta(), known_unrate(), main(), metrics(), monthly_strategy(), run_daily(), shift_null() (+30 more)

### Community 3 - "Significance Tests & Box-Spread Study"
Cohesion: 0.07
Nodes (35): _block_sample(), _extract_returns(), _max_drawdown(), _mean_block(), _metric_fn(), row(), _null_result(), p_value_test() (+27 more)

### Community 4 - "Backtester Core"
Cohesion: 0.08
Nodes (26): Backtester, Backtest skill step 6: evaluation, Backtest skill steps 1-3: setup, run_aapl_backtest(), run_multi_ticker_backtest(), run_multi_ticker_backtest(), Signal/price date alignment, Adaptive-window alpha/beta (+18 more)

### Community 5 - "Options Data Fetch & DynamoDB"
Cohesion: 0.06
Nodes (32): count_records_by_ticker(), delete_ticker_records(), get_all_tickers(), main(), _batch_write(), flatten_options_data(), main(), read_tickers() (+24 more)

### Community 6 - "Framework Regression Tests"
Cohesion: 0.12
Nodes (14): periods_per_year(), _FakePandas, make(), noise(), prices(), test_alpha_beta_measures_the_portfolio(), test_gaps_never_use_future_prices(), test_monte_carlo_varies_sharpe_and_keeps_actual_row() (+6 more)

### Community 7 - "Feature Evaluation"
Cohesion: 0.12
Nodes (8): Feature evaluation: monotonicity, decay, regimes, Quantile binning and monotonicity, Feature regime analysis (time of day, volatility), Signal decay: Fragile vs Realistic, Workflow: evaluate a feature's signal, FeatureEvaluator, run_evaluation_system(), result_features_test()

### Community 8 - "Technical Indicators"
Cohesion: 0.13
Nodes (10): Technical indicator feature set, Workflow: add a technical indicator, compute_atr(), compute_bollinger_bands(), compute_macd(), compute_moving_averages(), compute_returns(), compute_rsi() (+2 more)

### Community 9 - "Live Trading Runner"
Cohesion: 0.12
Nodes (18): deploy.sh script, Live trading (Alpaca) README, Dedicated Alpaca account / ALPACA_MAX_DOLLARS rule, Growth-trend rule (SPY, or BIL when unemployment rises and SPY < 10-month average), Live controls: HALT file, stop timer, trades.jsonl log, Alpaca live trader (paper by default, not deployed), Pi deployment (deploy.sh + pocketquant-live.timer), buy_amount() (+10 more)

### Community 10 - "Live Trading Tests"
Cohesion: 0.13
Nodes (17): do_cycle(), FakeClient, http_error(), scripted(), test_bad_cap_refuses(), test_cap_limits_the_buy_and_never_tops_up(), test_dry_run_places_nothing(), test_first_buy_then_nothing() (+9 more)

### Community 11 - "SQLite Price Cache"
Cohesion: 0.13
Nodes (15): DB cache-bypass logic (skip API if range cached, 1-day buffer), market_data.db schema: table per ticker, PK (DATE, INTERVAL), options_data.db schema and dedup key, Gotcha 3: SQLite write locks (fixed with try/finally), Gotcha 4: tickers must be uppercase, Gotcha 5: weekend options FETCH_DATE back-dated to Friday, Bug: price cache key omits vendor and adjustment mode (fixed 2026-12-10), create_or_connect_db() (+7 more)

### Community 12 - "Lookahead & Leakage Rules"
Cohesion: 0.14
Nodes (11): Backtest skill step 4: signals, Gotcha 8: structural leakage test (failure = real lookahead bug), Test suite summary, Model validation test suite, Next-bar direction target label, XGBoost direction-classifier pipeline, test_target_definition(), test_feature_shift() (+3 more)

### Community 13 - "Data Pipeline Setup"
Cohesion: 0.12
Nodes (3): BaseSetup, test_aapl_fetch(), TestScraperRefactor

### Community 14 - "Price Scrapers & Cleaning"
Cohesion: 0.16
Nodes (4): BaseSetup -> Backtester inheritance model, Data flow: API -> SQLite -> memory -> features -> consumers, fill_gaps(), filter_data()

### Community 15 - "Yahoo Client & Options Scan"
Cohesion: 0.16
Nodes (8): main(), read_tickers(), analyze_options_for_ticker(), calculate_implied_interest_rate(), main(), main(), StockScraper, test_missing_open_does_not_see_its_own_close()

### Community 16 - "XGBoost Direction Models"
Cohesion: 0.14
Nodes (8): test_auc_not_random(), test_probability_distribution(), test_return_feature_direction(), main(), prepare_data(), train_model(), Codex verdict: MA demos, stock XGB, feature bins need work (no after-cost OOS evidence), test_last_label_is_missing_not_down()

### Community 17 - "Robustness Rules & Checklist"
Cohesion: 0.22
Nodes (12): Backtest skill: final checklist, Backtest skill step 0: preflight, Backtest skill step 7: robustness, Monte Carlo block bootstrap, P-value test (mean return > 0; < 0.05), Parameter sensitivity analysis, Timing test (position shift null), Backtest skill step 8: walk-forward (+4 more)

### Community 18 - "Agent Guides & Docs Index"
Cohesion: 0.24
Nodes (11): Venv rule (.agent/rules/venv.md), Run everything through .venv Python, Backtest skill step 5: execution, Backtest skill (SKILL.md), Event-driven execution (from_orders), Signal-driven execution (from_signals), Template: event-driven dividend reinvestment, Template: MA crossover backtest (+3 more)

### Community 19 - "Growth-Trend Live Signal"
Cohesion: 0.23
Nodes (7): add_months(), DataError, fetch_unrate(), known_unrate(), month_ends(), parse_unrate(), signal()

### Community 20 - "AlphaVantage Client"
Cohesion: 0.17
Nodes (3): TestAlphaVantage, AlphaVantage throttle (5 requests/min), StockScraperAV

### Community 22 - "XGBoost Test Fixtures"
Cohesion: 0.33
Nodes (7): df(), feature_cols(), model_results(), probs_test(), X_test(), X_train(), y_test()

### Community 23 - "Live Signal Tests"
Cohesion: 0.39
Nodes (8): decide(), bars_for(), test_ignores_an_unrate_print_published_after_the_decision(), test_incomplete_prices_refuse(), test_leaves_stocks_only_when_both_are_bad(), test_matches_the_backtest_signal(), test_one_missing_print_is_carried_forward_but_two_refuse(), unrate_for()

## Ambiguous Edges - Review These
- `Gotcha 2: features are pre-shifted 1 bar, never shift again` → `Template: XGBoost strategy (stale: double-shifts features)`  [AMBIGUOUS]
  instructions/examples.md · relation: conceptually_related_to

## Knowledge Gaps
- **1 isolated node(s):** `Documentation and reproducibility (trade log, env specs)`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 226 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Backtester` connect `Backtester Core` to `SNDK/MU Pairs Study`, `Codex Review & Growth-Trend Study`, `Significance Tests & Box-Spread Study`, `Framework Regression Tests`, `Technical Indicators`, `Data Pipeline Setup`, `Price Scrapers & Cleaning`, `Agent Guides & Docs Index`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `Backtester` (e.g. with `load_data()` and `main()`) actually correct?**
  _`Backtester` has 7 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Documentation and reproducibility (trade log, env specs)` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `VIX Mean-Reversion Research` be split into smaller, more focused modules?**
  _Cohesion score 0.07888697647733792 - nodes in this community are weakly interconnected._
- **Why does `run_evaluation_system()` connect `Feature Evaluation` to `VIX Mean-Reversion Research`, `Data Pipeline Setup`?**
  _High betweenness centrality (0.045) - this node is a cross-community bridge._
- **Should `SNDK/MU Pairs Study` be split into smaller, more focused modules?**
  _Cohesion score 0.060350877192982454 - nodes in this community are weakly interconnected._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Gotcha 2: features are pre-shifted 1 bar, never shift again` and `Template: XGBoost strategy (stale: double-shifts features)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._