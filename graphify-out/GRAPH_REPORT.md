# Graph Report - PocketQuant2  (2026-12-23)

## Corpus Check
- 178 files · ~118,198 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 15 file(s) not represented in the graph (top: (none) 11, .csv 1, .example 1)

## Summary
- 1605 nodes · 4495 edges · 92 communities (82 shown, 10 thin omitted)
- Extraction: 95% EXTRACTED · 5% INFERRED · 0% AMBIGUOUS · INFERRED: 218 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4a836396`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- analyzer.py
- SNDK/MU Pairs Study
- Codex Review & Growth-Trend Study
- box_spread_svol_backtest.py
- Backtester Core
- Options Data Fetch & DynamoDB
- test_framework_fixes.py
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
- sector_short_reversal/backtest.py
- Alpaca HTTP Client
- nw_tstat
- sector_momentum/backtest.py
- g10_fx_momentum_carry/backtest.py
- low_vol_sectors/backtest.py
- btc_hour_of_day/backtest.py
- metrics
- halloween_nasdaq/backtest.py
- classic_pairs/backtest.py
- cross_asset_tsmom/backtest.py
- pytest
- pandas
- gold_real_yield/backtest.py
- run_research.py
- pension_rebalance/backtest.py
- timing_test
- perf.py
- pathlib
- test_ideas_2026_12_17.py
- pre_holiday_nasdaq/backtest.py
- daily_rf
- p_value_test
- credit_spread_gate/backtest.py
- test_ideas_2026_12_13.py
- vol_managed_spy/backtest.py
- month_positions
- datetime
- simulate
- backtester.py
- ideas_lib/yahoo_chart.py
- test_ideas_2026_12_15.py
- periods_per_year
- fred
- SilverAnalysis
- Codex Review 2026-12-10 (bugs, verdicts, roadmap)
- btc_funding_contrarian/data.py
- trailing_vol
- write_options_to_db
- time
- fetch-options.yml
- steps
- VIX Shock Mean-Reversion Research Report
- Macro Growth-Trend Timing README
- Pre-holiday effect on the NASDAQ Composite
- Hour-of-day seasonality in BTC (Deribit BTC-PERPETUAL)
- Cross-asset time-series momentum: NASDAQ + 10y Treasury
- G10 FX carry and momentum vs USD
- Opening-gap fade on SPY, QQQ and IWM
- Gold timed by the 10-year TIPS real yield
- "Sell in May" / Halloween effect on the NASDAQ Composite
- Low-volatility anomaly across the 9 original sector SPDRs
- Overnight drift: SPY close-to-open vs open-to-close vs buy & hold
- Month-end stock/bond rebalancing reversal (SPY vs TLT)
- Sector momentum rotation (nine Select Sector SPDRs)
- Weekly short-term reversal across the nine sector SPDRs
- Term-spread duration timing: 10y Treasury only when the curve is steep
- 2s5s10s Treasury butterfly mean reversion (FRED constant-maturity yields)
- Volatility-managed SPY (Moreira-Muir)
- SVXY gated by the variance risk premium
- coordinate_research.py
- BTC variance risk premium from Deribit DVOL
- Three textbook pairs out of sample: EWA/EWC, GLD/GDX, KO/PEP
- stationary_indices
- serialize_series
- CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `metrics()` - 42 edges
2. `Backtester` - 40 edges
3. `fred()` - 38 edges
4. `daily_rf()` - 33 edges
5. `sharpe_diff_bootstrap()` - 32 edges
6. `p_value_test()` - 32 edges
7. `Codex Review 2026-12-10 (bugs, verdicts, roadmap)` - 32 edges
8. `cache_info()` - 29 edges
9. `nw_tstat()` - 29 edges
10. `BaseSetup` - 27 edges

## Surprising Connections (you probably didn't know these)
- `Feature regime analysis (time of day, volatility)` --semantically_similar_to--> `split_regimes()`  [INFERRED] [semantically similar]
  instructions/evaluation_metrics.md → research/vix_mean_reversion/analyzer.py
- `bootstrap_confidence_interval()` --semantically_similar_to--> `Monte Carlo block bootstrap`  [INFERRED] [semantically similar]
  research/vix_mean_reversion/analyzer.py → .claude/skills/backtest/robustness.md
- `placebo()` --semantically_similar_to--> `Timing test (position shift null)`  [INFERRED] [semantically similar]
  experiments/sndk_mu_pairs/backtest.py → .claude/skills/backtest/robustness.md
- `shift_null()` --semantically_similar_to--> `Timing test (position shift null)`  [INFERRED] [semantically similar]
  experiments/macro_growth_trend/backtest.py → .claude/skills/backtest/robustness.md
- `Circular-shift random-timing null test` --semantically_similar_to--> `timing_test()`  [INFERRED] [semantically similar]
  experiments/macro_growth_trend/README.md → backtester/stats.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Backtest skill end-to-end workflow** — claude_skills_backtest_preflight, claude_skills_backtest_setup, claude_skills_backtest_signals, claude_skills_backtest_execution, claude_skills_backtest_evaluation, claude_skills_backtest_robustness, claude_skills_backtest_walk_forward, claude_skills_backtest_checklist [EXTRACTED 1.00]
- **Live trading flow on the Pi** — live_readme_pi_deployment, live_run, live_growth_trend_signal, live_alpaca_alpaca, live_readme_live_controls, live_readme_dedicated_account_rule [EXTRACTED 1.00]
- **Lookahead-bias prevention system** — instructions_rules_look_ahead_rule, instructions_gotchas_feature_shift, instructions_gotchas_structural_leakage_test, instructions_data_pipeline_gap_filling_rule, instructions_machine_learning_chronological_split, scraper_utils_feature_builder_build_features, models_daily_model_xgboost_tests_test_leakage_test_no_future_leakage [EXTRACTED 1.00]
- **Researched strategies and their verdicts** — experiments_box_spread_svol_readme_verdict, experiments_macro_growth_trend_readme_verdict, experiments_sndk_mu_pairs_readme_verdict, research_codex_review_2026_12_10_verdict_vix_spike, research_codex_review_2026_12_10_verdict_vix_ml, research_codex_review_2026_12_10_verdict_svol_vixy [INFERRED 0.95]
- **Valid timing significance tests vs the degenerate permutation bug** — research_codex_review_2026_12_10_degenerate_significance_tests, experiments_macro_growth_trend_readme_circular_shift_null, experiments_sndk_mu_pairs_readme_residual_placebo, backtester_stats_timing_test [INFERRED 0.95]
- **Open defects invalidating VIX strategy backtests** — research_codex_review_2026_12_10_vix_same_close_entry, research_codex_review_2026_12_10_spot_vix_untradable, research_codex_review_2026_12_10_cooldown_d_broken, research_codex_review_2026_12_10_vix_ml_unpurged_split, research_vix_mean_reversion_research_report_long_spy_post_spike, research_vix_mean_reversion_research_report_short_vix [INFERRED 0.95]

## Communities (92 total, 10 thin omitted)

### Community 0 - "analyzer.py"
Cohesion: 0.17
Nodes (14): main(), main(), bootstrap_confidence_interval(), calculate_forward_returns(), calculate_newey_west_variance(), filter_signal_overlap(), get_stats_table(), split_regimes() (+6 more)

### Community 1 - "SNDK/MU Pairs Study"
Cohesion: 0.06
Nodes (54): exposure(), main(), metrics(), placebo(), placebo_wf(), pnl(), predictive(), residuals() (+46 more)

### Community 2 - "Codex Review & Growth-Trend Study"
Cohesion: 0.10
Nodes (17): alpha_beta(), known_unrate(), main(), metrics(), monthly_strategy(), run_daily(), shift_null(), switches() (+9 more)

### Community 3 - "box_spread_svol_backtest.py"
Cohesion: 0.18
Nodes (12): _max_drawdown(), row(), _sharpe(), _total_return(), alpha_beta(), fmt_pct(), load_data(), main() (+4 more)

### Community 4 - "Backtester Core"
Cohesion: 0.11
Nodes (19): Backtester, run_aapl_backtest(), run_multi_ticker_backtest(), run_multi_ticker_backtest(), Signal/price date alignment, Canonical data shapes (bt.data, features, prices, signals), run_backtest(), create_test_data() (+11 more)

### Community 5 - "Options Data Fetch & DynamoDB"
Cohesion: 0.13
Nodes (13): count_records_by_ticker(), delete_ticker_records(), get_all_tickers(), main(), _batch_write(), flatten_options_data(), main(), read_tickers() (+5 more)

### Community 6 - "test_framework_fixes.py"
Cohesion: 0.23
Nodes (13): make(), noise(), prices(), test_alpha_beta_measures_the_portfolio(), test_drawdown_counts_the_first_loss(), test_gaps_never_use_future_prices(), test_missing_open_does_not_see_its_own_close(), test_monte_carlo_varies_sharpe_and_keeps_actual_row() (+5 more)

### Community 7 - "Feature Evaluation"
Cohesion: 0.11
Nodes (9): Feature evaluation: monotonicity, decay, regimes, Quantile binning and monotonicity, Feature regime analysis (time of day, volatility), Signal decay: Fragile vs Realistic, Workflow: evaluate a feature's signal, Codex verdict: MA demos, stock XGB, feature bins need work (no after-cost OOS evidence), FeatureEvaluator, run_evaluation_system() (+1 more)

### Community 8 - "Technical Indicators"
Cohesion: 0.13
Nodes (10): Technical indicator feature set, Workflow: add a technical indicator, compute_atr(), compute_bollinger_bands(), compute_macd(), compute_moving_averages(), compute_returns(), compute_rsi() (+2 more)

### Community 9 - "Live Trading Runner"
Cohesion: 0.16
Nodes (12): Dedicated Alpaca account / ALPACA_MAX_DOLLARS rule, Live controls: HALT file, stop timer, trades.jsonl log, buy_amount(), check_account(), cycle(), load_env(), main(), Refused (+4 more)

### Community 10 - "Live Trading Tests"
Cohesion: 0.13
Nodes (17): do_cycle(), FakeClient, http_error(), scripted(), test_bad_cap_refuses(), test_cap_limits_the_buy_and_never_tops_up(), test_dry_run_places_nothing(), test_first_buy_then_nothing() (+9 more)

### Community 11 - "SQLite Price Cache"
Cohesion: 0.19
Nodes (12): market_data.db schema: table per ticker, PK (DATE, INTERVAL), Gotcha 3: SQLite write locks (fixed with try/finally), Gotcha 4: tickers must be uppercase, Bug: price cache key omits vendor and adjustment mode (fixed 2026-12-10), create_or_connect_db(), get_ticker_date_range(), price_table(), read_by_date() (+4 more)

### Community 12 - "Lookahead & Leakage Rules"
Cohesion: 0.10
Nodes (17): Backtest skill step 4: signals, Gotcha 8: structural leakage test (failure = real lookahead bug), Gotcha 1: timezone-naive index alignment (fixed), Test suite summary, Model validation test suite, Next-bar direction target label, XGBoost direction-classifier pipeline, model_results() (+9 more)

### Community 13 - "Data Pipeline Setup"
Cohesion: 0.12
Nodes (5): DB cache-bypass logic (skip API if range cached, 1-day buffer), BaseSetup, test_setup_reads_the_cache_for_its_own_mode(), test_aapl_fetch(), TestScraperRefactor

### Community 14 - "Price Scrapers & Cleaning"
Cohesion: 0.13
Nodes (4): BaseSetup -> Backtester inheritance model, Data flow: API -> SQLite -> memory -> features -> consumers, fill_gaps(), filter_data()

### Community 15 - "Yahoo Client & Options Scan"
Cohesion: 0.15
Nodes (7): main(), read_tickers(), analyze_options_for_ticker(), calculate_implied_interest_rate(), main(), main(), StockScraper

### Community 16 - "XGBoost Direction Models"
Cohesion: 0.31
Nodes (4): main(), prepare_data(), train_model(), test_last_label_is_missing_not_down()

### Community 17 - "Robustness Rules & Checklist"
Cohesion: 0.23
Nodes (15): Backtest skill: final checklist, Backtest skill step 0: preflight, Backtest skill step 7: robustness, Monte Carlo block bootstrap, P-value test (mean return > 0; < 0.05), Parameter sensitivity analysis, Timing test (position shift null), Backtest skill steps 1-3: setup (+7 more)

### Community 18 - "Agent Guides & Docs Index"
Cohesion: 0.24
Nodes (10): Venv rule (.agent/rules/venv.md), Run everything through .venv Python, Backtest skill step 5: execution, Event-driven execution (from_orders), Signal-driven execution (from_signals), Template: event-driven dividend reinvestment, Template: MA crossover backtest, Template: XGBoost strategy (stale: double-shifts features) (+2 more)

### Community 19 - "Growth-Trend Live Signal"
Cohesion: 0.16
Nodes (15): add_months(), DataError, decide(), fetch_unrate(), known_unrate(), month_ends(), parse_unrate(), signal() (+7 more)

### Community 20 - "AlphaVantage Client"
Cohesion: 0.17
Nodes (3): TestAlphaVantage, AlphaVantage throttle (5 requests/min), StockScraperAV

### Community 22 - "XGBoost Test Fixtures"
Cohesion: 0.43
Nodes (6): df(), feature_cols(), probs_test(), X_test(), X_train(), y_test()

### Community 23 - "sector_short_reversal/backtest.py"
Cohesion: 0.10
Nodes (18): execution_days(), period_returns(), period_rf(), random_k_gross(), rank_weights(), rebalance_returns(), trailing_return(), cache_info() (+10 more)

### Community 24 - "Alpaca HTTP Client"
Cohesion: 0.18
Nodes (3): deploy.sh script, AlpacaError, Codex top-ten roadmap (repair accounting, live/ stdlib runtime, ALFRED, regression tests)

### Community 25 - "nw_tstat"
Cohesion: 0.05
Nodes (39): build(), main(), nw_t(), p_one_sided(), summarize(), dvol(), _get(), _ms() (+31 more)

### Community 26 - "sector_momentum/backtest.py"
Cohesion: 0.12
Nodes (18): equal_weights(), momentum_score(), month_end(), monthly_rf(), random_topk_gross(), rebalance_returns(), topk_weights(), fmt() (+10 more)

### Community 29 - "g10_fx_momentum_carry/backtest.py"
Cohesion: 0.13
Nodes (14): load(), main(), placebo(), run_all(), summarize(), excess_returns(), momentum_signal(), month_end_spot() (+6 more)

### Community 30 - "low_vol_sectors/backtest.py"
Cohesion: 0.11
Nodes (12): adj_factor(), daily_ohlc(), parse_chart(), total_return(), fmt(), load(), lowest_k(), main() (+4 more)

### Community 31 - "btc_hour_of_day/backtest.py"
Cohesion: 0.13
Nodes (14): daily_in_minus_out(), fast_net_sharpe(), hour_flags(), hour_sets(), hourly_means(), main(), n_trades(), sharpe() (+6 more)

### Community 32 - "metrics"
Cohesion: 0.13
Nodes (17): cache_info(), metrics(), sharpe_diff_bootstrap(), strategy_returns(), fmt(), load(), main(), net_sharpe() (+9 more)

### Community 33 - "halloween_nasdaq/backtest.py"
Cohesion: 0.13
Nodes (14): accrued_div(), bootstrap_mean_ci(), fmt(), load(), main(), placebo_all_starts(), season_flags(), season_year() (+6 more)

### Community 34 - "classic_pairs/backtest.py"
Cohesion: 0.11
Nodes (10): main(), metrics(), rolling_beta(), run_pair(), load(), main(), metrics(), run() (+2 more)

### Community 35 - "cross_asset_tsmom/backtest.py"
Cohesion: 0.17
Nodes (13): build(), fmt(), load(), main(), row(), sixty_forty(), daily_weights(), month_end_days() (+5 more)

### Community 36 - "pytest"
Cohesion: 0.13
Nodes (18): bond_total_return(), par_bond_price(), test_par_duration_matches_numerical_derivative(), test_spearman_and_perm_p(), test_trade_costs_count_runs_across_midnight(), test_bond_return_matches_duration_for_small_move(), test_carry_signal_is_lagged_and_momentum_has_no_lookahead(), test_daily_rf_uses_previous_rate_and_calendar_days() (+10 more)

### Community 37 - "pandas"
Cohesion: 0.15
Nodes (19): _synthetic_seasonal(), test_daily_in_minus_out(), test_hedge_ratios_are_neutral(), test_hourly_means_and_top_k(), test_hourly_panel_fills_gaps_and_shifts_funding(), test_placebo_windows_are_mirror_images(), test_positions_state_machine(), test_runs_and_placebo_preserve_structure() (+11 more)

### Community 38 - "gold_real_yield/backtest.py"
Cohesion: 0.16
Nodes (13): constant(), fmt(), held_vs_not(), load(), main(), run(), signal(), weekly() (+5 more)

### Community 39 - "run_research.py"
Cohesion: 0.13
Nodes (9): Codex verdict: drop VIX ML, Bug: VIX ML 10-day targets can cross the train cutoff (no purging) (open), calculate_portfolio_metrics(), generate_signals(), run_idealized_backtest(), walk_forward_optimization(), engineer_features(), train_predict_ml() (+1 more)

### Community 40 - "pension_rebalance/backtest.py"
Cohesion: 0.21
Nodes (13): ann_sharpe(), build(), load(), ls_returns(), main(), month_key(), month_signal(), monthly_sum() (+5 more)

### Community 41 - "timing_test"
Cohesion: 0.10
Nodes (17): timing_test(), BTC perpetual funding-rate contrarian timing (Deribit), Caveats, Data and field check, Method, Results (after funding and 5 bp per side), Verdict: binned, Caveats (+9 more)

### Community 42 - "perf.py"
Cohesion: 0.16
Nodes (12): build(), check_fields(), fmt(), main(), run(), switches(), bonferroni(), circular_shift_placebo() (+4 more)

### Community 43 - "pathlib"
Cohesion: 0.24
Nodes (7): Bug: VIX cooldown treatment D forgets cooldown once flat (open), main(), engineer_features_local(), main(), main(), compute_signals(), main()

### Community 44 - "test_ideas_2026_12_17.py"
Cohesion: 0.12
Nodes (19): _ohlc(), _payload(), _sectors(), test_book_is_equal_capital_with_missing_days_flat(), test_fade_positions_and_trade_costs(), test_gap_frame_ignores_ex_dividend_drop(), test_gap_frame_vol_is_known_before_the_day(), test_ls_returns_direction_threshold_and_costs() (+11 more)

### Community 45 - "pre_holiday_nasdaq/backtest.py"
Cohesion: 0.14
Nodes (11): holiday_neighbour_flags(), random_days_per_year(), split_closures(), weekday_gaps(), fmt(), main(), placebo(), run() (+3 more)

### Community 46 - "daily_rf"
Cohesion: 0.16
Nodes (8): legs(), strategy_returns(), daily_rf(), analyse(), breakevens(), load(), main(), test_overnight_strategy_costs_and_cash()

### Community 47 - "p_value_test"
Cohesion: 0.18
Nodes (9): _block_sample(), _extract_returns(), _mean_block(), _metric_fn(), monte_carlo(), _null_result(), p_value_test(), sensitivity_analysis() (+1 more)

### Community 48 - "credit_spread_gate/backtest.py"
Cohesion: 0.18
Nodes (10): fmt(), load(), main(), run(), signal(), below_ma(), not_rising(), positions_on() (+2 more)

### Community 49 - "test_ideas_2026_12_13.py"
Cohesion: 0.17
Nodes (10): daily_funding(), perp_returns(), threshold_positions(), trailing_8h_rate(), _spread(), test_daily_funding_labels_hours_ending_in_day(), test_funding_signal_does_not_look_ahead(), test_gate_positions_do_not_look_ahead() (+2 more)

### Community 50 - "vol_managed_spy/backtest.py"
Cohesion: 0.18
Nodes (9): ols_alpha(), constant(), fmt(), load(), main(), monthly(), run(), shuffle_months_placebo() (+1 more)

### Community 51 - "month_positions"
Cohesion: 0.15
Nodes (8): month_positions(), random_contiguous_flags(), round_trip_costs(), tom_flags(), placebo(), test_month_positions_and_tom_flags(), test_random_window_placebo_has_contiguous_days_per_month(), test_round_trip_costs_charge_half_on_entry_and_exit()

### Community 52 - "datetime"
Cohesion: 0.20
Nodes (8): easter_sunday(), nth_weekday(), nyse_holidays(), _observed(), test_easter_known_dates(), test_nth_weekday(), test_nyse_holidays_2022_matches_published_schedule(), test_nyse_holidays_observance_and_eras()

### Community 53 - "simulate"
Cohesion: 0.22
Nodes (12): _buy_hold_reinvest(), simulate(), accrued_balance(), close_box(), open_box(), Chart: box-SVOL vs SVOL vs SPY equity (-66% crash Apr 2025, ends below SPY), Box-Spread-Financed SVOL Carry README, Short XSP box spread as T-bill+25bps loan (+4 more)

### Community 55 - "ideas_lib/yahoo_chart.py"
Cohesion: 0.22
Nodes (6): adj_closes(), chart(), _download(), parse_chart(), load(), test_parse_chart_payload()

### Community 56 - "test_ideas_2026_12_15.py"
Cohesion: 0.24
Nodes (8): simulate_exposure(), _flat(), test_known_asof_uses_previous_observation_when_strict(), test_period_end_days_week_and_month(), test_schedule_moves_decisions_to_execution_day(), test_simulate_full_weight_tracks_asset_after_entry(), test_simulate_half_weight_drifts_and_rebalances(), test_simulate_leverage_pays_borrow_spread_and_band_skips_small_trades()

### Community 57 - "periods_per_year"
Cohesion: 0.27
Nodes (6): periods_per_year(), Backtest skill step 6: evaluation, Adaptive-window alpha/beta, Gotcha 7: keep agg_func=None in portfolio stats, Bug: vectorbt 365-day annualization inflates Sharpe (20% daily) (fixed 2026-12-10), test_periods_per_year()

### Community 58 - "fred"
Cohesion: 0.25
Nodes (4): _download(), _download_retry(), fred(), load()

### Community 60 - "Codex Review 2026-12-10 (bugs, verdicts, roadmap)"
Cohesion: 0.20
Nodes (11): Codex Review 2026-12-10 (bugs, verdicts, roadmap), Bug: unquoted ADJ CLOSE breaks raw-price SQL insert (fixed 2026-12-10), Bug: alpha/beta computed from underlying prices, not portfolio (fixed 2026-12-10), Bug: max drawdown ignores a first-bar loss (fixed 2026-12-10), Codex recommendation: paper-trade trend-only SPY/cash first, Bug: missing prices interpolated from future data (fixed 2026-12-10), Bug: multi-ticker prices keep only the first ticker calendar (fixed 2026-12-10), Codex: nothing qualifies as a live candidate (multiple testing uncorrected) (+3 more)

### Community 61 - "btc_funding_contrarian/data.py"
Cohesion: 0.29
Nodes (4): funding(), _get(), _ms(), perp_close()

### Community 62 - "trailing_vol"
Cohesion: 0.24
Nodes (6): permuted_targets(), trailing_vol(), vol_target_weight(), test_permuted_targets_keeps_values_and_days(), test_trailing_vol_and_vol_target_weight(), test_vol_weights_do_not_look_ahead()

### Community 63 - "write_options_to_db"
Cohesion: 0.22
Nodes (6): options_data.db schema and dedup key, Gotcha 5: weekend options FETCH_DATE back-dated to Friday, Bug: options dedup drops later daily snapshots (no FETCH_DATE) (fixed 2026-12-10), write_options_to_db(), _FakePandas, test_options_keep_daily_snapshots()

### Community 64 - "time"
Cohesion: 0.33
Nodes (5): fetch_candles(), fetch_funding(), _get(), hourly_panel(), load()

### Community 65 - "fetch-options.yml"
Cohesion: 0.22
Nodes (8): runs-on, jobs, fetch, name, on, schedule, workflow_dispatch, cron

### Community 66 - "steps"
Cohesion: 0.22
Nodes (9): steps, name, run, uses, with, aws-access-key-id, aws-region, aws-secret-access-key (+1 more)

### Community 67 - "VIX Shock Mean-Reversion Research Report"
Cohesion: 0.42
Nodes (9): Bug: VIX backtest shorts untradable spot VIX (open), Codex verdict: drop all VIX-spike strategies; report's long-SPY claim contradicts its results, Bug: VIX strategies enter at the same close that generates the signal (open), VIX Shock Mean-Reversion Research Report, Strategy: long SPY after VIX spike (report recommends; its own test Sharpe is -0.26), Finding: overlapping returns inflate t-stats; edge only significant 5-15d (Newey-West), Strategy: short VIX index, idealized (test CAGR -9.2%, DD -69%), Signal overlap treatments A/B/C/D (+1 more)

### Community 68 - "Macro Growth-Trend Timing README"
Cohesion: 0.48
Nodes (7): Macro Growth-Trend Timing README, Circular-shift random-timing null test, Verdict: drawdown overlay, not alpha (OOS Sharpe 0.73 vs SPY 0.85; fails Sharpe>1 gate), Live trading (Alpaca) README, Growth-trend rule (SPY, or BIL when unemployment rises and SPY < 10-month average), Alpaca live trader (paper by default, not deployed), Pi deployment (deploy.sh + pocketquant-live.timer)

### Community 69 - "Pre-holiday effect on the NASDAQ Composite"
Cohesion: 0.29
Nodes (6): Caveats, Method, Pre-holiday effect on the NASDAQ Composite, Results, Verdict: binned, Which closures count as holidays

### Community 70 - "Hour-of-day seasonality in BTC (Deribit BTC-PERPETUAL)"
Cohesion: 0.33
Nodes (5): Caveats, Hour-of-day seasonality in BTC (Deribit BTC-PERPETUAL), Method, Results, Verdict: Binned

### Community 71 - "Cross-asset time-series momentum: NASDAQ + 10y Treasury"
Cohesion: 0.33
Nodes (5): Caveats, Cross-asset time-series momentum: NASDAQ + 10y Treasury, Method, Results (net; Sharpe in excess of T-bills), Verdict: binned

### Community 72 - "G10 FX carry and momentum vs USD"
Cohesion: 0.33
Nodes (5): Caveats, G10 FX carry and momentum vs USD, Method, Results (net excess returns; Sharpe of excess returns; no T-bill income on collateral), Verdict: binned

### Community 73 - "Opening-gap fade on SPY, QQQ and IWM"
Cohesion: 0.33
Nodes (5): Caveats, Method, Opening-gap fade on SPY, QQQ and IWM, Results (chosen rule: fade |gap| > 2 sd; net of costs), Verdict: Binned

### Community 74 - "Gold timed by the 10-year TIPS real yield"
Cohesion: 0.33
Nodes (5): Caveats, Gold timed by the 10-year TIPS real yield, Method, Results (net; Sharpe is in excess of T-bills), Verdict: binned

### Community 75 - ""Sell in May" / Halloween effect on the NASDAQ Composite"
Cohesion: 0.33
Nodes (5): Caveats, Method, Results (net of costs, +1%/yr assumed dividend; Sharpe is in excess of T-bills), "Sell in May" / Halloween effect on the NASDAQ Composite, Verdict: Binned

### Community 76 - "Low-volatility anomaly across the 9 original sector SPDRs"
Cohesion: 0.33
Nodes (5): Caveats, Low-volatility anomaly across the 9 original sector SPDRs, Method, Results (net of costs; Sharpe over T-bills), Verdict: Binned

### Community 77 - "Overnight drift: SPY close-to-open vs open-to-close vs buy & hold"
Cohesion: 0.33
Nodes (5): Caveats, Method, Overnight drift: SPY close-to-open vs open-to-close vs buy & hold, Results (Sharpe in excess of T-bills), Verdict: binned (as a strategy; the effect itself is real)

### Community 78 - "Month-end stock/bond rebalancing reversal (SPY vs TLT)"
Cohesion: 0.33
Nodes (5): Caveats, Method, Month-end stock/bond rebalancing reversal (SPY vs TLT), Results (OOS 2014-01 to 2026-11 unless marked; net of costs), Verdict: Promising

### Community 79 - "Sector momentum rotation (nine Select Sector SPDRs)"
Cohesion: 0.33
Nodes (5): Caveats, Method, Results (net; Sharpe is in excess of T-bills, monthly), Sector momentum rotation (nine Select Sector SPDRs), Verdict: binned

### Community 80 - "Weekly short-term reversal across the nine sector SPDRs"
Cohesion: 0.33
Nodes (5): Caveats, Method, Results (net of 2 bp/side; weekly; Sharpe is in excess of T-bills), Verdict: binned, Weekly short-term reversal across the nine sector SPDRs

### Community 81 - "Term-spread duration timing: 10y Treasury only when the curve is steep"
Cohesion: 0.33
Nodes (5): Caveats, Method, Results (net; Sharpe in excess of T-bills, daily), Term-spread duration timing: 10y Treasury only when the curve is steep, Verdict: weak

### Community 82 - "2s5s10s Treasury butterfly mean reversion (FRED constant-maturity yields)"
Cohesion: 0.33
Nodes (5): 2s5s10s Treasury butterfly mean reversion (FRED constant-maturity yields), Caveats, Method, Results (per unit of belly notional; Sharpe = mean / sd of daily P&L × √252), Verdict: Binned

### Community 83 - "Volatility-managed SPY (Moreira-Muir)"
Cohesion: 0.33
Nodes (5): Caveats, Method, Results (net; Sharpe is in excess of T-bills), Verdict: binned, Volatility-managed SPY (Moreira-Muir)

### Community 84 - "SVXY gated by the variance risk premium"
Cohesion: 0.33
Nodes (5): Method, Results, SVXY gated by the variance risk premium, What might still work (not tested here), Why it fails

### Community 86 - "BTC variance risk premium from Deribit DVOL"
Cohesion: 0.40
Nodes (4): BTC variance risk premium from Deribit DVOL, Caveats, Method, Results (vol points per trade, after the 2-point cost)

### Community 87 - "Three textbook pairs out of sample: EWA/EWC, GLD/GDX, KO/PEP"
Cohesion: 0.40
Nodes (4): Method (all settings fixed in advance, nothing tuned), Results, Three textbook pairs out of sample: EWA/EWC, GLD/GDX, KO/PEP, Why it fails

## Ambiguous Edges - Review These
- `Gotcha 2: features are pre-shifted 1 bar, never shift again` → `Template: XGBoost strategy (stale: double-shifts features)`  [AMBIGUOUS]
  instructions/examples.md · relation: conceptually_related_to

## Knowledge Gaps
- **1 isolated node(s):** `Documentation and reproducibility (trade log, env specs)`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 537 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `timing_test()` connect `timing_test` to `SNDK/MU Pairs Study`, `Macro Growth-Trend Timing README`, `pandas`, `Pre-holiday effect on the NASDAQ Composite`, `test_framework_fixes.py`, `Gold timed by the 10-year TIPS real yield`, `p_value_test`, `Robustness Rules & Checklist`, `Term-spread duration timing: 10y Treasury only when the curve is steep`, `Volatility-managed SPY (Moreira-Muir)`, `SVXY gated by the variance risk premium`, `backtester.py`, `Three textbook pairs out of sample: EWA/EWC, GLD/GDX, KO/PEP`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **What connects `Documentation and reproducibility (trade log, env specs)` to the rest of the system?**
  _1 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `SNDK/MU Pairs Study` be split into smaller, more focused modules?**
  _Cohesion score 0.057729138166894664 - nodes in this community are weakly interconnected._
- **Why does `run_evaluation_system()` connect `Feature Evaluation` to `Data Pipeline Setup`, `pathlib`, `pandas`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Should `Codex Review & Growth-Trend Study` be split into smaller, more focused modules?**
  _Cohesion score 0.10420168067226891 - nodes in this community are weakly interconnected._
- **Why does `Method` connect `Pre-holiday effect on the NASDAQ Composite` to `timing_test`?**
  _High betweenness centrality (0.033) - this node is a cross-community bridge._

### Low-confidence Hints
_AMBIGUOUS edges — the extractor was unsure. Verify before acting on these._

- **What is the exact relationship between `Gotcha 2: features are pre-shifted 1 bar, never shift again` and `Template: XGBoost strategy (stale: double-shifts features)`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._