"""Shared helpers for the FRED-only trend / momentum / seasonality / macro experiments
(experiments/tom_nasdaq_seasonality, g10_fx_momentum_carry, cross_asset_tsmom) and the
2026-12-13 studies (credit_spread_gate, pre_holiday_nasdaq, btc_funding_contrarian), which use
market_calendar.py, gates.py and funding.py.

Pure numpy/pandas: nothing here imports vectorbt, so it runs (and is tested) on a bare
Python install. Tests: tests/test_ideas_lib.py, tests/test_ideas_2026_12_13.py.
"""
