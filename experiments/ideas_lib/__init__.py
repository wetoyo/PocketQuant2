"""Shared helpers for the trend / momentum / seasonality / macro experiments
(tom_nasdaq_seasonality, g10_fx_momentum_carry, cross_asset_tsmom, sector_momentum,
overnight_drift, term_spread_duration) and the 2026-12-13 studies (credit_spread_gate,
pre_holiday_nasdaq, btc_funding_contrarian), which use market_calendar.py, gates.py and
funding.py. Yahoo daily data comes from yahoo_chart.py (cached).

Pure numpy/pandas: nothing here imports vectorbt, so it runs (and is tested) on a bare
Python install. Tests: tests/test_ideas_lib.py, tests/test_ideas_2026_12_13.py,
tests/test_ideas_lib_rotation_overnight.py.
"""
