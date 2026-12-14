"""Shared helpers for the FRED-only trend / momentum / seasonality / macro experiments
(experiments/tom_nasdaq_seasonality, g10_fx_momentum_carry, cross_asset_tsmom, sector_momentum,
overnight_drift, term_spread_duration). Yahoo daily data comes from yahoo_chart.py (cached).

Pure numpy/pandas: nothing here imports vectorbt, so it runs (and is tested) on a bare
Python install. Tests: tests/test_ideas_lib.py, tests/test_ideas_lib_rotation_overnight.py.
"""
