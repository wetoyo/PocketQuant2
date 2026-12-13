"""Import backtester/stats.py on its own, so experiments that don't use vectorbt
can still run the repo's p_value_test / timing_test / monte_carlo (stats.py itself
only needs numpy and pandas; backtester/__init__ pulls in vectorbt)."""

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parent.parent / "backtester" / "stats.py"
_spec = importlib.util.spec_from_file_location("pq_stats", _path)
stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(stats)
