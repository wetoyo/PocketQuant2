"""Three textbook pairs, traded out of sample: EWA/EWC, GLD/GDX, KO/PEP.

These are the pairs most often quoted as cointegrated (Australia/Canada commodity
economies, gold/gold miners, the two colas). The question is whether a plain,
untuned z-score rule still makes money after costs in 2016-2026.

Rules (fixed before looking at any result, the common textbook settings):
- Hedge ratio b: OLS of ln A on ln B over the trailing 252 days, ending at t-1.
- Spread s_t = ln A_t - b * ln B_t; z = (s - mean60) / std60 over the trailing 60 days.
- Enter short-the-spread at z > 2, long at z < -2; exit at |z| < 0.5.
- Signal at close t trades at close t+1. Book: long/short with weights 1/(1+|b|) and
  -b/(1+|b|), so $1 gross; weights refreshed daily.
- Costs: 10 bp per $ traded (5 bp fee + 5 bp slippage) on every change, including the daily
  hedge refresh; borrow 0.5%/yr on the short leg.
Periods: IS 2006-2015 (shown for reference, nothing is tuned), OOS 2016-2026-12.
Significance: the repo's timing_test (circular shift of the position against the hedged
spread return) and p_value_test on the net returns.

    python experiments/classic_pairs/backtest.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import yahoo_chart  # noqa: E402
from stats_loader import stats  # noqa: E402

PAIRS = [("EWA", "EWC"), ("GLD", "GDX"), ("KO", "PEP")]
BETA_WIN, Z_WIN, ENTRY, EXIT = 252, 60, 2.0, 0.5
COST, BORROW = 0.0010, 0.005
IS_END, OOS_START = "2015-12-31", "2016-01-01"


def rolling_beta(y: pd.Series, x: pd.Series, w: int) -> pd.Series:
    mx, my = x.rolling(w).mean(), y.rolling(w).mean()
    cov = (x * y).rolling(w).mean() - mx * my
    var = (x * x).rolling(w).mean() - mx * mx
    return (cov / var).shift(1)  # known at t uses data through t-1


def run_pair(a: str, b: str, px: pd.DataFrame) -> pd.DataFrame:
    p = px[[a, b]].dropna()
    la, lb = np.log(p[a]), np.log(p[b])
    beta = rolling_beta(la, lb, BETA_WIN)
    s = la - beta * lb
    z = (s - s.rolling(Z_WIN).mean()) / s.rolling(Z_WIN).std()
    state, sig = 0, []
    for zt in z.to_numpy():
        if np.isnan(zt):
            state = 0
        elif state == 0 and zt > ENTRY:
            state = -1
        elif state == 0 and zt < -ENTRY:
            state = 1
        elif state != 0 and abs(zt) < EXIT:
            state = 0
        sig.append(state)
    sig = pd.Series(sig, index=p.index, dtype=float)
    wa, wb = 1 / (1 + beta.abs()), -beta / (1 + beta.abs())
    # trade at close t+1 on the signal from close t: hold from t+1 to t+2
    pos = sig.shift(1)
    ha, hb = (pos * wa).shift(1).fillna(0), (pos * wb).shift(1).fillna(0)  # holdings over bar t
    r = p.pct_change()
    gross = ha * r[a] + hb * r[b]
    traded = ha.diff().abs().fillna(ha.abs()) + hb.diff().abs().fillna(hb.abs())
    short = ha.clip(upper=0).abs() + hb.clip(upper=0).abs()
    net = gross - traded * COST - short * BORROW / 252
    return pd.DataFrame({"pos": pos.shift(1).fillna(0), "gross": gross, "net": net,
                         "spread_ret": wa.shift(1) * r[a] + wb.shift(1) * r[b], "z": z}).dropna(subset=["z"])


def metrics(r: pd.Series) -> dict:
    r = r.dropna().to_numpy()
    yrs = len(r) / 252
    return {"cagr": float(np.prod(1 + r) ** (1 / yrs) - 1), "sharpe": float(stats._sharpe(r)),
            "max_dd": float(stats._max_drawdown(r))}


def main():
    tick = sorted({t for pr in PAIRS for t in pr})
    px = yahoo_chart.closes(tick, HERE / "data", start="2005-01-01")
    rows, nets = [], {}
    for a, b in PAIRS:
        res = run_pair(a, b, px)
        nets[f"{a}/{b}"] = res["net"]
        for label, sl in [("IS 2006-2015", slice(None, IS_END)), ("OOS 2016-2026", slice(OOS_START, None))]:
            part = res.loc[sl]
            m, mg = metrics(part["net"]), metrics(part["gross"])
            trades = int(((part["pos"] != 0) & (part["pos"].shift(1) == 0)).sum())
            row = {"pair": f"{a}/{b}", "period": label, "trades": trades, "in_market": float((part["pos"] != 0).mean()),
                   "gross_sharpe": mg["sharpe"], "net_sharpe": m["sharpe"], "net_cagr": m["cagr"], "max_dd": m["max_dd"]}
            if label.startswith("OOS"):
                row["timing_p"] = stats.timing_test(part["pos"], part["spread_ret"], n_permutations=3000,
                                                    random_state=3)["p_value"]
                row["pvalue_net"] = stats.p_value_test(part["net"].to_numpy(), n_permutations=3000,
                                                       random_state=3)["p_value"]
            rows.append(row)
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    book = pd.concat(nets, axis=1).loc[OOS_START:].mean(axis=1)
    mb = metrics(book)
    pb = stats.p_value_test(book.to_numpy(), n_permutations=3000, random_state=3)["p_value"]
    print(f"\nEqual-weight book of the three, OOS: Sharpe {mb['sharpe']:.2f}, CAGR {mb['cagr']:.3%}, "
          f"max DD {mb['max_dd']:.1%}, p = {pb:.3f}")
    (HERE / "results.json").write_text(json.dumps({"rows": rows, "oos_book": mb | {"p": pb}}, indent=2))


if __name__ == "__main__":
    main()
