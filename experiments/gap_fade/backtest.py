"""
Opening-gap fade on SPY, QQQ and IWM, 2005-2026
===============================================
Idea: large overnight gaps partly reverse during the regular session. When today's open
gaps away from yesterday's close by more than a threshold, take the opposite side at the
open and close the trade at today's close.

Protocol
  * Data: Yahoo v8 chart API (keyless), daily raw open/close plus adjclose. The gap is
    measured on dividend-adjusted prices (open x adjclose/close vs the prior adjclose) so
    ex-dividend days do not look like gaps; the trade return is the raw close/open - 1 of
    the same day. Cache under experiments/gap_fade/data/ (gitignored).
  * Threshold definitions: fixed % gap, or gap in units of trailing 20-day close-to-close
    vol (known at the prior close). One rule (definition + level) is chosen on 2005-2014 by
    the in-sample net Sharpe of the equal-weight three-ETF book; 2015-2026 is out of sample.
    2000-2004 (thinner, noisier early open prints) is reported as a pre-sample check only.
  * Costs per side: SPY/QQQ 1 bp fee + 1 bp slippage = 2 bp; IWM 1 bp + 2 bp = 3 bp.
    Break-even cost = gross mean per trade / 2 (per side).
  * Book: each ETF gets 1/3 of capital; a day with no gap is flat (in cash, rf not added).
  * Tests: Newey-West t on daily P&L; sign-flip permutation of the trades (is fading better
    than a random side on the same days); placebo that trades the same side on random
    non-gap days; gap-up vs gap-down split; the momentum (follow-the-gap) mirror.

Run: python experiments/gap_fade/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.perf import nw_tstat, norm_sf  # noqa: E402
from ideas_lib.yahoo_ohlc import adj_factor, daily_ohlc  # noqa: E402

TICKERS = ("SPY", "QQQ", "IWM")
COST_SIDE = {"SPY": 0.0002, "QQQ": 0.0002, "IWM": 0.0003}
PRE = ("2000-06-01", "2004-12-31")
IS = ("2005-01-01", "2014-12-31")
OOS = ("2015-01-01", "2026-12-31")
PCT_GRID = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
VOL_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
VOL_LB = 20
N_PERM = 20000
OUT = HERE / "results"
DATA = HERE / "data"


# ───────────────────────────── pure helpers ─────────────────────────────

def gap_frame(df: pd.DataFrame, vol_lb: int = VOL_LB) -> pd.DataFrame:
    """Per day: dividend-adjusted gap, raw open->close return, and trailing vol known at t-1."""
    f = adj_factor(df)
    gap = df["open"] * f / df["adjclose"].shift(1) - 1
    oc = df["close"] / df["open"] - 1
    cc = df["adjclose"].pct_change()
    vol = cc.rolling(vol_lb, min_periods=vol_lb).std().shift(1)
    return pd.DataFrame({"gap": gap, "oc": oc, "vol": vol, "z": gap / vol}).dropna()


def fade_positions(g: pd.DataFrame, kind: str, thr: float) -> pd.Series:
    """-1 after a gap up beyond thr, +1 after a gap down beyond -thr, else 0."""
    x = g["gap"] if kind == "pct" else g["z"]
    return pd.Series(np.where(x > thr, -1.0, np.where(x < -thr, 1.0, 0.0)), index=g.index)


def trade_returns(g: pd.DataFrame, pos: pd.Series, cost_side: float) -> pd.Series:
    """Daily P&L: pos * open->close return minus a round trip (2 sides) on traded days."""
    p = pos.reindex(g.index).fillna(0.0)
    return p * g["oc"] - (p != 0) * 2 * cost_side


def book(rets: dict) -> pd.Series:
    """Equal 1/3 capital per ETF; days where an ETF has no data count as flat."""
    return pd.concat(rets, axis=1).fillna(0.0).mean(axis=1)


def ann_sharpe(r: pd.Series, ppy: int = 252) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


def sign_flip_p(x, n: int = N_PERM, seed: int = 0) -> float:
    x = np.asarray(x, float)
    if len(x) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    null = (rng.choice([-1.0, 1.0], size=(n, len(x))) * x).mean(axis=1)
    return float((np.sum(null >= x.mean() - 1e-15) + 1) / (n + 1))


def random_day_placebo(g: pd.DataFrame, pos: pd.Series, n: int = 2000, seed: int = 0) -> dict:
    """Keep the strategy's list of sides (+1/-1) but put each trade on a random non-signal day.
    Returns the placebo distribution of the gross mean per trade vs the actual one."""
    p = pos.reindex(g.index).fillna(0.0).to_numpy()
    oc = g["oc"].to_numpy()
    traded = p != 0
    sides = p[traded]
    pool = oc[~traded]
    actual = float((sides * oc[traded]).mean())
    rng = np.random.default_rng(seed)
    null = np.array([(sides * pool[rng.integers(len(pool), size=len(sides))]).mean() for _ in range(n)])
    return {"actual_gross_bp": actual * 1e4, "placebo_mean_bp": float(null.mean() * 1e4),
            "p_one_sided": float((np.sum(null >= actual) + 1) / (n + 1))}


# ───────────────────────────── main ─────────────────────────────

def summarize(r: pd.Series, pos: pd.Series, g: pd.DataFrame, cost_side: float) -> dict:
    p = pos.reindex(r.index).fillna(0.0)
    tr = r[p != 0]
    gross = (p * g["oc"].reindex(r.index))[p != 0]
    nw = nw_tstat(r, lags=5)
    return {"sharpe": ann_sharpe(r), "ann_return": float(r.mean() * 252), "n_trades": int(len(tr)),
            "trades_per_year": float(len(tr) / (len(r) / 252)), "hit_rate": float((tr > 0).mean()) if len(tr) else np.nan,
            "mean_net_bp": float(tr.mean() * 1e4) if len(tr) else np.nan,
            "mean_gross_bp": float(gross.mean() * 1e4) if len(tr) else np.nan,
            "break_even_cost_side_bp": float(gross.mean() / 2 * 1e4) if len(tr) else np.nan,
            "cost_side_bp": cost_side * 1e4, "nw_t": nw["t"], "nw_p": nw["p_one_sided"],
            "sign_flip_p": sign_flip_p(gross.to_numpy(), seed=1) if len(tr) else 1.0}


def main():
    OUT.mkdir(exist_ok=True)
    G = {t: gap_frame(daily_ohlc(t, DATA)) for t in TICKERS}
    for t, g in G.items():
        print(f"{t}: {g.index[0].date()} -> {g.index[-1].date()} ({len(g)} days); median |gap| IS "
              f"{g.loc[IS[0]:IS[1], 'gap'].abs().median() * 1e4:.1f} bp, OOS {g.loc[OOS[0]:OOS[1], 'gap'].abs().median() * 1e4:.1f} bp")
    print("costs per side: " + ", ".join(f"{t} {c * 1e4:.0f} bp" for t, c in COST_SIDE.items()))
    sl = {"PRE": slice(*PRE), "IS": slice(*IS), "OOS": slice(*OOS)}
    res = {"settings": {"IS": IS, "OOS": OOS, "PRE": PRE, "cost_side": COST_SIDE, "vol_lookback": VOL_LB}}

    def run(kind, thr, sign=1.0):
        pos = {t: sign * fade_positions(G[t], kind, thr) for t in TICKERS}
        rets = {t: trade_returns(G[t], pos[t], COST_SIDE[t]) for t in TICKERS}
        return pos, rets

    # ── 1. IS choice ────────────────────────────────────────────────────
    grid = {}
    for kind, levels in (("pct", PCT_GRID), ("vol", VOL_GRID)):
        for thr in levels:
            _, rets = run(kind, thr)
            b = book(rets)
            grid[(kind, thr)] = {"IS": ann_sharpe(b.loc[sl["IS"]]), "OOS": ann_sharpe(b.loc[sl["OOS"]]),
                                 "IS_gross": ann_sharpe(book({t: rets[t] + (rets[t] != 0) * 2 * COST_SIDE[t] for t in TICKERS}).loc[sl["IS"]])}
    print(f"\n=== 1. IS (2005-2014) Sharpe of the equal-weight fade book, {len(grid)} rules (net / gross of costs) ===")
    for (kind, thr), v in grid.items():
        lab = f"{thr:.2%}" if kind == "pct" else f"{thr:.2f} sd"
        print(f"  {kind:3s} {lab:>8s}: net {v['IS']:5.2f}  gross {v['IS_gross']:5.2f}")
    best = max(grid, key=lambda c: grid[c]["IS"])
    kind, thr = best
    print(f"Chosen on IS: {kind} threshold {thr} (IS net Sharpe {grid[best]['IS']:.2f})")
    res["is_grid"] = [{"kind": c[0], "thr": c[1], **v} for c, v in grid.items()]
    res["chosen"] = {"kind": kind, "thr": thr}

    # ── 2. Performance ──────────────────────────────────────────────────
    pos, rets = run(kind, thr)
    b = book(rets)
    print("\n=== 2. Chosen rule: per ETF and book; NW t (5 lags) on daily P&L, sign-flip p on gross trade returns ===")
    perf = {}
    for per in ("PRE", "IS", "OOS"):
        perf[per] = {}
        for t in TICKERS:
            r = rets[t].loc[sl[per]]
            if len(r) < 100:
                continue
            st = summarize(r, pos[t], G[t], COST_SIDE[t])
            perf[per][t] = st
            print(f"  [{per}] {t}: Sharpe {st['sharpe']:5.2f}  trades {st['n_trades']:4d} ({st['trades_per_year']:.0f}/yr)  "
                  f"hit {st['hit_rate']:.0%}  gross {st['mean_gross_bp']:6.1f} bp  net {st['mean_net_bp']:6.1f} bp  "
                  f"break-even {st['break_even_cost_side_bp']:5.1f} bp/side  NW t {st['nw_t']:5.2f} (p={st['nw_p']:.3f})  "
                  f"flip p={st['sign_flip_p']:.3f}")
        bb = b.loc[sl[per]]
        nw = nw_tstat(bb, lags=5)
        gross_b = book({t: rets[t] + (rets[t] != 0) * 2 * COST_SIDE[t] for t in TICKERS}).loc[sl[per]]
        perf[per]["book"] = {"sharpe": ann_sharpe(bb), "sharpe_gross": ann_sharpe(gross_b), "ann_return": float(bb.mean() * 252),
                             "nw_t": nw["t"], "nw_p": nw["p_one_sided"],
                             "max_dd_cum": float((bb.cumsum() - bb.cumsum().cummax()).min())}
        pb = perf[per]["book"]
        print(f"  [{per}] BOOK: Sharpe net {pb['sharpe']:5.2f} (gross {pb['sharpe_gross']:.2f}), ann {pb['ann_return']:.2%}, "
              f"NW t {pb['nw_t']:.2f} (p={pb['nw_p']:.3f})")
    res["performance"] = perf

    # ── 3. Placebos and splits (OOS) ────────────────────────────────────
    print("\n=== 3. OOS placebo (same sides on random non-gap days), gap-up vs gap-down, momentum mirror ===")
    pl = {}
    for t in TICKERS:
        g = G[t].loc[sl["OOS"]]
        p = pos[t].loc[sl["OOS"]]
        rp = random_day_placebo(g, p, seed=3)
        up, dn = (p < 0), (p > 0)
        pl[t] = {"random_day": rp,
                 "gap_up_fade_gross_bp": float((p * g.oc)[up].mean() * 1e4), "n_up": int(up.sum()),
                 "gap_down_fade_gross_bp": float((p * g.oc)[dn].mean() * 1e4), "n_down": int(dn.sum())}
        print(f"  {t}: actual gross {rp['actual_gross_bp']:.1f} bp vs random-day {rp['placebo_mean_bp']:.1f} bp (p={rp['p_one_sided']:.3f}); "
              f"fade gap-ups {pl[t]['gap_up_fade_gross_bp']:.1f} bp (n={pl[t]['n_up']}), fade gap-downs "
              f"{pl[t]['gap_down_fade_gross_bp']:.1f} bp (n={pl[t]['n_down']})")
    _, mom = run(kind, thr, sign=-1.0)
    mb = book(mom).loc[sl["OOS"]]
    pl["momentum_book_oos_sharpe"] = ann_sharpe(mb)
    print(f"  Follow-the-gap mirror (net), OOS book Sharpe {ann_sharpe(mb):.2f}")
    res["oos_checks"] = pl

    # ── 4. Robustness: every grid rule OOS (information only) ────────────
    print("\n=== 4. OOS net book Sharpe for every rule (not used for choice) ===")
    print("  " + ", ".join(f"{c[0]} {c[1]}: {v['OOS']:.2f}" for c, v in grid.items()))
    oo = pd.Series({c: v["OOS"] for c, v in grid.items()})
    ii = pd.Series({c: v["IS"] for c, v in grid.items()})
    res["robustness"] = {"oos_grid_median": float(oo.median()), "is_oos_rank_corr": float(ii.rank().corr(oo.rank()))}
    print(f"  median {oo.median():.2f}; IS/OOS rank corr {res['robustness']['is_oos_rank_corr']:.2f}")
    for lab, (s, e) in {"2015-2019": ("2015-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", OOS[1])}.items():
        x = b.loc[s:e]
        res["robustness"][lab] = {"sharpe": ann_sharpe(x), "nw_t": nw_tstat(x, lags=5)["t"]}
        print(f"  {lab}: book Sharpe {ann_sharpe(x):.2f}, NW t {res['robustness'][lab]['nw_t']:.2f}")
    res["data"] = {t: [str(g.index[0].date()), str(g.index[-1].date()), int(len(g))] for t, g in G.items()}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
