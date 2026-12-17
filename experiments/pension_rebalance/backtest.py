"""
Month-end equity/bond rebalancing reversal (SPY vs TLT), 2003-2026
==================================================================
Idea (Harvey, Mazzoleni & Melone, "The Unintended Consequences of Rebalancing"): balanced
funds that hold fixed stock/bond weights must sell whichever asset outperformed during the
month and buy the laggard near month end. If that flow moves prices, the month-to-date
leader should underperform the laggard over the last few trading days of the month, and
the pressure may unwind in the first days of the next month.

Protocol
  * Data: Yahoo v8 chart API (keyless), SPY and TLT daily adjclose (total return); IEF as a
    robustness check. Risk-free: FRED DTB3. Cache under experiments/pension_rebalance/data/.
  * Signal: s = cumulative SPY total return minus cumulative TLT total return from the
    month's first trading day through the close of the cutoff day (from_end = k + 1 + gap).
    The trade is entered at that close (or at the close `gap` days later) and held over the
    last k trading days of the month. Reversal: long the laggard, short the leader, $1 per
    leg (dollar-neutral), only when |s| > threshold.
  * Long-only variant: a 60/40 SPY/TLT portfolio whose weights tilt 30 points toward the
    laggard over the same window (90/10 or 30/70), compared with the static 60/40.
  * Next-month leg: the same month's signal traded over the first j days of the next month,
    direction chosen in sample (continuation of the reversal or its unwind).
  * Parameters picked on 2003-01..2013-12 ONLY, by in-sample net Sharpe of the daily L/S
    series; 2014-01..2026-12 is out of sample.
  * Costs: 2 bp per side per leg (a L/S event = 4 sides = 8 bp; the 30-point tilt = 2.4 bp).
  * Tests: Newey-West t on monthly P&L; sign-flip permutation of each month's direction;
    placebo with the same rule shifted to mid-month windows; IEF instead of TLT.

Run: python experiments/pension_rebalance/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.fred_cache import fred  # noqa: E402
from ideas_lib.perf import metrics, norm_sf, nw_tstat, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf, month_positions  # noqa: E402
from ideas_lib.yahoo_ohlc import daily_ohlc, total_return  # noqa: E402

IS = ("2003-01-01", "2013-12-31")
OOS = ("2014-01-01", "2026-11-30")
LAST_FULL_MONTH_END = "2026-12-01"  # December 2026 is incomplete: month-end positions unknown
COST_SIDE = 0.0002
TILT = 0.30
BASE_W = 0.60
K_GRID = (1, 2, 3, 4, 5)
GAP_GRID = (0, 2)
THR_GRID = (0.0, 0.01, 0.02)
J_GRID = (1, 2, 3)
N_PERM = 20000
OUT = HERE / "results"
DATA = HERE / "data"


# ───────────────────────────── pure helpers ─────────────────────────────

def month_key(dates: pd.DatetimeIndex) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return d.year * 12 + d.month - 1


def month_signal(ra: pd.Series, rb: pd.Series, k: int, gap: int = 0, shift: int = 0) -> pd.Series:
    """Per month: cumulative return of a minus b from the month's first day through the cutoff
    day (from_end == k + 1 + gap + shift). Indexed by month key. Months too short are dropped."""
    p = month_positions(ra.index)
    key = month_key(ra.index)
    cut = k + 1 + gap + shift
    use = p.from_end.to_numpy() >= cut
    df = pd.DataFrame({"a": np.log1p(ra.to_numpy()), "b": np.log1p(rb.to_numpy()), "key": key})[use]
    g = df.groupby("key")[["a", "b"]].sum()
    return pd.Series(np.expm1(g.a) - np.expm1(g.b), index=g.index)


def window_flags(dates: pd.DatetimeIndex, k: int, shift: int = 0, next_month: bool = False) -> pd.Series:
    """True on the k days held. Month-end leg: from_end in (shift, shift + k]. Next-month leg:
    from_start <= k. The month key of a held day is its own month (month-end leg) or the
    previous month (next-month leg), returned as the Series' values (-1 when not held)."""
    p = month_positions(dates)
    key = month_key(dates)
    if next_month:
        held = p.from_start.to_numpy() <= k
        sig_key = key - 1
    else:
        fe = p.from_end.to_numpy()
        held = (fe > shift) & (fe <= shift + k)
        sig_key = key
    return pd.Series(np.where(held, sig_key, -1), index=pd.DatetimeIndex(dates))


def range_flags(dates: pd.DatetimeIndex, lo: int, hi: int) -> pd.Series:
    """Held-key series for days with lo < from_end <= hi (same-month signal key), for placebos."""
    p = month_positions(dates)
    fe = p.from_end.to_numpy()
    return pd.Series(np.where((fe > lo) & (fe <= hi), month_key(dates), -1), index=pd.DatetimeIndex(dates))


def ls_returns(ra: pd.Series, rb: pd.Series, sig: pd.Series, held_key: pd.Series, thr: float,
               direction: float, cost_side: float, weight: float = 1.0) -> pd.Series:
    """Daily P&L of `weight` long one asset / short the other on held days.

    direction = -1 is the reversal (long the laggard): position on a = direction * sign(s).
    Costs: 4 sides x weight x cost_side per event, half on the first and half on the last day."""
    s = sig.reindex(held_key.to_numpy()).to_numpy()
    on = (held_key.to_numpy() >= 0) & np.isfinite(s) & (np.abs(np.nan_to_num(s)) > thr)
    pos = np.where(on, direction * np.sign(np.nan_to_num(s)), 0.0)
    r = pos * weight * (ra.to_numpy() - rb.to_numpy())
    # an event is a run of identical non-zero (key, pos)
    k = np.where(on, held_key.to_numpy(), -1)
    prev = np.concatenate(([-2], k[:-1]))
    nxt = np.concatenate((k[1:], [-2]))
    first = on & (k != prev)
    last = on & (k != nxt)
    cost = (first.astype(float) + last.astype(float)) * 2 * weight * cost_side
    return pd.Series(r - cost, index=ra.index)


def monthly_sum(r: pd.Series) -> pd.Series:
    return r.groupby(month_key(r.index)).sum()


def sign_flip_p(x, n: int = N_PERM, seed: int = 0) -> float:
    """One-sided p that the mean of x is > 0 under random sign flips."""
    x = np.asarray(x, float)
    x = x[x != 0]
    if len(x) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    null = (rng.choice([-1.0, 1.0], size=(n, len(x))) * x).mean(axis=1)
    return float((np.sum(null >= x.mean() - 1e-15) + 1) / (n + 1))


def ann_sharpe(r: pd.Series, ppy: int = 252) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else 0.0


# ───────────────────────────── main ─────────────────────────────

def load(bond="TLT"):
    spy = daily_ohlc("SPY", DATA)
    bnd = daily_ohlc(bond, DATA)
    r = pd.concat([total_return(spy), total_return(bnd)], axis=1, keys=["a", "b"]).dropna()
    r = r[(r.index >= "2002-09-01") & (r.index < LAST_FULL_MONTH_END)]  # complete months only
    rf = daily_rf(fred("DTB3"), r.index)
    return r.a, r.b, rf


def build(ra, rb, k, gap, thr, direction=-1.0, shift=0, weight=1.0):
    sig = month_signal(ra, rb, k, gap, shift)
    held = window_flags(ra.index, k, shift=shift)
    return ls_returns(ra, rb, sig, held, thr, direction, COST_SIDE, weight)


def next_leg(ra, rb, k_sig, gap, thr, j, direction, weight=1.0):
    sig = month_signal(ra, rb, k_sig, gap)
    held = window_flags(ra.index, j, next_month=True)
    return ls_returns(ra, rb, sig, held, thr, direction, COST_SIDE, weight)


def stats_block(r: pd.Series) -> dict:
    m = monthly_sum(r)
    nz = m[m != 0]
    nw = nw_tstat(m, lags=3)
    return {"sharpe_daily_ann": ann_sharpe(r), "mean_month_bp": float(m.mean() * 1e4), "ann_return": float(m.mean() * 12),
            "n_months": int(len(m)), "n_trades": int(len(nz)), "hit_rate": float((nz > 0).mean()) if len(nz) else np.nan,
            "mean_trade_bp": float(nz.mean() * 1e4) if len(nz) else np.nan, "nw_t": nw["t"], "nw_p": nw["p_one_sided"],
            "sign_flip_p": sign_flip_p(nz.to_numpy(), seed=1), "max_dd": float((np.cumsum(r.to_numpy()) - np.maximum.accumulate(np.cumsum(r.to_numpy()))).min())}


def main():
    OUT.mkdir(exist_ok=True)
    ra, rb, rf = load("TLT")
    print(f"SPY/TLT daily total returns {ra.index[0].date()} -> {ra.index[-1].date()} ({len(ra)} days); "
          f"cost {COST_SIDE * 1e4:.0f} bp per side per leg")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    res = {"settings": {"IS": IS, "OOS": OOS, "cost_side": COST_SIDE, "tilt": TILT, "base_w_spy": BASE_W, "bond": "TLT"}}

    # ── 1. IS grid for the month-end reversal ─────────────────────────────
    grid = {}
    for k, gap, thr in product(K_GRID, GAP_GRID, THR_GRID):
        r = build(ra, rb, k, gap, thr)
        grid[(k, gap, thr)] = (ann_sharpe(r.loc[sl["IS"]]), ann_sharpe(r.loc[sl["OOS"]]))
    best = max(grid, key=lambda c: grid[c][0])
    k, gap, thr = best
    print(f"\n=== 1. IS grid (k days held, gap, |s| threshold): net Sharpe of daily L/S, {len(grid)} configs ===")
    tab = pd.DataFrame([{"k": c[0], "gap": c[1], "thr": c[2], "IS_sharpe": v[0]} for c, v in grid.items()])
    print(tab.pivot_table(index=["k", "gap"], columns="thr", values="IS_sharpe").round(2).to_string())
    print(f"Chosen on IS: k={k}, gap={gap}, threshold={thr:.0%} (IS Sharpe {grid[best][0]:.2f})")
    res["is_grid"] = [{"k": c[0], "gap": c[1], "thr": c[2], "IS_sharpe": v[0]} for c, v in grid.items()]
    res["chosen"] = {"k": k, "gap": gap, "thr": thr}
    ls = build(ra, rb, k, gap, thr)

    # ── 2. IS choice of next-month leg ──────────────────────────────────
    nl = {}
    for j, d in product(J_GRID, (-1.0, 1.0)):
        nl[(j, d)] = ann_sharpe(next_leg(ra, rb, k, gap, thr, j, d).loc[sl["IS"]])
    jb = max(nl, key=nl.get)
    print("\n=== 2. Next-month leg, IS net Sharpe (direction -1 = keep long the month's laggard, +1 = long the leader) ===")
    print("  " + ", ".join(f"j={j} dir={d:+.0f}: {v:.2f}" for (j, d), v in nl.items()))
    print(f"Chosen on IS: j={jb[0]}, direction={jb[1]:+.0f}")
    res["next_leg_is_grid"] = {f"j{j}_dir{int(d)}": v for (j, d), v in nl.items()}
    res["next_leg_chosen"] = {"j": jb[0], "direction": jb[1]}
    nxt = next_leg(ra, rb, k, gap, thr, *jb)
    combo = ls + nxt

    # ── 3. Performance IS / OOS ─────────────────────────────────────────
    print("\n=== 3. Dollar-neutral L/S ($1 per leg), net of costs; monthly NW t (3 lags), sign-flip p on trades ===")
    perf = {}
    for per in ("IS", "OOS"):
        perf[per] = {}
        for name, r in (("month_end", ls), ("next_month", nxt), ("combined", combo)):
            st = stats_block(r.loc[sl[per]])
            perf[per][name] = st
            print(f"  [{per}] {name:10s} Sharpe {st['sharpe_daily_ann']:5.2f}  ann {st['ann_return']:6.2%}  "
                  f"trades {st['n_trades']:3d}  hit {st['hit_rate']:.0%}  mean/trade {st['mean_trade_bp']:6.1f} bp  "
                  f"NW t {st['nw_t']:5.2f} (p={st['nw_p']:.3f})  sign-flip p={st['sign_flip_p']:.3f}")
    oos_tr = monthly_sum(ls.loc[sl["OOS"]])
    oos_tr = oos_tr[oos_tr != 0]
    gross_mean = oos_tr.mean() + 4 * COST_SIDE
    perf["OOS"]["month_end"]["break_even_cost_side_bp"] = float(gross_mean / 4 * 1e4)
    print(f"  OOS month-end gross mean per trade {gross_mean * 1e4:.1f} bp -> break-even cost {gross_mean / 4 * 1e4:.1f} bp per side per leg")
    # direction breakdown: is it a reversal, or a calendar drift in one asset?
    brk = {}
    for name, r, sgn in (("month_end", ls, -1.0), ("next_month", nxt, jb[1])):
        sig = month_signal(ra, rb, k, gap)
        m = monthly_sum(r.loc[sl["OOS"]])
        m = m[m != 0]
        key = m.index - (1 if name == "next_month" else 0)
        long_spy = (sgn * np.sign(sig.reindex(key).to_numpy())) > 0
        brk[name] = {"long_spy_n": int(long_spy.sum()), "long_spy_mean_bp": float(m[long_spy].mean() * 1e4),
                     "long_bond_n": int((~long_spy).sum()), "long_bond_mean_bp": float(m[~long_spy].mean() * 1e4)}
        print(f"  OOS {name}: long-SPY trades {brk[name]['long_spy_n']} avg {brk[name]['long_spy_mean_bp']:.1f} bp | "
              f"long-TLT trades {brk[name]['long_bond_n']} avg {brk[name]['long_bond_mean_bp']:.1f} bp")
    res["performance_ls"] = perf
    res["oos_direction_breakdown"] = brk

    # ── 4. Long-only tilt vs static 60/40 ───────────────────────────────
    print(f"\n=== 4. Long-only: 60/40 SPY/TLT, tilted {TILT:.0%} toward the laggard over the window, vs static 60/40 ===")
    base = BASE_W * ra + (1 - BASE_W) * rb
    tilt = base + build(ra, rb, k, gap, thr, weight=TILT)
    lo = {}
    for per in ("IS", "OOS"):
        b, t, r_f = base.loc[sl[per]], tilt.loc[sl[per]], rf.loc[sl[per]]
        mb, mt = metrics(b, r_f), metrics(t, r_f)
        sd = sharpe_diff_bootstrap(t - r_f, b - r_f, 252, n_boot=2000, seed=2)
        lo[per] = {"tilt": mt, "static_60_40": mb, "sharpe_diff": sd}
        print(f"  [{per}] tilt CAGR {mt['CAGR']:.2%} Sharpe {mt['Sharpe']:.3f} MaxDD {mt['MaxDD']:.1%} | "
              f"static CAGR {mb['CAGR']:.2%} Sharpe {mb['Sharpe']:.3f} MaxDD {mb['MaxDD']:.1%} | "
              f"diff {sd['diff']:+.3f} (90% CI {sd['ci90'][0]:+.3f}..{sd['ci90'][1]:+.3f}, boot p={sd['p_one_sided']:.3f})")
    res["long_only_tilt"] = lo

    # ── 5. Placebo: same rule shifted to mid-month windows ──────────────
    print("\n=== 5. Placebo: same k-day reversal rule, window shifted `shift` days before month end (OOS) ===")
    pl = {}
    for shift in range(0, 13):
        r = build(ra, rb, k, gap, thr, shift=shift).loc[sl["OOS"]]
        pl[shift] = {"sharpe": ann_sharpe(r), "mean_month_bp": float(monthly_sum(r).mean() * 1e4)}
    vals = np.array([v["sharpe"] for s, v in pl.items() if s >= 3])
    act = pl[0]["sharpe"]
    rank_p = float((np.sum(vals >= act) + 1) / (len(vals) + 1))
    print("  " + ", ".join(f"{s}:{v['sharpe']:.2f}" for s, v in pl.items()))
    print(f"  actual (shift 0) OOS Sharpe {act:.2f}; share of mid-month placebos (shift 3-12) >= it: p={rank_p:.2f}")
    # combined rule with a pseudo month end `shift` days early: reversal over the k days before
    # it, unwind over the j days after it (all inside the real month)
    sig_c = {}
    for shift in range(jb[0], 13):
        sig = month_signal(ra, rb, k, gap, shift)
        a = ls_returns(ra, rb, sig, range_flags(ra.index, shift, shift + k), thr, -1.0, COST_SIDE)
        b = ls_returns(ra, rb, sig, range_flags(ra.index, shift - jb[0], shift), thr, jb[1], COST_SIDE)
        sig_c[shift] = ann_sharpe((a + b).loc[sl["OOS"]])
    act_c = perf["OOS"]["combined"]["sharpe_daily_ann"]
    vals_c = np.array([v for s_, v in sig_c.items() if s_ >= 5])
    rank_pc = float((np.sum(vals_c >= act_c) + 1) / (len(vals_c) + 1))
    print("  combined rule at a pseudo month end `shift` days early (OOS Sharpe): "
          + ", ".join(f"{s_}:{v:.2f}" for s_, v in sig_c.items()))
    print(f"  actual combined OOS Sharpe {act_c:.2f}; share of placebos (shift 5-12) >= it: p={rank_pc:.2f}")
    res["placebo_shift"] = {"by_shift": pl, "rank_p": rank_p, "combined_by_shift": sig_c, "combined_rank_p": rank_pc}

    # ── 6. Robustness (information only) ────────────────────────────────
    print("\n=== 6. Robustness (information only) ===")
    rob = {}
    oos_grid = pd.Series({c: v[1] for c, v in grid.items()})
    is_grid = pd.Series({c: v[0] for c, v in grid.items()})
    rob["oos_grid_sharpe_range"] = [float(oos_grid.min()), float(oos_grid.max())]
    rob["oos_grid_median"] = float(oos_grid.median())
    rob["is_oos_rank_corr"] = float(is_grid.rank().corr(oos_grid.rank()))
    print(f"  OOS Sharpe across all {len(grid)} IS grid configs: median {oos_grid.median():.2f}, range "
          f"{oos_grid.min():.2f}..{oos_grid.max():.2f}; IS/OOS rank corr {rob['is_oos_rank_corr']:.2f}")
    for lab, (s, e) in {"2014-2019": ("2014-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", OOS[1])}.items():
        st = stats_block(ls.loc[s:e])
        rob[lab] = st
        print(f"  {lab}: month-end Sharpe {st['sharpe_daily_ann']:.2f}, mean/trade {st['mean_trade_bp']:.1f} bp, NW t {st['nw_t']:.2f}")
    ra2, rb2, _ = load("IEF")
    li = build(ra2, rb2, k, gap, thr)
    st = stats_block(li.loc[sl["OOS"]])
    rob["ief_oos"] = st
    print(f"  SPY vs IEF (same rule), OOS: Sharpe {st['sharpe_daily_ann']:.2f}, mean/trade {st['mean_trade_bp']:.1f} bp, "
          f"NW t {st['nw_t']:.2f} (p={st['nw_p']:.3f})")
    st0 = stats_block(build(ra, rb, k, gap, thr, direction=1.0).loc[sl["OOS"]])
    print(f"  Momentum (opposite direction), OOS: Sharpe {st0['sharpe_daily_ann']:.2f}")
    rob["momentum_oos"] = st0
    res["robustness"] = rob
    res["data"] = {"SPY_TLT": [str(ra.index[0].date()), str(ra.index[-1].date()), int(len(ra))]}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
