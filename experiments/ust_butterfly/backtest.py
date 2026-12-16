"""
2s5s10s Treasury butterfly mean reversion (FRED constant-maturity yields, 1976-2026)
====================================================================================
Idea: the curvature of the Treasury curve, fly = 2*y5 - y2 - y10, mean-reverts. When the fly
is unusually high (the 5-year is cheap versus the wings) buy the belly and sell the wings;
when it is unusually low do the reverse; get out when it has come back.

Protocol
  * Data: FRED DGS2, DGS5, DGS10 (daily par yields, %) and DTB3 (repo proxy). Keyless,
    cached under experiments/ideas_lib/data/fred/ (gitignored).
  * Trade (primary): a 50:50 DV01-weighted fly. Long 1 of 5-year notional; 2-year and 10-year
    notionals chosen so each wing carries half the belly's DV01 (h2*D2 = h10*D10 = D5/2).
    It is duration-neutral and its P&L is exactly -D5/2 * d(fly) to first order, so the traded
    spread is the signal spread. It is not cash-neutral: the cash difference is financed or
    invested at the T-bill rate (that matters only for carry).
    Variant: cash-AND-duration-neutral weights (h2 + h10 = 1, h2*D2 + h10*D10 = D5).
  * Durations: modified duration of a par bond at today's yield,
    D = (1 - (1 + y/2)^(-2M)) / y (semiannual). Hedge ratios use the previous close's yields and
    are reset daily (the small rebalancing trades are not charged).
  * P&L per unit of belly notional, day t: pos(t-1) * -(D5 dy5 - h2 D2 dy2 - h10 D10 dy10).
    Convexity and roll-down are ignored. Carry, shown separately, is
    pos * [(y5 - r) - h2 (y2 - r) - h10 (y10 - r)] * days/365 with r = DTB3.
  * Signal at the close of day t: z = (fly - mean_N) / sd_N over the trailing N days (incl. t).
    Enter long belly if z > a, short belly if z < -a; exit a long when z < b, a short when
    z > -b. Position held from the next day.
  * Costs: 0.25 bp of yield per leg per side, i.e. 0.25 bp x (sum of the legs' DV01s) each
    time the position changes by one unit (a flip is two units).
  * N, a, b chosen on 1977-2004 from a 24-cell grid by IS net Sharpe (no carry). OOS
    2005-2026 untouched.
  * Tests (OOS): Newey-West t of daily net P&L; t over per-trade P&L; placebo with the same
    trade lengths and flat-gap lengths in shuffled order and random direction (5000 draws);
    one-extra-day execution lag (checks whether the profit is one-day bounce in the fitted
    CMT curve); full-grid OOS sensitivity.

Run: python experiments/ust_butterfly/backtest.py  (prints; writes results/results.json)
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

from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.perf import max_drawdown, nw_tstat  # noqa: E402

IS = ("1977-01-01", "2004-12-31")
OOS = ("2005-01-01", "2026-12-31")
COST_BP_LEG_SIDE = 0.25
GRID = [(n, a, b) for n in (20, 60, 120, 250) for a in (1.0, 1.5, 2.0) for b in (0.0, 0.5)]
N_PLACEBO = 5000
MAT = {"y2": 2.0, "y5": 5.0, "y10": 10.0}
OUT = HERE / "results"


# ───────────────────────────── pure helpers ─────────────────────────────

def par_mod_duration(y, maturity: float):
    """Modified duration of a semiannual par bond at yield y (decimal)."""
    y = np.asarray(y, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (1.0 - (1.0 + y / 2.0) ** (-2.0 * maturity)) / y
    return np.where(np.abs(y) < 1e-8, maturity, d)


def fly(y: pd.DataFrame) -> pd.Series:
    """Butterfly level in bp: 2*y5 - y2 - y10 (y in decimal)."""
    return (2 * y["y5"] - y["y2"] - y["y10"]) * 1e4


def hedge_ratios(y: pd.DataFrame, weighting: str = "dv01_5050") -> pd.DataFrame:
    """Wing notionals per 1 of belly notional, and durations, from each row's yields."""
    d = pd.DataFrame({k: par_mod_duration(y[k], m) for k, m in MAT.items()}, index=y.index)
    if weighting == "dv01_5050":
        h2, h10 = 0.5 * d.y5 / d.y2, 0.5 * d.y5 / d.y10
    elif weighting == "cash_duration":
        h2 = (d.y10 - d.y5) / (d.y10 - d.y2)
        h10 = (d.y5 - d.y2) / (d.y10 - d.y2)
    else:
        raise ValueError(weighting)
    return pd.DataFrame({"D2": d.y2, "D5": d.y5, "D10": d.y10, "h2": h2, "h10": h10})


def unit_pnl(y: pd.DataFrame, rf: pd.Series, weighting: str = "dv01_5050") -> pd.DataFrame:
    """Daily P&L of +1 fly unit (long belly / short wings) held from the previous close.

    Columns: price (first-order duration P&L), carry (yield minus financing, accrued), and
    dv01_sum (sum of the legs' |DV01| per 1 bp, for costs). Uses previous-close durations.
    """
    h = hedge_ratios(y, weighting).shift(1)
    dy = y.diff()
    price = -(h.D5 * dy.y5 - h.h2 * h.D2 * dy.y2 - h.h10 * h.D10 * dy.y10)
    days = y.index.to_series().diff().dt.days
    y0, r0 = y.shift(1), rf.reindex(y.index).ffill().shift(1)
    carry = ((y0.y5 - r0) - h.h2 * (y0.y2 - r0) - h.h10 * (y0.y10 - r0)) * days / 365.0
    dv01 = (h.D5 + h.h2 * h.D2 + h.h10 * h.D10) * 1e-4
    return pd.DataFrame({"price": price, "carry": carry, "dv01_sum": dv01}).iloc[1:]


def zscore(x: pd.Series, n: int) -> pd.Series:
    m = x.rolling(n, min_periods=n).mean()
    s = x.rolling(n, min_periods=n).std(ddof=1)
    return (x - m) / s


def positions(z: pd.Series, a: float, b: float) -> pd.Series:
    """Mean-reversion state machine on z (decided at each close).

    +1 (long belly) when z > a, -1 when z < -a; a long exits when z < b, a short when z > -b.
    A same-day exit and opposite entry is allowed (a flip)."""
    zz = z.to_numpy()
    out = np.zeros(len(zz))
    p = 0.0
    for i, v in enumerate(zz):
        if np.isnan(v):
            p = 0.0
        else:
            if p > 0 and v < b:
                p = 0.0
            elif p < 0 and v > -b:
                p = 0.0
            if p == 0.0:
                if v > a:
                    p = 1.0
                elif v < -a:
                    p = -1.0
        out[i] = p
    return pd.Series(out, index=z.index)


def strategy_pnl(pos: pd.Series, pnl: pd.DataFrame, cost_bp: float, with_carry: bool = False, lag: int = 1) -> pd.Series:
    """Daily net P&L: position decided at close t-lag earns day t; cost on every change."""
    held = pos.shift(lag).reindex(pnl.index).fillna(0.0)
    g = held * (pnl.price + (pnl.carry if with_carry else 0.0))
    turn = held.diff().abs().fillna(held.abs())
    return g - turn * cost_bp * pnl.dv01_sum


def runs(pos: pd.Series) -> tuple[list[tuple[float, int]], list[int]]:
    """Split a position path into trades (sign, length) and the flat gaps around them.

    There is always one more gap than trades (leading/trailing gaps may be 0). Back-to-back
    trades (a flip) are separated by a zero-length gap."""
    p = pos.to_numpy()
    trades, gaps, cur = [], [], 0
    i = 0
    while i < len(p):
        if p[i] == 0:
            cur += 1
            i += 1
            continue
        gaps.append(cur)
        cur = 0
        j = i
        while j < len(p) and p[j] == p[i]:
            j += 1
        trades.append((float(p[i]), j - i))
        i = j
    gaps.append(cur)
    return trades, gaps


def placebo_path(trades, gaps, rng) -> np.ndarray:
    """Same trade lengths and gap lengths in random order, random trade directions."""
    lens = [L for _, L in trades]
    order = rng.permutation(len(lens))
    g = rng.permutation(gaps)
    out = []
    for k, idx in enumerate(order):
        out += [0.0] * int(g[k])
        out += [float(rng.choice([-1.0, 1.0]))] * lens[idx]
    out += [0.0] * int(g[len(order)])
    return np.array(out)


def trade_pnls(pos: pd.Series, daily: pd.Series, lag: int = 1) -> pd.Series:
    """Sum of daily net P&L over each holding run (by the held position)."""
    held = pos.shift(lag).reindex(daily.index).fillna(0.0).to_numpy()
    starts = (held != 0) & (np.concatenate(([0.0], held[:-1])) != held)
    tid = np.cumsum(starts)
    m = held != 0
    return pd.Series(daily.to_numpy()[m]).groupby(tid[m]).sum()


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    s = x.std(ddof=1)
    return float(x.mean() / s * math.sqrt(252)) if s > 0 else 0.0


# ───────────────────────────── main ─────────────────────────────

def load():
    y = pd.concat({k: fred(s) for k, s in (("y2", "DGS2"), ("y5", "DGS5"), ("y10", "DGS10"))}, axis=1, sort=True).dropna() / 100.0
    rf = fred("DTB3") / 100.0
    return y, rf


def evaluate(pos, pnl, sl, with_carry=False, lag=1):
    d = strategy_pnl(pos, pnl, COST_BP_LEG_SIDE, with_carry, lag).loc[sl]
    return d


def describe(d: pd.Series, pos: pd.Series, lag: int = 1) -> dict:
    tp = trade_pnls(pos, d, lag)
    held = pos.shift(lag).reindex(d.index).fillna(0.0)
    nw = nw_tstat(d * 1e4)
    return {"Sharpe": sharpe(d), "ann_ret_pct_of_belly": float(d.mean() * 252 * 100),
            "ann_vol_pct_of_belly": float(d.std(ddof=1) * math.sqrt(252) * 100), "MaxDD": max_drawdown(d),
            "nw_t": nw["t"], "nw_p_one_sided": nw["p_one_sided"], "n_trades": int(len(tp)),
            "hit_rate": float((tp > 0).mean()) if len(tp) else float("nan"),
            "trade_t": float(tp.mean() / (tp.std(ddof=1) / math.sqrt(len(tp)))) if len(tp) > 2 else float("nan"),
            "avg_hold_days": float((held != 0).sum() / max(len(tp), 1)), "exposure": float((held != 0).mean())}


def main():
    OUT.mkdir(exist_ok=True)
    y, rf = load()
    f = fly(y)
    pnl = unit_pnl(y, rf)
    pnl_cd = unit_pnl(y, rf, "cash_duration")
    print(f"DGS2/5/10 {y.index[0].date()} -> {y.index[-1].date()} ({len(y)} days). fly = 2*y5 - y2 - y10: "
          f"mean {f.mean():.1f} bp, sd {f.std():.1f} bp")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    for per in ("IS", "OOS"):
        df = f.diff().loc[sl[per]]
        print(f"  {per}: daily d(fly) sd {df.std():.2f} bp; lag-1 autocorr of d(fly) {df.autocorr(1):+.3f}; "
              f"lag-1 autocorr of d(y5) {y.y5.diff().loc[sl[per]].autocorr(1):+.3f}")
    h = hedge_ratios(y)
    print(f"  typical hedge (median): D2 {h.D2.median():.2f}, D5 {h.D5.median():.2f}, D10 {h.D10.median():.2f}; "
          f"50:50 DV01 wings h2 {h.h2.median():.2f}, h10 {h.h10.median():.2f} per 1 belly; "
          f"round-trip cost {2 * COST_BP_LEG_SIDE * (h.D5 * 2).median():.2f} bp of belly notional "
          f"(= {2 * 2 * COST_BP_LEG_SIDE * 2:.1f} bp of fly: P&L is -(D5/2) per bp of fly)")
    res = {}

    # ── 1. IS grid ─────────────────────────────────────────────────────
    grid, pos_cache = {}, {}
    for n, a, b in GRID:
        pos = positions(zscore(f, n), a, b)
        pos_cache[(n, a, b)] = pos
        grid[(n, a, b)] = describe(evaluate(pos, pnl, sl["IS"]), pos)
    best = max(grid, key=lambda k: grid[k]["Sharpe"])
    print("\n=== 1. In-sample (1977-2004) grid, net Sharpe (no carry) / trades ===")
    for k, v in grid.items():
        print(f"  N={k[0]:3d} a={k[1]:.1f} b={k[2]:.1f}: Sharpe {v['Sharpe']:5.2f}  trades {v['n_trades']:4d}  "
              f"hit {v['hit_rate']:.0%}  avg hold {v['avg_hold_days']:.0f}d")
    print(f"Chosen on IS only: N={best[0]}, a={best[1]}, b={best[2]}")
    res["is_grid"] = {f"N{k[0]}_a{k[1]}_b{k[2]}": v for k, v in grid.items()}
    res["chosen"] = {"N": best[0], "a": best[1], "b": best[2]}
    pos = pos_cache[best]

    # ── 2. Performance ─────────────────────────────────────────────────
    print("\n=== 2. Performance (returns per unit of belly notional; Sharpe on daily P&L, x sqrt 252) ===")
    perf = {}
    for per in ("IS", "OOS"):
        rows = {
            "net": describe(evaluate(pos, pnl, sl[per]), pos),
            "gross": describe(strategy_pnl(pos, pnl, 0.0).loc[sl[per]], pos),
            "net_with_carry": describe(evaluate(pos, pnl, sl[per], with_carry=True), pos),
            "net_cash_duration_neutral": describe(evaluate(pos, pnl_cd, sl[per]), pos),
            "net_cash_duration_neutral_with_carry": describe(evaluate(pos, pnl_cd, sl[per], with_carry=True), pos),
            "net_extra_day_lag": describe(evaluate(pos, pnl, sl[per], lag=2), pos, lag=2),
            "static_long_belly_with_carry": describe((pnl.price + pnl.carry).loc[sl[per]], pd.Series(1.0, index=pnl.index)),
        }
        perf[per] = rows
        print(f"[{per}]")
        for k, v in rows.items():
            print(f"  {k:38s} Sharpe {v['Sharpe']:5.2f}  ret {v['ann_ret_pct_of_belly']:6.2f}%/yr  vol {v['ann_vol_pct_of_belly']:5.2f}%  "
                  f"NW t {v['nw_t']:5.2f} (p={v['nw_p_one_sided']:.3f})  trades {v['n_trades']:4d}  hit {v['hit_rate']:.0%}  "
                  f"trade t {v['trade_t']:5.2f}")
    res["performance"] = perf

    # ── 3. OOS placebo ─────────────────────────────────────────────────
    rng = np.random.default_rng(5)
    p_oos = pos.loc[pnl.loc[sl["OOS"]].index[0]:]
    tr, gp = runs(p_oos)
    pnl_o = pnl.loc[p_oos.index]
    actual = sharpe(strategy_pnl(p_oos, pnl_o, COST_BP_LEG_SIDE).iloc[1:])
    actual_g = sharpe(strategy_pnl(p_oos, pnl_o, 0.0).iloc[1:])
    null, null_g = np.empty(N_PLACEBO), np.empty(N_PLACEBO)
    for i in range(N_PLACEBO):
        pp = pd.Series(placebo_path(tr, gp, rng), index=p_oos.index)
        null[i] = sharpe(strategy_pnl(pp, pnl_o, COST_BP_LEG_SIDE).iloc[1:])
        null_g[i] = sharpe(strategy_pnl(pp, pnl_o, 0.0).iloc[1:])
    p_pl = float((np.sum(null >= actual) + 1) / (N_PLACEBO + 1))
    p_plg = float((np.sum(null_g >= actual_g) + 1) / (N_PLACEBO + 1))
    print(f"\n=== 3. OOS placebo: {len(tr)} trades, same lengths and gaps, shuffled order, random direction ({N_PLACEBO} draws) ===")
    print(f"  gross Sharpe {actual_g:.2f} vs placebo median {np.median(null_g):.2f}, 95th pct {np.quantile(null_g, .95):.2f}; p={p_plg:.4f}")
    print(f"  net Sharpe {actual:.2f} vs placebo median {np.median(null):.2f}, 95th pct {np.quantile(null, .95):.2f}; p={p_pl:.4f}")
    print("  (the placebo pays the same costs, so it says the timing beats random entries, not that it beats costs)")
    res["oos_placebo"] = {"n_trades": len(tr), "net_sharpe": actual, "null_median": float(np.median(null)),
                          "null_95": float(np.quantile(null, .95)), "p_value": p_pl, "gross_sharpe": actual_g,
                          "gross_null_median": float(np.median(null_g)), "p_value_gross": p_plg}

    # ── 4. Grid sensitivity (OOS, information only) ─────────────────────────
    print("\n=== 4. OOS net Sharpe for every grid cell (information only; lag-2 in brackets) ===")
    oos_grid = {}
    for k, ps in pos_cache.items():
        d1 = describe(evaluate(ps, pnl, sl["OOS"]), ps)
        d2 = describe(evaluate(ps, pnl, sl["OOS"], lag=2), ps, lag=2)
        oos_grid[k] = {"lag1": d1["Sharpe"], "lag2": d2["Sharpe"], "trades": d1["n_trades"]}
        print(f"  N={k[0]:3d} a={k[1]:.1f} b={k[2]:.1f}: OOS {d1['Sharpe']:5.2f} [{d2['Sharpe']:5.2f}]  trades {d1['n_trades']}")
    is_s = pd.Series({k: v["Sharpe"] for k, v in grid.items()})
    oos_s = pd.Series({k: v["lag1"] for k, v in oos_grid.items()})
    rc = float(is_s.rank().corr(oos_s.rank()))
    print(f"  cells with OOS net Sharpe > 0: {int((oos_s > 0).sum())}/{len(oos_s)}; median {oos_s.median():.2f}; "
          f"IS-vs-OOS rank corr {rc:.2f}; chosen ranks {int(oos_s.rank(ascending=False)[best])}/{len(oos_s)} OOS")
    # sub-periods and cost sensitivity for the chosen cell
    sub = {}
    for lab, (s, e) in {"2005-2015": ("2005-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", OOS[1])}.items():
        sub[lab] = describe(evaluate(pos, pnl, slice(s, e)), pos)
        print(f"  {lab}: net Sharpe {sub[lab]['Sharpe']:.2f}, trades {sub[lab]['n_trades']}, hit {sub[lab]['hit_rate']:.0%}")
    costs = {}
    for c in (0.0, 0.25, 0.5, 1.0):
        costs[c] = sharpe(strategy_pnl(pos, pnl, c).loc[sl["OOS"]])
    print("  OOS Sharpe by cost per leg per side: " + ", ".join(f"{c} bp: {v:.2f}" for c, v in costs.items()))
    res["oos_grid"] = {f"N{k[0]}_a{k[1]}_b{k[2]}": v for k, v in oos_grid.items()}
    res["robustness"] = {"is_oos_rank_corr": rc, "subperiods": sub, "cost_bp_leg_side": costs}
    res["data"] = cache_info(["DGS2", "DGS5", "DGS10", "DTB3"])
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_bp_leg_side": COST_BP_LEG_SIDE, "grid": GRID}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
