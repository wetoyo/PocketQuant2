"""
"Sell in May" / Halloween effect on the NASDAQ Composite, 1971-2026
===================================================================
Idea (Bouman & Jacobsen 2002): stock returns are higher from November to April than from
May to October. Hold the index over the "winter" months and 3-month T-bills otherwise.

Protocol
  * Data: FRED NASDAQCOM (daily PRICE index, no dividends) and DTB3 (T-bill, % discount,
    act/360); FRED SP500 (price index, only the last ~10 years) as a check. Keyless, cached
    under experiments/ideas_lib/data/fred/ (gitignored).
  * The window (start month in Oct/Nov/Dec x end month in Mar/Apr/May, 9 windows) is chosen
    on 1971-02 .. 1999-12 ONLY, by in-sample excess Sharpe after costs. 2000-01 .. 2026-11 is
    out of sample.
  * Execution: switch at the close of the last trading day before the window starts / ends,
    so a day's return belongs to the season of its calendar month. Cost: each switch sells
    one asset and buys the other at 2 bp per side (4 bp per switch, 8 bp per year).
  * Dividends: NASDAQCOM excludes dividends. The main tables add an assumed 1%/yr dividend
    accrued daily on days in the index (strategy and buy & hold alike); price-only numbers too.
  * Tests: winter-minus-summer mean daily excess return (Welch t on days; t over yearly
    differences; sign-flip permutation and bootstrap over years); placebo: every 6-month
    window start month (12 windows); paired block bootstrap of the Sharpe difference vs buy
    & hold; a constant 50%-exposure mix as a same-exposure benchmark.

Run: python experiments/halloween_nasdaq/backtest.py  (prints; writes results/results.json)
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
from ideas_lib.perf import metrics, norm_sf, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf, strategy_returns  # noqa: E402

IS = ("1971-02-01", "1999-12-31")
OOS = ("2000-01-01", "2026-11-30")
SWITCH_COST = 0.0004  # 2 bp sell + 2 bp buy per switch
COST_RT = 2 * SWITCH_COST  # in and out once a year
DIV_YIELD = 0.01
GRID = [(s, e) for s in (10, 11, 12) for e in (3, 4, 5)]
N_PERM = 20000
OUT = HERE / "results"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


# ───────────────────────────── pure helpers ─────────────────────────────

def window_months(start: int, end: int) -> list[int]:
    """Calendar months from ``start`` to ``end`` inclusive, wrapping over the year end."""
    out, m = [start], start
    while m != end:
        m = m % 12 + 1
        out.append(m)
    return out


def season_flags(dates: pd.DatetimeIndex, start: int, end: int) -> pd.Series:
    """True on days whose calendar month is in the (start..end) holding window."""
    d = pd.DatetimeIndex(dates)
    return pd.Series(np.isin(d.month, window_months(start, end)), index=d, name="in")


def season_year(dates: pd.DatetimeIndex, start: int) -> np.ndarray:
    """Label each day with the 'season year': a window starting in month ``start`` belongs to the
    year it ends in, and the following off-season to the same label (Nov y-1..Apr y, May y..Oct y)."""
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= start, d.year + 1, d.year)


def yearly_differences(ex: pd.Series, flags: pd.Series, start: int) -> pd.Series:
    """Per season-year: mean daily excess return in the window minus outside it (complete years only)."""
    df = pd.DataFrame({"ex": ex, "in": flags.reindex(ex.index).astype(bool), "y": season_year(ex.index, start)})
    g = df.groupby(["y", "in"])["ex"].agg(["mean", "size"]).unstack()
    ok = (g["size"][True] >= 40) & (g["size"][False] >= 40)
    return (g["mean"][True] - g["mean"][False])[ok].dropna()


def welch_t(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = d / se
    return {"diff": float(d), "t": float(t), "p_one_sided": norm_sf(t)}


def sign_flip_p(x, n: int = N_PERM, seed: int = 0) -> float:
    """One-sided p that the mean of x is > 0 under random sign flips (exchangeable years)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(n, len(x)))
    null = (s * x).mean(axis=1)
    return float((np.sum(null >= x.mean() - 1e-15) + 1) / (n + 1))


def bootstrap_mean_ci(x, n: int = 10000, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(len(x), size=(n, len(x)))].mean(axis=1)
    return {"ci90": [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))], "p_one_sided": float((m <= 0).mean())}


def seasonal_test(ex: pd.Series, flags: pd.Series, start: int, seed: int = 0) -> dict:
    """Winter-minus-summer tests on daily excess returns."""
    f = flags.reindex(ex.index).astype(bool)
    w = welch_t(ex[f], ex[~f])
    yd = yearly_differences(ex, f, start)
    t_y = yd.mean() / (yd.std(ddof=1) / math.sqrt(len(yd)))
    return {"mean_in_bp": float(ex[f].mean() * 1e4), "mean_out_bp": float(ex[~f].mean() * 1e4),
            "daily_welch": w, "n_years": int(len(yd)), "yearly_mean_diff_bp": float(yd.mean() * 1e4),
            "yearly_t": float(t_y), "yearly_p_normal": norm_sf(t_y), "years_positive": int((yd > 0).sum()),
            "sign_flip_p": sign_flip_p(yd.to_numpy(), seed=seed), "bootstrap": bootstrap_mean_ci(yd.to_numpy(), seed=seed)}


def placebo_all_starts(ex: pd.Series, length: int = 6) -> pd.DataFrame:
    """Winter-minus-rest test for every possible start month of a ``length``-month window."""
    rows = []
    for s in range(1, 13):
        e = (s + length - 2) % 12 + 1
        f = season_flags(ex.index, s, e)
        st = seasonal_test(ex, f, s)
        rows.append({"start": MONTHS[s - 1], "end": MONTHS[e - 1], "mean_in_bp": st["mean_in_bp"],
                     "mean_out_bp": st["mean_out_bp"], "diff_bp": st["mean_in_bp"] - st["mean_out_bp"],
                     "daily_t": st["daily_welch"]["t"], "yearly_t": st["yearly_t"]})
    return pd.DataFrame(rows)


def accrued_div(dates: pd.DatetimeIndex, yld: float) -> pd.Series:
    days = pd.DatetimeIndex(dates).to_series().diff().dt.days.fillna(1).to_numpy()
    return pd.Series(yld * days / 365.0, index=dates)


# ───────────────────────────── main ─────────────────────────────

def load():
    px = fred("NASDAQCOM")
    px = px[px.index < px.index[-1].to_period("M").start_time]  # complete months only
    ret = px.pct_change().dropna().loc[IS[0]:]
    rf = daily_rf(fred("DTB3"), ret.index)
    return ret, rf


def fmt(name, m):
    return (f"  {name:30s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}  Calmar {m['Calmar']:5.2f}")


def main():
    OUT.mkdir(exist_ok=True)
    ret_px, rf = load()
    ret = ret_px + accrued_div(ret_px.index, DIV_YIELD)
    print(f"NASDAQCOM daily {ret.index[0].date()} -> {ret.index[-1].date()} ({len(ret)} days); DTB3 cash; "
          f"assumed dividend {DIV_YIELD:.0%}/yr (NASDAQCOM is a price index); cost {SWITCH_COST * 1e4:.0f} bp per switch")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    res = {}

    # ── 1. IS window choice ──────────────────────────────────────────────
    a, r_f = ret.loc[sl["IS"]], rf.loc[sl["IS"]]
    grid = {}
    for s, e in GRID:
        f = season_flags(a.index, s, e)
        grid[(s, e)] = metrics(strategy_returns(a, r_f, f, COST_RT), r_f, 252)["Sharpe"]
    best = max(grid, key=grid.get)
    print("\n=== 1. In-sample (1971-1999) excess Sharpe after costs, start month x end month ===")
    g = pd.Series({(MONTHS[s - 1], MONTHS[e - 1]): v for (s, e), v in grid.items()}).unstack()
    print(g.round(3).to_string())
    print(f"Chosen on IS only: hold {MONTHS[best[0] - 1]}-{MONTHS[best[1] - 1]} (IS Sharpe {grid[best]:.3f})")
    res["is_grid_sharpe"] = {f"{MONTHS[s - 1]}-{MONTHS[e - 1]}": v for (s, e), v in grid.items()}
    res["chosen"] = f"{MONTHS[best[0] - 1]}-{MONTHS[best[1] - 1]}"
    flags = season_flags(ret.index, *best)

    # ── 2. Performance and tests ─────────────────────────────────────────
    print("\n=== 2. Performance (Sharpe over T-bills) and winter-minus-summer tests ===")
    perf = {}
    for per in ("IS", "OOS"):
        a, r_f, f, apx = ret.loc[sl[per]], rf.loc[sl[per]], flags.loc[sl[per]], ret_px.loc[sl[per]]
        strat = strategy_returns(a, r_f, f, COST_RT)
        mix = 0.5 * a + 0.5 * r_f  # constant 50% exposure, rebalanced daily, no cost
        p = {"halloween": metrics(strat, r_f, 252), "buy_hold": metrics(a, r_f, 252), "mix_50_50": metrics(mix, r_f, 252),
             "halloween_price_only": metrics(strategy_returns(apx, r_f, f, COST_RT), r_f, 252),
             "buy_hold_price_only": metrics(apx, r_f, 252), "exposure": float(f.mean())}
        p["tests"] = seasonal_test(a - r_f, f, best[0], seed=1)
        p["sharpe_diff_vs_bh"] = sharpe_diff_bootstrap(strat - r_f, a - r_f, 252, n_boot=2000, seed=1)
        perf[per] = p
        print(f"[{per}] {a.index[0].date()} -> {a.index[-1].date()}  (exposure {p['exposure']:.0%})")
        print(fmt(f"Halloween {res['chosen']} (+1% div)", p["halloween"]))
        print(fmt("Buy & hold (+1% div)", p["buy_hold"]))
        print(fmt("50% index / 50% bills", p["mix_50_50"]))
        print(fmt("Halloween price-only", p["halloween_price_only"]))
        print(fmt("Buy & hold price-only", p["buy_hold_price_only"]))
        t = p["tests"]
        print(f"  mean daily excess: window {t['mean_in_bp']:.2f} bp vs outside {t['mean_out_bp']:.2f} bp; "
              f"daily Welch t={t['daily_welch']['t']:.2f} (p={t['daily_welch']['p_one_sided']:.4f})")
        print(f"  over {t['n_years']} years: mean yearly diff {t['yearly_mean_diff_bp']:.2f} bp/day, t={t['yearly_t']:.2f}, "
              f"positive in {t['years_positive']}/{t['n_years']}; sign-flip p={t['sign_flip_p']:.4f}; "
              f"bootstrap 90% CI {t['bootstrap']['ci90'][0] * 1e4:.2f}..{t['bootstrap']['ci90'][1] * 1e4:.2f} bp, p={t['bootstrap']['p_one_sided']:.4f}")
        sd = p["sharpe_diff_vs_bh"]
        print(f"  Sharpe Halloween - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"block-bootstrap p={sd['p_one_sided']:.3f}  (the 50/50 mix has B&H's Sharpe by construction)")
    res["performance"] = perf

    # ── 3. Placebo: every 6-month window start ───────────────────────────
    print("\n=== 3. Placebo: every 6-month window (in minus out, mean daily excess, bp) ===")
    pl = {}
    for per in ("IS", "OOS"):
        ex = (ret - rf).loc[sl[per]]
        tab = placebo_all_starts(ex)
        tab["rank"] = tab["diff_bp"].rank(ascending=False).astype(int)
        pl[per] = tab.to_dict(orient="records")
        print(f"[{per}]")
        print(tab.round(2).to_string(index=False))
    res["placebo_6m_windows"] = pl
    print("  (A window and its complement are mirror images; only 6 of the 12 are independent.)")

    # ── 4. Robustness and checks (information only) ────────────────────────
    print("\n=== 4. Robustness (information only) ===")
    rob = {"subperiods": {}, "oos_grid_sharpe": {}}
    for lab, (s, e) in {"2000-2012": ("2000-01-01", "2012-12-31"), "2013-2026": ("2013-01-01", OOS[1])}.items():
        a, r_f, f = ret.loc[s:e], rf.loc[s:e], flags.loc[s:e]
        mh, mb = metrics(strategy_returns(a, r_f, f, COST_RT), r_f, 252), metrics(a, r_f, 252)
        t = seasonal_test(a - r_f, f, best[0], seed=2)
        rob["subperiods"][lab] = {"halloween": mh, "buy_hold": mb, "yearly_t": t["yearly_t"], "sign_flip_p": t["sign_flip_p"]}
        print(f"  {lab}: Halloween CAGR {mh['CAGR']:.1%} Sharpe {mh['Sharpe']:.2f} MaxDD {mh['MaxDD']:.0%} | "
              f"B&H CAGR {mb['CAGR']:.1%} Sharpe {mb['Sharpe']:.2f} MaxDD {mb['MaxDD']:.0%} | yearly t={t['yearly_t']:.2f}")
    a, r_f = ret.loc[sl["OOS"]], rf.loc[sl["OOS"]]
    for s, e in GRID:
        rob["oos_grid_sharpe"][f"{MONTHS[s - 1]}-{MONTHS[e - 1]}"] = metrics(
            strategy_returns(a, r_f, season_flags(a.index, s, e), COST_RT), r_f, 252)["Sharpe"]
    print("  OOS excess Sharpe for every grid window (not used): "
          + ", ".join(f"{k} {v:.2f}" for k, v in rob["oos_grid_sharpe"].items()))
    # Drop the single worst summer (2008 crash) and best summer to check concentration
    ex = (a - r_f)
    yd = yearly_differences(ex, flags.loc[sl["OOS"]], best[0])
    top = yd.sort_values()
    print(f"  OOS yearly diffs, largest 3 (bp/day): { {int(k): round(float(v) * 1e4, 1) for k, v in top.tail(3).items()} }; smallest 3: { {int(k): round(float(v) * 1e4, 1) for k, v in top.head(3).items()} }")
    trim = yd.drop(top.index[-3:])
    print(f"  OOS yearly-diff mean without the 3 largest years: {trim.mean() * 1e4:.2f} bp/day, "
          f"t={trim.mean() / (trim.std(ddof=1) / math.sqrt(len(trim))):.2f}")
    rob["oos_yearly_diffs_bp"] = {int(k): float(v * 1e4) for k, v in yd.items()}

    # S&P 500 check (FRED SP500 covers only ~10 years, all inside OOS)
    sp = fred("SP500")
    sp = sp[sp.index < sp.index[-1].to_period("M").start_time]
    spr = sp.pct_change().dropna()
    sp_rf = daily_rf(fred("DTB3"), spr.index)
    spr_d = spr + accrued_div(spr.index, 0.015)
    f_sp = season_flags(spr.index, *best)
    m_h = metrics(strategy_returns(spr_d, sp_rf, f_sp, COST_RT), sp_rf, 252)
    m_b = metrics(spr_d, sp_rf, 252)
    t_sp = seasonal_test(spr_d - sp_rf, f_sp, best[0], seed=3)
    print(f"  S&P 500 check {spr.index[0].date()} -> {spr.index[-1].date()} (+1.5%/yr assumed div): Halloween CAGR {m_h['CAGR']:.1%} "
          f"Sharpe {m_h['Sharpe']:.2f} MaxDD {m_h['MaxDD']:.0%} | B&H CAGR {m_b['CAGR']:.1%} Sharpe {m_b['Sharpe']:.2f} "
          f"MaxDD {m_b['MaxDD']:.0%} | in {t_sp['mean_in_bp']:.2f} vs out {t_sp['mean_out_bp']:.2f} bp/day, "
          f"yearly t={t_sp['yearly_t']:.2f} ({t_sp['n_years']} yrs), sign-flip p={t_sp['sign_flip_p']:.3f}")
    rob["sp500_check"] = {"halloween": m_h, "buy_hold": m_b, "tests": t_sp}
    res["robustness"] = rob
    res["data"] = cache_info(["NASDAQCOM", "DTB3", "SP500"])
    res["settings"] = {"IS": IS, "OOS": OOS, "switch_cost": SWITCH_COST, "div_yield_assumed": DIV_YIELD}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
