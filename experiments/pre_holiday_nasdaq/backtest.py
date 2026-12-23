"""
Pre-holiday effect on the NASDAQ Composite, 1971-2026
=====================================================
Idea: stock returns on the trading day before a market holiday are several times the average day
(Ariel 1990; Lakonishok-Smidt 1988; Kim-Park 1994). Hold the NASDAQ Composite only on the last
trading day before each scheduled US market holiday, T-bills (DTB3) otherwise. Variant: also hold
the first trading day after the holiday.

Protocol (fixed before any out-of-sample number was computed)
  * Data: FRED NASDAQCOM (price index) and DTB3, keyless, cached. The fredgraph CSV has a row for
    almost every weekday, with '.' (NaN) when the market was shut (two 2026 holidays have no row at
    all, so "no-trade weekday" = NaN or missing row). Good Friday 2019 carries a stale price
    (unchanged to 1e-4) although the market was shut; it is treated as closed.
  * Holidays: a weekday NaN counts only if it is also a scheduled NYSE holiday computed from the
    rules alone (ideas_lib/market_calendar.py). Unscheduled closures (9/11, Sandy, the 1977 blackout,
    Hurricane Gloria, presidential funerals) were not known in advance and are excluded; they are
    listed in the output and the README. Scheduled holidays that fall on a day the data show trading
    (e.g. Saturday New Year's) never enter, because only NaN weekdays are used.
  * Pre-holiday day t = last trading day before a holiday; the strategy earns close(t-1) -> close(t)
    (buy at the close of t-1, sell at the close of t). The exchange calendar is published in advance,
    so this is not look-ahead. 10 bp per round trip (a pre+post pair around one holiday is one round trip).
  * In-sample 1971-03..1999-12 picks between "pre" and "pre+post" by excess Sharpe after costs.
    Out of sample 2000-01..2026-11.
  * Dividends: 1%/yr assumed on the index (strategy and buy & hold), as in the TOM study.
  * Significance: Newey-West t of mean excess return on flagged days minus all other days; hit rate;
    random-day placebo (same number of days per calendar year drawn at random, 5000 draws, gross mean
    excess return on the drawn days); the repo's timing_test.

Run: python experiments/pre_holiday_nasdaq/backtest.py  (prints; writes results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.fred_cache import CACHE, cache_info, fred  # noqa: E402
from ideas_lib.market_calendar import (holiday_neighbour_flags, nyse_holidays, random_days_per_year,  # noqa: E402
                                      split_closures, weekday_gaps)
from ideas_lib.perf import metrics, nw_mean_diff, repo_stats  # noqa: E402
from ideas_lib.seasonality import daily_rf, strategy_returns  # noqa: E402

IS = ("1971-03-01", "1999-12-31")
OOS = ("2000-01-01", "2026-11-30")
COST_RT = 0.0010
DIV_YIELD = 0.01
N_PLACEBO = 5000


def load():
    fred("NASDAQCOM")  # make sure the cache exists
    raw = pd.read_csv(CACHE / "NASDAQCOM.csv")
    px = pd.Series(pd.to_numeric(raw["value"], errors="coerce").to_numpy(), index=pd.to_datetime(raw["date"])).dropna()
    hol = nyse_holidays(px.index[0].year, px.index[-1].year)
    # A scheduled holiday that carries a price is a data error if the price did not move (FRED has
    # 7998.063 on Good Friday 2019-04-19 vs 7998.06 the day before; the market was shut). Drop it.
    chg = px.pct_change().abs()
    on_hol = hol.index[hol.index.isin(px.index)]
    spurious = on_hol[chg.reindex(on_hol).to_numpy() < 1e-4]
    traded_on_holiday = hol[on_hol.difference(spurious)]
    px = px.drop(spurious)
    # No-trade weekdays: NaN rows and rows missing from the CSV altogether (2026-09-07 and
    # 2026-11-26 are absent rather than '.').
    gaps = weekday_gaps(px.index)
    sched, unsched = split_closures(gaps, hol)
    ret = px.pct_change().dropna()
    flags = holiday_neighbour_flags(px.index, sched.index).reindex(ret.index)
    ret = ret.loc[IS[0]:]
    flags = flags.loc[IS[0]:]
    rf = daily_rf(fred("DTB3"), ret.index)
    days = ret.index.to_series().diff().dt.days.fillna(1).to_numpy()
    div = pd.Series(DIV_YIELD * days / 365.0, index=ret.index)
    return ret + div, ret, rf, flags, sched, unsched, traded_on_holiday, spurious


def run(asset, rf, f, cost=COST_RT):
    r = strategy_returns(asset, rf, f, cost)
    m = metrics(r, rf, 252)
    m["days_per_year"] = float(f.sum() / m["Years"])
    m["exposure"] = float(f.mean())
    return r, m


def placebo(asset, rf, f, n_draws, seed=11):
    rng = np.random.default_rng(seed)
    ex = (asset - rf).to_numpy()
    counts = f.groupby(f.index.year).sum()
    actual = ex[f.to_numpy()].mean()
    null = np.array([ex[random_days_per_year(asset.index, counts, rng)].mean() for _ in range(n_draws)])
    return {"actual_mean_ex_bp": float(actual * 1e4), "null_median_bp": float(np.median(null) * 1e4),
            "null_95pct_bp": float(np.quantile(null, 0.95) * 1e4),
            "p_value": float((np.sum(null >= actual) + 1) / (n_draws + 1)), "n_draws": n_draws}


def fmt(name, m):
    return (f"  {name:26s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe(ex) {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}" + (f"  {m['days_per_year']:.1f} days/yr" if "days_per_year" in m else ""))


def main():
    st = repo_stats()
    ret, ret_px, rf, flags, sched, unsched, traded, spurious = load()
    print(f"NASDAQCOM daily returns {ret.index[0].date()} -> {ret.index[-1].date()} ({len(ret)} days); DTB3 cash; "
          f"{DIV_YIELD:.0%}/yr assumed dividend; cost {COST_RT * 1e4:.0f} bp per round trip")
    print(f"\nNo-trade weekdays (NaN or missing rows) matched to the rule-based NYSE calendar: {len(sched)} "
          f"({', '.join(f'{k}: {v}' for k, v in sched.value_counts().items())})")
    print(f"No-trade weekdays EXCLUDED (not scheduled holidays): {len(unsched)}")
    for d in unsched:
        print(f"    {d.date()} {d.day_name()[:3]}")
    print(f"Scheduled holidays with a stale (unchanged) FRED price, treated as closed: {[str(d.date()) for d in spurious]}")
    print(f"Scheduled holidays on which the data show real trading: {len(traded)} {[str(d.date()) for d in traded.index]}")
    exp = nyse_holidays(1971, 2026)
    exp = exp[(exp.index > ret.index[0]) & (exp.index <= ret.index[-1])]
    print(f"Rule-based holidays inside the sample: {len(exp)}; found as closures in the data: "
          f"{int(exp.index.isin(sched.index).sum())}")
    variants = {"pre": flags["pre"], "pre+post": flags["pre"] | flags["post"]}
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}

    # ── 1. day-level effect ────────────────────────────────────────────────
    print("\n=== 1. Mean daily excess return (NASDAQ - T-bill, +1% div), flagged days vs all other days ===")
    res = {"n_scheduled_holidays": int(len(sched)), "excluded_closures": [str(d.date()) for d in unsched],
           "stale_price_holidays_treated_closed": [str(d.date()) for d in spurious],
           "day_effect": {}}
    for per in ("IS", "OOS"):
        a, r_f = ret.loc[sl[per]], rf.loc[sl[per]]
        ex = a - r_f
        res["day_effect"][per] = {}
        for name, f in {"pre": flags["pre"], "post": flags["post"]}.items():
            f = f.loc[sl[per]]
            d = nw_mean_diff(ex, f)
            hit = float((ex[f] > 0).mean())
            hit_o = float((ex[~f] > 0).mean())
            print(f"  [{per}] {name:4s}: {d['n_in']:4d} days, mean {d['mean_in'] * 1e4:+6.1f} bp vs others {d['mean_out'] * 1e4:+5.1f} bp; "
                  f"diff NW t={d['t']:.2f} (one-sided p={d['p_one_sided']:.4f}); hit rate {hit:.0%} vs {hit_o:.0%}")
            res["day_effect"][per][name] = d | {"hit_rate": hit, "hit_rate_others": hit_o}

    # ── 2. in-sample choice ────────────────────────────────────────────────
    a, r_f = ret.loc[sl["IS"]], rf.loc[sl["IS"]]
    print("\n=== 2. In-sample (1971-1999) after costs; variant picked by excess Sharpe ===")
    is_tab = {k: run(a, r_f, f.loc[sl["IS"]])[1] for k, f in variants.items()}
    for k, m in is_tab.items():
        print(fmt(k, m))
    best = max(is_tab, key=lambda k: is_tab[k]["Sharpe"])
    print(f"Chosen on IS only: {best}")
    res["chosen"] = best
    res["is_table"] = is_tab

    # ── 3. performance and tests ───────────────────────────────────────────
    print("\n=== 3. Performance and significance (chosen variant) ===")
    perf = {}
    for per in ("IS", "OOS"):
        a, r_f, f = ret.loc[sl[per]], rf.loc[sl[per]], variants[best].loc[sl[per]]
        sr, m = run(a, r_f, f)
        mb = metrics(a, r_f, 252)
        _, m_px = run(ret_px.loc[sl[per]], r_f, f)
        ex = a - r_f
        d = nw_mean_diff(ex, f)
        pl = placebo(a, r_f, f, N_PLACEBO)
        tt = st.timing_test(f.astype(float), ex, n_permutations=2000, random_state=1)
        print(f"[{per}] {a.index[0].date()} -> {a.index[-1].date()}")
        print(fmt(f"{best} strategy", m))
        print(fmt(f"{best} price-only", m_px))
        print(fmt("Buy & hold (+1% div)", mb))
        print(f"  flagged-minus-other daily excess: {d['diff'] * 1e4:+.1f} bp, NW t={d['t']:.2f} (p={d['p_one_sided']:.4f})")
        print(f"  random-day placebo ({N_PLACEBO} draws, same days per year, gross): mean {pl['actual_mean_ex_bp']:+.1f} bp "
              f"vs null median {pl['null_median_bp']:+.1f}, 95th {pl['null_95pct_bp']:+.1f}; p={pl['p_value']:.4f}; "
              f"repo timing_test p={tt['p_value']:.4f}")
        perf[per] = {"strategy": m, "strategy_price_only": m_px, "buy_hold": mb, "flagged_minus_other": d,
                     "random_day_placebo": pl, "timing_test": tt}
    res["performance"] = perf

    # ── 4. OOS robustness (information only) ───────────────────────────────
    print("\n=== 4. OOS robustness (information only; nothing here was used to choose) ===")
    a, r_f = ret.loc[sl["OOS"]], rf.loc[sl["OOS"]]
    rob = {"other_variant": {}, "cost_bp_rt": {}, "subperiods": {}, "by_holiday": {}, "lag1_autocorr": {}}
    for k, f in variants.items():
        rob["other_variant"][k] = run(a, r_f, f.loc[sl["OOS"]])[1]
        print(fmt(f"OOS {k}", rob["other_variant"][k]))
    for c in (0, 10, 20, 40):
        _, mm = run(a, r_f, variants[best].loc[sl["OOS"]], c / 1e4)
        rob["cost_bp_rt"][c] = mm
        print(f"  cost {c:2d} bp RT: CAGR {mm['CAGR']:.2%}  Sharpe(ex) {mm['Sharpe']:.2f}")
    for lab, (s, e) in {"2000-2012": ("2000-01-01", "2012-12-31"), "2013-2026": ("2013-01-01", OOS[1])}.items():
        ex = ret.loc[s:e] - rf.loc[s:e]
        d = nw_mean_diff(ex, flags["pre"].loc[s:e])
        rob["subperiods"][lab] = d
        print(f"  {lab}: pre-holiday {d['mean_in'] * 1e4:+.1f} bp vs {d['mean_out'] * 1e4:+.1f} bp, NW t={d['t']:.2f}")
    # by holiday (which holiday follows each pre-holiday day), OOS
    ex = a - r_f
    pre = flags["pre"].loc[sl["OOS"]]
    nxt = pd.Series(sched.to_numpy(), index=sched.index)
    pos = np.searchsorted(nxt.index.values, ex.index[pre].values, side="right")
    names = nxt.iloc[pos].to_numpy()
    by = pd.DataFrame({"ex": ex[pre].to_numpy(), "h": names}).groupby("h")["ex"].agg(["count", "mean", lambda x: (x > 0).mean()])
    by.columns = ["n", "mean_bp", "hit"]
    by["mean_bp"] *= 1e4
    print("  OOS pre-holiday excess return by holiday:")
    print(by.round(2).to_string())
    rob["by_holiday"] = by.to_dict(orient="index")
    for lab, (s, e) in {"1971-1989": ("1971", "1989"), "1990-1999": ("1990", "1999"), "2000-2012": ("2000", "2012"),
                        "2013-2026": ("2013", "2026")}.items():
        x = ret_px.loc[s:e]
        rob["lag1_autocorr"][lab] = float(x.autocorr(1))
    print("  NASDAQ lag-1 autocorrelation of daily returns: " +
          ", ".join(f"{k} {v:+.2f}" for k, v in rob["lag1_autocorr"].items()))
    res["robustness"] = rob
    res["data"] = cache_info(["NASDAQCOM", "DTB3"])
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_rt": COST_RT, "div_yield_assumed": DIV_YIELD,
                       "placebo_draws": N_PLACEBO}
    json.dump(res, open(HERE / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
