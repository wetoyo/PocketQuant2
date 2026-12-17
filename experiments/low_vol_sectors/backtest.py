"""
Low-volatility anomaly across the 9 original sector SPDRs, 1999-2026
====================================================================
Idea: low-risk assets earn higher risk-adjusted returns than high-risk ones (Baker,
Bradley & Wurgler 2011; Frazzini & Pedersen 2014). Each month, hold the k sector ETFs with
the lowest trailing volatility, equal weight.

Protocol
  * Data: Yahoo v8 chart API (keyless), daily adjclose (total return) of XLB XLE XLF XLI XLK
    XLP XLU XLV XLY and SPY; FRED DTB3 for the risk-free rate. Cache under
    experiments/low_vol_sectors/data/ (gitignored).
  * Signal: at the last close of each month, realised vol of daily total returns over the
    previous L trading days; hold the k lowest, equal weight, from the next day for a month
    (weights drift within the month). L in {21, 63, 126, 252}, k in {1, 2, 3, 4}, chosen on
    1999-2012 by in-sample net Sharpe (over T-bills); 2013-01..2026-11 is out of sample.
  * Benchmarks: equal-weight 9 sectors (rebalanced monthly, same cost model) and SPY.
  * Costs: 2 bp per side on turnover (sum of |weight changes| at each rebalance).
  * Tests: Sharpe difference vs SPY and vs EW (paired stationary block bootstrap); CAPM
    alpha vs SPY with Newey-West t (the beta-adjusted comparison); placebo of random k
    sectors each month (distribution of OOS Sharpe and alpha); a lowest-beta variant.

Run: python experiments/low_vol_sectors/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.fred_cache import fred  # noqa: E402
from ideas_lib.perf import metrics, ols_alpha, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402
from ideas_lib.yahoo_ohlc import daily_ohlc, total_return  # noqa: E402

SECTORS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
IS = ("1999-01-01", "2012-12-31")
OOS = ("2013-01-01", "2026-11-30")
LAST_FULL_MONTH_END = "2026-12-01"
COST_SIDE = 0.0002
L_GRID = (21, 63, 126, 252)
K_GRID = (1, 2, 3, 4)
N_PLACEBO = 1000
OUT = HERE / "results"
DATA = HERE / "data"


# ───────────────────────────── pure helpers ─────────────────────────────

def month_end_dates(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in idx."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby([idx.year, idx.month]).max().to_numpy())


def lowest_k(score: pd.Series, k: int) -> list:
    """Names of the k smallest finite scores (ties broken by name order)."""
    s = score.dropna().sort_index().sort_values(kind="mergesort")
    return list(s.index[:k])


def target_weights(R: pd.DataFrame, L: int, k: int, rank_by: str = "vol", mkt: pd.Series | None = None) -> pd.DataFrame:
    """Rows = rebalance dates (month ends) with at least L days of history; equal weight on the
    k lowest trailing-vol (or trailing-beta vs `mkt`) names, using data through that close."""
    rows = {}
    for d in month_end_dates(R.index):
        hist = R.loc[:d].tail(L)
        if len(hist) < L or hist.isna().any().any():
            continue
        if rank_by == "vol":
            score = hist.std(ddof=1)
        else:
            m = mkt.reindex(hist.index)
            score = hist.apply(lambda c: np.cov(c, m)[0, 1] / m.var(ddof=1))
        w = pd.Series(0.0, index=R.columns)
        w[lowest_k(score, k)] = 1.0 / k
        rows[d] = w
    return pd.DataFrame(rows).T


def simulate(R: pd.DataFrame, W: pd.DataFrame, cost_side: float) -> tuple[pd.Series, pd.Series]:
    """Daily returns of a portfolio rebalanced to W's rows at those closes and left to drift in
    between. Cost = cost_side x sum|w_target - w_drifted| charged on the first day after each
    rebalance. Returns (daily net returns from the day after the first rebalance, turnover)."""
    R = R.loc[W.index[0]:]
    dates = R.index
    reb = set(W.index)
    w = np.zeros(R.shape[1])
    out = np.zeros(len(dates))
    turn = {}
    pending_cost = 0.0
    X = R.fillna(0.0).to_numpy()
    for i, d in enumerate(dates):
        if i > 0:
            gross = float(w @ X[i])
            out[i] = gross - pending_cost
            pending_cost = 0.0
            w = w * (1 + X[i])
            w = w / w.sum() if w.sum() > 0 else w
        if d in reb:
            tgt = W.loc[d].reindex(R.columns).fillna(0.0).to_numpy()
            to = float(np.abs(tgt - w).sum())
            turn[d] = to
            pending_cost = to * cost_side
            w = tgt.copy()
    return pd.Series(out[1:], index=dates[1:]), pd.Series(turn)


def random_weights(R: pd.DataFrame, template: pd.DataFrame, k: int, rng) -> pd.DataFrame:
    """Placebo: on the same rebalance dates, k sectors chosen at random."""
    W = pd.DataFrame(0.0, index=template.index, columns=R.columns)
    for d in W.index:
        W.loc[d, rng.choice(R.columns.to_numpy(), size=k, replace=False)] = 1.0 / k
    return W


# ───────────────────────────── main ─────────────────────────────

def load():
    px = {t: daily_ohlc(t, DATA) for t in SECTORS + ("SPY",)}
    R = pd.concat({t: total_return(px[t]) for t in SECTORS}, axis=1)
    R = R[(R.index >= "1998-12-23") & (R.index < LAST_FULL_MONTH_END)].dropna()
    spy = total_return(px["SPY"]).reindex(R.index)
    rf = daily_rf(fred("DTB3"), R.index)
    return R, spy, rf


def fmt(name, m):
    return (f"  {name:24s} CAGR {m['CAGR']:6.1%}  Vol {m['Vol']:5.1%}  Sharpe {m['Sharpe']:5.2f}  "
            f"MaxDD {m['MaxDD']:6.1%}")


def main():
    OUT.mkdir(exist_ok=True)
    R, spy, rf = load()
    print(f"9 sector SPDRs + SPY daily total returns {R.index[0].date()} -> {R.index[-1].date()} ({len(R)} days); "
          f"cost {COST_SIDE * 1e4:.0f} bp per side on turnover")
    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    res = {"settings": {"IS": IS, "OOS": OOS, "cost_side": COST_SIDE, "L_grid": L_GRID, "k_grid": K_GRID}}

    W_ew = pd.DataFrame(1.0 / len(SECTORS), index=month_end_dates(R.index), columns=R.columns)
    ew, _ = simulate(R, W_ew, COST_SIDE)

    # ── 1. IS grid ──────────────────────────────────────────────────────
    grid, cache = {}, {}
    for L, k in product(L_GRID, K_GRID):
        W = target_weights(R, L, k)
        r, to = simulate(R, W, COST_SIDE)
        cache[(L, k)] = (r, to, W)
        # common IS start so every L is judged on the same months (after the longest lookback)
        r_is = r.loc["2000-01-01":IS[1]]
        grid[(L, k)] = {"IS": metrics(r_is, rf)["Sharpe"], "OOS": metrics(r.loc[sl["OOS"]], rf)["Sharpe"]}
    best = max(grid, key=lambda c: grid[c]["IS"])
    L, k = best
    print("\n=== 1. IS (2000-2012) excess Sharpe after costs: lookback L (rows) x k lowest-vol sectors (cols) ===")
    print(pd.Series({c: v["IS"] for c, v in grid.items()}).unstack().round(2).to_string())
    print(f"Chosen on IS: L={L} days, k={k} (IS Sharpe {grid[best]['IS']:.2f}); "
          f"EW sectors IS Sharpe {metrics(ew.loc['2000-01-01':IS[1]], rf)['Sharpe']:.2f}, "
          f"SPY {metrics(spy.loc['2000-01-01':IS[1]], rf)['Sharpe']:.2f}")
    res["is_grid"] = [{"L": c[0], "k": c[1], **v} for c, v in grid.items()]
    res["chosen"] = {"L": L, "k": k}
    lv, turn, W = cache[best]

    # ── 2. Performance and tests ─────────────────────────────────────────
    print("\n=== 2. Performance (Sharpe over T-bills), Sharpe-difference bootstrap, CAPM alpha vs SPY (NW t) ===")
    perf = {}
    for per, (s, e) in {"IS": ("2000-01-01", IS[1]), "OOS": OOS}.items():
        a, b, c, r_f = lv.loc[s:e], ew.loc[s:e], spy.loc[s:e], rf.loc[s:e]
        p = {"low_vol": metrics(a, r_f), "ew_sectors": metrics(b, r_f), "spy": metrics(c, r_f),
             "sharpe_diff_vs_spy": sharpe_diff_bootstrap(a - r_f, c - r_f, 252, n_boot=2000, seed=1),
             "sharpe_diff_vs_ew": sharpe_diff_bootstrap(a - r_f, b - r_f, 252, n_boot=2000, seed=1),
             "capm_vs_spy": ols_alpha(a - r_f, c - r_f, 252, lags=10),
             "capm_ew_vs_spy": ols_alpha(b - r_f, c - r_f, 252, lags=10),
             "turnover_per_year": float(turn.loc[s:e].sum() / (len(a) / 252))}
        # constant-beta mix of SPY and T-bills with the strategy's beta: a passive look-alike
        beta = p["capm_vs_spy"]["beta"]
        mix = beta * c + (1 - beta) * r_f
        p["beta_matched_spy_mix"] = metrics(mix, r_f)
        perf[per] = p
        print(f"[{per}] {a.index[0].date()} -> {a.index[-1].date()}  (turnover {p['turnover_per_year']:.1f}x/yr)")
        print(fmt(f"Low-vol L={L} k={k}", p["low_vol"]))
        print(fmt("EW 9 sectors", p["ew_sectors"]))
        print(fmt("SPY", p["spy"]))
        print(fmt(f"{beta:.2f}xSPY + T-bills", p["beta_matched_spy_mix"]))
        for nm in ("vs_spy", "vs_ew"):
            sd = p[f"sharpe_diff_{nm}"]
            print(f"  Sharpe diff {nm}: {sd['diff']:+.3f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), boot p={sd['p_one_sided']:.3f}")
        ca = p["capm_vs_spy"]
        print(f"  CAPM vs SPY: alpha {ca['alpha_ann']:+.2%}/yr, beta {ca['beta']:.2f}, NW t {ca['alpha_t']:.2f} "
              f"(p={ca['alpha_p_one_sided']:.3f}); EW sectors alpha {p['capm_ew_vs_spy']['alpha_ann']:+.2%} "
              f"(t {p['capm_ew_vs_spy']['alpha_t']:.2f})")
    res["performance"] = perf

    # ── 3. Placebo: random k sectors (OOS) ───────────────────────────────
    print(f"\n=== 3. Placebo: random {k} sectors each month, {N_PLACEBO} draws (OOS 2013-2026) ===")
    rng = np.random.default_rng(7)
    Wo = W.loc[pd.Timestamp(OOS[0]) - pd.offsets.MonthEnd(1):]
    sh, al = [], []
    for _ in range(N_PLACEBO):
        r, _ = simulate(R, random_weights(R, Wo, k, rng), COST_SIDE)
        r = r.loc[sl["OOS"]]
        sh.append(metrics(r, rf)["Sharpe"])
        al.append(ols_alpha(r - rf.reindex(r.index), spy.reindex(r.index) - rf.reindex(r.index), 252, lags=10)["alpha_ann"])
    sh, al = np.array(sh), np.array(al)
    a_sh = perf["OOS"]["low_vol"]["Sharpe"]
    a_al = perf["OOS"]["capm_vs_spy"]["alpha_ann"]
    pl = {"sharpe_p": float((np.sum(sh >= a_sh) + 1) / (len(sh) + 1)), "alpha_p": float((np.sum(al >= a_al) + 1) / (len(al) + 1)),
          "sharpe_median": float(np.median(sh)), "sharpe_95": float(np.quantile(sh, 0.95)),
          "alpha_median": float(np.median(al)), "alpha_95": float(np.quantile(al, 0.95))}
    print(f"  Sharpe: actual {a_sh:.2f} vs random median {pl['sharpe_median']:.2f}, 95th pct {pl['sharpe_95']:.2f}, p={pl['sharpe_p']:.3f}")
    print(f"  alpha:  actual {a_al:+.2%} vs random median {pl['alpha_median']:+.2%}, 95th pct {pl['alpha_95']:+.2%}, p={pl['alpha_p']:.3f}")
    res["placebo_random_sectors"] = pl

    # ── 4. Robustness (information only) ─────────────────────────────────
    print("\n=== 4. Robustness (information only) ===")
    rob = {}
    oo = pd.Series({c: v["OOS"] for c, v in grid.items()})
    ii = pd.Series({c: v["IS"] for c, v in grid.items()})
    rob["oos_grid"] = {f"L{c[0]}_k{c[1]}": v for c, v in oo.items()}
    rob["is_oos_rank_corr"] = float(ii.rank().corr(oo.rank()))
    print("  OOS Sharpe for every (L, k):")
    print(oo.unstack().round(2).to_string())
    print(f"  IS/OOS rank corr {rob['is_oos_rank_corr']:.2f}")
    Wb = target_weights(R, L, k, rank_by="beta", mkt=spy)
    rb_, _ = simulate(R, Wb, COST_SIDE)
    mb = metrics(rb_.loc[sl["OOS"]], rf)
    cb = ols_alpha(rb_.loc[sl["OOS"]] - rf, spy - rf, 252, lags=10)
    rob["lowest_beta_oos"] = {"metrics": mb, "capm": cb}
    print(f"  Lowest-beta {k} sectors (same L), OOS: Sharpe {mb['Sharpe']:.2f}, alpha {cb['alpha_ann']:+.2%} (t {cb['alpha_t']:.2f}), beta {cb['beta']:.2f}")
    held = (W.loc[OOS[0]:] > 0).mean().sort_values(ascending=False)
    rob["oos_holding_share"] = held.to_dict()
    print("  OOS share of months each sector is held: " + ", ".join(f"{t} {v:.0%}" for t, v in held.items()))
    for lab, (s, e) in {"2013-2019": ("2013-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", OOS[1])}.items():
        a, c, r_f = lv.loc[s:e], spy.loc[s:e], rf.loc[s:e]
        ca = ols_alpha(a - r_f, c - r_f, 252, lags=10)
        rob[lab] = {"low_vol_sharpe": metrics(a, r_f)["Sharpe"], "spy_sharpe": metrics(c, r_f)["Sharpe"], "alpha": ca}
        print(f"  {lab}: low-vol Sharpe {rob[lab]['low_vol_sharpe']:.2f} vs SPY {rob[lab]['spy_sharpe']:.2f}; "
              f"alpha {ca['alpha_ann']:+.2%} (t {ca['alpha_t']:.2f}), beta {ca['beta']:.2f}")
    res["robustness"] = rob
    res["data"] = {"first": str(R.index[0].date()), "last": str(R.index[-1].date()), "n_days": int(len(R))}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
