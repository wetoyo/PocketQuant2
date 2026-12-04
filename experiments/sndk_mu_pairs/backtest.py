"""
Beta-hedged pairs trading: SNDK vs MU
======================================================================
Question: do deviations of SNDK from its beta-adjusted relation to MU predict
reversals strongly enough to make money out of sample after costs?

Model (rolling OLS on simple returns, window W ending at bar t-1):
    r_SNDK(t) = a(t-1) + b(t-1) * r_MU(t) + eps(t)     <- eps is out-of-sample
    X(t) = X(t-1) + eps(t)                             <- cumulative residual

Signals (all computed from data up to bar t):
  cumres   z of X over its trailing W bars (the hypothesis being tested)
  reversal last-bar residual eps(t) / std_W(eps)       (short-term residual reversal)
  price    z of the log-price spread ln P_S - c - h ln P_M, h by rolling OLS on log prices
           (conventional price-based pairs)

Book: s = +1 long SNDK / short b x MU, s = -1 the reverse, weights scaled to
gross exposure 1 (w_S = s/(1+|b|), w_M = -s b/(1+|b|)). Enter at |z| > entry,
exit at |z| < exit. The signal decided at the close of bar t is executed at the
close of bar t+1 with the hedge ratio known at t; returns are per $1 gross.

Costs: fee + slippage per $ traded on every leg (entries, exits, flips, daily hedge
rebalancing, drift), short-borrow fees accrued per bar on each short leg.

Evaluation
  1. Relation diagnostics: beta / corr / R^2 and their stability.
  2. Stationarity of X: ADF + KPSS on the raw (un-normalised) X, AR(1) half-life.
  3. Predictive regressions: forward residual vs today's z (HAC t-stats). This is
     the direct test of the hypothesis, independent of trading rules.
  4. Fixed a-priori config (W = 60 days, entry 2.0, exit 0.5), daily and hourly.
  5. Walk-forward: grid re-selected each quarter on expanding IS by net Sharpe,
     traded on the next quarter (OOS = 2026).
  6. Residual-shuffle placebo: shuffle the order of SNDK's residuals (keeps MU,
     beta path and residual distribution; destroys any reversal) and rerun the
     whole pipeline. p = share of placebo paths with Sharpe >= actual.
  7. Exposure of the strategy and of the hedged spread to SPY and SOXX.
  8. Sensitivity grids and cost / borrow / hedge-rebalancing variants.

Run:  python experiments/sndk_mu_pairs/backtest.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from statsmodels.tsa.stattools import adfuller, kpss  # noqa: E402

HERE = Path(__file__).parent
sys.path.append(str(HERE))
sys.path.append(str(HERE.parent.parent))

from backtester import monte_carlo, p_value_test  # noqa: E402
from data import daily_prices, hourly_prices  # noqa: E402

OUT = HERE / "results"
OOS_START = "2026-01-01"
FOLDS = ["2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01"]
COST = 0.0005 + 0.0005          # fee + slippage per side per $ traded (10 bp)
BORROW = {"SNDK": 0.02, "MU": 0.005}   # annual short-borrow fee
BASE = {"W": 60, "entry": 2.0, "exit": 0.5}            # in days; chosen before looking
GRID_W_DAYS = [20, 40, 60, 90]
GRID_ENTRY = [1.0, 1.5, 2.0, 2.5]
GRID_EXIT = [0.0, 0.5]
N_PLACEBO = 300
FREQS = {"daily": 1, "hourly": 7}          # bars per day
SIGNALS = ["cumres", "reversal", "price"]

C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "text": "#191919", "muted": "#666666", "grid": "#e6e6e6"}


# ── model pieces ────────────────────────────────────────────────────────────
def roll_ols(y: pd.Series, x: pd.Series, w: int):
    """Rolling OLS of y on x over the window ending at each bar (inclusive)."""
    mx, my = x.rolling(w).mean(), y.rolling(w).mean()
    cov = (x * y).rolling(w).mean() - mx * my
    vx = (x * x).rolling(w).mean() - mx ** 2
    vy = (y * y).rolling(w).mean() - my ** 2
    b = cov / vx
    a = my - b * mx
    corr = cov / np.sqrt(vx * vy)
    return a, b, corr


def residuals(rs: pd.Series, rm: pd.Series, w: int):
    """Out-of-sample residual: params from the window ending t-1 applied at t."""
    a, b, _ = roll_ols(rs, rm, w)
    eps = rs - a.shift(1) - b.shift(1) * rm
    return eps, b


def signal(kind: str, px: pd.DataFrame, rets: pd.DataFrame, w: int):
    """Return (z, hedge ratio) series, both known at the close of each bar."""
    rs, rm = rets["SNDK"], rets["MU"]
    if kind in ("cumres", "reversal"):
        eps, b = residuals(rs, rm, w)
        if kind == "cumres":
            x = eps.cumsum()          # NaN warm-up stays NaN; cumsum skips it
            x[eps.isna()] = np.nan
            z = (x - x.rolling(w).mean()) / x.rolling(w).std()
        else:
            z = eps / eps.rolling(w).std().shift(1)
        return z, b
    ls, lm = np.log(px["SNDK"]), np.log(px["MU"])
    c, h, _ = roll_ols(ls, lm, w)
    spread = ls - c - h * lm
    # in-window residual std of the price regression (same window as the fit)
    res_sd = np.sqrt(((ls - ls.rolling(w).mean()) ** 2).rolling(w).mean() -
                     h ** 2 * ((lm - lm.rolling(w).mean()) ** 2).rolling(w).mean()).clip(lower=1e-6)
    z = spread / res_sd
    return z, h


def states(z: np.ndarray, entry: float, exit_: float) -> np.ndarray:
    """Threshold state machine. +1 = long SNDK spread (SNDK cheap), -1 = short."""
    s = np.zeros(len(z))
    cur = 0.0
    for i, v in enumerate(z):
        if np.isnan(v):
            cur = 0.0
        elif cur == 0:
            cur = -1.0 if v > entry else (1.0 if v < -entry else 0.0)
        elif cur == 1 and (v > -exit_):
            cur = -1.0 if v > entry else 0.0
        elif cur == -1 and (v < exit_):
            cur = 1.0 if v < -entry else 0.0
        s[i] = cur
    return s


def target_weights(s: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Weights decided at bar t (executed at t+1). Gross exposure 1."""
    b = np.nan_to_num(b)
    g = 1 + np.abs(b)
    return np.column_stack([s / g, -s * b / g])


def pnl(wt: np.ndarray, rets: np.ndarray, ppy: int, cost=COST, borrow=BORROW, rebalance="daily"):
    """
    wt[t]   target weights decided at close t (executed at close t+1)
    rets[t] simple returns of (SNDK, MU) from close t-1 to close t
    Returns dict of per-bar arrays: gross, cost, borrow, net, held weights, turnover.
    """
    n = len(wt)
    held = np.zeros((n, 2))       # weights held over bar t (set at close t-1)
    gross = np.zeros(n)
    tc = np.zeros(n)
    bc = np.zeros(n)
    turn = np.zeros(n)
    pre = np.zeros(2)             # drifted weights before trading at close t
    cur = np.zeros(2)             # weights after trading at close t
    br = np.array([borrow["SNDK"], borrow["MU"]]) / ppy
    for t in range(1, n):
        # P&L over bar t on weights set at close t-1
        held[t] = cur
        r = np.nan_to_num(rets[t])
        gross[t] = cur @ r
        bc[t] = np.sum(np.where(cur < 0, -cur, 0) * br)
        # drifted holdings, re-expressed per $1 of gross exposure (returns are per $ gross)
        dollars = cur * (1 + r)
        g = np.abs(dollars).sum()
        pre = dollars / g if g > 0 else dollars
        # trade at close t to the target decided at close t-1
        tgt = wt[t - 1]
        same_side = np.sign(tgt[0]) == np.sign(pre[0]) and tgt[0] != 0
        if rebalance == "static" and same_side:
            tgt = pre                 # hold shares; no hedge rebalance while in trade
        turn[t] = np.abs(tgt - pre).sum()
        tc[t] = turn[t] * cost
        cur = tgt
    net = gross - tc - bc
    return {"gross": gross, "tc": tc, "borrow": bc, "net": net, "held": held, "turn": turn}


def trades(held: np.ndarray, net: np.ndarray, bpd: int):
    """Per-trade stats from the held-weight path (a trade = a run of one sign)."""
    side = np.sign(held[:, 0])
    out, start = [], None
    for t in range(len(side) + 1):
        s = side[t] if t < len(side) else 0
        prev = side[t - 1] if t > 0 else 0
        if s != prev:
            if prev != 0 and start is not None:
                # include the exit cost charged at the close where the run ends
                end = min(t, len(net) - 1)
                out.append({"bars": t - start, "pnl": net[start:end + 1].sum()})
            start = t if s != 0 else None
    if not out:
        return {"n_trades": 0, "win_rate": np.nan, "avg_hold_days": np.nan}
    df = pd.DataFrame(out)
    return {"n_trades": len(df), "win_rate": (df.pnl > 0).mean(), "avg_hold_days": df.bars.mean() / bpd}


def metrics(res: dict, idx: pd.DatetimeIndex, ppy: int, bpd: int, period=None) -> dict:
    m = pd.Series(True, index=idx) if period is None else (idx >= period[0]) & (idx <= period[1])
    m = np.asarray(m)
    g, n = res["gross"][m], res["net"][m]
    eq = np.cumprod(1 + n)
    yrs = m.sum() / ppy
    sd = n.std(ddof=1)
    out = {
        "ann_gross": g.mean() * ppy, "ann_net": n.mean() * ppy,
        "ann_vol": sd * np.sqrt(ppy), "sharpe_gross": g.mean() / g.std(ddof=1) * np.sqrt(ppy) if g.std() > 0 else 0,
        "sharpe_net": n.mean() / sd * np.sqrt(ppy) if sd > 0 else 0,
        "max_dd": (eq / np.maximum.accumulate(eq) - 1).min(),
        "turnover_ann": res["turn"][m].sum() / yrs, "cost_ann": res["tc"][m].sum() / yrs,
        "borrow_ann": res["borrow"][m].sum() / yrs,
        "time_in_mkt": (np.abs(res["held"][m, 0]) > 0).mean(),
    }
    out.update(trades(res["held"][m], n, bpd))
    return out


# ── study pieces ────────────────────────────────────────────────────────────
def run_config(kind, px, rets, w_bars, entry, exit_, ppy, **kw):
    z, b = signal(kind, px, rets, w_bars)
    s = states(z.to_numpy(), entry, exit_)
    wt = target_weights(s, b.to_numpy())
    return pnl(wt, rets[["SNDK", "MU"]].to_numpy(), ppy, **kw), wt, z


def stationarity(x: pd.Series) -> dict:
    x = x.dropna()
    adf = adfuller(x, autolag="AIC")
    kp = kpss(x, regression="c", nlags="auto")
    dx, lag = x.diff().dropna(), x.shift(1).dropna().loc[x.diff().dropna().index]
    lam = sm.OLS(dx, sm.add_constant(lag)).fit().params.iloc[1]
    hl = -np.log(2) / np.log(1 + lam) if -1 < lam < 0 else np.inf
    return {"n": len(x), "adf_stat": adf[0], "adf_p": adf[1], "kpss_stat": kp[0], "kpss_p": kp[1],
            "ar1_lambda": lam, "half_life_bars": hl}


def predictive(eps: pd.Series, z: pd.Series, h: int) -> dict:
    """Forward residual sum over bars t+2..t+1+h (one-bar execution delay) on z_t."""
    fwd = sum(eps.shift(-k) for k in range(2, h + 2))
    df = pd.concat([fwd, z], axis=1, keys=["fwd", "z"]).dropna()
    fit = sm.OLS(df.fwd, sm.add_constant(df.z)).fit(cov_type="HAC", cov_kwds={"maxlags": max(h, 1)})
    return {"h": h, "slope": fit.params["z"], "t": fit.tvalues["z"], "n": len(df), "r2": fit.rsquared}


def exposure(r: pd.Series, mkt: pd.DataFrame) -> dict:
    df = pd.concat([r, mkt], axis=1).dropna()
    df.columns = ["y", "SPY", "SOXX"]
    out = {}
    for xs in (["SPY"], ["SOXX"], ["SPY", "SOXX"]):
        f = sm.OLS(df.y, sm.add_constant(df[xs])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        key = "+".join(xs)
        for x in xs:
            out[f"{key}:beta_{x}"] = f.params[x]
            out[f"{key}:t_{x}"] = f.tvalues[x]
        out[f"{key}:r2"] = f.rsquared
        out[f"{key}:alpha_ann"] = f.params["const"] * 252
        out[f"{key}:alpha_t"] = f.tvalues["const"]
    return out


def to_daily(r: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(r, index=idx)
    return (1 + s).groupby(s.index.normalize()).prod() - 1


def walk_forward(kind, px, rets, bpd, ppy):
    """Expanding-IS quarterly re-selection by IS net Sharpe; returns stitched result."""
    idx = rets.index
    cfgs, paths = [], []
    for wd in GRID_W_DAYS:
        for en in GRID_ENTRY:
            for ex in GRID_EXIT:
                res, wt, _ = run_config(kind, px, rets, wd * bpd, en, ex, ppy)
                cfgs.append((wd, en, ex))
                paths.append((res, wt))
    wt_all = np.zeros((len(idx), 2))
    chosen = []
    bounds = FOLDS + [str(idx[-1].date() + pd.Timedelta(days=1))]
    for i, f0 in enumerate(FOLDS):
        is_mask = idx < f0
        best, best_sh = None, -np.inf
        for c, (res, _) in zip(cfgs, paths):
            n = res["net"][is_mask]
            active = np.abs(res["held"][is_mask, 0]) > 0
            if active.sum() < 10 or n.std() == 0:
                continue
            sh = n.mean() / n.std()
            if sh > best_sh:
                best, best_sh = c, sh
        k = cfgs.index(best)
        oos = (idx >= f0) & (idx < bounds[i + 1])
        # weights decided at the last IS bar belong to the new config too
        first = np.argmax(oos) - 1
        oos[first] = True
        wt_all[oos] = paths[k][1][oos]
        chosen.append({"fold": f0, "W_days": best[0], "entry": best[1], "exit": best[2],
                       "is_sharpe": best_sh * np.sqrt(ppy)})
    res = pnl(wt_all, rets[["SNDK", "MU"]].to_numpy(), ppy)
    return res, chosen


def shuffled_paths(px, rets, w_bars, n, seed=7):
    """
    Placebo data: keep MU, the rolling-beta fit and the residual distribution, but
    shuffle the time order of SNDK's out-of-sample residuals (destroys any reversal),
    then rebuild SNDK's returns and price path.
    """
    rng = np.random.default_rng(seed)
    eps, _ = residuals(rets["SNDK"], rets["MU"], w_bars)
    valid = eps.notna().to_numpy()
    e = eps.to_numpy()
    base = rets["SNDK"].to_numpy() - np.nan_to_num(e)
    for _ in range(n):
        e2 = e.copy()
        e2[valid] = rng.permutation(e[valid])
        rs = np.where(valid, base + np.nan_to_num(e2), rets["SNDK"].to_numpy())
        r2 = rets.copy()
        r2["SNDK"] = rs
        p2 = px.copy()
        p2["SNDK"] = px["SNDK"].iloc[0] * np.cumprod(1 + np.nan_to_num(rs))
        yield p2, r2


def _sharpe(n, ppy):
    return n.mean() / n.std() * np.sqrt(ppy) if n.std() > 0 else 0.0


def _summ(actual, sh):
    sh = np.array(sh)
    return {"actual": actual, "null_median": float(np.median(sh)), "null_p95": float(np.percentile(sh, 95)),
            "p_value": float((sh >= actual).mean()), "n": len(sh)}, sh


def placebo(kind, px, rets, w_bars, entry, exit_, ppy, actual_sharpe, n=N_PLACEBO):
    """Fixed config, full period."""
    sh = [_sharpe(run_config(kind, p2, r2, w_bars, entry, exit_, ppy)[0]["net"], ppy)
          for p2, r2 in shuffled_paths(px, rets, w_bars, n)]
    return _summ(actual_sharpe, sh)


def placebo_wf(kind, px, rets, bpd, ppy, actual_sharpe, n):
    """Whole walk-forward procedure (grid search included), OOS 2026 Sharpe."""
    m = np.asarray(rets.index >= OOS_START)
    sh = [_sharpe(walk_forward(kind, p2, r2, bpd, ppy)[0]["net"][m], ppy)
          for p2, r2 in shuffled_paths(px, rets, BASE["W"] * bpd, n)]
    return _summ(actual_sharpe, sh)


# ── plotting helpers ────────────────────────────────────────────────────────
def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11, color=C["text"])
    if ylabel:
        ax.set_ylabel(ylabel, color=C["muted"], fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])
    ax.tick_params(colors=C["muted"], labelsize=8)
    ax.grid(axis="y", color=C["grid"], linewidth=0.8)


def fmt_pct(v):
    return f"{v:.1%}"


# ── main ────────────────────────────────────────────────────────────────────
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    data = {"daily": daily_prices(), "hourly": hourly_prices()}
    report = {}

    # data sanity: hourly closes at the last bar of each day vs daily closes
    hd = data["hourly"].groupby(data["hourly"].index.normalize()).last()
    ratio = (hd[["SNDK", "MU"]] / data["daily"][["SNDK", "MU"]].reindex(hd.index)).dropna()
    print(f"Daily {data['daily'].index[0].date()} -> {data['daily'].index[-1].date()} ({len(data['daily'])} bars); "
          f"hourly {data['hourly'].index[0]} -> {data['hourly'].index[-1]} ({len(data['hourly'])} bars)")
    print(f"Hourly last-bar / daily close ratio: SNDK {ratio.SNDK.min():.3f}-{ratio.SNDK.max():.3f}, "
          f"MU {ratio.MU.min():.3f}-{ratio.MU.max():.3f}")

    # ── 1. relation diagnostics ────────────────────────────────────────────
    d = data["daily"]
    rd = d.pct_change().dropna()
    full = sm.OLS(rd.SNDK, sm.add_constant(rd.MU)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    diag = {"daily_full_beta": full.params["MU"], "daily_full_beta_se": full.bse["MU"],
            "daily_full_alpha_ann": full.params["const"] * 252, "daily_full_r2": full.rsquared,
            "daily_corr": rd.SNDK.corr(rd.MU)}
    rh = data["hourly"].pct_change().dropna()
    fh = sm.OLS(rh.SNDK, sm.add_constant(rh.MU)).fit()
    diag.update({"hourly_full_beta": fh.params["MU"], "hourly_full_r2": fh.rsquared, "hourly_corr": rh.SNDK.corr(rh.MU)})
    q = {}
    for per, g in rd.groupby(rd.index.to_period("Q")):
        f = sm.OLS(g.SNDK, sm.add_constant(g.MU)).fit()
        q[str(per)] = {"beta": f.params["MU"], "se": f.bse["MU"], "r2": f.rsquared, "corr": g.SNDK.corr(g.MU),
                       "vol_SNDK": g.SNDK.std() * np.sqrt(252), "vol_MU": g.MU.std() * np.sqrt(252), "n": len(g)}
    qt = pd.DataFrame(q).T
    roll = {w: roll_ols(rd.SNDK, rd.MU, w) for w in (20, 60, 120)}
    for w, (_, b, c) in roll.items():
        diag[f"roll{w}_beta_min"], diag[f"roll{w}_beta_max"] = b.min(), b.max()
        diag[f"roll{w}_beta_sd"] = b.std()
        diag[f"roll{w}_r2_median"] = (c ** 2).median()
    print("\n=== 1. Relation diagnostics ===")
    print(pd.Series(diag).round(3).to_string())
    print("\nQuarterly OLS (daily returns):")
    print(qt.astype(float).round(2).to_string())
    report["diagnostics"] = diag
    qt.to_csv(OUT / "beta_by_quarter.csv")

    # ── 2. stationarity + 3. predictive regressions ────────────────────────
    st_rows, pr_rows = {}, []
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        w = BASE["W"] * bpd
        eps, _ = residuals(r.SNDK, r.MU, w)
        x = eps.cumsum()
        x[eps.isna()] = np.nan
        st_rows[(fq, "X: rolling OOS residual (W=60d)")] = stationarity(x)
        static_eps = sm.OLS(r.SNDK, sm.add_constant(r.MU)).fit().resid
        st_rows[(fq, "X: full-sample static beta (in-sample)")] = stationarity(static_eps.cumsum())
        hh = sm.OLS(np.log(px.SNDK), sm.add_constant(np.log(px.MU))).fit()
        st_rows[(fq, "log-price spread (static h, in-sample)")] = stationarity(hh.resid)
        z_c, _ = signal("cumres", px, r, w)
        z_r, _ = signal("reversal", px, r, w)
        z_p, _ = signal("price", px, r, w)
        lb = sm.stats.acorr_ljungbox(eps.dropna(), lags=[1, 5, 10])
        ac = [eps.autocorr(k) for k in (1, 2, 3, 5)]
        print(f"\n[{fq}] residual autocorr lags 1,2,3,5: {np.round(ac, 3)}; Ljung-Box p (1,5,10): "
              f"{np.round(lb['lb_pvalue'].to_numpy(), 3)}")
        report[f"{fq}_resid_autocorr"] = dict(zip(["1", "2", "3", "5"], ac))
        report[f"{fq}_ljungbox_p"] = lb["lb_pvalue"].tolist()
        for hd_ in (1, 5, 20):
            for nm, z in (("cumres", z_c), ("reversal", z_r), ("price", z_p)):
                for per, mask in (("full", slice(None)), ("2026", slice(OOS_START, None))):
                    row = predictive(eps.loc[mask], z.loc[mask], hd_ * bpd)
                    pr_rows.append({"freq": fq, "signal": nm, "period": per, "h_days": hd_, **row})
        if fq == "daily":
            dx_daily, eps_daily, zc_daily = x, eps, z_c
        else:
            dx_hourly = x
    st = pd.DataFrame(st_rows).T
    pr = pd.DataFrame(pr_rows)
    print("\n=== 2. Stationarity (raw series, no rolling normalisation) ===")
    print(st.astype(float).round(3).to_string())
    print("\n=== 3. Predictive regressions: forward residual (t+2..t+1+h) on z_t, HAC t ===")
    print("    reversal => negative slope")
    print(pr.pivot_table(index=["freq", "signal", "h_days"], columns="period", values=["slope", "t"])
          .round(4).to_string())
    st.to_csv(OUT / "stationarity.csv")
    pr.to_csv(OUT / "predictive_regressions.csv", index=False)

    # ── 4. fixed a-priori configs ──────────────────────────────────────────
    rows, curves, fixed_res = {}, {}, {}
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        ppy = 252 * bpd
        for kind in SIGNALS:
            res, wt, z = run_config(kind, px, r, BASE["W"] * bpd, BASE["entry"], BASE["exit"], ppy)
            fixed_res[(fq, kind)] = (res, r.index)
            for per, rng in (("full", None), ("IS 2025", (r.index[0], pd.Timestamp("2025-12-31 23:59"))),
                             ("OOS 2026", (pd.Timestamp(OOS_START), r.index[-1]))):
                rows[(fq, kind, per)] = metrics(res, r.index, ppy, bpd, rng)
            curves[(fq, kind)] = pd.Series(np.cumprod(1 + res["net"]), index=r.index)
    ft = pd.DataFrame(rows).T
    print(f"\n=== 4. Fixed config (W={BASE['W']}d, entry {BASE['entry']}, exit {BASE['exit']}), "
          f"costs {COST * 1e4:.0f} bp/side, borrow SNDK {BORROW['SNDK']:.1%} MU {BORROW['MU']:.1%} ===")
    print(ft.astype(float).round(3).to_string())
    ft.to_csv(OUT / "fixed_config.csv")

    # ── 5. walk-forward ────────────────────────────────────────────────────
    wf_rows, wf_choices, wf_curves = {}, {}, {}
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        ppy = 252 * bpd
        for kind in SIGNALS:
            res, ch = walk_forward(kind, px, r, bpd, ppy)
            wf_rows[(fq, kind)] = metrics(res, r.index, ppy, bpd, (pd.Timestamp(OOS_START), r.index[-1]))
            wf_choices[f"{fq}/{kind}"] = ch
            m = r.index >= OOS_START
            wf_curves[(fq, kind)] = pd.Series(np.cumprod(1 + res["net"][m]), index=r.index[m])
    wft = pd.DataFrame(wf_rows).T
    print("\n=== 5. Walk-forward OOS 2026 (quarterly re-selection on expanding IS) ===")
    print(wft.astype(float).round(3).to_string())
    for k, v in wf_choices.items():
        print(f"  {k}: " + "; ".join(f"{c['fold']}: W={c['W_days']} in={c['entry']} out={c['exit']} "
                                     f"(IS Sh {c['is_sharpe']:.2f})" for c in v))
    wft.to_csv(OUT / "walk_forward_oos.csv")

    # ── 6. placebo + repo robustness tests ─────────────────────────────────
    print("\n=== 6. Residual-shuffle placebo (fixed config, full period, net Sharpe) ===")
    plac, plac_dist = {}, {}
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        for kind in SIGNALS:
            act = rows[(fq, kind, "full")]["sharpe_net"]
            p, dist = placebo(kind, px, r, BASE["W"] * bpd, BASE["entry"], BASE["exit"], 252 * bpd, act,
                              n=N_PLACEBO if fq == "daily" else 100)
            plac[f"fixed {fq}/{kind}"], plac_dist[(fq, kind)] = p, dist
            print(f"  fixed {fq:6s} {kind:8s}: Sharpe {act:6.2f} | null median {p['null_median']:6.2f}, "
                  f"95th pct {p['null_p95']:5.2f} | p = {p['p_value']:.3f} ({p['n']} shuffles)")
    # the walk-forward results that looked positive, plus the primary hypothesis
    for fq, kind, n in (("daily", "cumres", 100), ("daily", "reversal", 100), ("hourly", "price", 40)):
        bpd = FREQS[fq]
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        act = wft.loc[(fq, kind), "sharpe_net"]
        p, _ = placebo_wf(kind, px, r, bpd, 252 * bpd, act, n)
        plac[f"walk-forward {fq}/{kind}"] = p
        print(f"  WF OOS {fq:6s} {kind:8s}: Sharpe {act:6.2f} | null median {p['null_median']:6.2f}, "
              f"95th pct {p['null_p95']:5.2f} | p = {p['p_value']:.3f} ({p['n']} shuffles of the full WF search)")
    res, idx = fixed_res[("daily", "cumres")]
    pv = p_value_test(pd.Series(res["net"], index=idx), n_permutations=2_000, random_state=42)
    mc = monte_carlo(pd.Series(res["net"], index=idx), n_simulations=500, random_state=42)
    mc_act = mc[mc.simulation_id == -1].iloc[0]
    mc_pct = (mc[mc.simulation_id != -1]["sharpe"] <= mc_act["sharpe"]).mean()
    print(f"  repo p_value_test (return shuffle): p={pv['p_value']:.3f}; monte_carlo Sharpe pct {mc_pct:.0%} "
          "(return shuffles keep mean/std, so Sharpe is unchanged by construction; uninformative here)")

    # ── 7. exposures ───────────────────────────────────────────────────────
    mk = data["daily"][["SPY", "SOXX"]].pct_change()
    ex_rows = {}
    rd_ = data["daily"].pct_change().iloc[1:]
    _, bb = residuals(rd_.SNDK, rd_.MU, BASE["W"])
    bb = bb.shift(1).fillna(1.0)
    hedged = (rd_.SNDK - bb * rd_.MU) / (1 + bb.abs())
    ex_rows["hedged spread, always long (1 SNDK : -b MU)"] = exposure(hedged, mk)
    for fq in FREQS:
        for kind in SIGNALS:
            res, idx = fixed_res[(fq, kind)]
            sr = pd.Series(res["net"], index=idx) if fq == "daily" else to_daily(res["net"], idx)
            ex_rows[f"{fq} {kind} (fixed, net)"] = exposure(sr, mk)
    ext = pd.DataFrame(ex_rows).T
    print("\n=== 7. Exposure to SPY / SOXX (daily returns, HAC t) ===")
    cols = ["SPY:beta_SPY", "SPY:t_SPY", "SOXX:beta_SOXX", "SOXX:t_SOXX", "SPY+SOXX:beta_SPY",
            "SPY+SOXX:beta_SOXX", "SPY+SOXX:r2", "SPY+SOXX:alpha_ann", "SPY+SOXX:alpha_t"]
    print(ext[cols].astype(float).round(3).to_string())
    ext.to_csv(OUT / "exposures.csv")

    # ── 8. sensitivity ─────────────────────────────────────────────────────
    print("\n=== 8. Sensitivity: net Sharpe, full period, exit 0.5 (rows W days, cols entry) ===")
    sens = {}
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        for kind in SIGNALS:
            g = {}
            for wd in GRID_W_DAYS:
                for en in GRID_ENTRY:
                    for ex in GRID_EXIT:
                        res, _, _ = run_config(kind, px, r, wd * bpd, en, ex, 252 * bpd)
                        mm = metrics(res, r.index, 252 * bpd, bpd)
                        g[(wd, en, ex)] = {"sharpe_net": mm["sharpe_net"], "sharpe_gross": mm["sharpe_gross"]}
            gdf = pd.DataFrame(g).T
            gdf.index.names = ["W_days", "entry", "exit"]
            gdf.to_csv(OUT / f"sensitivity_{fq}_{kind}.csv")
            sens[(fq, kind)] = gdf
            tab = gdf.xs(0.5, level="exit")["sharpe_net"].unstack()
            print(f"\n[{fq} {kind}]  share of 32 configs with net Sharpe > 0: "
                  f"{(gdf.sharpe_net > 0).mean():.0%}, gross > 0: {(gdf.sharpe_gross > 0).mean():.0%}")
            print(tab.round(2).to_string())

    print("\n=== 8b. Cost / borrow / rebalancing variants (fixed config, daily & hourly cumres, full period) ===")
    var_rows = {}
    for fq, bpd in FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        for label, kw in {"no costs": {"cost": 0, "borrow": {"SNDK": 0, "MU": 0}},
                          "5 bp/side": {"cost": 0.0005}, "10 bp/side (base)": {},
                          "20 bp/side": {"cost": 0.002}, "base + SNDK borrow 10%": {"borrow": {"SNDK": 0.10, "MU": 0.005}},
                          "static hedge (no rebalance)": {"rebalance": "static"}}.items():
            res, _, _ = run_config("cumres", px, r, BASE["W"] * bpd, BASE["entry"], BASE["exit"], 252 * bpd, **kw)
            mm = metrics(res, r.index, 252 * bpd, bpd)
            var_rows[(fq, label)] = {k: mm[k] for k in ("ann_net", "sharpe_net", "max_dd", "turnover_ann", "cost_ann")}
    vt = pd.DataFrame(var_rows).T
    print(vt.astype(float).round(3).to_string())
    vt.to_csv(OUT / "cost_variants.csv")

    # ── plots ──────────────────────────────────────────────────────────────
    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": C["grid"]})
    # (a) prices and rolling beta
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    for t, col in (("SNDK", C["blue"]), ("MU", C["orange"])):
        s = d[t] / d[t].iloc[0]
        ax.plot(s.index, s, color=col, lw=2, label=t)
        ax.annotate(t, (s.index[-1], s.iloc[-1]), xytext=(4, 0), textcoords="offset points", color=C["text"],
                    fontsize=9, va="center")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax, "Price, indexed to 1 on 2025-02-24 (log scale)", "x initial")
    ax = axes[1]
    for (w, (_, b, _)), col in zip(roll.items(), (C["aqua"], C["blue"], C["orange"])):
        ax.plot(b.index, b, color=col, lw=2 if w == 60 else 1.2, label=f"{w}-day rolling beta")
    ax.axhline(diag["daily_full_beta"], color=C["muted"], lw=1, ls="--", label=f"full sample {diag['daily_full_beta']:.2f}")
    ax.axhline(1.2, color=C["yellow"], lw=1, ls=":", label="hypothesised 1.2")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    style(ax, "Beta of SNDK daily returns on MU", "beta")
    fig.tight_layout()
    fig.savefig(OUT / "beta_stability.png", dpi=130)
    plt.close(fig)

    # (b) cumulative residual, daily and hourly
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, x, nm in ((axes[0], dx_daily, "daily"), (axes[1], dx_hourly, "hourly")):
        ax.plot(x.index, x, color=C["blue"], lw=1.5)
        ax.axhline(0, color=C["muted"], lw=0.8)
        style(ax, f"Cumulative out-of-sample residual X(t), {nm} bars (rolling 60-day beta)", "sum of residuals")
    fig.tight_layout()
    fig.savefig(OUT / "cumulative_residual.png", dpi=130)
    plt.close(fig)

    # (c) predictive decile plot (daily, cumres z vs next-5-day residual)
    fwd = sum(eps_daily.shift(-k) for k in range(2, 7))
    dfp = pd.concat([zc_daily, fwd], axis=1, keys=["z", "fwd"]).dropna()
    dfp["bin"] = pd.qcut(dfp.z, 10, labels=False)
    gb = dfp.groupby("bin").agg(z=("z", "mean"), fwd=("fwd", "mean"), se=("fwd", lambda v: v.std() / np.sqrt(len(v))))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(gb.z, gb.fwd * 100, yerr=1.96 * gb.se * 100, fmt="o", color=C["blue"], ms=8, lw=1.5, capsize=3)
    ax.axhline(0, color=C["muted"], lw=0.8)
    style(ax, "Next-5-day SNDK residual by decile of today's cumulative-residual z (daily)", "mean residual, % (95% CI)")
    ax.set_xlabel("z-score (decile mean)", color=C["muted"], fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "predictive_deciles.png", dpi=130)
    plt.close(fig)

    # (d) equity curves: fixed config and walk-forward OOS
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    cols = dict(zip(SIGNALS, (C["blue"], C["orange"], C["aqua"])))
    for j, fq in enumerate(FREQS):
        for i, (src, ttl) in enumerate(((curves, "fixed config, full period"), (wf_curves, "walk-forward, OOS 2026"))):
            ax = axes[i, j]
            for kind in SIGNALS:
                s = src[(fq, kind)]
                ax.plot(s.index, s, color=cols[kind], lw=1.6, label=kind)
            ax.axhline(1, color=C["muted"], lw=0.8)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            style(ax, f"{fq}: {ttl}", "net equity per $1 gross")
            ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "equity_curves.png", dpi=130)
    plt.close(fig)

    # (e) placebo distributions
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, key in zip(axes.ravel(), plac_dist):
        ax.hist(plac_dist[key], bins=30, color=C["blue"], alpha=0.85, edgecolor="white", linewidth=1)
        a = plac[f"fixed {key[0]}/{key[1]}"]["actual"]
        ax.axvline(a, color=C["orange"], lw=2, label=f"actual {a:.2f}")
        ax.legend(frameon=False, fontsize=8)
        style(ax, f"{key[0]} {key[1]}: placebo Sharpe", "count")
    fig.tight_layout()
    fig.savefig(OUT / "placebo.png", dpi=130)
    plt.close(fig)

    json.dump({"diagnostics": diag, "placebo": plac, "walk_forward_choices": wf_choices,
               "repo_p_value_test": pv, "repo_mc_sharpe_pct": mc_pct, **{k: v for k, v in report.items()
                                                                          if k != "diagnostics"}},
              open(OUT / "summary.json", "w"), indent=2, default=float)
    print(f"\nSaved results and plots to {OUT}")


if __name__ == "__main__":
    main()
