"""
2026-only view of the SNDK / MU study (exploratory: the date cut was chosen after
seeing the full-period results, so p-values here are optimistic).

Signals still use trailing data from 2025 for warm-up (causal); only 2026 bars are
scored. Adds the original "SNDK ~ 1.2 x MU" idea as a fixed-hedge variant.

Run:  python experiments/sndk_mu_pairs/y2026.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

HERE = Path(__file__).parent
sys.path.append(str(HERE))

import backtest as B  # noqa: E402
from data import daily_prices, hourly_prices  # noqa: E402

START = "2026-01-01"
OUT = B.OUT
N_PLACEBO = {"daily": 300, "hourly": 100}
FIXED_B = 1.2


def fixed_beta_signal(rets, w, b=FIXED_B):
    """Cumulative residual with a constant hedge ratio and no alpha: X = sum(r_S - b r_M)."""
    eps = rets["SNDK"] - b * rets["MU"]
    x = eps.cumsum()
    z = (x - x.rolling(w).mean()) / x.rolling(w).std()
    return z, pd.Series(b, index=rets.index)


def run(kind, px, r, w, entry, exit_, ppy):
    if kind == "cumres b=1.2":
        z, b = fixed_beta_signal(r, w)
        s = B.states(z.to_numpy(), entry, exit_)
        return B.pnl(B.target_weights(s, b.to_numpy()), r[["SNDK", "MU"]].to_numpy(), ppy)
    return B.run_config(kind, px, r, w, entry, exit_, ppy)[0]


def placebo_2026(kind, px, r, w, entry, exit_, ppy, actual, n, seed=11):
    """Shuffle SNDK's OOS residuals within 2026 only; 2025 path untouched."""
    rng = np.random.default_rng(seed)
    eps, _ = B.residuals(r["SNDK"], r["MU"], w)
    e = eps.to_numpy()
    m = np.asarray(r.index >= START) & ~np.isnan(e)
    base = r["SNDK"].to_numpy() - np.nan_to_num(e)
    score = np.asarray(r.index >= START)
    sh = []
    for _ in range(n):
        e2 = e.copy()
        e2[m] = rng.permutation(e[m])
        rs = np.where(m, base + e2, r["SNDK"].to_numpy())
        r2 = r.copy()
        r2["SNDK"] = rs
        p2 = px.copy()
        p2["SNDK"] = px["SNDK"].iloc[0] * np.cumprod(1 + np.nan_to_num(rs))
        nn = run(kind, p2, r2, w, entry, exit_, ppy)["net"][score]
        sh.append(nn.mean() / nn.std() * np.sqrt(ppy) if nn.std() > 0 else 0)
    sh = np.array(sh)
    return {"null_median": np.median(sh), "p": (sh >= actual).mean()}


def main():
    pd.set_option("display.width", 220)
    data = {"daily": daily_prices(), "hourly": hourly_prices()}
    kinds = ["cumres", "cumres b=1.2", "reversal", "price"]

    # ── relation in 2026 ───────────────────────────────────────────────────
    rd = data["daily"].pct_change().dropna()
    r6 = rd.loc[START:]
    f = sm.OLS(r6.SNDK, sm.add_constant(r6.MU)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    _, b60, _ = B.roll_ols(rd.SNDK, rd.MU, 60)
    b60 = b60.loc[START:]
    print(f"2026 daily: beta {f.params['MU']:.2f} (SE {f.bse['MU']:.2f}), R2 {f.rsquared:.2f}, "
          f"corr {r6.SNDK.corr(r6.MU):.2f}, alpha {f.params['const'] * 252:.0%}/yr (t {f.tvalues['const']:.1f}); "
          f"60d rolling beta {b60.min():.2f}-{b60.max():.2f}; n={len(r6)}")
    print(f"2026 return: SNDK {(1 + r6.SNDK).prod() - 1:.0%}, MU {(1 + r6.MU).prod() - 1:.0%}")

    print("\nStationarity of X within 2026 (re-based at 2026-01-01, raw, no normalisation):")
    st = {}
    for fq, bpd in B.FREQS.items():
        r = data[fq].pct_change().iloc[1:]
        eps, _ = B.residuals(r.SNDK, r.MU, 60 * bpd)
        st[(fq, "rolling-beta residual")] = B.stationarity(eps.loc[START:].cumsum())
        st[(fq, "fixed b=1.2, no alpha")] = B.stationarity((r.SNDK - FIXED_B * r.MU).loc[START:].cumsum())
        st[(fq, "2026 static OLS beta (in-sample)")] = B.stationarity(
            sm.OLS(r.SNDK.loc[START:], sm.add_constant(r.MU.loc[START:])).fit().resid.cumsum())
    print(pd.DataFrame(st).T[["n", "adf_p", "kpss_p", "half_life_bars"]].astype(float).round(3).to_string())

    # ── fixed config + placebo, scored on 2026 ─────────────────────────────
    rows, curves = {}, {}
    for fq, bpd in B.FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        ppy = 252 * bpd
        w = B.BASE["W"] * bpd
        for kind in kinds:
            res = run(kind, px, r, w, B.BASE["entry"], B.BASE["exit"], ppy)
            m = B.metrics(res, r.index, ppy, bpd, (pd.Timestamp(START), r.index[-1]))
            pl = placebo_2026(kind, px, r, w, B.BASE["entry"], B.BASE["exit"], ppy, m["sharpe_net"], N_PLACEBO[fq])
            m["placebo_median"], m["placebo_p"] = pl["null_median"], pl["p"]
            rows[(fq, kind)] = m
            sel = r.index >= START
            curves[(fq, kind)] = pd.Series(np.cumprod(1 + res["net"][sel]), index=r.index[sel])
    ft = pd.DataFrame(rows).T
    cols = ["ann_gross", "ann_net", "sharpe_gross", "sharpe_net", "max_dd", "n_trades", "win_rate",
            "avg_hold_days", "time_in_mkt", "cost_ann", "placebo_median", "placebo_p"]
    print(f"\n2026 only, fixed config (W=60d, entry 2.0, exit 0.5), 10 bp/side + borrow:")
    print(ft[cols].astype(float).round(3).to_string())
    ft.to_csv(OUT / "y2026_fixed.csv")

    # ── grid scored on 2026 ────────────────────────────────────────────────
    print("\n2026 net Sharpe across the 32-config grid (rows W days, cols entry; exit 0.5):")
    summ = {}
    for fq, bpd in B.FREQS.items():
        px = data[fq]
        r = px.pct_change().iloc[1:]
        px = px.loc[r.index]
        ppy = 252 * bpd
        for kind in kinds:
            g = {}
            for wd in B.GRID_W_DAYS:
                for en in B.GRID_ENTRY:
                    for ex in B.GRID_EXIT:
                        res = run(kind, px, r, wd * bpd, en, ex, ppy)
                        g[(wd, en, ex)] = B.metrics(res, r.index, ppy, bpd, (pd.Timestamp(START), r.index[-1]))[
                            "sharpe_net"]
            gs = pd.Series(g)
            gs.index.names = ["W_days", "entry", "exit"]
            summ[(fq, kind)] = {"share_pos": (gs > 0).mean(), "median": gs.median(), "min": gs.min(), "max": gs.max()}
            print(f"\n[{fq} {kind}]  positive in {(gs > 0).mean():.0%} of configs, median {gs.median():.2f}")
            print(gs.xs(0.5, level="exit").unstack().round(2).to_string())
            gs.to_csv(OUT / f"y2026_grid_{fq}_{kind.replace(' ', '_').replace('=', '')}.csv")
    print("\nGrid summary (2026 net Sharpe):")
    print(pd.DataFrame(summ).T.astype(float).round(2).to_string())

    # ── plot ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    cols_c = dict(zip(kinds, (B.C["blue"], B.C["yellow"], B.C["orange"], B.C["aqua"])))
    for ax, fq in zip(axes, B.FREQS):
        for kind in kinds:
            s = curves[(fq, kind)]
            ax.plot(s.index, s, color=cols_c[kind], lw=1.6, label=kind)
        ax.axhline(1, color=B.C["muted"], lw=0.8)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        B.style(ax, f"{fq}, 2026 only, fixed config (net)", "net equity per $1 gross")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(OUT / "y2026_equity.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
