"""
BTC perpetual funding-rate contrarian timing (Deribit BTC-PERPETUAL), 2019-2026
==============================================================================
Idea: a high funding rate means the crowd is leveraged long and paying up for it; a low or negative
rate means it is not. Be long the perpetual only when the trailing funding rate is low (and, in a
long/short version, short when it is very high), flat otherwise.

Protocol (all fixed before any out-of-sample number was computed)
  * Data: Deribit public API, no key (data.py): hourly funding (interest_1h = funding accrued in the
    hour, interest_8h = its trailing 8-hour sum; checked in the data) and 1D BTC-PERPETUAL closes.
  * Day D = the UTC day D 00:00 -> D+1 00:00 (Deribit's 1D candle labelled D).
    Signal at D's close = mean 8h funding rate over the 7 UTC days ending at D's close.
  * Long-only: target +1 if signal < q_lo, else 0. Long/short: +1 if < q_lo, -1 if > q_hi, else 0.
    q_lo in {50th, 67th, 80th} and q_hi in {80th, 90th, 95th} (q_hi > q_lo) percentiles of the
    in-sample signal, picked by in-sample Sharpe after costs on 2019-06-01..2022-12-31.
    Out of sample: 2023-01-01..2026-11-30, with the threshold VALUES frozen from the in-sample period.
  * Execution: the target known at D's close is held over day D+1 (close D -> close D+1).
    Daily P&L = pos * (price return - funding accrued over the day) - 5 bp * |change in pos|.
    Longs pay positive funding, shorts receive it. Benchmark: buy & hold the perp, net of funding.
  * Annualisation 365 days; Sharpe is on raw returns (rf = 0).
  * Significance (OOS): Newey-West t of daily (strategy - B&H); NW t of the perp's net return on
    long days minus other days; circular-shift placebo (positions rolled >= 30 days, 2000 draws) and
    the repo's timing_test; paired bootstrap of the Sharpe difference.

Run: python experiments/btc_funding_contrarian/backtest.py  (prints; writes results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import data  # noqa: E402
from ideas_lib.funding import daily_funding, perp_returns, threshold_positions, trailing_8h_rate  # noqa: E402
from ideas_lib.gates import switches  # noqa: E402
from ideas_lib.perf import (bonferroni, circular_shift_placebo, metrics, nw_mean_diff, nw_tstat,  # noqa: E402
                            repo_stats, sharpe_diff_bootstrap)

IS = ("2019-06-01", "2022-12-31")
OOS = ("2023-01-01", "2026-11-30")
COST_SIDE = 0.0005
LOOKBACK = 7
LO_Q = [50, 67, 80]
HI_Q = [80, 90, 95]
PPY = 365
N_PLACEBO = 2000


def build():
    f = data.funding()
    px = data.perp_close().iloc[:-1]  # drop the latest candle in case it is still open
    fund = daily_funding(f["interest_1h"])
    # a day's funding is only complete if all 24 hourly rows are there (one 3h gap in the history)
    n_rows = f["interest_1h"].groupby((f.index - pd.Timedelta(hours=1)).floor("D")).size()
    ret = px.pct_change()
    df = pd.DataFrame({"close": px, "ret": ret, "funding": fund, "rows": n_rows}).dropna(subset=["ret", "funding"])
    df["signal"] = trailing_8h_rate(df["funding"], LOOKBACK)
    return df, f


def check_fields(f):
    s8 = f["interest_1h"].rolling(8).sum()
    ok = pd.concat([s8, f["interest_8h"], 8 * f["interest_1h"]], axis=1, keys=["sum8", "i8", "x8"]).dropna()
    nz = ok[ok.i8.abs() > 1e-6]
    return {"corr_interest8h_vs_rolling8_sum_1h": float(ok.sum8.corr(ok.i8)),
            "median_ratio_rolling8_sum_over_8h": float((nz.sum8 / nz.i8).median()),
            "corr_interest8h_vs_8x_interest1h": float(ok.x8.corr(ok.i8)),
            "median_ratio_8x1h_over_8h": float((nz.x8 / nz.i8).median()),
            "mean_annualised_from_1h": float(f["interest_1h"].mean() * 24 * 365),
            "first_row": str(f.index[0]), "last_row": str(f.index[-1]), "hours": int(len(f))}


def run(df, lo, hi=None, cost=COST_SIDE, lag=1):
    target = threshold_positions(df["signal"], lo, hi)
    pos = target.shift(lag)
    r = perp_returns(df["ret"], df["funding"], pos, cost)
    m = metrics(r, None, PPY)
    p = pos.fillna(0)
    m["time_long"] = float((p > 0).mean())
    m["time_short"] = float((p < 0).mean())
    m["switches"] = switches(p)
    return r, pos, m


def fmt(name, m):
    s = (f"  {name:26s} CAGR {m['CAGR']:7.1%}  Vol {m['Vol']:5.1%}  Sharpe {m['Sharpe']:5.2f}  "
         f"MaxDD {m['MaxDD']:6.1%}")
    if "time_long" in m:
        s += f"  long {m['time_long']:4.0%} short {m['time_short']:4.0%}  switches {m['switches']}"
    return s


def main():
    st = repo_stats()
    df, f = build()
    fc = check_fields(f)
    print(f"Deribit BTC-PERPETUAL funding {fc['first_row']} -> {fc['last_row']} ({fc['hours']} hourly rows); "
          f"daily closes {df.index[0].date()} -> {df.index[-1].date()}")
    print(f"Field check: corr(interest_8h, rolling 8-hour sum of interest_1h) = {fc['corr_interest8h_vs_rolling8_sum_1h']:.3f} "
          f"(median ratio {fc['median_ratio_rolling8_sum_over_8h']:.3f}); corr(interest_8h, 8*interest_1h) = "
          f"{fc['corr_interest8h_vs_8x_interest1h']:.3f} (median ratio {fc['median_ratio_8x1h_over_8h']:.2f}). "
          f"=> interest_1h is the hour's accrual, interest_8h its trailing 8h sum. Mean funding {fc['mean_annualised_from_1h']:.1%}/yr.")
    print(f"Days with < 24 hourly funding rows: {int((df['rows'] < 24).sum())}")

    sl = {"IS": slice(*IS), "OOS": slice(*OOS)}
    sig_is = df["signal"].loc[sl["IS"]].dropna()
    q = {p: float(np.percentile(sig_is, p)) for p in sorted(set(LO_Q + HI_Q))}
    print("\nIn-sample signal percentiles (mean 8h rate, bp): " + ", ".join(f"p{p}={v * 1e4:.2f}" for p, v in q.items()))
    print("OOS share of days below each IS percentile (information only): " + ", ".join(
        f"p{p}={(df['signal'].loc[sl['OOS']] < v).mean():.0%}" for p, v in q.items()))

    # ── 1. in-sample choice ────────────────────────────────────────────────
    bh = lambda d: d["ret"] - d["funding"]  # noqa: E731
    d_is = df.loc[sl["IS"]]
    print("\n=== 1. In-sample (2019-06..2022-12), after costs and funding; picked by Sharpe ===")
    print(fmt("Buy & hold perp", metrics(bh(d_is), None, PPY)))
    grid_lo, grid_ls = {}, {}
    for lo in LO_Q:
        r, pos, _ = run(df, q[lo])
        p_is = pos.loc[sl["IS"]].fillna(0)
        grid_lo[lo] = metrics(r.loc[sl["IS"]], None, PPY) | {"time_long": float((p_is > 0).mean()),
                                                              "time_short": 0.0, "switches": switches(p_is)}
        print(fmt(f"long if < p{lo}", grid_lo[lo]))
    for lo in LO_Q:
        for hi in HI_Q:
            if hi <= lo:
                continue
            r, pos, _ = run(df, q[lo], q[hi])
            p_is = pos.loc[sl["IS"]].fillna(0)
            grid_ls[(lo, hi)] = metrics(r.loc[sl["IS"]], None, PPY) | {
                "time_long": float((p_is > 0).mean()), "time_short": float((p_is < 0).mean()), "switches": switches(p_is)}
            print(fmt(f"long < p{lo}, short > p{hi}", grid_ls[(lo, hi)]))
    best_lo = max(grid_lo, key=lambda k: grid_lo[k]["Sharpe"])
    best_ls = max(grid_ls, key=lambda k: grid_ls[k]["Sharpe"])
    print(f"Chosen on IS only: long-only p{best_lo} ({q[best_lo] * 1e4:.2f} bp/8h); "
          f"long/short p{best_ls[0]}/p{best_ls[1]} ({q[best_ls[0]] * 1e4:.2f} / {q[best_ls[1]] * 1e4:.2f} bp/8h)")
    res = {"field_check": fc, "is_percentiles_bp_per_8h": {f"p{k}": v * 1e4 for k, v in q.items()},
           "chosen": {"long_only": f"p{best_lo}", "long_short": f"p{best_ls[0]}/p{best_ls[1]}"},
           "is_grid_long_only": {f"p{k}": v for k, v in grid_lo.items()},
           "is_grid_long_short": {f"p{a}/p{b}": v for (a, b), v in grid_ls.items()}}

    # ── 2. IS / OOS performance and tests ──────────────────────────────────
    print("\n=== 2. Performance and significance ===")
    variants = {"long_only": (q[best_lo], None), "long_short": (q[best_ls[0]], q[best_ls[1]])}
    perf = {}
    for per in ("IS", "OOS"):
        d = df.loc[sl[per]]
        b = bh(d)
        mb = metrics(b, None, PPY)
        print(f"[{per}] {d.index[0].date()} -> {d.index[-1].date()}")
        print(fmt("Buy & hold perp (net fund)", mb))
        perf[per] = {"buy_hold": mb, "buy_hold_funding_drag_ann": float(d["funding"].mean() * PPY)}
        for name, (lo, hi) in variants.items():
            r, pos, m = run(df, lo, hi)
            r, pos = r.loc[sl[per]], pos.loc[sl[per]].fillna(0)
            m = metrics(r, None, PPY) | {"time_long": float((pos > 0).mean()), "time_short": float((pos < 0).mean()),
                                         "switches": switches(pos)}
            dd = nw_tstat(r - b)
            io = nw_mean_diff(b, pos > 0)
            pl = circular_shift_placebo(pos, b, N_PLACEBO, min_shift=30, ppy=PPY, seed=5)
            tt = st.timing_test(pos, b, n_permutations=N_PLACEBO, periods_per_year=PPY, random_state=1)
            sd = sharpe_diff_bootstrap(r, b, PPY, n_boot=1000, seed=1)
            print(fmt(name, m))
            print(f"    daily strategy - B&H: mean {dd['mean'] * 1e4:+.1f} bp, NW t={dd['t']:.2f} (one-sided p={dd['p_one_sided']:.3f})")
            print(f"    perp net return on long days {io['mean_in'] * 1e4:+.1f} bp vs other days {io['mean_out'] * 1e4:+.1f} bp; "
                  f"NW t={io['t']:.2f} (p={io['p_one_sided']:.3f})")
            print(f"    circular-shift placebo (>=30d, net of funding, before trading costs): Sharpe {pl['actual_sharpe']:.2f} vs null median {pl['null_median']:.2f}, "
                  f"95th {pl['null_95pct']:.2f}; p={pl['p_value']:.3f}; repo timing_test p={tt['p_value']:.3f}")
            print(f"    Sharpe strategy - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
                  f"bootstrap p={sd['p_one_sided']:.3f}")
            perf[per][name] = {"metrics": m, "strategy_minus_bh": dd, "long_minus_other": io, "shift_placebo": pl,
                               "timing_test": tt, "sharpe_diff_vs_bh": sd}
    perf["IS"]["long_only"]["long_minus_other"]["p_bonferroni_3"] = bonferroni(
        perf["IS"]["long_only"]["long_minus_other"]["p_one_sided"], len(LO_Q))
    res["performance"] = perf

    # ── 3. OOS robustness (information only) ───────────────────────────────
    print("\n=== 3. OOS robustness (information only; nothing here was used to choose) ===")
    rob = {"long_only_all": {}, "long_short_all": {}, "by_year": {}, "cost_bp_side": {}}
    for lo in LO_Q:
        r, _, _ = run(df, q[lo])
        rob["long_only_all"][f"p{lo}"] = metrics(r.loc[sl["OOS"]], None, PPY)
        print(fmt(f"OOS long if < p{lo}", rob["long_only_all"][f"p{lo}"]))
    for (lo, hi) in grid_ls:
        r, _, _ = run(df, q[lo], q[hi])
        rob["long_short_all"][f"p{lo}/p{hi}"] = metrics(r.loc[sl["OOS"]], None, PPY)
        print(fmt(f"OOS L<p{lo} S>p{hi}", rob["long_short_all"][f"p{lo}/p{hi}"]))
    for c in (0, 5, 10, 20):
        r, _, _ = run(df, *variants["long_only"], cost=c / 1e4)
        rob["cost_bp_side"][c] = metrics(r.loc[sl["OOS"]], None, PPY)
        print(f"  long-only cost {c:2d} bp/side: CAGR {rob['cost_bp_side'][c]['CAGR']:.1%}  Sharpe {rob['cost_bp_side'][c]['Sharpe']:.2f}")
    r_lo, _, _ = run(df, *variants["long_only"])
    r_ls, _, _ = run(df, *variants["long_short"])
    b = bh(df)
    for y in range(2019, 2027):
        s = slice(f"{y}-06-01" if y == 2019 else f"{y}-01-01", f"{y}-12-31")
        rob["by_year"][y] = {k: float((1 + x.loc[s]).prod() - 1) for k, x in
                             {"long_only": r_lo, "long_short": r_ls, "buy_hold": b}.items()}
        print(f"  {y}: long-only {rob['by_year'][y]['long_only']:+7.1%}  long/short {rob['by_year'][y]['long_short']:+7.1%}  "
              f"B&H {rob['by_year'][y]['buy_hold']:+7.1%}")
    res["robustness"] = rob
    res["settings"] = {"IS": IS, "OOS": OOS, "cost_per_side": COST_SIDE, "lookback_days": LOOKBACK,
                       "lo_percentiles": LO_Q, "hi_percentiles": HI_Q, "ppy": PPY, "placebo_draws": N_PLACEBO}
    json.dump(res, open(HERE / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
