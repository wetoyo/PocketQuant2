"""
G10 FX carry and momentum vs USD, monthly, 1987-2026 (FRED only)
======================================================================
Idea: the two best-documented FX premia. Carry: long high-yielders, short low-yielders
(Lustig-Roussanov-Verdelhan 2011). Momentum: long currencies whose carry-inclusive return was
high over the last L months (Menkhoff et al. 2012), cross-sectionally or per currency
(time-series momentum, Moskowitz-Ooi-Pedersen 2012).

Protocol
  * Universe: USD + 9 G10 currencies (EUR from 1999; no DEM before it: FRED's DEM is a monthly
    average, whose smoothed returns would flatter momentum). Spot = month-end noon NY rate.
  * Returns include carry: spot return plus the 1-month rate differential (see ideas_lib/fx.py).
  * Signals at month-end t use spot through t and rates through month t-1 (publication lag);
    positions are held over month t+1.
  * Strategies: XS carry (top 3 / bottom 3 of 10 incl. USD, no parameter), XS momentum
    (top 3 / bottom 3), TS momentum (sign per currency, 1/N each), 50/50 carry + XS momentum.
    Momentum lookback L in {1, 3, 6, 12} months chosen on 1987-2009 ONLY (net Sharpe).
    2010-2026 is out of sample.
  * Costs: 5 bp per unit of spot turnover + 1 bp per month per unit of gross exposure for the
    forward roll.
  * Significance: Newey-West t of mean monthly net return, the repo's p_value_test, a random
    3-long/3-short placebo (2000 draws, gross), alpha vs an equal-weight short-USD basket;
    Bonferroni over the 4 OOS strategies.

Run: python experiments/g10_fx_momentum_carry/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.fx import (FX_SPEC, RATE_SPEC, excess_returns, momentum_signal, month_end_spot,  # noqa: E402
                          net_returns, rate_diff_signal, splice_rates, ts_weights, xs_weights)
from ideas_lib.perf import bonferroni, metrics, nw_tstat, ols_alpha, repo_stats  # noqa: E402

START = "1987-01-31"  # first holding month with all 8 non-EUR rates + a 12-month lookback
IS_END, OOS_START = "2009-12-31", "2010-01-31"
COST_TO, COST_ROLL = 0.0005, 0.0001
LOOKBACKS = [1, 3, 6, 12]
K = 3
N_PLACEBO = 2000
OUT = HERE / "results"


def load():
    spot = {}
    for c, (sid, inv) in FX_SPEC.items():
        spot[c] = month_end_spot(fred(sid), inv)
    spot = pd.DataFrame(spot)
    last = max(fred(sid).index[-1] for sid, _ in FX_SPEC.values())
    spot = spot[spot.index < last.to_period("M").start_time]  # complete months only
    rates = pd.DataFrame({c: splice_rates([fred(s) for s in ids]) for c, ids in RATE_SPEC.items()})
    rates = rates.reindex(spot.index.union(rates.index)).sort_index()
    # A currency is only traded while its own rate exists; carry the last rate forward at most
    # 2 months so a late OECD print doesn't drop a currency.
    rates = rates.ffill(limit=2).reindex(spot.index)
    return spot, rates


def run_all(xr, rates, spot, lookbacks):
    carry_score = rate_diff_signal(rates).reindex(xr.index)
    carry_score = carry_score.where(spot.notna())  # rank only currencies quoted at the decision date
    strategies = {"XS carry": xs_weights(carry_score, K)}
    for L in lookbacks:
        mom = momentum_signal(xr, L)
        mom = mom.where(carry_score.notna())
        strategies[f"XS mom L={L}"] = xs_weights(mom, K)
        strategies[f"TS mom L={L}"] = ts_weights(mom)
    return strategies


def summarize(net, ppy=12):
    m = metrics(net, None, ppy)
    m.update({k: v for k, v in nw_tstat(net).items() if k in ("t", "p_one_sided")})
    return m


def placebo(xr, weights, n_draws, seed=11):
    """Random 3-long/3-short among the same available currencies each month (gross Sharpe)."""
    rng = np.random.default_rng(seed)
    held = weights.shift(1).reindex(xr.index).fillna(0.0)
    avail = xr.notna().to_numpy()
    X = xr.fillna(0.0).to_numpy()
    n_long = (held > 0).sum(axis=1).to_numpy()
    n_short = (held < 0).sum(axis=1).to_numpy()
    act = (held * xr.fillna(0)).sum(axis=1).to_numpy()

    def sh(x):
        return x.mean() / x.std(ddof=1) * np.sqrt(12)

    null = np.empty(n_draws)
    for d in range(n_draws):
        out = np.zeros(len(X))
        for t in range(len(X)):
            if n_long[t] + n_short[t] == 0:
                continue
            idx = rng.permutation(np.flatnonzero(avail[t]))
            lo, sh_ = idx[: n_long[t]], idx[n_long[t]: n_long[t] + n_short[t]]
            out[t] = X[t, lo].sum() / K - X[t, sh_].sum() / K
        null[d] = sh(out)
    return {"actual_gross_sharpe": float(sh(act)), "null_median": float(np.median(null)),
            "null_95pct": float(np.quantile(null, 0.95)), "p_value": float((np.sum(null >= sh(act)) + 1) / (n_draws + 1))}


def main():
    OUT.mkdir(exist_ok=True)
    st = repo_stats()
    spot, rates = load()
    xr = excess_returns(spot, rates)
    xr = xr.where(rates.shift(1)[xr.columns].notna() & rates.shift(1)["USD"].notna().to_numpy()[:, None])
    print(f"Monthly spot {spot.index[0].date()} -> {spot.index[-1].date()}; rates last: "
          + ", ".join(f"{c} {rates[c].last_valid_index().date()}" for c in rates.columns))
    print(f"Currencies with a return each year-start: "
          + ", ".join(f"{y}:{int(xr.loc[str(y)].notna().any().sum())}" for y in (1980, 1985, 1987, 1999, 2010, 2026)))
    dollar = xr.mean(axis=1)  # equal-weight long G10 / short USD basket

    strategies = run_all(xr, rates, spot, LOOKBACKS)
    nets = {k: net_returns(w, xr, COST_TO, COST_ROLL) for k, w in strategies.items()}
    sl_is, sl_oos = slice(START, IS_END), slice(OOS_START, None)

    print("\n=== 1. In-sample 1987-2009, net of costs (monthly; Sharpe of excess returns) ===")
    is_tab = {k: summarize(v.net.loc[sl_is]) for k, v in nets.items()}
    is_tab["Short-USD basket"] = summarize(dollar.loc[sl_is])
    print(pd.DataFrame(is_tab).T[["CAGR", "Vol", "Sharpe", "MaxDD", "t"]].round(3).to_string())
    pick = {fam: max(LOOKBACKS, key=lambda L: is_tab[f"{fam} L={L}"]["Sharpe"]) for fam in ("XS mom", "TS mom")}
    print(f"Lookbacks chosen on IS only: {pick}")

    final = {
        "XS carry": nets["XS carry"],
        f"XS mom L={pick['XS mom']}": nets[f"XS mom L={pick['XS mom']}"],
        f"TS mom L={pick['TS mom']}": nets[f"TS mom L={pick['TS mom']}"],
    }
    combo_w = 0.5 * strategies["XS carry"] + 0.5 * strategies[f"XS mom L={pick['XS mom']}"]
    final[f"50/50 carry + XS mom L={pick['XS mom']}"] = net_returns(combo_w, xr, COST_TO, COST_ROLL)
    weights_final = {"XS carry": strategies["XS carry"], f"XS mom L={pick['XS mom']}": strategies[f"XS mom L={pick['XS mom']}"],
                     f"TS mom L={pick['TS mom']}": strategies[f"TS mom L={pick['TS mom']}"],
                     f"50/50 carry + XS mom L={pick['XS mom']}": combo_w}

    res = {"is_table_all_lookbacks": is_tab, "chosen_lookbacks": pick, "final": {}}
    print("\n=== 2. Chosen strategies: IS 1987-2009 vs OOS 2010-2026 (net) ===")
    for name, df in final.items():
        row = {}
        for per, sl in (("IS", sl_is), ("OOS", sl_oos)):
            net = df.net.loc[sl]
            m = summarize(net)
            m["avg_turnover"] = float(df.turnover.loc[sl].mean())
            m["cost_per_yr"] = float(df.cost.loc[sl].mean() * 12)
            m.update(ols_alpha(net, dollar.loc[sl], 12))
            m["p_value_test"] = st.p_value_test(net, n_permutations=2000, periods_per_year=12, random_state=3)["p_value"]
            if not name.startswith("TS"):
                w = weights_final[name]
                if name.startswith("50/50"):
                    m["placebo"] = None
                else:
                    m["placebo"] = placebo(xr.loc[sl], w, N_PLACEBO)
            row[per] = m
            pl = m.get("placebo")
            print(f"  [{per:3s}] {name:32s} CAGR {m['CAGR']:6.2%}  Vol {m['Vol']:5.1%}  Sharpe {m['Sharpe']:5.2f}  "
                  f"MaxDD {m['MaxDD']:6.1%}  NW t {m['t']:5.2f} (p {m['p_one_sided']:.3f})  repo p {m['p_value_test']:.3f}  "
                  f"alpha vs USD basket {m['alpha_ann']:6.2%} (t {m['alpha_t']:5.2f}, beta {m['beta']:5.2f})"
                  + (f"  placebo p {pl['p_value']:.3f}" if pl else "") + f"  cost/yr {m['cost_per_yr']:.2%}")
        row["OOS"]["p_bonferroni_4"] = bonferroni(row["OOS"]["p_one_sided"], 4)
        res["final"][name] = row
    bench = {per: summarize(dollar.loc[sl]) for per, sl in (("IS", sl_is), ("OOS", sl_oos))}
    for per in ("IS", "OOS"):
        m = bench[per]
        print(f"  [{per:3s}] {'Short-USD basket (benchmark)':32s} CAGR {m['CAGR']:6.2%}  Vol {m['Vol']:5.1%}  "
              f"Sharpe {m['Sharpe']:5.2f}  MaxDD {m['MaxDD']:6.1%}  NW t {m['t']:5.2f}")
    res["benchmark_short_usd"] = bench

    print("\n=== 3. OOS information only (not used for any choice) ===")
    oos_all = {k: summarize(v.net.loc[sl_oos]) for k, v in nets.items()}
    print(pd.DataFrame(oos_all).T[["CAGR", "Sharpe", "MaxDD", "t"]].round(3).to_string())
    res["oos_all_lookbacks"] = oos_all
    sub = {}
    for lab, (a, b) in {"2010-2017": ("2010-01-31", "2017-12-31"), "2018-2026": ("2018-01-31", None)}.items():
        sub[lab] = {k: summarize(v.net.loc[a:b])["Sharpe"] for k, v in final.items()}
    print("OOS sub-period Sharpe:")
    print(pd.DataFrame(sub).round(2).to_string())
    res["oos_subperiod_sharpe"] = sub
    for c in (0.0, 0.0005, 0.0010, 0.0020):
        s = {k: summarize(net_returns(w, xr, c, COST_ROLL).net.loc[sl_oos])["Sharpe"] for k, w in weights_final.items()}
        res.setdefault("oos_cost_sensitivity_sharpe", {})[f"{c * 1e4:.0f}bp"] = s
        print(f"  spot cost {c * 1e4:4.0f} bp: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()))
    last_w = {k: w.iloc[-1][w.iloc[-1] != 0].round(3).to_dict() for k, w in weights_final.items()}
    print(f"Latest weights (decided {xr.index[-1].date()}): {last_w}")
    res["latest_weights"] = {k: v for k, v in last_w.items()}
    res["data"] = cache_info(sorted({s for s, _ in FX_SPEC.values()} | {s for ids in RATE_SPEC.values() for s in ids}))
    res["settings"] = {"start": START, "is_end": IS_END, "oos_start": OOS_START, "cost_turnover": COST_TO,
                       "cost_roll_per_month": COST_ROLL, "k": K}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
