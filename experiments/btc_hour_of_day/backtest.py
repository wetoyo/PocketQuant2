"""
Hour-of-day seasonality in BTC (Deribit BTC-PERPETUAL, hourly, 2019-2026)
=========================================================================
Idea: BTC returns are said to bunch up in certain UTC hours (US open, Asia close, ...).
Be long the perpetual only in the k UTC hours with the best in-sample mean return, flat
otherwise.

Protocol
  * Data: Deribit public API, BTC-PERPETUAL hourly candles (get_tradingview_chart_data) and
    hourly funding (get_funding_rate_history, field interest_1h). Cached under data/
    (gitignored). The sample starts at the first hour with published funding (2019-05).
  * Hour h's return is close(h) / close(h-1) - 1, i.e. the candle that STARTS at hh:00 UTC.
    To earn it you buy at the hh:00 print and sell at hh+1:00.
  * In-sample 2019-05 .. 2022-12-31: rank the 24 hours by mean return; choose k (1..12) by
    in-sample net Sharpe. Out of sample: 2023-01-01 onward, untouched.
  * Costs: Deribit taker 5 bp per side; a run of contiguous held hours (wrapping across
    midnight) is one round trip (10 bp). Funding: a long pays interest_1h for each held hour
    (Deribit funding accrues continuously, so this is exact up to the hour boundary).
  * Significance (OOS): Newey-West t of daily (chosen-hours minus other-hours) mean return;
    permutation test against random sets of k hours (all C(24,k) sets, or 20k draws);
    Spearman rank correlation of the 24 hourly means IS vs OOS with a permutation p.
  * Benchmark: buy-and-hold the perp (net of funding).

Run: python experiments/btc_hour_of_day/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib.perf import max_drawdown, norm_sf, nw_tstat  # noqa: E402

API = "https://www.deribit.com/api/v2/public"
INSTR = "BTC-PERPETUAL"
DATA = HERE / "data"
OUT = HERE / "results"
IS_END = "2022-12-31 23:00"
OOS_START = "2023-01-01 00:00"
COST_SIDE = 0.0005
PPY = 24 * 365
K_GRID = list(range(1, 13))
N_PERM = 20000


# ───────────────────────────── data ─────────────────────────────

def _get(path: str, params: dict, tries: int = 5):
    import requests

    for i in range(tries):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=60)
            r.raise_for_status()
            return r.json()["result"]
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = 2.0 * 2**i
            print(f"deribit {path}: {type(e).__name__}; retry in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)


def fetch_candles(start_ms: int, end_ms: int, step_h: int = 4000) -> pd.DataFrame:
    rows = []
    t = start_ms
    while t < end_ms:
        e = min(t + step_h * 3_600_000, end_ms)
        r = _get("get_tradingview_chart_data",
                 {"instrument_name": INSTR, "resolution": "60", "start_timestamp": t, "end_timestamp": e})
        if r.get("ticks"):
            rows.append(pd.DataFrame({k: r[k] for k in ("ticks", "open", "high", "low", "close", "volume")}))
        t = e
        time.sleep(0.2)
    df = pd.concat(rows).drop_duplicates("ticks").sort_values("ticks")
    df["time"] = pd.to_datetime(df.ticks, unit="ms")
    return df.drop(columns="ticks").set_index("time")


def fetch_funding(start_ms: int, end_ms: int, step_h: int = 700) -> pd.DataFrame:
    rows = []
    t = start_ms
    while t < end_ms:
        e = min(t + step_h * 3_600_000, end_ms)
        r = _get("get_funding_rate_history", {"instrument_name": INSTR, "start_timestamp": t, "end_timestamp": e})
        if r:
            rows.append(pd.DataFrame(r))
        t = e
        time.sleep(0.2)
    df = pd.concat(rows).drop_duplicates("timestamp").sort_values("timestamp")
    df["time"] = pd.to_datetime(df.timestamp, unit="ms")
    return df.set_index("time")[["interest_1h", "interest_8h", "index_price"]]


def load(refresh: bool = False):
    """Hourly perp return and hourly funding on a complete UTC hour grid (cached CSVs)."""
    DATA.mkdir(exist_ok=True)
    cpath, fpath = DATA / "btc_perp_1h.csv", DATA / "btc_perp_funding_1h.csv"
    end_ms = int(pd.Timestamp.now(tz="UTC").floor("D").timestamp() * 1000)  # complete days only
    start_ms = int(pd.Timestamp("2018-08-01", tz="UTC").timestamp() * 1000)
    if refresh or not cpath.exists():
        fetch_candles(start_ms, end_ms).to_csv(cpath)
    if refresh or not fpath.exists():
        fetch_funding(int(pd.Timestamp("2019-01-01", tz="UTC").timestamp() * 1000), end_ms).to_csv(fpath)
    c = pd.read_csv(cpath, index_col="time", parse_dates=True)
    f = pd.read_csv(fpath, index_col="time", parse_dates=True)
    return c, f


def hourly_panel(candles: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    """Return of the candle starting at each hour, and the funding a long pays over that hour.

    Missing candles (no trades) get the previous close, i.e. a zero return. Deribit stamps
    interest_1h at the END of the hour it covers, so it is shifted back one hour.
    """
    start = max(candles.index[0], funding.index[0] - pd.Timedelta(hours=1)).ceil("D")
    grid = pd.date_range(start, candles.index[-1], freq="h")
    close = candles["close"].reindex(candles.index.union(grid)).ffill().reindex(grid)
    prev_close = candles["close"].shift(1).reindex(grid)  # close of the hour before (if present)
    prev_close = prev_close.fillna(close.shift(1))
    ret = (close / prev_close - 1.0)
    fund = funding["interest_1h"].copy()
    fund.index = fund.index - pd.Timedelta(hours=1)
    fund = fund.reindex(grid)
    df = pd.DataFrame({"ret": ret, "funding": fund, "traded": candles["volume"].reindex(grid).fillna(0) > 0})
    df = df.iloc[1:]
    df["funding"] = df["funding"].fillna(0.0)
    df["hour"] = df.index.hour
    return df


# ───────────────────────────── strategy (pure) ─────────────────────────────

def hourly_means(ret: pd.Series) -> pd.Series:
    """Mean return by UTC hour (0..23)."""
    return ret.groupby(ret.index.hour).mean().reindex(range(24))


def top_k_hours(means: pd.Series, k: int) -> list[int]:
    """The k hours with the highest mean (ties broken by hour)."""
    return sorted(means.sort_values(ascending=False, kind="mergesort").index[:k].tolist())


def hour_flags(index: pd.DatetimeIndex, hours) -> pd.Series:
    """True for every hour whose UTC hour-of-day is in ``hours``."""
    return pd.Series(np.isin(index.hour, list(hours)), index=index)


def trade_costs(flags: pd.Series, cost_side: float) -> pd.Series:
    """cost_side charged on the first hour of every contiguous held run (entry) and on its
    last hour (exit). Runs are contiguous in the hourly index, so 23:00 -> 00:00 is one run."""
    f = flags.astype(int).to_numpy()
    prev = np.concatenate(([0], f[:-1]))
    nxt = np.concatenate((f[1:], [0]))
    n = ((f == 1) & (prev == 0)).astype(float) + ((f == 1) & (nxt == 0)).astype(float)
    return pd.Series(n * cost_side, index=flags.index)


def strategy_returns(ret: pd.Series, funding: pd.Series, flags: pd.Series, cost_side: float,
                     with_funding: bool = True) -> pd.Series:
    """Long the perp on flagged hours, flat otherwise, minus taker costs and funding paid."""
    f = flags.reindex(ret.index).fillna(False).astype(bool)
    r = ret.where(f, 0.0)
    if with_funding:
        r = r - funding.reindex(ret.index).fillna(0.0).where(f, 0.0)
    return r - trade_costs(f, cost_side)


def n_trades(flags: pd.Series) -> int:
    f = flags.astype(int).to_numpy()
    return int(((f == 1) & (np.concatenate(([0], f[:-1])) == 0)).sum())


def sharpe(r, ppy: int = PPY) -> float:
    r = np.asarray(r, dtype=float)
    s = r.std(ddof=1)
    return float(r.mean() / s * math.sqrt(ppy)) if s > 0 else 0.0


def spearman(a, b) -> float:
    a, b = pd.Series(np.asarray(a, float)), pd.Series(np.asarray(b, float))
    return float(a.rank().corr(b.rank()))


def spearman_perm_p(a, b, n: int = 20000, seed: int = 0) -> float:
    """One-sided permutation p for a positive rank correlation."""
    rng = np.random.default_rng(seed)
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    obs = np.corrcoef(ra, rb)[0, 1]
    null = np.array([np.corrcoef(ra, rng.permutation(rb))[0, 1] for _ in range(n)])
    return float((np.sum(null >= obs - 1e-12) + 1) / (n + 1))


def hour_sets(k: int, n_max: int, rng):
    """All k-subsets of 24 hours if there are at most n_max, else n_max random ones."""
    total = math.comb(24, k)
    if total <= n_max:
        return [list(c) for c in itertools.combinations(range(24), k)], True
    return [sorted(rng.choice(24, size=k, replace=False).tolist()) for _ in range(n_max)], False


def fast_net_sharpe(ret: np.ndarray, fund: np.ndarray, hours_idx: np.ndarray, hours, cost_side: float) -> tuple[float, float]:
    """(gross, net) Sharpe for a held-hour set, vectorised for the permutation test."""
    f = np.isin(hours_idx, hours)
    g = np.where(f, ret, 0.0)
    prev = np.concatenate(([False], f[:-1]))
    nxt = np.concatenate((f[1:], [False]))
    c = ((f & ~prev).astype(float) + (f & ~nxt).astype(float)) * cost_side
    net = g - np.where(f, fund, 0.0) - c
    return sharpe(g), sharpe(net)


def daily_in_minus_out(ret: pd.Series, flags: pd.Series) -> pd.Series:
    """Per UTC day: mean return of held hours minus mean of the other hours."""
    df = pd.DataFrame({"r": ret, "f": flags.reindex(ret.index).astype(bool)})
    g = df.groupby([df.index.normalize(), "f"])["r"].mean().unstack()
    return (g[True] - g[False]).dropna()


def summary(r: pd.Series, flags: pd.Series | None = None) -> dict:
    out = {"ann_return": float(r.mean() * PPY), "ann_vol": float(r.std(ddof=1) * math.sqrt(PPY)),
           "Sharpe": sharpe(r), "MaxDD": max_drawdown(r), "total_return": float(np.prod(1 + r.to_numpy()) - 1)}
    if flags is not None:
        held = r[flags.reindex(r.index).astype(bool)]
        out.update({"exposure": float(flags.mean()), "trades": n_trades(flags),
                    "trades_per_day": n_trades(flags) / (len(r) / 24),
                    "hit_rate_held_hours": float((held > 0).mean()) if len(held) else float("nan")})
        # per-trade hit rate (compounded return of each contiguous run)
        f = flags.reindex(r.index).astype(int).to_numpy()
        run_id = np.cumsum((f == 1) & (np.concatenate(([0], f[:-1])) == 0))
        runs = pd.Series(r.to_numpy()[f == 1]).groupby(run_id[f == 1]).apply(lambda x: np.prod(1 + x) - 1)
        out["hit_rate_trades"] = float((runs > 0).mean()) if len(runs) else float("nan")
    return out


# ───────────────────────────── main ─────────────────────────────

def main():
    OUT.mkdir(exist_ok=True)
    candles, funding = load()
    df = hourly_panel(candles, funding)
    IS, OOS = df.loc[:IS_END], df.loc[OOS_START:]
    print(f"BTC-PERPETUAL hourly {df.index[0]} -> {df.index[-1]} UTC ({len(df)} hours); "
          f"IS {IS.index[0].date()}..{IS.index[-1].date()} ({len(IS)} h), OOS {OOS.index[0].date()}..{OOS.index[-1].date()} ({len(OOS)} h)")
    print(f"hours with no trade (zero return filled): IS {1 - IS.traded.mean():.2%}, OOS {1 - OOS.traded.mean():.2%}")
    print(f"mean funding paid by a long, bp per hour: IS {IS.funding.mean() * 1e4:.3f}, OOS {OOS.funding.mean() * 1e4:.3f} "
          f"(= {IS.funding.mean() * PPY:.1%} / {OOS.funding.mean() * PPY:.1%} per year)")
    res = {"sample": {"start": str(df.index[0]), "end": str(df.index[-1]), "is_hours": len(IS), "oos_hours": len(OOS)}}

    # ── 1. IS hourly means and choice of k ───────────────────────────────
    m_is, m_oos = hourly_means(IS.ret), hourly_means(OOS.ret)
    t_is = IS.ret.groupby(IS.index.hour).apply(lambda x: x.mean() / x.std(ddof=1) * math.sqrt(len(x)))
    tab = pd.DataFrame({"IS_mean_bp": m_is * 1e4, "IS_t": t_is, "OOS_mean_bp": m_oos * 1e4,
                        "IS_rank": m_is.rank(ascending=False).astype(int), "OOS_rank": m_oos.rank(ascending=False).astype(int)})
    tab.index.name = "UTC hour"
    print("\n=== 1. Mean return by UTC hour (bp) ===")
    print(tab.round(2).to_string())
    wk = IS.index.dayofweek >= 5
    print(f"IS weekday vs weekend all-hour mean (bp): {IS.ret[~wk].mean() * 1e4:.2f} vs {IS.ret[wk].mean() * 1e4:.2f} "
          "(descriptive only; not used)")
    k_tab = {}
    for k in K_GRID:
        hrs = top_k_hours(m_is, k)
        fl = hour_flags(IS.index, hrs)
        k_tab[k] = {"hours": hrs, "IS_net_sharpe": sharpe(strategy_returns(IS.ret, IS.funding, fl, COST_SIDE)),
                    "IS_gross_sharpe": sharpe(IS.ret.where(fl, 0.0)), "IS_trades_per_day": n_trades(fl) / (len(IS) / 24)}
    k_best = max(k_tab, key=lambda k: k_tab[k]["IS_net_sharpe"])
    hours = k_tab[k_best]["hours"]
    print("\nIS choice of k (top-k hours by IS mean; net of 5 bp/side and funding):")
    for k, v in k_tab.items():
        print(f"  k={k:2d} hours={v['hours']}  IS gross Sharpe {v['IS_gross_sharpe']:5.2f}  net {v['IS_net_sharpe']:6.2f}  "
              f"trades/day {v['IS_trades_per_day']:.2f}")
    print(f"Chosen on IS only: k={k_best}, hours {hours} UTC")
    res["is_hour_table"] = tab.reset_index().to_dict(orient="records")
    res["k_grid"] = k_tab
    res["chosen"] = {"k": k_best, "hours": hours}

    # ── 2. Performance ─────────────────────────────────────────────────
    print("\n=== 2. Performance (hourly returns, annualised x8760; flat = 0% cash) ===")
    perf = {}
    for name, d in (("IS", IS), ("OOS", OOS)):
        fl = hour_flags(d.index, hours)
        gross = d.ret.where(fl, 0.0)
        net_nofund = strategy_returns(d.ret, d.funding, fl, COST_SIDE, with_funding=False)
        net = strategy_returns(d.ret, d.funding, fl, COST_SIDE)
        bh = d.ret - d.funding
        bh_k = (d.ret - d.funding) * fl.mean()  # constant fractional exposure, same average exposure
        p = {"gross": summary(gross, fl), "net_costs_only": summary(net_nofund, fl), "net": summary(net, fl),
             "buy_hold_net_funding": summary(bh), "constant_exposure_same_avg": summary(bh_k)}
        dio = daily_in_minus_out(d.ret, fl)
        p["daily_in_minus_out_bp"] = {**nw_tstat(dio * 1e4)}
        perf[name] = p
        print(f"[{name}] {d.index[0].date()} -> {d.index[-1].date()}  exposure {fl.mean():.0%}, "
              f"{p['net']['trades_per_day']:.2f} round trips/day")
        for lab in ("gross", "net_costs_only", "net", "buy_hold_net_funding", "constant_exposure_same_avg"):
            s = p[lab]
            print(f"  {lab:28s} ann.ret {s['ann_return']:8.1%}  vol {s['ann_vol']:6.1%}  Sharpe {s['Sharpe']:6.2f}  "
                  f"MaxDD {s['MaxDD']:7.1%}" + (f"  hit(hours) {s['hit_rate_held_hours']:.1%}  hit(trades) {s['hit_rate_trades']:.1%}"
                                                 if "hit_rate_trades" in s else ""))
        t = p["daily_in_minus_out_bp"]
        print(f"  daily mean(held hours) - mean(other hours): {t['mean']:.2f} bp/h, NW t={t['t']:.2f} (one-sided p={t['p_one_sided']:.3f})")
    res["performance"] = perf

    # ── 3. OOS permutation vs random hour sets ─────────────────────────────
    rng = np.random.default_rng(11)
    sets, exact = hour_sets(k_best, N_PERM, rng)
    r_o, f_o, h_o = OOS.ret.to_numpy(), OOS.funding.to_numpy(), OOS.index.hour.to_numpy()
    null = np.array([fast_net_sharpe(r_o, f_o, h_o, s, COST_SIDE) for s in sets])
    g_act, n_act = fast_net_sharpe(r_o, f_o, h_o, hours, COST_SIDE)
    pg = float((np.sum(null[:, 0] >= g_act) + 1) / (len(sets) + 1))
    pn = float((np.sum(null[:, 1] >= n_act) + 1) / (len(sets) + 1))
    print(f"\n=== 3. OOS permutation: {len(sets)} {'(all)' if exact else 'random'} sets of {k_best} hours ===")
    print(f"  gross Sharpe {g_act:.2f} vs null median {np.median(null[:, 0]):.2f} (95th {np.quantile(null[:, 0], .95):.2f}); p={pg:.3f}")
    print(f"  net Sharpe   {n_act:.2f} vs null median {np.median(null[:, 1]):.2f} (95th {np.quantile(null[:, 1], .95):.2f}); p={pn:.3f}")
    res["oos_permutation"] = {"n_sets": len(sets), "exhaustive": exact, "gross_sharpe": g_act, "net_sharpe": n_act,
                              "gross_null_median": float(np.median(null[:, 0])), "net_null_median": float(np.median(null[:, 1])),
                              "p_gross": pg, "p_net": pn}

    # ── 4. Persistence of the hourly pattern ───────────────────────────────
    rho = spearman(m_is, m_oos)
    prho = spearman_perm_p(m_is.to_numpy(), m_oos.to_numpy())
    oos_avg = m_oos.mean()
    chosen_oos = m_oos[hours]
    print("\n=== 4. Does the IS ranking persist OOS? ===")
    print(f"  Spearman(IS hourly means, OOS hourly means) = {rho:.2f}, one-sided permutation p={prho:.3f}")
    print(f"  chosen hours' OOS means (bp): {dict(zip(hours, (chosen_oos * 1e4).round(2).tolist()))}; "
          f"average of all 24 hours {oos_avg * 1e4:.2f} bp; {int((chosen_oos > oos_avg).sum())}/{len(hours)} chosen hours above average")
    yearly = {}
    for y, d in df.groupby(df.index.year):
        yearly[int(y)] = float(spearman(m_is, hourly_means(d.ret)))
    print("  Spearman of each calendar year's hourly means with the IS means: "
          + ", ".join(f"{y}: {v:+.2f}" for y, v in yearly.items()))
    res["persistence"] = {"spearman_is_oos": rho, "perm_p": prho, "chosen_oos_mean_bp": (chosen_oos * 1e4).to_dict(),
                          "oos_all_hours_mean_bp": float(oos_avg * 1e4), "yearly_spearman_vs_is": yearly}

    # ── 5. Robustness (information only) ───────────────────────────────────
    print("\n=== 5. OOS robustness (information only, nothing chosen here) ===")
    rob = {"k": {}, "cost_side_bp": {}}
    for k in K_GRID:
        fl = hour_flags(OOS.index, top_k_hours(m_is, k))
        rob["k"][k] = {"gross": sharpe(OOS.ret.where(fl, 0.0)), "net": sharpe(strategy_returns(OOS.ret, OOS.funding, fl, COST_SIDE))}
    print("  OOS Sharpe by k (IS-ranked hours): " + ", ".join(f"k={k}: {v['gross']:.2f}/{v['net']:.2f}" for k, v in rob["k"].items())
          + "  (gross/net)")
    fl = hour_flags(OOS.index, hours)
    for c in (0, 1, 2.5, 5):
        rob["cost_side_bp"][c] = sharpe(strategy_returns(OOS.ret, OOS.funding, fl, c / 1e4))
    print("  OOS net Sharpe by cost per side: " + ", ".join(f"{c} bp: {v:.2f}" for c, v in rob["cost_side_bp"].items()))
    # Best contiguous block of hours chosen on IS (fewest round trips for a given exposure)
    blocks = {}
    for s in range(24):
        for L in range(1, 13):
            hrs = [(s + i) % 24 for i in range(L)]
            blocks[(s, L)] = sharpe(strategy_returns(IS.ret, IS.funding, hour_flags(IS.index, hrs), COST_SIDE))
    bs, bl = max(blocks, key=blocks.get)
    bh = [(bs + i) % 24 for i in range(bl)]
    flb = hour_flags(OOS.index, bh)
    rob["contiguous_block"] = {"start": bs, "length": bl, "IS_net_sharpe": blocks[(bs, bl)],
                               "OOS_gross": summary(OOS.ret.where(flb, 0.0), flb),
                               "OOS_net": summary(strategy_returns(OOS.ret, OOS.funding, flb, COST_SIDE), flb)}
    print(f"  variant: best contiguous block on IS = {bs:02d}:00 for {bl} h (IS net Sharpe {blocks[(bs, bl)]:.2f}); "
          f"OOS gross {rob['contiguous_block']['OOS_gross']['Sharpe']:.2f}, net {rob['contiguous_block']['OOS_net']['Sharpe']:.2f}")
    res["robustness"] = rob
    res["settings"] = {"cost_side": COST_SIDE, "is_end": IS_END, "oos_start": OOS_START, "k_grid": K_GRID}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
