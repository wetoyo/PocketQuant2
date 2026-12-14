"""
Overnight drift: SPY held close-to-open vs open-to-close vs buy & hold, 1994-2026
===============================================================================
Idea: most of the US equity premium has been earned overnight (Cliff-Cooper-Gulen 2008,
Kelly-Clark 2011, Lou-Polk-Skouras 2019). Buy at the close (MOC), sell at the next open
(MOO), hold T-bills otherwise; compare with the open-to-close leg and with buy & hold.

Protocol
  * Data: Yahoo v8 chart OHLC + cash dividends + adjusted close for SPY (QQQ, IWM as
    robustness); FRED DTB3. Cached under experiments/ideas_lib/data/ (gitignored).
    Data through 2026-11-30.
  * Dividends: Yahoo open/close are split- but not dividend-adjusted; the cash dividend is
    added to the overnight leg on its ex-date (see ideas_lib/overnight.py). The two legs
    then compound to the adjusted-close total return to within ~1e-5 a day.
  * Cash: interest is credited on overnight balances, so the overnight strategy earns no
    T-bill interest and the intraday strategy earns the full daily DTB3 accrual.
  * No free parameters. In-sample 1994-2009 is where the hypothesis (the overnight leg carries
    the premium) is checked; 2010-2026 is out of sample.
  * Costs: two trades a day (buy + sell). Gross and net at 1, 2, 5 bp per side. Break-even
    cost per side vs cash (net excess mean = 0) and vs buy & hold (equal Sharpe).
  * Significance: Newey-West t of the net daily overnight excess return; paired stationary
    bootstrap of Sharpe(overnight net) - Sharpe(buy & hold); NW t of overnight minus intraday.

Run: python experiments/overnight_drift/backtest.py  (prints; writes results/results.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ideas_lib import yahoo_chart  # noqa: E402
from ideas_lib.fred_cache import cache_info, fred  # noqa: E402
from ideas_lib.overnight import legs, strategy_returns  # noqa: E402
from ideas_lib.perf import metrics, nw_tstat, sharpe_diff_bootstrap  # noqa: E402
from ideas_lib.seasonality import daily_rf  # noqa: E402

TICKERS = ["SPY", "QQQ", "IWM"]
IS = ("1994-01-01", "2009-12-31")
OOS = ("2010-01-01", "2026-11-30")
COSTS_BP = (0, 1, 2, 5)
BASE_BP = 1
OUT = HERE / "results"


def load(ticker, dtb3):
    df = yahoo_chart.chart(ticker).loc[:OOS[1]]
    lg = legs(df).dropna()
    rf = daily_rf(dtb3, lg.index)
    return lg, rf


def breakevens(lg, rf, bh_sharpe):
    """Cost per side (bp) at which the overnight leg's net excess mean hits 0, and at which its
    excess Sharpe equals buy & hold's. Costs are a constant drag, so both are closed-form."""
    ex = lg["overnight"] - rf
    mu, sd = ex.mean(), ex.std(ddof=1)
    vs_cash = mu / 2 * 1e4
    vs_bh = (mu - bh_sharpe * sd / np.sqrt(252)) / 2 * 1e4
    return float(vs_cash), float(vs_bh)


def analyse(ticker, lg, rf, per, sl, verbose=True):
    l, r_f = lg.loc[sl], rf.loc[sl]
    out = {"period": [str(l.index[0].date()), str(l.index[-1].date())], "days": len(l), "by_cost": {}}
    bh = metrics(l["total"], r_f, 252)
    out["buy_hold"] = bh
    ann = lambda x: float((1 + x).prod() ** (252 / len(x)) - 1)  # noqa: E731
    out["leg_cagr_gross"] = {"overnight": ann(l["overnight"]), "intraday": ann(l["intraday"]), "total": ann(l["total"])}
    for c in COSTS_BP:
        s = strategy_returns(l, r_f, c / 1e4)
        mo, mi = metrics(s["overnight"], r_f, 252), metrics(s["intraday"], r_f, 252)
        nw = nw_tstat(s["overnight"] - r_f)
        out["by_cost"][c] = {"overnight": mo, "intraday": mi, "overnight_net_excess_nw": nw}
    s = strategy_returns(l, r_f, BASE_BP / 1e4)
    out["sharpe_diff_overnight_vs_bh"] = sharpe_diff_bootstrap(s["overnight"] - r_f, l["total"] - r_f, 252,
                                                               n_boot=2000, seed=1)
    out["sharpe_diff_overnight_gross_vs_bh"] = sharpe_diff_bootstrap(l["overnight"] - r_f, l["total"] - r_f, 252,
                                                                     n_boot=2000, seed=1)
    out["overnight_minus_intraday_gross_nw"] = nw_tstat(l["overnight"] - l["intraday"])
    be_cash, be_bh = breakevens(l, r_f, bh["Sharpe"])
    out["breakeven_bp_per_side"] = {"vs_cash": be_cash, "vs_buy_hold_sharpe": be_bh}
    if verbose:
        lc = out["leg_cagr_gross"]
        print(f"[{ticker} {per}] {out['period'][0]} -> {out['period'][1]} ({len(l)} days); gross leg CAGR: "
              f"overnight {lc['overnight']:.1%}, intraday {lc['intraday']:.1%}, total {lc['total']:.1%}")
        print(f"  buy & hold          CAGR {bh['CAGR']:6.1%}  Vol {bh['Vol']:5.1%}  Sharpe(ex) {bh['Sharpe']:5.2f}  MaxDD {bh['MaxDD']:6.1%}")
        for c in COSTS_BP:
            b = out["by_cost"][c]
            mo, mi, nw = b["overnight"], b["intraday"], b["overnight_net_excess_nw"]
            tag = "gross" if c == 0 else f"{c} bp/side"
            print(f"  {tag:9s} overnight CAGR {mo['CAGR']:6.1%} Sharpe {mo['Sharpe']:5.2f} MaxDD {mo['MaxDD']:6.1%} "
                  f"(NW t of net excess {nw['t']:5.2f}, p={nw['p_one_sided']:.4f}) | intraday CAGR {mi['CAGR']:6.1%} "
                  f"Sharpe {mi['Sharpe']:5.2f}")
        sd = out["sharpe_diff_overnight_gross_vs_bh"]
        print(f"  Sharpe overnight(gross) - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        sd = out["sharpe_diff_overnight_vs_bh"]
        oi = out["overnight_minus_intraday_gross_nw"]
        print(f"  Sharpe overnight({BASE_BP} bp) - B&H = {sd['diff']:+.2f} (90% CI {sd['ci90'][0]:+.2f}..{sd['ci90'][1]:+.2f}), "
              f"bootstrap one-sided p={sd['p_one_sided']:.3f}")
        print(f"  overnight - intraday (gross, daily): {oi['mean'] * 1e4:+.2f} bp, NW t={oi['t']:.2f}")
        print(f"  break-even cost per side: vs cash {be_cash:.2f} bp; vs buy & hold Sharpe {be_bh:.2f} bp")
    return out


def main():
    OUT.mkdir(exist_ok=True)
    dtb3 = fred("DTB3")
    res = {"settings": {"IS": IS, "OOS": OOS, "costs_bp_per_side": COSTS_BP, "base_bp": BASE_BP,
                        "dividend": "cash dividend added to overnight leg on ex-date",
                        "cash": "overnight strategy earns no interest; intraday earns full daily DTB3"}}
    print("Overnight = buy at close, sell next open; intraday = buy open, sell close. Sharpe over DTB3 (252/yr).")
    for t in TICKERS:
        lg, rf = load(t, dtb3)
        recon = ((1 + lg["overnight"]) * (1 + lg["intraday"]) - 1 - lg["total"]).abs()
        print(f"\n=== {t} === legs vs adjclose total return: median |diff| {recon.median():.1e}, max {recon.max():.1e}")
        r = {"recon_abs_diff": {"median": float(recon.median()), "max": float(recon.max())}}
        for per, sl in (("IS", slice(*IS)), ("OOS", slice(*OOS))):
            if len(lg.loc[sl]) < 252:
                continue
            r[per] = analyse(t, lg, rf, per, sl)
        sub = {}
        for lab, (a, b) in {"2010-2019": ("2010-01-01", "2019-12-31"), "2020-2026": ("2020-01-01", OOS[1])}.items():
            s = strategy_returns(lg.loc[a:b], rf.loc[a:b], BASE_BP / 1e4)
            sub[lab] = {k: metrics(s[k], rf.loc[a:b], 252) for k in s.columns}
            print(f"  OOS {lab} @{BASE_BP} bp: overnight CAGR {sub[lab]['overnight']['CAGR']:.1%} Sharpe "
                  f"{sub[lab]['overnight']['Sharpe']:.2f} | intraday {sub[lab]['intraday']['CAGR']:.1%} / "
                  f"{sub[lab]['intraday']['Sharpe']:.2f} | B&H {sub[lab]['buy_hold']['CAGR']:.1%} / "
                  f"{sub[lab]['buy_hold']['Sharpe']:.2f}")
        r["oos_subperiods"] = sub
        yr = lg.loc[slice(*OOS), "overnight"].groupby(lg.loc[slice(*OOS)].index.year).apply(lambda x: (1 + x).prod() - 1)
        yi = lg.loc[slice(*OOS), "intraday"].groupby(lg.loc[slice(*OOS)].index.year).apply(lambda x: (1 + x).prod() - 1)
        r["oos_years_overnight_beats_intraday_gross"] = f"{int((yr > yi).sum())}/{len(yr)}"
        print(f"  OOS calendar years overnight (gross) > intraday: {r['oos_years_overnight_beats_intraday_gross']}")
        res[t] = r
    res["data"] = {**yahoo_chart.cache_info(TICKERS), **cache_info(["DTB3"])}
    json.dump(res, open(OUT / "results.json", "w"), indent=2, default=float)
    print(f"\nwrote {OUT / 'results.json'}")


if __name__ == "__main__":
    main()
