import ast
import json
import sys
import urllib.error
from datetime import date
from io import BytesIO
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from live import growth_trend as gt  # noqa: E402
from live import run  # noqa: E402
from live.alpaca import Alpaca, AlpacaError  # noqa: E402

TODAY = date(2026, 12, 1)


class FakeClient:
    """An account where market orders fill instantly at $100."""

    def __init__(self, cash=0.0, positions=None, orders=(), fill=True, **account):
        self.cash, self.qty, self.orders, self.fill = cash, dict(positions or {}), list(orders), fill
        self.extra, self.placed, self.by_id = account, [], {}

    def account(self):
        equity = self.cash + sum(self.qty.values()) * 100
        return {"status": "ACTIVE", "cash": str(self.cash), "equity": str(equity),
                "non_marginable_buying_power": str(self.cash), **self.extra}

    def positions(self):
        return {s: {"symbol": s, "qty": str(q)} for s, q in self.qty.items()}

    def open_orders(self):
        return self.orders

    def order_by_client_id(self, cid):
        return self.by_id.get(cid)

    def market_order(self, symbol, side, cid, qty=None, notional=None):
        if cid in self.by_id:
            return self.by_id[cid]
        self.placed.append((side, symbol))
        order = {"symbol": symbol, "side": side, "client_order_id": cid, "status": "filled" if self.fill else "new"}
        self.by_id[cid] = order
        if self.fill:
            if side == "sell":
                self.cash += self.qty.pop(symbol) * 100
            else:
                self.cash -= notional
                self.qty[symbol] = self.qty.get(symbol, 0) + notional / 100
        return order


def do_cycle(client, target, cap=0.0, execute=True):
    return run.cycle(client, {"target": target}, TODAY, cap, execute, lambda m: None, sleep=lambda s: None)


# -- trading -----------------------------------------------------------------

def test_first_buy_then_nothing():
    c = FakeClient(cash=1000)
    do_cycle(c, "SPY")
    do_cycle(c, "SPY")
    assert c.placed == [("buy", "SPY")]


def test_switch_sells_before_buying():
    c = FakeClient(positions={"SPY": 10})
    do_cycle(c, "BIL")
    assert c.placed == [("sell", "SPY"), ("buy", "BIL")]
    assert set(c.qty) == {"BIL"} and c.cash >= 0


def test_unfilled_sell_stops_the_cycle():
    c = FakeClient(cash=500, positions={"SPY": 10}, fill=False)
    with pytest.raises(run.Refused):
        do_cycle(c, "BIL")
    assert c.placed == [("sell", "SPY")]


def test_resumes_after_dying_between_sell_and_buy():
    c = FakeClient(cash=1000)  # SPY already sold
    do_cycle(c, "BIL")
    assert c.placed == [("buy", "BIL")]


def test_dry_run_places_nothing():
    c = FakeClient(cash=1000, positions={"SPY": 10})
    do_cycle(c, "BIL", execute=False)
    assert c.placed == []


def test_idle_cash_is_reinvested_but_small_cash_is_not():
    big, small = FakeClient(cash=100, positions={"SPY": 10}), FakeClient(cash=15, positions={"SPY": 10})
    do_cycle(big, "SPY")
    do_cycle(small, "SPY")
    assert big.placed == [("buy", "SPY")] and small.placed == []


def test_cap_limits_the_buy_and_never_tops_up():
    c = FakeClient(cash=1000)
    do_cycle(c, "SPY", cap=200)
    assert c.cash == pytest.approx(800)
    do_cycle(c, "SPY", cap=200)
    assert len(c.placed) == 1


@pytest.mark.parametrize("client", [
    FakeClient(cash=1000, status="ACCOUNT_UPDATED"),
    FakeClient(cash=1000, trading_blocked=True),
    FakeClient(cash=1000, orders=[{"symbol": "SPY"}]),
    FakeClient(cash=1000, positions={"SPY": -1}),
    FakeClient(cash=1000, positions={"AAPL": 1}),
])
def test_refuses(client):
    with pytest.raises(run.Refused):
        do_cycle(client, "SPY")
    assert client.placed == []


# -- settings ----------------------------------------------------------------

KEYS = {"ALPACA_PAPER_KEY_ID": "p", "ALPACA_PAPER_SECRET_KEY": "p",
        "ALPACA_LIVE_KEY_ID": "l", "ALPACA_LIVE_SECRET_KEY": "l"}


def test_paper_by_default():
    assert run.settings(KEYS)[:2] == ("paper", "p")


def test_live_needs_confirmation():
    with pytest.raises(run.Refused):
        run.settings({**KEYS, "ALPACA_MODE": "live"})
    assert run.settings({**KEYS, "ALPACA_MODE": "live", "ALPACA_LIVE_CONFIRM": "real-money"})[:2] == ("live", "l")


@pytest.mark.parametrize("cap", ["lots", "-5", "nan", "inf"])
def test_bad_cap_refuses(cap):
    with pytest.raises(run.Refused):
        run.settings({**KEYS, "ALPACA_MAX_DOLLARS": cap})


# -- API client --------------------------------------------------------------

def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, BytesIO(b"{}"))


def scripted(*steps):
    calls = []

    def opener(req, timeout):
        calls.append(req)
        step = steps[len(calls) - 1]
        if isinstance(step, Exception):
            raise step
        return BytesIO(json.dumps(step).encode())

    return Alpaca("k", "s", opener=opener, sleep=lambda s: None), calls


def test_get_retries_then_succeeds():
    client, calls = scripted(http_error(503), TimeoutError(), {"is_open": True})
    assert client.clock()["is_open"] and len(calls) == 3


def test_order_not_resent_if_id_already_used():
    client, calls = scripted({"status": "filled"})
    client.market_order("SPY", "buy", "id", notional=10)
    assert [c.method for c in calls] == ["GET"]


def test_timed_out_order_is_looked_up_not_resent():
    client, calls = scripted(http_error(404), TimeoutError(), {"status": "new"})
    assert client.market_order("SPY", "buy", "id", notional=10) == {"status": "new"}
    assert [c.method for c in calls] == ["GET", "POST", "GET"]


def test_rejected_order_raises():
    client, _ = scripted(http_error(404), http_error(403))
    with pytest.raises(AlpacaError):
        client.market_order("SPY", "buy", "id", notional=10)


# -- signal ------------------------------------------------------------------

def bars_for(closes, last_month):
    out = []
    for i, close in enumerate(reversed(closes)):
        m = gt.add_months(last_month, -i)
        out += [{"t": f"{m}-{d:02d}T05:00:00Z", "c": close} for d in range(8, 29)]
    return out


def unrate_for(values, last_month):
    return {gt.add_months(last_month, -i): v for i, v in enumerate(reversed(values))}


FALLING, RISING = [100] * 9 + [90], [100] * 9 + [110]
UR_UP, UR_DOWN = [4.0] * 14 + [5.0], [4.0] * 14 + [3.0]


@pytest.mark.parametrize("closes,ur,target", [
    (FALLING, UR_UP, "BIL"), (RISING, UR_UP, "SPY"), (FALLING, UR_DOWN, "SPY"), (RISING, UR_DOWN, "SPY"),
])
def test_leaves_stocks_only_when_both_are_bad(closes, ur, target):
    unrate = unrate_for(ur, "2026-10")
    assert gt.decide(bars_for(closes, "2026-11"), unrate, "2026-11")["target"] == target


def test_ignores_an_unrate_print_published_after_the_decision():
    unrate = unrate_for(UR_DOWN, "2026-10") | {"2026-11": 9.0}
    assert gt.decide(bars_for(FALLING, "2026-11"), unrate, "2026-11")["target"] == "SPY"


def test_one_missing_print_is_carried_forward_but_two_refuse():
    unrate = unrate_for(UR_UP, "2026-10")
    del unrate["2026-10"]
    unrate["2026-09"] = 5.0
    assert gt.decide(bars_for(FALLING, "2026-11"), unrate, "2026-11")["unrate"] == 5.0
    del unrate["2026-09"]
    with pytest.raises(gt.DataError):
        gt.decide(bars_for(FALLING, "2026-11"), unrate, "2026-11")


def test_incomplete_prices_refuse():
    with pytest.raises(gt.DataError):
        gt.decide(bars_for(FALLING, "2026-10"), unrate_for(UR_UP, "2026-10"), "2026-11")


def test_matches_the_backtest_signal():
    """Same decision as experiments/macro_growth_trend, month by month, on random data."""
    np, pd = pytest.importorskip("numpy"), pytest.importorskip("pandas")
    src = REPO / "experiments/macro_growth_trend/backtest.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("known_unrate", "target_weight")]
    scope = {"pd": pd, "np": np, "UR_MA": 12, "PX_MA": 10}
    exec(compile(ast.Module(wanted, []), str(src), "exec"), scope)

    rng = np.random.default_rng(0)
    days = pd.bdate_range("2000-01-03", "2025-12-31")
    px = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.012, len(days)))), index=days)
    months = pd.date_range("1999-01-01", "2025-12-01", freq="MS")
    ur = pd.Series(np.round(5 + np.cumsum(rng.normal(0, 0.15, len(months))), 1), index=months)
    ur.iloc[100] = np.nan
    weights = scope["target_weight"](px.resample("ME").last(), scope["known_unrate"](ur))

    bars = [{"t": f"{d:%Y-%m-%d}T05:00:00Z", "c": c} for d, c in px.items()]
    unrate = {f"{d:%Y-%m}": v for d, v in ur.dropna().items()}
    live = [gt.decide(bars, unrate, f"{d:%Y-%m}")["target"] for d in weights.index]
    assert live == ["SPY" if w == 1 else "BIL" for w in weights]
    assert {"SPY", "BIL"} == set(live)
