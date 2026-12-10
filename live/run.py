"""One live cycle: compute the target, bring the Alpaca account to it, log, exit.

    python3 -m live.run             dry run: show what it would do
    python3 -m live.run --execute   place the orders

Safe to run any number of times a day. It trades only when the target changes or cash is idle.
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from live.alpaca import Alpaca, AlpacaError
from live.growth_trend import RISK_OFF, RISK_ON, DataError, signal

ROOT = Path(__file__).resolve().parent.parent
UNIVERSE = (RISK_ON, RISK_OFF)
MIN_ORDER = 25.0        # dollars
IDLE_CASH_PCT = 0.02    # reinvest cash (dividends, deposits) above this share of equity
CASH_BUFFER = 0.995     # leave room for the price moving before a market buy fills
FILL_TIMEOUT = 90       # seconds
DEAD_STATUSES = {"canceled", "expired", "rejected", "suspended"}


class Refused(RuntimeError):
    """A safety check failed, so nothing (more) was traded."""


def load_env(path):
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not line.lstrip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def settings(env):
    mode = env.get("ALPACA_MODE") or "paper"
    if mode not in ("paper", "live"):
        raise Refused(f"ALPACA_MODE must be paper or live, not {mode!r}")
    if mode == "live" and env.get("ALPACA_LIVE_CONFIRM") != "real-money":
        raise Refused("live mode also needs ALPACA_LIVE_CONFIRM=real-money")
    prefix = f"ALPACA_{mode.upper()}_"
    key, secret = env.get(prefix + "KEY_ID"), env.get(prefix + "SECRET_KEY")
    if not key or not secret:
        raise Refused(f"set {prefix}KEY_ID and {prefix}SECRET_KEY")
    try:
        cap = float(env.get("ALPACA_MAX_DOLLARS") or 0)
    except ValueError:
        cap = -1
    if not (math.isfinite(cap) and cap >= 0):
        raise Refused("ALPACA_MAX_DOLLARS must be a number, 0 or more")
    return mode, key, secret, cap


def check_account(account, positions, orders, cap):
    if account.get("status") != "ACTIVE":
        raise Refused(f"account status is {account.get('status')}")
    for flag in ("trading_blocked", "account_blocked", "trade_suspended_by_user"):
        if account.get(flag):
            raise Refused(f"account has {flag}")
    if any(o["symbol"] in UNIVERSE for o in orders):
        raise Refused("an order is already open")
    if any(float(positions[s]["qty"]) < 0 for s in UNIVERSE if s in positions):
        raise Refused("short position in a traded symbol")
    others = sorted(set(positions) - set(UNIVERSE))
    if others and not cap:
        raise Refused(f"account holds {', '.join(others)}: set ALPACA_MAX_DOLLARS to share it")


def buy_amount(account, positions, target, cap):
    """Dollars of the target to buy now. With a cap, buys only when switching in."""
    held = target in positions
    if cap and held:
        return 0.0
    cash = min(float(account["cash"]), float(account["non_marginable_buying_power"])) * CASH_BUFFER
    if held and cash < float(account["equity"]) * IDLE_CASH_PCT:
        return 0.0
    amount = math.floor((min(cash, cap) if cap else cash) * 100) / 100
    return amount if amount >= MIN_ORDER else 0.0


def wait_filled(client, order, sleep=time.sleep):
    for _ in range(FILL_TIMEOUT // 3):
        if order["status"] == "filled":
            return order
        if order["status"] in DEAD_STATUSES:
            break
        sleep(3)
        order = client.order_by_client_id(order["client_order_id"]) or order
    raise Refused(f"{order['side']} {order['symbol']} not filled: {order['status']}")


def cycle(client, decision, today, cap, execute, log, sleep=time.sleep):
    target = decision["target"]
    account, positions = client.account(), client.positions()
    check_account(account, positions, client.open_orders(), cap)

    def order_id(side, symbol):
        return f"pq2-growthtrend-{today:%Y%m%d}-{side}-{symbol}"

    for symbol in UNIVERSE:
        if symbol != target and symbol in positions:
            qty = positions[symbol]["qty"]
            log(f"sell {qty} {symbol}")
            if execute:
                wait_filled(client, client.market_order(symbol, "sell", order_id("sell", symbol), qty=qty), sleep)
                account, positions = client.account(), client.positions()

    amount = buy_amount(account, positions, target, cap)
    if amount:
        log(f"buy ${amount:,.2f} {target}")
        if execute:
            wait_filled(client, client.market_order(target, "buy", order_id("buy", target), notional=amount), sleep)
    elif target in positions:
        log(f"holding {target}")
    else:
        log(f"target is {target}, no cash to buy it yet")
    return account


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="place orders (default: dry run)")
    execute = parser.parse_args(argv).execute
    load_env(ROOT / ".env")
    now = datetime.now(ZoneInfo("America/New_York"))
    record = {"time": now.isoformat(timespec="seconds"), "execute": execute, "actions": []}

    def log(message):
        print(message if execute else f"[dry run] {message}", flush=True)
        record["actions"].append(message)

    try:
        mode, key, secret, cap = settings(os.environ)
        record["mode"] = mode
        if (ROOT / "HALT").exists():
            raise Refused("HALT file present")
        client = Alpaca(key, secret, mode)
        if execute and not client.clock()["is_open"]:
            print("market closed")
            return 0
        decision = record["decision"] = signal(client, now.date())
        print(f"{mode}: {decision}", flush=True)
        record["equity"] = cycle(client, decision, now.date(), cap, execute, log)["equity"]
    except (Refused, DataError, AlpacaError) as e:
        record["error"] = str(e)
        print(f"ERROR: {e}", file=sys.stderr)
    if execute:
        with open(ROOT / "trades.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
    return 1 if "error" in record else 0


if __name__ == "__main__":
    sys.exit(main())
