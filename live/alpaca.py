"""Minimal Alpaca REST client. Stdlib only, so the Pi needs no venv."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request

TRADING_URLS = {
    "paper": "https://paper-api.alpaca.markets",
    "live": "https://api.alpaca.markets",
}
DATA_URL = "https://data.alpaca.markets"
RETRY_STATUSES = {429, 500, 502, 503, 504}
GET_ATTEMPTS = 3


class AlpacaError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class Alpaca:
    def __init__(self, key, secret, mode="paper", opener=urllib.request.urlopen, sleep=time.sleep):
        self.base = TRADING_URLS[mode]
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._open = opener
        self._sleep = sleep

    def _request(self, method, url, params=None, body=None):
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = dict(self._headers)
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        # Only GETs are retried: a retried POST could place a second order.
        attempts = GET_ATTEMPTS if method == "GET" else 1
        for attempt in range(1, attempts + 1):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with self._open(req, timeout=30) as resp:
                    return json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_STATUSES or attempt == attempts:
                    raise AlpacaError(e.code, e.read().decode(errors="replace")[:500]) from None
            except OSError as e:  # includes URLError and timeouts
                if attempt == attempts:
                    raise AlpacaError(0, str(e)) from None
            self._sleep(2 ** attempt)

    def account(self):
        return self._request("GET", self.base + "/v2/account")

    def clock(self):
        return self._request("GET", self.base + "/v2/clock")

    def positions(self):
        return {p["symbol"]: p for p in self._request("GET", self.base + "/v2/positions")}

    def open_orders(self):
        return self._request("GET", self.base + "/v2/orders", {"status": "open", "limit": 500})

    def order_by_client_id(self, client_order_id):
        """The order, or None if it was never placed."""
        try:
            return self._request(
                "GET", self.base + "/v2/orders:by_client_order_id", {"client_order_id": client_order_id}
            )
        except AlpacaError as e:
            if e.status == 404:
                return None
            raise

    def market_order(self, symbol, side, client_order_id, qty=None, notional=None):
        """Place a market day order, unless this client_order_id was already used."""
        existing = self.order_by_client_id(client_order_id)
        if existing:
            return existing
        body = {"symbol": symbol, "side": side, "type": "market", "time_in_force": "day",
                "client_order_id": client_order_id}
        if qty is not None:
            body["qty"] = str(qty)
        else:
            body["notional"] = f"{notional:.2f}"
        try:
            return self._request("POST", self.base + "/v2/orders", body=body)
        except AlpacaError as e:
            # Timeout, 5xx or duplicate id: the order may exist anyway.
            existing = self.order_by_client_id(client_order_id) if e.status in (0, 422) or e.status >= 500 else None
            if existing:
                return existing
            raise

    def daily_bars(self, symbol, start, end):
        """Split- and dividend-adjusted daily bars, full-market (SIP) history."""
        params = {"timeframe": "1Day", "start": start, "end": end, "adjustment": "all",
                  "feed": "sip", "limit": 10000}
        bars = []
        while True:
            page = self._request("GET", f"{DATA_URL}/v2/stocks/{symbol}/bars", params)
            bars += page.get("bars") or []
            if not page.get("next_page_token"):
                return bars
            params["page_token"] = page["next_page_token"]
