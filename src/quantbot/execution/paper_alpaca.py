"""Alpaca PAPER adapter (plan 5.1). Paper endpoint only; live endpoints are refused.

Keys come only from ALPACA_PAPER_API_KEY / ALPACA_PAPER_API_SECRET (never logged).
The trading client is injectable so the adapter is testable without network or keys.
Idempotency: every order carries client_order_id; before submitting, the adapter asks the
broker whether that id already exists and returns the existing order instead of resubmitting.
"""
from __future__ import annotations

import os
from typing import Any

from .broker_base import Broker, Fill, Order


class PaperOnlyError(PermissionError):
    pass


def make_alpaca_paper_client() -> Any:
    key = os.environ.get("ALPACA_PAPER_API_KEY")
    secret = os.environ.get("ALPACA_PAPER_API_SECRET")
    if not key or not secret:
        raise RuntimeError("ALPACA_PAPER_API_KEY / ALPACA_PAPER_API_SECRET not set")
    from alpaca.trading.client import TradingClient  # optional dependency: alpaca-py

    return TradingClient(key, secret, paper=True)


class AlpacaPaperBroker(Broker):
    def __init__(self, client: Any):
        # alpaca-py exposes the base URL it talks to; refuse anything but the paper endpoint.
        raw = getattr(client, "_base_url", None) or getattr(client, "base_url", "")
        base = str(getattr(raw, "value", raw))  # alpaca-py uses a BaseURL enum
        if "paper-api." not in base.lower():
            raise PaperOnlyError(f"refusing non-paper Alpaca endpoint: {base!r}")
        self.client = client

    def _existing(self, client_order_id: str):
        try:
            return self.client.get_order_by_client_id(client_order_id)
        except Exception as exc:
            # Only "not found" means the order does not exist. Any other error (network,
            # 5xx, auth) must propagate so R6 can halt; treating it as "absent" could
            # resubmit and duplicate the order.
            status = getattr(exc, "status_code", None)
            if status == 404 or "not found" in str(exc).lower() or str(exc) == "'404'":
                return None
            raise

    @staticmethod
    def _to_fill(o) -> Fill | None:
        qty = float(getattr(o, "filled_qty", 0) or 0)
        if qty <= 0:
            return None
        return Fill(o.client_order_id, o.symbol, str(getattr(o.side, "value", o.side)), qty,
                    float(o.filled_avg_price), 0.0)

    def submit(self, order: Order) -> Fill | None:
        existing = self._existing(order.client_order_id)
        if existing is not None:
            return self._to_fill(existing)
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        req = MarketOrderRequest(symbol=order.symbol, qty=order.qty,
                                 side=OrderSide.BUY if order.side == "buy" else OrderSide.SELL,
                                 time_in_force=TimeInForce.GTC,
                                 client_order_id=order.client_order_id)
        return self._to_fill(self.client.submit_order(req))

    def get_order(self, client_order_id: str) -> Fill | None:
        o = self._existing(client_order_id)
        return self._to_fill(o) if o is not None else None

    def balances(self) -> dict[str, float]:
        acct = self.client.get_account()
        out = {"USD": float(acct.cash)}
        for p in self.client.get_all_positions():
            out[p.symbol] = float(p.qty)
        return out
