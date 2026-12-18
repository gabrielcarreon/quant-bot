"""Internal paper broker: fills marketable orders at a supplied reference price with the
Section 3.8 cost model. Idempotent by client_order_id. Never touches a real exchange."""
from __future__ import annotations

from ..backtest.costs import CostModel
from .broker_base import Broker, Fill, Order


class PaperBroker(Broker):
    def __init__(self, cash: float, costs: CostModel, quote: str = "USD"):
        self.quote = quote
        self.costs = costs
        self._bal: dict[str, float] = {quote: float(cash)}
        self._fills: dict[str, Fill] = {}

    def submit(self, order: Order) -> Fill | None:
        if order.client_order_id in self._fills:  # idempotent retry
            return self._fills[order.client_order_id]
        side = 1 if order.side == "buy" else -1
        px = self.costs.fill_price(order.ref_price, side)
        fee = self.costs.fee_amount(order.qty, px)
        base = order.symbol.split("/")[0]
        if side > 0:
            cost = order.qty * px + fee
            if cost > self._bal[self.quote] + 1e-9:
                raise ValueError("insufficient cash (paper broker never lends)")
            self._bal[self.quote] -= cost
            self._bal[base] = self._bal.get(base, 0.0) + order.qty
        else:
            if order.qty > self._bal.get(base, 0.0) + 1e-12:
                raise ValueError("insufficient position (no shorting)")
            self._bal[base] -= order.qty
            self._bal[self.quote] += order.qty * px - fee
        fill = Fill(order.client_order_id, order.symbol, order.side, order.qty, px, fee)
        self._fills[order.client_order_id] = fill
        return fill

    def get_order(self, client_order_id: str) -> Fill | None:
        return self._fills.get(client_order_id)

    def balances(self) -> dict[str, float]:
        return dict(self._bal)

    # ---- persistence so the internal paper account survives between daily runs
    def to_json(self) -> str:
        import json
        return json.dumps({"quote": self.quote, "balances": self._bal,
                           "fills": {k: v.__dict__ for k, v in self._fills.items()}})

    @classmethod
    def from_json(cls, text: str, costs: CostModel) -> "PaperBroker":
        import json
        d = json.loads(text)
        b = cls(0.0, costs, d["quote"])
        b._bal = {k: float(v) for k, v in d["balances"].items()}
        b._fills = {k: Fill(**v) for k, v in d["fills"].items()}
        return b
