"""Section 3.8 execution cost model."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    fee: float = 0.0015       # f, fraction of notional
    spread: float = 0.0005    # s, full quoted spread as fraction of mid
    slippage: float = 0.0005  # eta

    @property
    def c_side(self) -> float:
        return self.fee + 0.5 * self.spread + self.slippage

    @property
    def c_rt(self) -> float:
        return 2 * self.c_side

    def fill_price(self, p_ref: float, side: int) -> float:
        """P_fill = P_ref (1 + side (s/2 + eta)); side +1 buy, -1 sell."""
        return p_ref * (1.0 + side * (0.5 * self.spread + self.slippage))

    def fee_amount(self, qty: float, p_fill: float) -> float:
        return self.fee * abs(qty) * p_fill

    def scaled(self, k: float) -> "CostModel":
        return CostModel(self.fee * k, self.spread * k, self.slippage * k)

    @classmethod
    def from_cfg(cls, cfg: dict) -> "CostModel":
        c = cfg["costs"]
        return cls(float(c["fee"]), float(c["spread"]), float(c["slippage"]))
