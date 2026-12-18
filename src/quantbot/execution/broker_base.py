"""Broker interface. Implementations: paper_internal.PaperBroker (crypto, internal simulator).
An Alpaca paper adapter would implement the same interface (Phase 5, needs paper keys)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Order:
    client_order_id: str
    symbol: str
    side: str      # "buy" | "sell"
    qty: float
    ref_price: float


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: str
    qty: float
    price: float
    fee: float


class Broker(ABC):
    @abstractmethod
    def submit(self, order: Order) -> Fill | None: ...

    @abstractmethod
    def get_order(self, client_order_id: str) -> Fill | None: ...

    @abstractmethod
    def balances(self) -> dict[str, float]: ...
