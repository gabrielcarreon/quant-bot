import types

import pytest

from quantbot.data.spreads import capture, spread_snapshot
from quantbot.execution.broker_base import Order
from quantbot.execution.paper_alpaca import AlpacaPaperBroker, PaperOnlyError


class FakeAlpaca:
    """Stands in for alpaca-py's TradingClient (no network, no keys)."""

    def __init__(self, base_url="https://paper-api.alpaca.markets"):
        self._base_url = base_url
        self.orders = {}
        self.submits = 0
        self.fail_lookup = False

    def get_order_by_client_id(self, cid):
        if self.fail_lookup:
            raise ConnectionError("network down")
        if cid not in self.orders:
            err = RuntimeError("order not found")
            err.status_code = 404
            raise err
        return self.orders[cid]

    def submit_order(self, req):
        self.submits += 1
        o = types.SimpleNamespace(client_order_id=req.client_order_id, symbol=req.symbol,
                                  side=req.side, filled_qty=req.qty, filled_avg_price=100.0)
        self.orders[req.client_order_id] = o
        return o


def test_alpaca_refuses_live_endpoint():
    with pytest.raises(PaperOnlyError):
        AlpacaPaperBroker(FakeAlpaca("https://api.alpaca.markets"))


def test_alpaca_idempotent_submit():
    pytest.importorskip("alpaca")
    fake = FakeAlpaca()
    b = AlpacaPaperBroker(fake)
    o = Order("qb-abc", "SPY", "buy", 1.0, 100.0)
    b.submit(o)
    b.submit(o)  # retry after e.g. a timeout must not create a second order
    assert fake.submits == 1
    assert b.get_order("qb-abc").qty == 1.0


def test_spread_snapshot():
    s = spread_snapshot({"bids": [[99.9, 2.0]], "asks": [[100.1, 1.0]]})
    assert s["spread_frac"] == pytest.approx(0.2 / 100.0)
    with pytest.raises(ValueError):
        spread_snapshot({"bids": [[100.1, 1]], "asks": [[100.0, 1]]})


def test_capture_writes_rows_and_records_errors(tmp_path):
    class FakeEx:
        def fetch_order_book(self, s, limit=5):
            if s == "BAD/USD":
                raise RuntimeError("no market")
            return {"bids": [[10.0, 1.0]], "asks": [[10.01, 1.0]]}
    rows = capture(tmp_path / "s.sqlite", "fake", ["BTC/USD", "BAD/USD"], exchange=FakeEx())
    assert rows[0]["spread_frac"] > 0 and "error" in rows[1]


def test_alpaca_accepts_real_paper_client_object():
    pytest.importorskip("alpaca")
    from alpaca.trading.client import TradingClient
    AlpacaPaperBroker(TradingClient("dummy-key", "dummy-secret", paper=True))  # no network call
    with pytest.raises(PaperOnlyError):
        AlpacaPaperBroker(TradingClient("dummy-key", "dummy-secret", paper=False))


def test_alpaca_lookup_error_does_not_resubmit():
    pytest.importorskip("alpaca")
    fake = FakeAlpaca()
    b = AlpacaPaperBroker(fake)
    fake.fail_lookup = True
    with pytest.raises(ConnectionError):
        b.submit(Order("qb-x", "SPY", "buy", 1.0, 100.0))
    assert fake.submits == 0
