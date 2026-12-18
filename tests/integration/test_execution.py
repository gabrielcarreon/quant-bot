import json

import pytest

from quantbot.backtest.costs import CostModel
from quantbot.execution.broker_base import Order
from quantbot.execution.live_guard import LiveTradingBlocked, assert_live_allowed
from quantbot.execution.paper_internal import PaperBroker
from quantbot.execution.state_machine import (InvalidTransition, ORDER, RunLock, StateMachine,
                                              client_order_id)
from quantbot.validation.gates import GateReport


def test_live_guard_blocks_even_with_everything_present(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTBOT_MODE", "live")
    rep = GateReport("G4")
    rep.add("x", 1, ">0", True)
    g4 = tmp_path / "g4.json"
    g4.write_text(json.dumps(rep.signed()))
    appr = tmp_path / "APPROVAL_LIVE"
    appr.write_text("ok")
    with pytest.raises(LiveTradingBlocked, match="not compiled"):
        assert_live_allowed(g4, appr)


def test_client_order_id_deterministic():
    a = client_order_id("run1", "2024-01-01T00:00Z", "BTC/USD", "buy")
    assert a == client_order_id("run1", "2024-01-01T00:00Z", "BTC/USD", "buy")
    assert a != client_order_id("run1", "2024-01-01T00:00Z", "BTC/USD", "sell")


def test_paper_broker_idempotent_and_no_leverage():
    b = PaperBroker(1000.0, CostModel(0.001, 0.0, 0.0))
    o = Order(client_order_id("r", "t", "BTC/USD", "buy"), "BTC/USD", "buy", 0.01, 50000.0)
    f1 = b.submit(o)
    f2 = b.submit(o)  # retry must not duplicate
    assert f1 == f2 and b.balances()["BTC"] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        b.submit(Order("big", "BTC/USD", "buy", 1.0, 50000.0))
    with pytest.raises(ValueError):
        b.submit(Order("short", "ETH/USD", "sell", 1.0, 3000.0))


def test_state_machine_cycle_halt_and_resume(tmp_path):
    sm = StateMachine(tmp_path / "state.sqlite")
    for s in ORDER[1:]:
        sm.advance(s)
    assert sm.state == "IDLE"
    with pytest.raises(InvalidTransition):
        sm.advance("ORDERS_SUBMITTED")
    sm.advance("DATA_READY")
    # crash/restart: a new object resumes from persisted state
    assert StateMachine(tmp_path / "state.sqlite").state == "DATA_READY"
    sm.halt("R6", "reconciliation mismatch")
    with pytest.raises(InvalidTransition):
        sm.advance("SIGNAL_COMPUTED")
    sm.manual_reset("Gabriel")
    assert sm.state == "IDLE"


def test_run_lock_prevents_second_runner(tmp_path):
    with RunLock(tmp_path / "run.lock"):
        with pytest.raises(RuntimeError):
            with RunLock(tmp_path / "run.lock"):
                pass
    with RunLock(tmp_path / "run.lock"):
        pass
