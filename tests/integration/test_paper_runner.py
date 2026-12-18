"""Phase 5 paper cycle: decision parity with the backtester, idempotency, crash-resume, halts."""
import numpy as np
import pandas as pd
import pytest

from quantbot.backtest.costs import CostModel
from quantbot.backtest.engine import Backtester
from quantbot.backtest.runner import first_signal_index
from quantbot.execution.paper_internal import PaperBroker
from quantbot.execution.state_machine import HALTED, StateMachine
from quantbot.paper_runner import run_cycle
from quantbot.strategies.regime import regime_multiplier
from quantbot.strategies.tsmom import compute_features
from tests.unit.test_engine1 import A, make_panel, small_cfg


@pytest.fixture
def setup():
    cfg = small_cfg(**{"regime.enabled": False})
    panel, _ = make_panel(n=400, k=3, cfg=cfg, drifts=[0.004, 0.003, 0.002])
    return cfg, panel


def now_after(panel):
    return panel.index[-1] + pd.Timedelta(hours=1)


def test_plan_last_equals_executed_decision(setup):
    """The decision the paper cycle uses at T equals what the backtester executes at T."""
    cfg, panel = setup
    f = compute_features(panel, cfg, A)
    reg = regime_multiplier(panel, cfg)
    bt = Backtester(cfg, A)
    T = 300
    s0 = first_signal_index(f)
    plan = bt.run(panel, f.score, f.sigma_ann, reg, f.atr, f.log_ret, start=s0, end=T + 1,
                  plan_last=True).meta["planned"]
    longer = bt.run(panel, f.score, f.sigma_ann, reg, f.atr, f.log_ret, start=s0, end=T + 3)
    trades_T = longer.trades[longer.trades["decision_time"] == panel.index[T]] if len(longer.trades) else []
    for s in panel.symbols:
        traded = len(trades_T) and (trades_T["symbol"] == s).any()
        assert traded == (abs(plan["w_planned"][s] - plan["w_cur"][s]) > 1e-12)


def test_cycle_trades_toward_plan_and_is_idempotent(setup, tmp_path):
    cfg, panel = setup
    broker = PaperBroker(10_000, CostModel.from_cfg(cfg))
    db = tmp_path / "state.sqlite"
    out = run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))
    assert out["status"] == "ok" and out["n_orders"] > 0
    bal = broker.balances()
    out2 = run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))  # same day again
    assert broker.balances() == bal  # no duplicate orders
    assert out2["status"] == "ok"
    assert StateMachine(db).state == "IDLE"
    assert bal["USD"] >= 0 and all(v >= 0 for v in bal.values())


def test_crash_resume_does_not_duplicate(setup, tmp_path):
    cfg, panel = setup
    broker = PaperBroker(10_000, CostModel.from_cfg(cfg))
    db = tmp_path / "state.sqlite"
    run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))
    bal = broker.balances()
    sm = StateMachine(db)  # simulate a crash right after submission on a re-run of the same day
    for s in ["DATA_READY", "SIGNAL_COMPUTED", "TARGETS_COMPUTED", "RISK_CHECKED", "ORDERS_PLANNED",
              "ORDERS_SUBMITTED"]:
        sm.advance(s)
    out = run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))
    assert out["status"] == "ok" and broker.balances() == bal


def test_stale_data_blocks_orders(setup, tmp_path):
    cfg, panel = setup
    broker = PaperBroker(10_000, CostModel.from_cfg(cfg))
    out = run_cycle(cfg, broker, panel, tmp_path / "s.sqlite", "r1",
                    now=panel.index[-1] + pd.Timedelta(days=5))
    assert out["status"] == "stale" and broker.balances() == {"USD": 10_000}


def test_reconciliation_mismatch_halts(setup, tmp_path):
    cfg, panel = setup

    class LeakyBroker(PaperBroker):
        def balances(self):
            b = super().balances()
            if self._fills:
                b["USD"] = b.get("USD", 0) - 1.0  # money disappears after a fill
            return b

    broker = LeakyBroker(10_000, CostModel.from_cfg(cfg))
    db = tmp_path / "s.sqlite"
    out = run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))
    assert out["status"] == "halted" and out["rule"] == "R6"
    assert StateMachine(db).state == HALTED
    assert run_cycle(cfg, broker, panel, db, "r1", now=now_after(panel))["status"] == "halted"


def test_broker_state_roundtrip():
    b = PaperBroker(1000, CostModel(0.001, 0, 0))
    from quantbot.execution.broker_base import Order
    b.submit(Order("id1", "BTC/USD", "buy", 0.001, 50_000))
    b2 = PaperBroker.from_json(b.to_json(), CostModel(0.001, 0, 0))
    assert b2.balances() == b.balances() and b2.get_order("id1") == b.get_order("id1")


def test_replay_from_starts_flat_and_skips_earlier_pnl(setup, tmp_path):
    """With replay_from = the last bar, the replay holds nothing before it: no earlier-period PnL."""
    cfg, panel = setup
    broker = PaperBroker(10_000, CostModel.from_cfg(cfg))
    out = run_cycle(cfg, broker, panel, tmp_path / "s.sqlite", "r1", now=now_after(panel),
                    replay_from=panel.index[-1])
    assert out["status"] == "ok"
    assert out["replay_equity"] == cfg["backtest"]["initial_equity"]
