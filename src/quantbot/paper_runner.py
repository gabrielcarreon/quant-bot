"""Phase 5 daily paper cycle (internal paper broker by default).

ONE decision implementation: the cycle replays the backtester up to the latest closed bar with
plan_last=True and trades the broker toward the planned weights. Run once per day after the
00:00 UTC close:  python -m quantbot.paper_runner --broker internal

Not to be run for real until G3 passes (plan 4.6); see docs/RUNBOOK.md.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.costs import CostModel
from .backtest.engine import Backtester
from .backtest.runner import first_signal_index
from .config import ROOT, config_hash, load_config
from .execution.broker_base import Broker, Order
from .execution.paper_internal import PaperBroker
from .execution.state_machine import HALTED, RunLock, StateMachine, advance_to, client_order_id
from .math_core.volatility import annualization_factor
from .monitoring.logging import get_logger
from .portfolio.rebalance import band_width
from .risk.limits import RiskParams, r8_order_ok
from .strategies.panel import Panel
from .strategies.regime import regime_multiplier
from .strategies.tsmom import compute_features

log = get_logger("quantbot.paper")


def _positions(bal: dict, quote: str) -> dict[str, float]:
    return {k: v for k, v in bal.items() if k != quote and abs(v) > 1e-12}


def _equity(bal: dict, quote: str, px: dict[str, float]) -> float:
    return bal.get(quote, 0.0) + sum(q * px.get(f"{a}/{quote}", 0.0) for a, q in _positions(bal, quote).items())


def run_cycle(cfg: dict, broker: Broker, panel: Panel, state_db: str | Path, run_id: str,
              now: pd.Timestamp | None = None, quote: str = "USD", recon_tol: float = 1e-6,
              replay_from: pd.Timestamp | None = None) -> dict:
    """replay_from: first bar of the decision replay (the paper start date). Features still use all
    earlier bars as causal warm-up, but no portfolio PnL is simulated before this date, so the
    sealed holdout's performance is never computed or shown (decision 18 Dec 2026)."""
    A = annualization_factor(cfg["market"], cfg["timeframe"])
    sm = StateMachine(state_db)
    if sm.state == HALTED:
        return {"status": "halted", "detail": "manual reset required"}
    now = now or pd.Timestamp.now(tz="UTC")
    decision_time = panel.index[-1]
    rp = RiskParams.from_cfg(cfg)

    # R5: stale data blocks new orders (positions kept); not a halt.
    bar = panel.index[-1] - panel.index[-2]
    if now - decision_time > rp.stale_bars * bar:
        log.info(json.dumps({"rule": "R5", "last_bar": str(decision_time), "now": str(now)}))
        return {"status": "stale", "decision_time": str(decision_time)}
    advance_to(sm, "DATA_READY", {"decision_time": str(decision_time)})

    feats = compute_features(panel, cfg, A)
    reg = regime_multiplier(panel, cfg)
    advance_to(sm, "SIGNAL_COMPUTED")

    costs = CostModel.from_cfg(cfg)
    res = Backtester(cfg, A, costs).run(panel, feats.score, feats.sigma_ann, reg, feats.atr, feats.log_ret,
                                        start=max(first_signal_index(feats),
                                                  int(panel.index.searchsorted(replay_from)) if replay_from is not None else 0),
                                        plan_last=True)
    plan = res.meta["planned"]
    advance_to(sm, "TARGETS_COMPUTED", {"planned": plan["w_planned"]})

    px = {s: float(panel.close[s].iloc[-1]) for s in panel.symbols}
    bal0 = broker.balances()
    eq = _equity(bal0, quote, px)
    w_broker = {s: bal0.get(s.split("/")[0], 0.0) * px[s] / eq if eq > 0 else 0.0 for s in panel.symbols}
    delta = band_width(costs.c_side, cfg["rebalance"]["delta_min"], cfg["rebalance"]["k_delta"])
    advance_to(sm, "RISK_CHECKED", {"halted_in_replay": plan["halted"]})

    # Orders: move the broker to the planned weights. Assets the replay does not trade are only
    # touched if the broker has drifted outside the band (e.g. first day, or after an outage).
    orders: list[Order] = []
    for s in sorted(panel.symbols):
        w_plan, w_rep, w_b = plan["w_planned"][s], plan["w_cur"][s], w_broker[s]
        replay_trades = abs(w_plan - w_rep) > 1e-12
        drifted = abs(w_plan - w_b) > delta or (w_plan == 0.0 and w_b > 0)
        if not (replay_trades or drifted) or px[s] <= 0 or not np.isfinite(px[s]):
            continue
        base = s.split("/")[0]
        held = bal0.get(base, 0.0)
        dq = -held if w_plan == 0.0 else (w_plan * eq - held * px[s]) / px[s]
        if abs(dq * px[s]) < cfg["rebalance"]["min_notional"] and w_plan != 0.0:
            continue
        if dq > 0 and not r8_order_ok(dq * px[s], eq, rp):
            log.info(json.dumps({"rule": "R8", "symbol": s, "notional": dq * px[s]}))
            continue
        side = "buy" if dq > 0 else "sell"
        orders.append(Order(client_order_id(run_id, decision_time.isoformat(), s, side), s, side,
                            abs(dq), px[s]))
    orders.sort(key=lambda o: o.side != "sell")  # sells first
    advance_to(sm, "ORDERS_PLANNED", {"orders": [o.__dict__ for o in orders]})

    fills = []
    for o in orders:
        if broker.get_order(o.client_order_id) is not None:
            continue  # already executed by an earlier (crashed) attempt of this same decision
        if o.side == "buy":  # never buy more than available cash (no leverage)
            cash = broker.balances().get(quote, 0.0)
            unit = costs.fill_price(o.ref_price, 1) * (1 + costs.fee)
            if o.qty * unit > cash:
                o = Order(o.client_order_id, o.symbol, o.side, max(cash / unit - 1e-12, 0.0), o.ref_price)
                if o.qty <= 0:
                    continue
        f = broker.submit(o)
        if f is not None:
            fills.append(f)
    advance_to(sm, "ORDERS_SUBMITTED", {"n_fills": len(fills)})

    # Reconciliation (R6): broker balances must equal starting balances plus this run's fills.
    exp = dict(bal0)
    for f in fills:
        base = f.symbol.split("/")[0]
        sign = 1 if f.side == "buy" else -1
        exp[base] = exp.get(base, 0.0) + sign * f.qty
        exp[quote] = exp.get(quote, 0.0) - sign * f.qty * f.price - f.fee
    bal1 = broker.balances()
    mismatch = max((abs(bal1.get(k, 0.0) - exp.get(k, 0.0)) for k in set(bal1) | set(exp)), default=0.0)
    if mismatch > recon_tol:
        sm.halt("R6", f"reconciliation mismatch {mismatch:.6g}")
        return {"status": "halted", "rule": "R6", "mismatch": mismatch}
    advance_to(sm, "FILLS_RECONCILED")

    eq1 = _equity(bal1, quote, px)
    snap = {"decision_time": str(decision_time), "run_id": run_id, "config_hash": config_hash(cfg),
            "equity": eq1, "balances": bal1, "planned": plan["w_planned"],
            "replay_equity": plan["equity"], "w_broker_before": w_broker,
            "tracking_abs_weight_diff": float(sum(abs(plan["w_planned"][s] - bal1.get(s.split("/")[0], 0.0)
                                                      * px[s] / eq1) for s in panel.symbols)) if eq1 > 0 else None,
            "halted_in_replay": plan["halted"], "n_orders": len(orders),
            "scores": {s: (None if not np.isfinite(v) else float(v)) for s, v in feats.s_ts.iloc[-1].items()},
            "eligible": {s: bool(v) for s, v in panel.eligible.iloc[-1].items()},
            "regime": float(reg.iloc[-1]) if np.isfinite(reg.iloc[-1]) else None,
            "s_entry": float(cfg["signal"]["s_entry"]), "prices": px,
            "fills": [f.__dict__ for f in fills]}
    with sqlite3.connect(state_db) as con:
        con.execute("CREATE TABLE IF NOT EXISTS snapshots (ts TEXT, payload TEXT)")
        con.execute("INSERT INTO snapshots VALUES (?,?)",
                    (datetime.now(timezone.utc).isoformat(), json.dumps(snap, default=float)))
    advance_to(sm, "SNAPSHOT_SAVED")  # wraps to IDLE
    if plan["halted"]:
        sm.halt("R4", "replay kill switch: flattened; manual restart only")
    return {"status": "ok", **snap}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", choices=["internal"], default="internal")
    ap.add_argument("--state-dir", default=str(ROOT / "runs" / "paper"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "engine1_t2_coinbase.yaml"))
    args = ap.parse_args(argv)
    from .data.cleaning import CleaningParams, clean_bars
    from .data.spreads import capture
    from .research import load_data
    from .strategies.panel import build_panel

    cfg = load_config(args.config)
    state = Path(args.state_dir)
    state.mkdir(parents=True, exist_ok=True)
    with RunLock(state / "paper.lock"):
        raw = load_data(cfg, refresh=True)
        cp = CleaningParams(**cfg["cleaning"])
        cleaned = {s: clean_bars(d, s, cp)[0] for s, d in raw.items()}
        l_min = max(cfg["signal"]["horizons"]) + cfg["universe"]["warmup"]
        panel = build_panel(cleaned, cfg["universe"]["v_min_quote"], l_min, cfg["universe"]["vol_window"])
        bfile = state / "paper_broker.json"
        costs = CostModel.from_cfg(cfg)
        broker = PaperBroker.from_json(bfile.read_text(), costs) if bfile.exists() \
            else PaperBroker(cfg["backtest"]["initial_equity"], costs, cfg["data"]["quote"])
        sfile = state / "paper_start.txt"  # fixed on the first run; the replay never goes earlier
        if not sfile.exists():
            sfile.write_text(str(panel.index[-1]))
        out = run_cycle(cfg, broker, panel, state / "paper_state.sqlite", run_id=f"paper-{config_hash(cfg)[:12]}",
                        replay_from=pd.Timestamp(sfile.read_text().strip()))
        bfile.write_text(broker.to_json())
        try:
            capture(ROOT / "data" / "spreads.sqlite", cfg["data"]["venue"], cfg["data"]["symbols"])
        except Exception as exc:  # spreads are evidence, not a trading dependency
            log.info(json.dumps({"spread_capture_error": str(exc)[:200]}))
        print(json.dumps(out, default=str, indent=2))


if __name__ == "__main__":
    main()
