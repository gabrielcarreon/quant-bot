"""Futures paper account. Simulated money only: this module has no order-sending code at all.

Each run updates public data, applies every newly closed bar to the open positions (funding,
liquidation test), then makes at most one decision on the latest bar and fills it at the current
market price. State and history are written in one transaction, so an interrupted run changes nothing.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..execution.state_machine import RunLock
from . import data
from .engine import Account, accrue, decide, default_costs, execute, funding_per_bar, prepare
from .settings import Settings, load_settings, risk_settings

STATE_DIR = ROOT / "runs" / "futures_paper"
INITIAL = 10_000.0


def _db(path) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK (id=1), payload TEXT)")
    con.execute("CREATE TABLE IF NOT EXISTS history (ts TEXT, payload TEXT)")
    return con


def run_cycle(s: Settings, raw: dict, funding: pd.DataFrame, prices: dict[str, float],
              now: pd.Timestamp, db: str | Path) -> dict:
    r, p = risk_settings(s), prepare(raw, funding, s)
    syms, idx = p.symbols, p.index
    bar = idx[-1] - idx[-2]
    if now - idx[-1] > 2 * bar:
        return {"status": "stale", "detail": f"latest candle closed {idx[-1]}"}
    px = np.array([prices.get(x, np.nan) for x in syms], float)
    con = _db(db)
    try:
        row = con.execute("SELECT payload FROM account").fetchone()
        st = json.loads(row[0]) if row else {}
        a = Account.from_dict(st["account"], syms) if st else Account.new(INITIAL, len(syms))
        held = a.qty != 0
        if (held & ~np.isfinite(px)).any():
            return {"status": "error", "detail": "no current price for an open position; nothing changed"}
        last_bar = pd.Timestamp(st["last_bar"]) if st else idx[-1]
        last_run = pd.Timestamp(st["last_run"]) if st else now
        last_decision = pd.Timestamp(st["last_decision"]) if st else idx[-1] - pd.Timedelta(hours=s.rebalance_hours)
        # Funding settled before the previous run belongs to positions that no longer exist.
        rates = funding_per_bar(funding[funding.index > last_run], idx, syms)
        first = int(idx.searchsorted(last_bar, side="right"))
        was = a.halted
        for t in range(first, len(idx)):
            accrue(a, p, t, r, rates[t])
        events = [{"time": idx[-1], "rule": "liquidation", "detail": "account lost"}] if a.halted != was else []
        fills = []
        decided = not st or first < len(idx)
        if decided:
            step = pd.Timedelta(hours=s.rebalance_hours)
            due = (idx[-1].floor(step) if s.rebalance_hours <= 24 else
                   pd.Timestamp(int(idx[-1].timestamp()) // (s.rebalance_hours * 3600)
                                * s.rebalance_hours * 3600, unit="s", tz="UTC")) > last_decision or not st
            new, cur, ev = decide(a, p, len(idx) - 1, r, s.direction, due)
            events += ev
            marks = np.where(np.isfinite(px), px, p.close[-1])
            for f in execute(a, new, cur, marks, p.can_trade[-1] & np.isfinite(px), default_costs(), r):
                fills.append({"symbol": syms[f.pop("i")], **f})
            if due:
                last_decision = idx[-1]
        marks = np.where(np.isfinite(px), px, p.close[-1])
        eq = a.equity(marks)
        snap = {
            "time": str(now), "bar": str(idx[-1]), "equity": eq, "settings": s.as_dict(), "decided": decided,
            "halted": a.halted, "regime": float(p.regime[-1]), "funding_paid": a.funding_paid,
            "costs_paid": a.costs_paid, "fills": fills, "events": events,
            "coins": {x: {"score": None if not np.isfinite(p.score[-1, i]) else float(p.score[-1, i]),
                          "price": float(marks[i]), "qty": float(a.qty[i]),
                          "weight": float(a.qty[i] * marks[i] / eq) if eq > 0 else 0.0}
                      for i, x in enumerate(syms)},
        }
        state = {"account": a.to_dict(syms), "last_bar": str(idx[-1]), "last_run": str(now),
                 "last_decision": str(last_decision), "started": st.get("started", str(now))}
        with con:  # one transaction
            con.execute("INSERT OR REPLACE INTO account VALUES (1, ?)", (json.dumps(state),))
            con.execute("INSERT INTO history VALUES (?, ?)", (str(now), json.dumps(snap, default=str)))
        return {"status": "ok", **snap}
    finally:
        con.close()


def run(state_dir: str | Path = STATE_DIR) -> dict:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(state_dir / "paper.lock"):
        s = load_settings()
        ex = data.exchange()
        data.update(s.timeframe, ex=ex)
        raw, funding = data.load(s.timeframe)
        prices = data.last_prices(ex=ex)
        return run_cycle(s, raw, funding, prices, pd.Timestamp.now(tz="UTC"), state_dir / "paper.sqlite")


def view(state_dir: str | Path = STATE_DIR) -> dict:
    db = Path(state_dir) / "paper.sqlite"
    if not db.exists():
        return {"started": None}
    con = _db(db)
    try:
        row = con.execute("SELECT payload FROM account").fetchone()
        hist = [json.loads(x[0]) for x in con.execute("SELECT payload FROM history ORDER BY rowid")]
    finally:
        con.close()
    if not row or not hist:
        return {"started": None}
    return {"started": json.loads(row[0])["started"], "initial": INITIAL, "last": hist[-1],
            "equity": [{"time": h["time"], "equity": h["equity"]} for h in hist],
            "fills": [{"time": h["time"], **f} for h in hist for f in h["fills"]][-50:]}
