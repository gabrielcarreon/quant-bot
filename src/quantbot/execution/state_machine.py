"""Section 5.4: idempotent execution state machine with SQLite persistence and a run lock.

IDLE -> DATA_READY -> SIGNAL_COMPUTED -> TARGETS_COMPUTED -> RISK_CHECKED -> ORDERS_PLANNED
     -> ORDERS_SUBMITTED -> FILLS_RECONCILED -> SNAPSHOT_SAVED -> IDLE
Any state -> HALTED; HALTED -> IDLE only via manual_reset().
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ORDER = ["IDLE", "DATA_READY", "SIGNAL_COMPUTED", "TARGETS_COMPUTED", "RISK_CHECKED",
         "ORDERS_PLANNED", "ORDERS_SUBMITTED", "FILLS_RECONCILED", "SNAPSHOT_SAVED"]
HALTED = "HALTED"


def client_order_id(run_id: str, decision_time: str, symbol: str, side: str, seq: int = 0) -> str:
    raw = f"{run_id}|{decision_time}|{symbol}|{side}|{seq}"
    return "qb-" + hashlib.sha256(raw.encode()).hexdigest()[:32]


class InvalidTransition(RuntimeError):
    pass


class RunLock:
    """Single-instance lock via exclusive file creation."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.fd = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"another runner holds {self.path}") from exc
        os.write(self.fd, str(os.getpid()).encode())
        return self

    def __exit__(self, *exc):
        os.close(self.fd)
        self.path.unlink(missing_ok=True)


class StateMachine:
    def __init__(self, db: str | Path):
        self.db = str(db)
        Path(self.db).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db) as con:
            con.execute("CREATE TABLE IF NOT EXISTS state_log (ts TEXT, state TEXT, payload TEXT)")

    @property
    def state(self) -> str:
        with sqlite3.connect(self.db) as con:
            row = con.execute("SELECT state FROM state_log ORDER BY rowid DESC LIMIT 1").fetchone()
        return row[0] if row else "IDLE"

    def _write(self, state: str, payload: dict | None = None) -> None:
        with sqlite3.connect(self.db) as con:  # one transaction
            con.execute("INSERT INTO state_log VALUES (?,?,?)",
                        (datetime.now(timezone.utc).isoformat(), state,
                         json.dumps(payload or {}, default=str)))

    def advance(self, to: str, payload: dict | None = None) -> None:
        cur = self.state
        if cur == HALTED:
            raise InvalidTransition("HALTED: manual reset required")
        nxt = ORDER[(ORDER.index(cur) + 1) % len(ORDER)]
        if to != nxt:
            raise InvalidTransition(f"{cur} -> {to} not allowed (expected {nxt})")
        self._write(to, payload)
        if to == "SNAPSHOT_SAVED":
            self._write("IDLE")

    def halt(self, rule: str, detail: str = "") -> None:
        self._write(HALTED, {"rule": rule, "detail": detail})

    def manual_reset(self, operator: str) -> None:
        if self.state != HALTED:
            raise InvalidTransition("not halted")
        self._write("IDLE", {"manual_reset_by": operator})


def advance_to(sm: StateMachine, target: str, payload: dict | None = None) -> None:
    """Idempotent advance used by the paper cycle: if a previous run crashed after reaching
    `target` (or later in this cycle), do nothing; otherwise step forward until `target`."""
    cur = sm.state
    if cur == HALTED:
        raise InvalidTransition("HALTED: manual reset required")
    ti = ORDER.index(target)
    # Bounded walk: reaching SNAPSHOT_SAVED wraps the machine back to IDLE, so "state < target"
    # alone is not a termination condition.
    for _ in range(len(ORDER)):
        if ORDER.index(sm.state) >= ti:
            return
        nxt = ORDER[ORDER.index(sm.state) + 1]
        sm.advance(nxt, payload if nxt == target else {"resumed": True})
        if nxt == target:
            return
    raise InvalidTransition(f"could not reach {target}")
