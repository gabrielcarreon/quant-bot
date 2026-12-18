"""Section 4.6 graduation gates (v2 thresholds) and the one-shot holdout guard.

A gate report is a JSON document; its sha256 over the canonical JSON is the "signature"
recorded in runs and required by execution.live_guard.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Criterion:
    name: str
    value: float | str | None
    threshold: str
    passed: bool


@dataclass
class GateReport:
    gate: str
    criteria: list[Criterion] = field(default_factory=list)
    context: dict = field(default_factory=dict)

    def add(self, name, value, threshold, passed):
        self.criteria.append(Criterion(name, value, threshold, bool(passed)))

    @property
    def passed(self) -> bool:
        return bool(self.criteria) and all(c.passed for c in self.criteria)

    def to_dict(self) -> dict:
        return {"gate": self.gate, "passed": self.passed,
                "criteria": [c.__dict__ for c in self.criteria], "context": self.context}

    def signed(self) -> dict:
        body = self.to_dict()
        canon = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
        body["sha256"] = hashlib.sha256(canon.encode()).hexdigest()
        return body


def verify_signature(doc: dict) -> bool:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    canon = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest() == doc.get("sha256")


def evaluate_g1(m: dict) -> GateReport:
    """m keys: sharpe, sharpe_vt, mdd, mdd_vt, sharpe_null, sharpe_2x,
    max_year_pnl_share, max_asset_pnl_share, tradeoff_signed (bool)."""
    g = GateReport("G1")
    g.add("net Sharpe > 0", m["sharpe"], "> 0", m["sharpe"] > 0)
    beats_sr = m["sharpe"] > m["sharpe_vt"]
    beats_mdd = (m["mdd"] < m["mdd_vt"]) and (m["sharpe"] >= m["sharpe_vt"] - 0.1) \
        and bool(m.get("tradeoff_signed", False))
    g.add("beats vol-targeted buy-and-hold", f"SR {m['sharpe']:.3f} vs {m['sharpe_vt']:.3f}; "
          f"MDD {m['mdd']:.3f} vs {m['mdd_vt']:.3f}",
          "Sharpe higher, or MDD lower with Sharpe >= VT-0.1 and signed trade-off", beats_sr or beats_mdd)
    g.add("beats historical-mean null on Sharpe", m["sharpe_null"], f"< {m['sharpe']:.3f}",
          m["sharpe"] > m["sharpe_null"])
    g.add("net Sharpe > 0 at 2x costs", m["sharpe_2x"], "> 0", m["sharpe_2x"] > 0)
    g.add("max single-year PnL share", m["max_year_pnl_share"], "<= 0.5", m["max_year_pnl_share"] <= 0.5)
    g.add("max single-asset PnL share", m["max_asset_pnl_share"], "<= 0.5", m["max_asset_pnl_share"] <= 0.5)
    return g


def evaluate_g2(m: dict) -> GateReport:
    """m keys: oos_sharpe, wfe, dsr, pbo (or None), n_variants, mintrl, oos_len, oos_mdd,
    ret_2x, n_trials, trial_budget."""
    g = GateReport("G2")
    g.add("OOS net Sharpe", m["oos_sharpe"], ">= 0.5", m["oos_sharpe"] >= 0.5)
    g.add("walk-forward efficiency", m["wfe"], ">= 0.5", m["wfe"] >= 0.5)
    g.add("DSR (raw N)", m["dsr"], ">= 0.95", m["dsr"] >= 0.95)
    if m.get("n_variants", 0) >= 10:
        g.add("PBO (CSCV)", m["pbo"], "<= 0.05", m["pbo"] is not None and m["pbo"] <= 0.05)
    g.add("MinTRL <= OOS length", f"{m['mintrl']:.0f} vs {m['oos_len']}", "MinTRL <= T_oos",
          m["mintrl"] <= m["oos_len"])
    g.add("OOS max drawdown", m["oos_mdd"], "<= 0.30", m["oos_mdd"] <= 0.30)
    g.add("net return at 2x costs", m["ret_2x"], "> 0", m["ret_2x"] > 0)
    g.add("trial count within budget", m["n_trials"], f"<= {m['trial_budget']}",
          m["n_trials"] <= m["trial_budget"])
    return g


def evaluate_g3(m: dict) -> GateReport:
    """m keys: holdout_sharpe, holdout_mdd, oos_mdd, holdout_psr."""
    g = GateReport("G3")
    g.add("holdout net Sharpe", m["holdout_sharpe"], ">= 0.5", m["holdout_sharpe"] >= 0.5)
    g.add("holdout MDD <= 1.5 x OOS MDD", m["holdout_mdd"], f"<= {1.5 * m['oos_mdd']:.3f}",
          m["holdout_mdd"] <= 1.5 * m["oos_mdd"])
    g.add("holdout PSR(0)", m["holdout_psr"], ">= 0.90", m["holdout_psr"] >= 0.90)
    return g


class HoldoutAccessError(RuntimeError):
    pass


class HoldoutGuard:
    """The final holdout may be read exactly once per holdout WINDOW (venue|timeframe|start date).
    Keying by window, not data hash, means a data refresh cannot reopen a used holdout (review #2).
    A new look requires a new window, i.e. a later holdout_start over genuinely unseen data."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _load(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {"accesses": []}

    def accesses(self, window_id: str) -> int:
        return sum(1 for a in self._load()["accesses"] if a["window_id"] == window_id and a["granted"])

    def request(self, window_id: str, config_hash: str, reason: str) -> None:
        log = self._load()
        granted = self.accesses(window_id) == 0
        log["accesses"].append({"time_utc": datetime.now(timezone.utc).isoformat(),
                                "window_id": window_id, "config_hash": config_hash,
                                "reason": reason, "granted": granted})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(log, indent=2))
        if not granted:
            raise HoldoutAccessError("holdout already used for this dataset; new unseen data required")
