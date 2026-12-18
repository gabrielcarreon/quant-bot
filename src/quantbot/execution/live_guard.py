"""Section 5.6: live-order guard.

THIS BUILD SHIPS WITH LIVE TRADING HARD-DISABLED. `LIVE_TRADING_COMPILED_IN` is a module
constant, not configuration; changing it is a code change that must pass Code Review, and even
then live orders also require: MODE=live, a signed and passing G4 gate report, and an approval
file created by Gabriel. Every check must pass; any failure raises.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..validation.gates import verify_signature

LIVE_TRADING_COMPILED_IN = False


class LiveTradingBlocked(PermissionError):
    pass


def assert_live_allowed(g4_report_path: str | Path | None = None,
                        approval_path: str | Path | None = None) -> None:
    if not LIVE_TRADING_COMPILED_IN:
        raise LiveTradingBlocked("live trading is not compiled into this build")
    if os.environ.get("QUANTBOT_MODE") != "live":
        raise LiveTradingBlocked("QUANTBOT_MODE is not 'live'")
    if not g4_report_path or not Path(g4_report_path).exists():
        raise LiveTradingBlocked("missing G4 gate report")
    doc = json.loads(Path(g4_report_path).read_text())
    if doc.get("gate") != "G4" or not doc.get("passed") or not verify_signature(doc):
        raise LiveTradingBlocked("G4 report missing, failing, or signature invalid")
    if not approval_path or not Path(approval_path).exists():
        raise LiveTradingBlocked("missing owner approval file")
