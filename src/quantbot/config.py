"""Config loading. YAML files are versioned; every run records the config hash.

Secrets come only from environment variables and are never stored on config objects
that get logged or hashed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    path = Path(path) if path else CONFIG_DIR / "engine1_default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def config_hash(cfg: dict) -> str:
    body = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def run_mode() -> str:
    """Run mode from env. Anything other than backtest/paper is refused here;
    live mode is additionally gated in execution.live_guard."""
    mode = os.environ.get("QUANTBOT_MODE", "backtest").strip().lower()
    if mode not in {"backtest", "paper"}:
        raise RuntimeError(f"QUANTBOT_MODE={mode!r} is not permitted in this build")
    return mode
