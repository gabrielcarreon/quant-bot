"""Futures page of the local dashboard: settings, research backtests, paper account."""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

from . import research
from .paper import view
from .settings import (DIRECTIONS, LEVELS, REBALANCE_HOURS, SPEEDS, TIMEFRAME_HOURS, Settings,
                       load_settings, risk_settings, save_settings)

HTML = Path(__file__).with_name("futures.html")
_busy = threading.Lock()


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def state() -> dict:
    f = research.OUT / "result.json"
    levels = {}
    for a in LEVELS:
        r = risk_settings(Settings(aggressiveness=a))
        levels[a] = {"max_leverage": r.max_leverage, "w_max": r.w_max, "dd_max": r.dd_max}
    return clean({
        "settings": load_settings().as_dict(), "levels": levels, "paper": view(),
        "options": {"timeframe": TIMEFRAME_HOURS, "trend_speed": SPEEDS,
                    "rebalance_hours": REBALANCE_HOURS, "direction": DIRECTIONS},
        "trial_set": json.loads(f.read_text(encoding="utf-8")) if f.exists() else None,
        "research_end": str(research.RESEARCH_END.date())})


def run_backtest(d: dict) -> dict:
    s = Settings.from_dict(d)
    if not _busy.acquire(blocking=False):
        raise RuntimeError("Another backtest is still running. Try again when it finishes.")
    try:
        res, st, n = research.run_one(s, "futures page backtest")
        e = res.equity[res.equity.index.hour == 0]
        btc = research.research_data(s.timeframe, s.trend_speed).panel.close["BTC"].reindex(e.index).ffill()
    finally:
        _busy.release()
    return clean({"settings": s.as_dict(), "stats": st, "trials": n,
                  "dates": [str(x.date()) for x in e.index],
                  "bot": [float(v) for v in e / e.iloc[0] * 100],
                  "btc": [float(v) for v in btc / btc.iloc[0] * 100]})


def save(d: dict) -> dict:
    s = Settings.from_dict(d)
    save_settings(s)
    return {"settings": s.as_dict()}
