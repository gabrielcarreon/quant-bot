"""Section 3.7 risk rules R1-R8 as pure functions.

Priority: R4 > R6 > R5 > R2 > R1 > R3 > strategy targets > band.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RiskParams:
    k_stop: float = 3.0
    loss_day_mult: float = 3.0
    loss_day_floor: float = 0.03
    dd1: float = 0.10
    dd2: float = 0.25
    g_min: float = 0.25
    dd_max: float = 0.30
    max_order_frac: float = 0.50
    max_limit_deviation: float = 0.10
    n_err: int = 3
    stale_bars: int = 2

    @classmethod
    def from_cfg(cls, cfg: dict) -> "RiskParams":
        r = cfg["risk"]
        return cls(**{k: float(r[k]) for k in
                      ["k_stop", "loss_day_mult", "loss_day_floor", "dd1", "dd2", "g_min",
                       "dd_max", "max_order_frac"] if k in r})


def drawdown(equity: float, peak: float) -> float:
    return 1.0 - equity / peak if peak > 0 else 0.0


def r1_trailing_stop(close: float, peak_close_since_entry: float, atr: float, k_stop: float) -> bool:
    """Exit if C_t <= max_{entry..t} C - k_stop * ATR_t (Wilder ATR)."""
    if not (math.isfinite(close) and math.isfinite(peak_close_since_entry) and math.isfinite(atr)):
        return False
    return close <= peak_close_since_entry - k_stop * atr


def r2_daily_loss_limit(sigma_target: float, A: int, p: RiskParams) -> float:
    return max(p.loss_day_floor, p.loss_day_mult * sigma_target / math.sqrt(A))


def r2_triggered(equity: float, prev_equity: float, limit: float) -> bool:
    return prev_equity > 0 and (1.0 - equity / prev_equity) > limit


def r3_multiplier(dd: float, p: RiskParams) -> float:
    """g(DD) = clip(1 - (DD - DD1)/(DD2 - DD1), g_min, 1)."""
    g = 1.0 - (dd - p.dd1) / (p.dd2 - p.dd1)
    return min(1.0, max(p.g_min, g))


def r4_kill(dd: float, p: RiskParams) -> bool:
    return dd >= p.dd_max


def r5_stale(now_ts, last_bar_close_ts, bar_seconds: float, p: RiskParams) -> bool:
    return (now_ts - last_bar_close_ts).total_seconds() > p.stale_bars * bar_seconds


def r6_errors(consecutive_errors: int, reconcile_mismatch: float, tol: float, p: RiskParams) -> bool:
    return consecutive_errors >= p.n_err or abs(reconcile_mismatch) > tol


def r7_exposure_ok(weights, eps: float = 1e-9) -> bool:
    return sum(weights) <= 1.0 + eps and min(weights, default=0.0) >= -eps


def r8_order_ok(notional: float, equity: float, p: RiskParams,
                limit_price: float | None = None, last_close: float | None = None) -> bool:
    if abs(notional) > p.max_order_frac * equity + 1e-9:
        return False
    if limit_price is not None and last_close:
        return abs(limit_price / last_close - 1.0) <= p.max_limit_deviation
    return True
