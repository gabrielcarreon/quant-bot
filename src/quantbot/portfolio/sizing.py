"""Section 3.3 (hysteresis) and 3.5 (sizing, caps, Kelly cap, portfolio-vol check)."""
from __future__ import annotations

import math

import numpy as np


def apply_hysteresis(score: np.ndarray, held: np.ndarray, s_entry: float) -> np.ndarray:
    """s = max(0,S) if held; S if not held and S > s_entry; else 0. NaN scores -> 0."""
    S = np.where(np.isfinite(score), score, 0.0)
    return np.where(held, np.maximum(S, 0.0), np.where(S > s_entry, S, 0.0))


def select_top(s: np.ndarray, k: int, symbols: list[str]) -> np.ndarray:
    """Keep the k largest positive scores; ties broken by symbol name (deterministic)."""
    pos = [i for i in range(len(s)) if s[i] > 0]
    if len(pos) <= k:
        return s.copy()
    keep = sorted(pos, key=lambda i: (-s[i], symbols[i]))[:k]
    out = np.zeros_like(s)
    out[keep] = s[keep]
    return out


def target_weights(
    s: np.ndarray,
    sigma_ann: np.ndarray,
    regime_mult: float,
    sigma_target: float,
    w_max: float,
    kelly_c: float = 0.25,
    kappa: float | None = None,
    cov_ann: np.ndarray | None = None,
    port_vol_tolerance: float = 1.25,
) -> np.ndarray:
    """w_raw = sigma_target / (N_active sigma_ann) * m_regime * s; cap; gross <= 1;
    optional fractional-Kelly cap; portfolio-vol sanity scaling. Result: w >= 0, sum <= 1."""
    s = np.asarray(s, dtype=float)
    active = (s > 0) & np.isfinite(sigma_ann) & (sigma_ann > 0)
    w = np.zeros_like(s)
    n_active = max(1, int(active.sum()))
    w[active] = sigma_target / (n_active * sigma_ann[active]) * regime_mult * s[active]
    w = np.minimum(w, w_max)
    gross = w.sum()
    if gross > 1.0:
        w = w / gross
    if kappa is not None:
        kelly = np.zeros_like(w)
        kelly[active] = kelly_c * kappa * np.maximum(0.0, s[active]) / sigma_ann[active]
        w = np.minimum(w, kelly)
    if cov_ann is not None and w.sum() > 0:
        sub = np.nan_to_num(cov_ann)
        port_vol = math.sqrt(max(float(w @ sub @ w), 0.0))
        cap = port_vol_tolerance * sigma_target
        if port_vol > cap:
            w = w * cap / port_vol
    return np.clip(w, 0.0, None)
