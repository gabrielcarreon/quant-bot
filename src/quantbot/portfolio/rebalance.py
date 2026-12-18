"""Section 3.6: no-trade band, trade to the NEAREST band edge (v2 fix)."""
from __future__ import annotations

import numpy as np


def band_width(c_side: float, delta_min: float = 0.02, k_delta: float = 10.0) -> float:
    return max(delta_min, k_delta * c_side)


def band_rebalance(
    w_tgt: np.ndarray,
    w_cur: np.ndarray,
    delta: float,
    risk_reduction: bool = False,
) -> np.ndarray:
    """Per asset:
      target 0 and held          -> 0 (exits never blocked)
      risk_reduction and tgt<cur -> tgt (risk reductions go all the way, bypass band)
      cur < tgt - delta          -> tgt - delta (buy up to the lower edge)
      cur > tgt + delta          -> tgt + delta (sell down to the upper edge)
      otherwise                  -> cur (no trade)
    """
    w_tgt = np.asarray(w_tgt, dtype=float)
    w_cur = np.asarray(w_cur, dtype=float)
    new = w_cur.copy()
    for i in range(w_tgt.size):
        t, c = w_tgt[i], w_cur[i]
        if t <= 0.0:
            new[i] = 0.0
        elif risk_reduction and t < c:
            new[i] = t
        elif c < t - delta:
            new[i] = t - delta
        elif c > t + delta:
            new[i] = t + delta
    return np.clip(new, 0.0, None)
