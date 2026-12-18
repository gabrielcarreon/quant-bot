"""Robust statistics (median / MAD)."""
from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826


def mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.median(np.abs(x - np.median(x))))


def robust_z(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """(x - median) / (1.4826 * MAD). Returns zeros when MAD < eps (degenerate cross-section)."""
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    out = np.full_like(x, np.nan)
    if not finite.any():
        return out
    med = np.median(x[finite])
    scale = MAD_TO_SIGMA * mad(x[finite])
    if not np.isfinite(scale) or scale < eps:
        out[finite] = 0.0
        return out
    out[finite] = (x[finite] - med) / scale
    return out


def rolling_robust_z(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    """Trailing robust z-score of each value vs. the window ending at t (inclusive, no future data)."""
    mp = min_periods or window
    med = series.rolling(window, min_periods=mp).median()
    abs_dev = (series - med).abs()
    # MAD of window: median of |x - median_window|. Computed exactly per window.
    mad_vals = series.rolling(window, min_periods=mp).apply(
        lambda w: np.median(np.abs(w - np.median(w))), raw=True
    )
    scale = MAD_TO_SIGMA * mad_vals
    z = abs_dev / scale.where(scale > 1e-12)
    return z
