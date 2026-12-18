"""Stationary block bootstrap (Politis & Romano, 1994) for Sharpe / MDD confidence intervals."""
from __future__ import annotations

import numpy as np

from .metrics import max_drawdown, sharpe_per_bar


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    for i in range(1, n):
        idx[i] = rng.integers(n) if rng.random() < p else (idx[i - 1] + 1) % n
    return idx


def bootstrap_ci(r, stat: str = "sharpe", mean_block: float = 20.0, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 12345) -> tuple[float, float]:
    r = np.asarray(r, dtype=float)
    rng = np.random.default_rng(seed)
    fn = {"sharpe": sharpe_per_bar, "mdd": max_drawdown}[stat]
    vals = np.array([fn(r[stationary_bootstrap_indices(r.size, mean_block, rng)])
                     for _ in range(n_boot)])
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
