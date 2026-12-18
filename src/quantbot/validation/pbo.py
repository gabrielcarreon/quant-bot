"""Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado & Zhu, 2017).

M: T x N matrix of per-bar returns for N strategy variants over the same bars.
1. Split rows into S equal contiguous blocks (S even).
2. For every combination C of S/2 blocks: IS = rows in C, OOS = the rest.
3. n* = argmax IS Sharpe; omega = rank of n* among OOS Sharpes / (N + 1); lambda = logit(omega).
4. PBO = fraction of combinations with lambda <= 0 (best IS variant is at or below OOS median).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats as sps


def _sharpe_cols(M: np.ndarray) -> np.ndarray:
    sd = M.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, M.mean(axis=0) / sd, 0.0)


def pbo_cscv(M: np.ndarray, S: int = 16) -> dict:
    M = np.asarray(M, dtype=float)
    T, N = M.shape
    if S % 2 or S < 2:
        raise ValueError("S must be even and >= 2")
    if N < 2:
        raise ValueError("need at least 2 variants")
    usable = (T // S) * S
    blocks = np.array_split(np.arange(usable), S)
    logits = []
    is_best_oos_sr = []
    for combo in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in combo])
        sr_is = _sharpe_cols(M[is_idx])
        sr_oos = _sharpe_cols(M[oos_idx])
        n_star = int(np.argmax(sr_is))
        rank = sps.rankdata(sr_oos)[n_star]  # 1..N
        omega = rank / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
        is_best_oos_sr.append(sr_oos[n_star])
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_combinations": int(logits.size),
            "logits": logits, "oos_sharpe_of_is_best": np.array(is_best_oos_sr)}
