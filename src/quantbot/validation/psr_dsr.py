"""Sections 4.2-4.3: Probabilistic Sharpe Ratio, Deflated Sharpe Ratio, MinTRL.

All Sharpe inputs are PER-BAR (non-annualized). Kurtosis is RAW (non-excess; normal = 3).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def _sr_denominator(sr: float, skew: float, kurt_raw: float) -> float:
    d = 1.0 - skew * sr + (kurt_raw - 1.0) / 4.0 * sr * sr
    if d <= 0:
        raise ValueError("non-positive variance term in PSR; check skew/kurtosis inputs")
    return math.sqrt(d)


def psr(sr: float, sr_star: float, T: int, skew: float = 0.0, kurt_raw: float = 3.0) -> float:
    """PSR(SR*) = Z[ (SR - SR*) sqrt(T-1) / sqrt(1 - g3 SR + (g4-1)/4 SR^2) ]."""
    return float(sps.norm.cdf((sr - sr_star) * math.sqrt(T - 1) / _sr_denominator(sr, skew, kurt_raw)))


def psr_from_returns(r, sr_star: float = 0.0) -> float:
    r = np.asarray(r, dtype=float)
    sr = r.mean() / r.std(ddof=1)
    return psr(sr, sr_star, r.size, float(sps.skew(r)), float(sps.kurtosis(r, fisher=False)))


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """SR_0 = sqrt(V) [ (1-g) Z^-1(1 - 1/N) + g Z^-1(1 - 1/(N e)) ]  (N >= 2)."""
    if n_trials < 2:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(var_sr) * ((1 - g) * sps.norm.ppf(1 - 1 / n_trials)
                                + g * sps.norm.ppf(1 - 1 / (n_trials * math.e)))


def dsr(sr: float, T: int, var_sr_trials: float, n_trials: int,
        skew: float = 0.0, kurt_raw: float = 3.0) -> float:
    """DSR = PSR(SR_0). For N = 1 this reduces to PSR against 0."""
    return psr(sr, expected_max_sharpe(var_sr_trials, n_trials), T, skew, kurt_raw)


def min_track_record_length(sr: float, sr_star: float, skew: float = 0.0,
                            kurt_raw: float = 3.0, alpha: float = 0.05) -> float:
    """MinTRL = 1 + (1 - g3 SR + (g4-1)/4 SR^2) (Z_{1-alpha} / (SR - SR*))^2 (in bars)."""
    if sr <= sr_star:
        return float("inf")
    z = sps.norm.ppf(1 - alpha)
    return 1.0 + _sr_denominator(sr, skew, kurt_raw) ** 2 * (z / (sr - sr_star)) ** 2


def haircut_sharpe(sr_per_bar: float, T: int, n_trials: int, A: int) -> dict:
    """Harvey & Liu (2015) Bonferroni-style haircut.
    t = SR sqrt(T); p_S two-sided; p_M = 1 - (1 - p_S)^N; haircut t = Z^-1(1 - p_M/2);
    haircut SR = t_h / sqrt(T) (annualized with sqrt(A))."""
    t = sr_per_bar * math.sqrt(T)
    p_s = 2.0 * (1.0 - sps.norm.cdf(abs(t)))
    p_m = 1.0 - (1.0 - p_s) ** max(n_trials, 1)
    p_m = min(max(p_m, 1e-300), 1.0)
    t_h = sps.norm.ppf(1.0 - p_m / 2.0) if p_m < 1.0 else 0.0
    sr_h = math.copysign(max(t_h, 0.0), sr_per_bar) / math.sqrt(T)
    return {"t": t, "p_single": p_s, "p_multiple": p_m, "haircut_sr_ann": sr_h * math.sqrt(A),
            "sr_ann": sr_per_bar * math.sqrt(A),
            "haircut_frac": 1.0 - (sr_h / sr_per_bar) if sr_per_bar else float("nan")}
