"""Section 3.3: Engine 1 time-series momentum signal (vectorized, causal).

Every output row t depends only on panel rows <= t (verified by the lookahead-invariance tests).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..math_core.returns import horizon_log_return, log_returns
from ..math_core.volatility import ewma_rs_variance, ewma_variance, sizing_volatility, wilder_atr
from .panel import Panel
from .xsec import xsec_overlay


@dataclass
class Features:
    sigma_bar: pd.DataFrame      # per-bar sizing volatility
    sigma_ann: pd.DataFrame
    m: dict[int, pd.DataFrame]   # vol-normalized horizon momentum
    s_ts: pd.DataFrame           # composite time-series score in (-1, 1)
    z_xsec: pd.DataFrame         # clipped/scaled cross-sectional overlay in [-1, 1]
    score: pd.DataFrame          # S = (1-alpha) S_TS + alpha z  (before hysteresis), NaN if ineligible
    atr: pd.DataFrame
    log_ret: pd.DataFrame


def compute_volatility(panel: Panel, cfg: dict) -> pd.DataFrame:
    v = cfg["volatility"]
    out = {}
    r = log_returns(panel.close)
    for s in panel.symbols:
        skip = panel.is_filled[s]
        ev = ewma_variance(r[s], v["halflife"], v["init_window"], skip=skip)
        rv = None
        if v.get("use_range_estimator", True):
            rv = ewma_rs_variance(panel.open[s], panel.high[s], panel.low[s], panel.close[s],
                                  v["halflife"], v["init_window"], skip=skip)
        out[s] = sizing_volatility(ev, rv, v["floor_quantile"], v["floor_min_periods"])
    return pd.DataFrame(out, index=panel.index)


def compute_features(panel: Panel, cfg: dict, A: int) -> Features:
    sig = cfg["signal"]
    horizons: list[int] = list(sig["horizons"])
    sigma_bar = compute_volatility(panel, cfg)
    m: dict[int, pd.DataFrame] = {}
    for h in horizons:
        m[h] = horizon_log_return(panel.close, h) / (sigma_bar * math.sqrt(h))
    u = [np.tanh(m[h]) for h in horizons]
    s_ts = sum(u) / len(u)  # equal weights; NaN until every horizon is available
    alpha = float(sig.get("alpha_xsec", 0.0))
    short = [h for h in horizons if h <= sig.get("xsec_max_h", 28)] or horizons[:1]
    q = sum(m[h] for h in short) / len(short)
    z = xsec_overlay(q, panel.eligible)
    score = (1 - alpha) * s_ts + alpha * z if alpha > 0 else s_ts.copy()
    score = score.where(panel.eligible)
    atr = pd.DataFrame({s: wilder_atr(panel.high[s], panel.low[s], panel.close[s],
                                      cfg["risk"]["atr_n"], skip=panel.is_filled[s])
                        for s in panel.symbols})
    return Features(sigma_bar=sigma_bar, sigma_ann=sigma_bar * math.sqrt(A), m=m, s_ts=s_ts,
                    z_xsec=z, score=score, atr=atr, log_ret=log_returns(panel.close))


def historical_mean_scores(panel: Panel) -> pd.DataFrame:
    """Null benchmark (Huang et al. 2020): 1 if the expanding mean log return > 0 else 0."""
    r = log_returns(panel.close)
    mean = r.expanding(min_periods=60).mean()
    return (mean > 0).astype(float).where(panel.eligible & mean.notna())


def always_long_scores(panel: Panel) -> pd.DataFrame:
    """Vol-targeted buy-and-hold benchmark: s = 1 for every eligible asset."""
    return pd.DataFrame(1.0, index=panel.index, columns=panel.symbols).where(panel.eligible)
