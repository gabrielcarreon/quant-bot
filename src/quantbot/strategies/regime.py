"""Section 3.4 Option A: volatility-ratio regime multiplier on the equal-weight eligible index.

m_t = clip(1 / rho_t, m_min, 1),  rho_t = sigma_short / sigma_long  (EWMA of index log returns).
Never above 1 (no leverage). Before both estimators are initialized, m = 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..math_core.returns import log_returns
from ..math_core.volatility import ewma_variance
from .panel import Panel


def index_returns(panel: Panel) -> pd.Series:
    r = log_returns(panel.close).where(panel.eligible)
    return r.mean(axis=1, skipna=True)  # NaN when no eligible asset


def regime_multiplier(panel: Panel, cfg: dict) -> pd.Series:
    rc = cfg["regime"]
    if not rc.get("enabled", True):
        return pd.Series(1.0, index=panel.index)
    rm = index_returns(panel)
    vs = ewma_variance(rm, rc["short_halflife"], 30)
    vl = ewma_variance(rm, rc["long_halflife"], 30)
    rho = np.sqrt(vs / vl)
    m = (1.0 / rho).clip(lower=rc["m_min"], upper=1.0)
    return m.fillna(1.0)
