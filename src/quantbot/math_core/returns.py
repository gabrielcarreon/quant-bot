"""Section 3.1: returns."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(close: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """r_t = ln(P_t / P_{t-1}). First row is NaN."""
    return np.log(close / close.shift(1))


def simple_returns(close: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """R_t = P_t / P_{t-1} - 1."""
    return close / close.shift(1) - 1.0


def horizon_log_return(close: pd.DataFrame | pd.Series, h: int):
    """ln(P_t / P_{t-h}); uses only data <= t."""
    return np.log(close / close.shift(h))
