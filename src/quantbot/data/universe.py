"""Point-in-time universe eligibility (Section 3.1 rules 5-6)."""
from __future__ import annotations

import pandas as pd


def eligibility(
    panel: dict[str, pd.DataFrame],
    v_min: float,
    l_min: int,
    vol_window: int = 30,
) -> pd.DataFrame:
    """eligible[t, i] = tradable & valid & history >= l_min
                        & median quote volume over trailing vol_window bars >= v_min.
    Every term uses only data <= t. Assets not yet listed at t are ineligible."""
    cols = {}
    for sym, df in panel.items():
        real = df["is_valid"] & df["close"].notna()
        history = real.cumsum()
        med_qv = df["quote_volume"].rolling(vol_window, min_periods=vol_window).median()
        cols[sym] = (df["tradable"] & real & (history >= l_min) & (med_qv >= v_min)).fillna(False)
    out = pd.DataFrame(cols).sort_index()
    return out.fillna(False).astype(bool)
