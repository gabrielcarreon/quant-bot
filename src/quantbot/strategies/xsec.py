"""Cross-sectional overlay: robust z-score among eligible assets, clipped to [-3, 3] / 3."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..math_core.stats import robust_z


def xsec_overlay(q: pd.DataFrame, eligible: pd.DataFrame, min_assets: int = 4) -> pd.DataFrame:
    out = np.full(q.shape, np.nan)
    qv = q.to_numpy(dtype=float)
    ev = eligible.reindex_like(q).fillna(False).to_numpy(dtype=bool)
    for t in range(qv.shape[0]):
        mask = ev[t] & np.isfinite(qv[t])
        if mask.sum() < min_assets:
            out[t, mask] = 0.0
            continue
        z = robust_z(qv[t, mask])
        out[t, mask] = np.clip(z, -3, 3) / 3
    return pd.DataFrame(out, index=q.index, columns=q.columns)
