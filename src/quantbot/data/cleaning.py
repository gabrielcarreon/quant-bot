"""Section 3.1 data-quality rules. Every rule is deterministic and causal.

Input: one symbol's bars, indexed by UTC close time, columns
open, high, low, close, volume[, quote_volume].
Output: a regular-grid frame with flags is_filled, is_valid, is_outlier, tradable,
plus a list of log events.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..math_core.stats import rolling_robust_z

PRICE_COLS = ["open", "high", "low", "close"]


@dataclass
class CleaningParams:
    freq: str = "1D"
    g_max: int = 2            # max gap (bars) that is forward-filled
    w_warm: int = 30          # consecutive real bars needed after a long gap
    outlier_k: float = 10.0
    outlier_window: int = 90


@dataclass
class CleaningReport:
    symbol: str
    n_raw: int = 0
    n_duplicates: int = 0
    n_invalid_ohlc: int = 0
    n_filled: int = 0
    n_long_gap_bars: int = 0
    n_outliers: int = 0
    events: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["events"] = list(self.events)
        return d


def ohlc_valid(df: pd.DataFrame) -> pd.Series:
    """L <= min(O,C) <= max(O,C) <= H and all prices > 0."""
    o, h, l, c = (df[k] for k in PRICE_COLS)
    ok = (l <= np.minimum(o, c)) & (np.maximum(o, c) <= h) & (o > 0) & (h > 0) & (l > 0) & (c > 0)
    return ok.fillna(False)


def clean_bars(raw: pd.DataFrame, symbol: str, p: CleaningParams | None = None
               ) -> tuple[pd.DataFrame, CleaningReport]:
    p = p or CleaningParams()
    rep = CleaningReport(symbol=symbol, n_raw=len(raw))
    df = raw.copy()
    if df.index.tz is None:
        raise ValueError("index must be tz-aware UTC close times")
    df = df.sort_index(kind="mergesort")

    # Rule 1: duplicates -> keep last, log.
    dup = df.index.duplicated(keep="last")
    rep.n_duplicates = int(dup.sum())
    if rep.n_duplicates:
        rep.events.append(f"dropped {rep.n_duplicates} duplicate timestamps (kept last)")
    df = df[~dup]

    if "quote_volume" not in df.columns:
        df["quote_volume"] = df["volume"] * df["close"]

    # Rule 3: invalid OHLC -> treated as missing (then handled by gap rules).
    valid = ohlc_valid(df)
    rep.n_invalid_ohlc = int((~valid).sum())
    if rep.n_invalid_ohlc:
        rep.events.append(f"{rep.n_invalid_ohlc} bars failed OHLC validity; treated as missing")
    df.loc[~valid, PRICE_COLS + ["volume", "quote_volume"]] = np.nan

    # Regular grid.
    grid = pd.date_range(df.index[0], df.index[-1], freq=p.freq, tz="UTC")
    df = df.reindex(grid)
    missing = df["close"].isna().to_numpy()

    # Rule 2: gaps. Identify runs of missing bars.
    n = len(df)
    is_filled = np.zeros(n, dtype=bool)
    long_gap = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not missing[i]:
            i += 1
            continue
        j = i
        while j < n and missing[j]:
            j += 1
        # Causal rule (decided in real time): the first g_max missing bars of any gap are
        # forward-filled, because at that moment the gap is still "short". Bars beyond g_max
        # (known only once the gap has lasted that long) are long-gap / untradable.
        if i == 0:
            long_gap[i:j] = True
        else:
            k = min(j, i + p.g_max)
            is_filled[i:k] = True
            long_gap[k:j] = True
        i = j

    close = df["close"].copy()
    prev_close = close.ffill()
    for col in PRICE_COLS:
        df.loc[is_filled, col] = prev_close[is_filled]
    df.loc[is_filled, ["volume", "quote_volume"]] = 0.0
    rep.n_filled = int(is_filled.sum())
    rep.n_long_gap_bars = int(long_gap.sum())
    if rep.n_long_gap_bars:
        rep.events.append(f"{rep.n_long_gap_bars} bars in gaps > g_max; asset untradable there")

    # Tradable: False inside long gaps and for the first w_warm real bars after one.
    tradable = np.ones(n, dtype=bool)
    since_gap = None  # None => no long gap seen yet
    for t in range(n):
        if long_gap[t]:
            tradable[t] = False
            since_gap = 0
            continue
        if since_gap is not None:
            if not is_filled[t]:
                since_gap += 1
            tradable[t] = since_gap >= p.w_warm
            if since_gap >= p.w_warm:
                since_gap = None

    tradable &= ~is_filled  # never trade on a synthetic (forward-filled) price
    df["is_filled"] = is_filled
    df["is_valid"] = ~long_gap
    df["tradable"] = tradable

    # Rule 4: outliers on log returns (flag only, never delete).
    r = np.log(df["close"] / df["close"].shift(1))
    z = rolling_robust_z(r, p.outlier_window, min_periods=max(20, p.outlier_window // 3))
    outlier = (z > p.outlier_k).fillna(False).to_numpy()
    df["is_outlier"] = outlier
    rep.n_outliers = int(outlier.sum())
    if rep.n_outliers:
        rep.events.append(f"{rep.n_outliers} outlier bars quarantined for review (kept)")
    df.index.name = "close_time_utc"
    return df, rep
