"""Section 3.2: volatility estimation.

All estimators are causal: the value at bar t uses only bars <= t.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ANNUALIZATION = {
    ("crypto", "1d"): 365,
    ("crypto", "4h"): 365 * 6,
    ("equity", "1d"): 252,
}


def annualization_factor(market: str, timeframe: str) -> int:
    try:
        return ANNUALIZATION[(market, timeframe)]
    except KeyError as exc:
        raise ValueError(f"unknown market/timeframe {market}/{timeframe}") from exc


def lambda_from_halflife(halflife: float) -> float:
    """lambda = 2^(-1/h_half)."""
    if halflife <= 0:
        raise ValueError("halflife must be > 0")
    return 2.0 ** (-1.0 / halflife)


def ewma_recursion(
    x: np.ndarray,
    lam: float,
    init_window: int,
    skip: np.ndarray | None = None,
) -> np.ndarray:
    """v_t = lam * v_{t-1} + (1 - lam) * x_t.

    Initialized at the init_window-th valid observation with the sample mean of
    the first init_window valid x values (for x = r^2 this is the zero-mean sample variance).
    Bars where x is NaN or skip[t] is True do not update the state (value carried forward).
    Output is NaN until initialization.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.full(n, np.nan)
    skip = np.zeros(n, dtype=bool) if skip is None else np.asarray(skip, dtype=bool)
    buf: list[float] = []
    state = math.nan
    for t in range(n):
        valid = np.isfinite(x[t]) and not skip[t]
        if math.isnan(state):
            if valid:
                buf.append(x[t])
                if len(buf) == init_window:
                    state = float(np.mean(buf))
                    out[t] = state
            continue
        if valid:
            state = lam * state + (1.0 - lam) * x[t]
        out[t] = state
    return out


def ewma_variance(
    returns: pd.Series, halflife: float, init_window: int = 30, skip: pd.Series | None = None
) -> pd.Series:
    """EWMA variance of per-bar log returns (zero-mean, RiskMetrics style)."""
    lam = lambda_from_halflife(halflife)
    sk = None if skip is None else skip.reindex(returns.index).fillna(False).to_numpy()
    vals = ewma_recursion(returns.to_numpy() ** 2, lam, init_window, sk)
    return pd.Series(vals, index=returns.index, name=returns.name)


def garman_klass_bar_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """sigma^2_GK = 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2 (per bar, no drift, no opening jump)."""
    hl = np.log(high / low)
    co = np.log(close / open_)
    return 0.5 * hl**2 - (2.0 * math.log(2.0) - 1.0) * co**2


def ewma_gk_variance(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    halflife: float,
    init_window: int = 30,
    skip: pd.Series | None = None,
) -> pd.Series:
    gk = garman_klass_bar_variance(open_, high, low, close).clip(lower=0.0)
    lam = lambda_from_halflife(halflife)
    sk = None if skip is None else skip.reindex(gk.index).fillna(False).to_numpy()
    vals = ewma_recursion(gk.to_numpy(), lam, init_window, sk)
    return pd.Series(vals, index=gk.index, name=close.name)


def sizing_volatility(
    ewma_var: pd.Series,
    range_var: pd.Series | None,
    floor_quantile: float = 0.05,
    floor_min_periods: int = 60,
) -> pd.Series:
    """Per-bar sizing vol = max(EWMA vol, range-based vol (Rogers-Satchell)), floored at an expanding (point-in-time)
    quantile of the asset's own past sizing vol. Conservative by construction."""
    vol = np.sqrt(ewma_var)
    if range_var is not None:
        vol = np.maximum(vol, np.sqrt(range_var.reindex(vol.index)))
    vol = pd.Series(vol, index=ewma_var.index)
    floor = vol.expanding(min_periods=floor_min_periods).quantile(floor_quantile)
    floored = vol.where(floor.isna() | (vol >= floor), floor)
    return floored


def rogers_satchell_bar_variance(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """sigma^2_RS = ln(H/C) ln(H/O) + ln(L/C) ln(L/O). Drift-independent (Rogers & Satchell 1991)."""
    return (np.log(high / close) * np.log(high / open_)
            + np.log(low / close) * np.log(low / open_))


def ewma_rs_variance(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    halflife: float,
    init_window: int = 30,
    skip: pd.Series | None = None,
) -> pd.Series:
    rs = rogers_satchell_bar_variance(open_, high, low, close).clip(lower=0.0)
    lam = lambda_from_halflife(halflife)
    sk = None if skip is None else skip.reindex(rs.index).fillna(False).to_numpy()
    vals = ewma_recursion(rs.to_numpy(), lam, init_window, sk)
    return pd.Series(vals, index=rs.index, name=close.name)


def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14,
               skip: pd.Series | None = None) -> pd.Series:
    """TR_t = max(H-L, |H-C_{t-1}|, |L-C_{t-1}|); ATR seeded with the mean of the first n TRs,
    then ATR_t = ATR_{t-1} + (TR_t - ATR_{t-1}) / n. NaN TRs carry the state forward."""
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1, skipna=False)
    tr = tr.where(pc.notna())
    if skip is not None:  # forward-filled bars carry no range information
        tr = tr.where(~skip.reindex(tr.index).fillna(False).astype(bool))
    out = np.full(len(tr), np.nan)
    vals = tr.to_numpy()
    buf: list[float] = []
    state = math.nan
    for t, x in enumerate(vals):
        if math.isnan(state):
            if np.isfinite(x):
                buf.append(x)
                if len(buf) == n:
                    state = float(np.mean(buf))
                    out[t] = state
            continue
        if np.isfinite(x):
            state = state + (x - state) / n
        out[t] = state
    return pd.Series(out, index=tr.index, name=close.name)
