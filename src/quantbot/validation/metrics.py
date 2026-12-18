"""Section 4.1: performance metrics on per-bar simple returns (net of costs)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def sharpe_per_bar(r: np.ndarray, rf: float = 0.0) -> float:
    r = np.asarray(r, dtype=float) - rf
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def annualized_sharpe(r, A: int, rf: float = 0.0) -> float:
    return sharpe_per_bar(r, rf) * math.sqrt(A)


def lo_adjusted_sharpe(r, A: int, max_lag: int = 1) -> float:
    """Lo (2002) annualization under autocorrelation:
    SR_A = SR_1 * A / sqrt(A + 2 * sum_{k=1}^{A-1} (A-k) rho_k), truncated at max_lag."""
    r = np.asarray(r, dtype=float)
    sr = sharpe_per_bar(r)
    rho = [pd.Series(r).autocorr(lag=k) for k in range(1, max_lag + 1)]
    denom = A + 2.0 * sum((A - k) * rk for k, rk in enumerate(rho, start=1) if np.isfinite(rk))
    return float(sr * A / math.sqrt(denom)) if denom > 0 else float("nan")


def sortino(r, A: int, rf: float = 0.0) -> float:
    r = np.asarray(r, dtype=float) - rf
    down = math.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(r.mean() / down * math.sqrt(A)) if down > 0 else float("nan")


def equity_curve(r) -> np.ndarray:
    return np.cumprod(1.0 + np.asarray(r, dtype=float))


def drawdown_series(equity) -> np.ndarray:
    e = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(e)
    return 1.0 - e / peak


def max_drawdown(r) -> float:
    return float(drawdown_series(equity_curve(r)).max()) if len(r) else 0.0


def cagr(r, A: int) -> float:
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return 0.0
    growth = float(np.prod(1.0 + r))
    return growth ** (A / r.size) - 1.0 if growth > 0 else -1.0


def profit_factor_per_bar(r) -> float:
    """Per-BAR profit factor (sum of positive bar returns / |sum of negative bar returns|).
    Not a per-trade statistic."""
    r = np.asarray(r, dtype=float)
    neg = abs(r[r < 0].sum())
    return float(r[r > 0].sum() / neg) if neg > 0 else float("inf")


def summarize(r: pd.Series, A: int, turnover: pd.Series | None = None,
              exposure: pd.Series | None = None) -> dict:
    x = np.asarray(r.dropna(), dtype=float)
    out = {
        "n_bars": int(x.size),
        "cagr": cagr(x, A),
        "ann_vol": float(x.std(ddof=1) * math.sqrt(A)) if x.size > 1 else float("nan"),
        "sharpe": annualized_sharpe(x, A) if x.size > 1 else float("nan"),
        "sharpe_per_bar": sharpe_per_bar(x) if x.size > 1 else float("nan"),
        "sortino": sortino(x, A) if x.size > 1 else float("nan"),
        "max_drawdown": max_drawdown(x),
        "skew": float(sps.skew(x, bias=False)) if x.size > 3 else float("nan"),
        "kurtosis_raw": float(sps.kurtosis(x, fisher=False, bias=False)) if x.size > 3 else float("nan"),
        "profit_factor_per_bar": profit_factor_per_bar(x),
    }
    mdd = out["max_drawdown"]
    out["calmar"] = out["cagr"] / mdd if mdd > 0 else float("nan")
    rho1 = pd.Series(x).autocorr(lag=1) if x.size > 2 else float("nan")
    out["autocorr_lag1"] = float(rho1)
    if np.isfinite(rho1) and abs(rho1) > 0.1:
        out["sharpe_lo_adjusted"] = lo_adjusted_sharpe(x, A)
    if turnover is not None and len(turnover):
        out["turnover_annual"] = float(turnover.sum() * A / max(len(turnover), 1))
    if exposure is not None and len(exposure):
        out["avg_exposure"] = float(exposure.mean())
        out["time_in_market"] = float((exposure > 1e-9).mean())
    return out
