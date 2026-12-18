"""Run Engine 1 and its benchmarks through identical machinery (plan 4.1 v2)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..math_core.returns import simple_returns
from ..math_core.volatility import annualization_factor
from ..strategies.panel import Panel
from ..strategies.regime import regime_multiplier
from ..strategies.tsmom import Features, always_long_scores, compute_features, historical_mean_scores
from ..validation.metrics import summarize
from .costs import CostModel
from .engine import Backtester, BacktestResult


@dataclass
class EngineRun:
    features: Features
    regime: pd.Series
    strategy: BacktestResult
    benchmarks: dict[str, pd.Series]  # per-bar simple returns


def first_signal_index(features: Features) -> int:
    ok = features.score.notna().any(axis=1).to_numpy()
    return int(np.argmax(ok)) if ok.any() else len(ok)


def run_engine1(panel: Panel, cfg: dict, costs: CostModel | None = None,
                start: int | None = None, end: int | None = None,
                benchmarks: bool = True) -> EngineRun:
    A = annualization_factor(cfg["market"], cfg["timeframe"])
    feats = compute_features(panel, cfg, A)
    reg = regime_multiplier(panel, cfg)
    s0 = first_signal_index(feats) if start is None else start
    bt = Backtester(cfg, A, costs)
    common = dict(sigma_ann=feats.sigma_ann, regime=reg, atr=feats.atr, log_ret=feats.log_ret,
                  start=s0, end=end)
    strat = bt.run(panel, feats.score, **common)
    bm: dict[str, pd.Series] = {}
    if benchmarks:
        # Benchmarks (c) and (d) hold the WHOLE eligible universe (no top-K: all scores tie
        # at 1.0, so top-K would pick by symbol name) and use the same risk rules incl. R1.
        allN = len(panel.symbols)
        bm["voltarget_bh"] = bt.run(panel, always_long_scores(panel), use_hysteresis=False,
                                    max_positions=allN, **common).returns
        bm["hist_mean_null"] = bt.run(panel, historical_mean_scores(panel), max_positions=allN,
                                      **common).returns
        idx = strat.returns.index
        R = simple_returns(panel.close)
        el = panel.eligible.shift(1, fill_value=False)  # held over bar t if eligible at t-1
        bm["equal_weight_bh"] = R.where(el).mean(axis=1).fillna(0.0).reindex(idx)
        btc = next((s for s in panel.symbols if s.startswith("BTC")), None)
        if btc:
            bm["btc_bh"] = R[btc].fillna(0.0).reindex(idx)
        bm["cash"] = pd.Series(0.0, index=idx)
    return EngineRun(features=feats, regime=reg, strategy=strat, benchmarks=bm)


def exposure_timing_decomposition(strategy: BacktestResult, universe_returns: pd.Series) -> dict:
    """Goyal & Jegadeesh-style split: static part = average gross exposure x equal-weight
    universe return; timing part = strategy return - static part."""
    x_bar = float(strategy.exposure.mean())
    static = x_bar * universe_returns
    r = strategy.returns.reindex(static.index).fillna(0.0)
    return {"avg_exposure": x_bar,
            "strategy_mean_ret": float(r.mean()),
            "static_exposure_mean_ret": float(static.mean()),
            "timing_mean_ret": float((r - static).mean())}


def report(run: EngineRun, A: int) -> pd.DataFrame:
    rows = {"engine1": summarize(run.strategy.returns, A, run.strategy.turnover.iloc[1:],
                                 run.strategy.exposure)}
    for k, r in run.benchmarks.items():
        rows[k] = summarize(r.dropna(), A)
    return pd.DataFrame(rows).T


def yearly_breakdown(returns: pd.Series) -> pd.Series:
    return (1 + returns).groupby(returns.index.year).prod() - 1
