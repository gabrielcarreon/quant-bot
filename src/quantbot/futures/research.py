"""Futures backtests on the research period (ends 2024-07-05). Every run is logged as a trial."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..config import ROOT, config_hash
from ..research import code_hash
from ..validation.metrics import max_drawdown, sharpe_per_bar, summarize
from ..validation.pbo import pbo_cscv
from ..validation.psr_dsr import dsr
from ..validation.trials_log import TrialsLog
from . import data
from .engine import Prepared, Result, backtest, prepare
from .settings import Settings, risk_settings

RESEARCH_END = pd.Timestamp("2024-07-05", tz="UTC")
TRIALS = ROOT / "data" / "trials_log.csv"
OUT = ROOT / "runs" / "futures_f1"
PRIMARY = Settings()
GRID = [Settings(3, tf, sp, 24, d) for tf in ("1d", "4h") for sp in ("fast", "normal", "slow")
        for d in ("both", "long_only")]
_log_lock = threading.Lock()


@lru_cache(maxsize=4)
def research_data(timeframe: str, trend_speed: str) -> Prepared:
    raw, funding = data.load(timeframe, end=RESEARCH_END)
    if not raw:
        data.update(timeframe)
        raw, funding = data.load(timeframe, end=RESEARCH_END)
    return prepare(raw, funding, Settings(timeframe=timeframe, trend_speed=trend_speed,
                                          rebalance_hours=24))


def daily_returns(res: Result) -> pd.Series:
    """Daily (00:00 UTC) returns, so results with different candle sizes are comparable."""
    e = res.equity[res.equity.index.hour == 0]
    return e.pct_change().iloc[1:].fillna(0.0)


def log_trial(s: Settings, res: Result, note: str) -> int:
    """Append to the hash-chained log once per (settings, code, data window). Returns the trial count."""
    r = daily_returns(res)
    sr = sharpe_per_bar(r) if r.std() > 0 else 0.0
    chash, commit = config_hash({"futures": s.as_dict()}), "code:" + code_hash()[:16]
    rng = f"futures {r.index[0].date()}..{r.index[-1].date()}"
    with _log_lock:
        log = TrialsLog(TRIALS)
        if not any((x["config_hash"], x["git_commit"], x["dataset_range"]) == (chash, commit, rng)
                   for x in log.rows()):
            log.append(config_hash=chash, params=s.as_dict(), dataset_range=rng, sharpe_per_bar=sr,
                       n_obs=len(r), git_commit=commit, note=note)
        return log.n_trials()


def stats(res: Result) -> dict:
    r = daily_returns(res)
    m = summarize(r, 365)
    e0 = float(res.equity.iloc[0])
    gross = res.weights.abs().sum(axis=1)
    return {
        "total_return": float(res.equity.iloc[-1] / e0 - 1), "cagr": m["cagr"], "ann_vol": m["ann_vol"],
        "sharpe": m["sharpe"], "max_drawdown": float((1 - res.equity / res.equity.cummax()).max()),
        "worst_day": float(r.min()), "avg_leverage": float(gross.mean()), "max_leverage": float(gross.max()),
        "avg_net": float(res.weights.sum(axis=1).mean()), "trades": len(res.trades),
        "costs": res.account.costs_paid / e0, "funding": res.account.funding_paid / e0,
        "halted": res.account.halted,
        "halted_at": str(res.events.iloc[-1]["time"].date()) if res.account.halted else None,
        "by_year": {int(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)},
    }


def run_one(s: Settings, note: str = "owner backtest", cost_multiple: float = 1.0
            ) -> tuple[Result, dict, int]:
    res = backtest(research_data(s.timeframe, s.trend_speed), s, cost_multiple=cost_multiple)
    return res, stats(res), log_trial(s, res, note) if cost_multiple == 1.0 else 0


def _work(job):
    s, start, k = job
    return backtest(research_data(s.timeframe, s.trend_speed), s, start=start, cost_multiple=k)


def run_trial_set(workers: int = 4) -> dict:
    """The pre-registered F1 grid (docs/PREREG_F1_futures.md)."""
    # Slow trends need the longest history; a shared start date makes the variants comparable.
    start = max(p.index[int(np.argmax(np.isfinite(p.score).any(axis=1)))]
                for p in (research_data(tf, "slow") for tf in ("1d", "4h")))
    sweep = [replace(PRIMARY, aggressiveness=a) for a in (1, 5, 7, 10)]
    jobs = [(s, start, 1.0) for s in GRID] + [(s, None, 1.0) for s in [PRIMARY, *sweep]] + [(PRIMARY, None, 2.0)]
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(_work, jobs))
    grid, levels, twice = out[:12], out[12:17], out[17]
    for s, res in zip(GRID, grid):
        n = log_trial(s, res, "futures F1 grid")
    for s, res in zip([PRIMARY, *sweep], levels):
        n = log_trial(s, res, "futures F1 aggressiveness sweep")
    M = pd.concat([daily_returns(x) for x in grid], axis=1).dropna().to_numpy()
    r = daily_returns(levels[0])
    srs = [float(x["sharpe_per_bar"]) for x in TrialsLog(TRIALS).rows()]
    st = stats(levels[0])
    pnl = levels[0].equity.diff().groupby(levels[0].equity.index.year).sum()
    total = float(pnl.sum())
    pbo = pbo_cscv(M, 16)["pbo"]
    d = dsr(sharpe_per_bar(r), len(r), float(np.var(srs, ddof=1)), n, float(sps.skew(r)),
            float(sps.kurtosis(r, fisher=False)))
    ret2 = float(twice.equity.iloc[-1] / twice.equity.iloc[0] - 1)
    share = float(pnl.max() / total) if total > 0 else None
    checks = [
        {"check": "PBO across the 12 variants", "value": pbo, "need": "<= 0.05", "pass": pbo <= 0.05},
        {"check": f"Deflated Sharpe ({n} trials)", "value": d, "need": ">= 0.95", "pass": d >= 0.95},
        {"check": "Return at twice the costs", "value": ret2, "need": "> 0", "pass": ret2 > 0},
        {"check": "No liquidation", "value": st["halted"] or "none", "need": "none",
         "pass": st["halted"] != "liquidated"},
        {"check": "Largest year's share of profit", "value": share, "need": "<= 0.60",
         "pass": share is not None and share <= 0.60},
    ]
    btc = research_data("1d", "normal").panel.close["BTC"].loc[levels[0].equity.index[0]:]
    result = {
        "research_end": str(RESEARCH_END.date()), "n_trials": n, "grid_start": str(start.date()),
        "primary_start": str(levels[0].equity.index[0].date()), "checks": checks,
        "grid": [{**s.as_dict(), **stats(x)} for s, x in zip(GRID, grid)],
        "levels": [{**s.as_dict(), **stats(x)} for s, x in zip([PRIMARY, *sweep], levels)],
        "btc": {"total_return": float(btc.iloc[-1] / btc.iloc[0] - 1),
                "sharpe": sharpe_per_bar(btc.pct_change().dropna()) * 365 ** 0.5,
                "max_drawdown": max_drawdown(btc.pct_change().dropna())},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    levels[0].equity.to_csv(OUT / "equity_primary.csv")
    return result
