"""Perpetual-futures engine: one set of account rules used by both the backtest and the paper bot.

For every closed bar t: accrue(t) applies funding, the liquidation test and marking to the positions held
during the bar; decide(t) turns row-t values into planned weights; execute() trades at a later price.
Accounting is for USDT-margined linear contracts: equity = cash + sum(quantity * price).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..backtest.costs import CostModel
from ..data.cleaning import CleaningParams, clean_bars
from ..math_core.volatility import lambda_from_halflife
from ..risk.limits import drawdown
from ..strategies.panel import Panel, build_panel
from ..strategies.regime import regime_multiplier
from ..strategies.tsmom import compute_features
from .settings import FEE, SLIPPAGE, SPREAD, RiskSettings, Settings, engine_config, risk_settings


@dataclass
class Prepared:
    """Row-t values that depend only on bars <= t."""
    panel: Panel
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    can_trade: np.ndarray
    score: np.ndarray
    sigma: np.ndarray
    regime: np.ndarray
    atr: np.ndarray
    cov: np.ndarray            # annualized, NaN until warm
    funding: np.ndarray        # rates settled in (close[t-1], close[t]]

    @property
    def index(self):
        return self.panel.index

    @property
    def symbols(self):
        return self.panel.symbols


def funding_per_bar(funding: pd.DataFrame, index: pd.DatetimeIndex, symbols: list[str]) -> np.ndarray:
    out = np.zeros((len(index), len(symbols)))
    f = funding.reindex(columns=symbols).fillna(0.0)
    pos = index.searchsorted(f.index, side="left")
    ok = (pos < len(index)) & (f.index > index[0])
    np.add.at(out, pos[ok], f.to_numpy()[ok])
    return out


def prepare(raw: dict[str, pd.DataFrame], funding: pd.DataFrame, s: Settings) -> Prepared:
    cfg = engine_config(s)
    b = s.bars_per_day
    cleaned = {k: clean_bars(d, k, CleaningParams(**cfg["cleaning"]))[0] for k, d in raw.items()}
    u = cfg["universe"]
    panel = build_panel(cleaned, u["v_min_quote"], max(cfg["signal"]["horizons"]) + u["warmup"], u["vol_window"])
    feats = compute_features(panel, cfg, 365 * b)
    syms, idx = panel.symbols, panel.index

    def arr(df):
        return df.reindex(index=idx, columns=syms).to_numpy(float)

    lr = np.nan_to_num(arr(feats.log_ret))
    lam = lambda_from_halflife(30 * b)
    cov = np.full((len(idx), len(syms), len(syms)), np.nan)
    c = np.zeros((len(syms), len(syms)))
    for t in range(len(idx)):
        c = lam * c + (1 - lam) * np.outer(lr[t], lr[t])
        if t + 1 >= 30 * b:
            cov[t] = c * 365 * b
    close = panel.close.ffill()
    return Prepared(
        panel=panel, open=arr(panel.open.fillna(close)), high=arr(panel.high.fillna(close)),
        low=arr(panel.low.fillna(close)), close=arr(close),
        can_trade=panel.tradable.to_numpy(bool) & np.isfinite(panel.close.to_numpy(float)),
        score=arr(feats.score), sigma=arr(feats.sigma_ann),
        regime=regime_multiplier(panel, cfg).to_numpy(float), atr=arr(feats.atr), cov=cov,
        funding=funding_per_bar(funding, idx, syms))


@dataclass
class Account:
    cash: float
    qty: np.ndarray
    best: np.ndarray           # best close since entry: highest for longs, lowest for shorts
    peak: float
    day: str = ""
    day_equity: float = 0.0
    last_equity: float = 0.0   # at the previous decision point
    last_risk: float = 1.0
    halted: str | None = None  # None, "kill_switch" or "liquidated"
    funding_paid: float = 0.0
    costs_paid: float = 0.0

    @classmethod
    def new(cls, equity: float, n: int) -> "Account":
        return cls(cash=equity, qty=np.zeros(n), best=np.full(n, np.nan), peak=equity,
                   day_equity=equity, last_equity=equity)

    def equity(self, px: np.ndarray) -> float:
        return self.cash + float(self.qty @ np.nan_to_num(px))

    def to_dict(self, symbols: list[str]) -> dict:
        d = asdict(self)
        d["qty"] = {s: float(q) for s, q in zip(symbols, self.qty)}
        d["best"] = {s: None if math.isnan(b) else float(b) for s, b in zip(symbols, self.best)}
        return d

    @classmethod
    def from_dict(cls, d: dict, symbols: list[str]) -> "Account":
        lost = [s for s, q in d["qty"].items() if q and s not in symbols]
        if lost:
            raise ValueError(f"open position in a symbol with no data: {', '.join(lost)}")
        best = [d["best"].get(s) for s in symbols]
        return cls(**{**d, "qty": np.array([d["qty"].get(s, 0.0) for s in symbols], float),
                      "best": np.array([np.nan if b is None else b for b in best], float)})


def accrue(a: Account, p: Prepared, t: int, r: RiskSettings, funding: np.ndarray | None = None) -> float:
    """Apply bar t to the positions held through it. Returns equity at the close."""
    px = np.nan_to_num(p.close[t])
    if a.qty.any():
        rates = p.funding[t] if funding is None else funding
        paid = float((a.qty * px) @ rates)  # a positive rate means longs pay shorts
        a.cash -= paid
        a.funding_paid += paid
        worst = np.nan_to_num(np.where(a.qty > 0, p.low[t], p.high[t]))
        if a.equity(worst) <= r.maintenance * float(np.abs(a.qty) @ worst):
            a.cash, a.halted = 0.0, "liquidated"
            a.qty[:] = 0.0
            a.best[:] = np.nan
    held = a.qty != 0
    a.best = np.where(~held, np.nan, np.where(a.qty > 0, np.fmax(a.best, px), np.fmin(a.best, px)))
    eq = a.equity(px)
    a.peak = max(a.peak, eq)
    return eq


def signal_strength(score: np.ndarray, side: np.ndarray, s_entry: float, direction: str) -> np.ndarray:
    """Signed signal after hysteresis: a held position lives until its score changes sign; a new one,
    including a flip to the other side, needs |score| > s_entry."""
    S = np.where(np.isfinite(score), score, 0.0)
    if direction == "long_only":
        S = np.maximum(S, 0.0)
    elif direction == "short_only":
        S = np.minimum(S, 0.0)
    return np.where((np.abs(S) > s_entry) | (S * side > 0), S, 0.0)


def size(s: np.ndarray, sigma: np.ndarray, regime: float, cov: np.ndarray, r: RiskSettings) -> np.ndarray:
    ok = (s != 0) & np.isfinite(sigma) & (sigma > 0)
    order = sorted(np.flatnonzero(ok), key=lambda i: (-abs(s[i]), i))[:r.max_positions]
    w = np.zeros_like(s)
    for i in order:
        w[i] = np.clip(r.sigma_target / (len(order) * sigma[i]) * regime * s[i], -r.w_max, r.w_max)
    gross = np.abs(w).sum()
    if gross > r.max_leverage:
        w *= r.max_leverage / gross
    if np.isfinite(cov).all():
        vol = math.sqrt(max(float(w @ cov @ w), 0.0))
        if vol > r.port_vol_tolerance * r.sigma_target:
            w *= r.port_vol_tolerance * r.sigma_target / vol
    return w


def band(target: np.ndarray, cur: np.ndarray, delta: float, reduce_risk: bool) -> np.ndarray:
    """No-trade band around the target; trades go to its nearest edge. Exits and risk cuts ignore it."""
    new = cur.copy()
    for i, (t, c) in enumerate(zip(target, cur)):
        if t == 0:
            new[i] = 0.0
            continue
        side = math.copysign(1.0, t)
        t, c = abs(t), c * side  # c < 0 means the current position is on the other side
        if c < 0:
            new[i] = side * max(t - delta, 0.0)
        elif reduce_risk and t < c:
            new[i] = side * t
        elif c < t - delta:
            new[i] = side * (t - delta)
        elif c > t + delta:
            new[i] = side * (t + delta)
    return new


def decide(a: Account, p: Prepared, t: int, r: RiskSettings, direction: str, due: bool
           ) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Returns (planned weights, current weights, risk events). Between scheduled decisions
    (due=False) only stops, the daily loss limit and the kill switch can act."""
    px = np.nan_to_num(p.close[t])
    eq = a.equity(px)
    cur = a.qty * px / eq if eq > 0 else np.zeros_like(a.qty)
    events = []
    when = p.index[t]
    # The bar closing at 00:00 belongs to the day that just ended.
    day = str((when - pd.Timedelta(seconds=1)).date())
    if day != a.day:
        a.day, a.day_equity = day, a.last_equity
    a.last_equity = eq
    dd = drawdown(eq, a.peak)
    if a.halted is None and dd >= r.dd_max:
        a.halted = "kill_switch"
        events.append({"time": when, "rule": "kill switch", "detail": f"drawdown {dd:.1%}"})
    if a.halted:
        return np.zeros_like(cur), cur, events
    day_stop = a.day_equity > 0 and 1 - eq / a.day_equity > r.day_loss
    if day_stop:
        events.append({"time": when, "rule": "daily loss limit", "detail": f"{1 - eq / a.day_equity:.1%}"})
    side = np.sign(a.qty)
    stop = (side != 0) & (side * (a.best - px) >= r.k_stop * p.atr[t])  # NaN compares False
    for i in np.flatnonzero(stop):
        events.append({"time": when, "rule": "trailing stop", "detail": p.symbols[i]})
    if due:
        s = signal_strength(p.score[t], side, r.s_entry, direction)
        s[stop] = 0.0
        g = float(np.clip(1 - (dd - r.dd1) / (r.dd2 - r.dd1), r.g_min, 1.0))
        target = size(s, p.sigma[t], p.regime[t], p.cov[t], r) * g
        risk = p.regime[t] * g
        new = band(target, cur, r.delta, risk < a.last_risk - 1e-12 or day_stop)
        a.last_risk = risk
        gross = np.abs(new).sum()  # price moves inside the band can drift past the cap
        if gross > r.max_leverage:
            new *= r.max_leverage / gross
    else:
        new = np.where(stop, 0.0, cur)
    if day_stop:  # reduce only
        new = np.where(new * cur > 0, side * np.minimum(np.abs(new), np.abs(cur)), 0.0)
    return np.where(p.can_trade[t], new, cur), cur, events


def execute(a: Account, new: np.ndarray, cur: np.ndarray, px: np.ndarray, ok: np.ndarray,
            costs: CostModel, r: RiskSettings) -> list[dict]:
    """Trade the changed weights at reference price px. Returns fills."""
    eq = a.equity(px)
    fills = []
    if eq <= 0:
        return fills
    for i in range(len(new)):
        if abs(new[i] - cur[i]) < 1e-12 or not ok[i] or not np.isfinite(px[i]) or px[i] <= 0:
            continue
        dq = -a.qty[i] if new[i] == 0 else new[i] * eq / px[i] - a.qty[i]
        if abs(dq * px[i]) < r.min_notional and new[i] != 0 or dq == 0:
            continue
        side = 1 if dq > 0 else -1
        fill = costs.fill_price(px[i], side)
        fee = costs.fee_amount(dq, fill)
        before = a.qty[i]
        a.cash -= dq * fill + fee
        a.qty[i] = 0.0 if new[i] == 0 else before + dq
        if a.qty[i] * before <= 0:
            a.best[i] = px[i] if a.qty[i] else np.nan
        a.costs_paid += fee + abs(dq) * abs(fill - px[i])
        fills.append({"i": i, "side": "buy" if side > 0 else "sell", "qty": abs(dq), "price": fill,
                      "fee": fee, "notional": abs(dq) * px[i]})
    return fills


def is_due(when: pd.Timestamp, hours: int) -> bool:
    return int(when.timestamp()) % (hours * 3600) == 0


@dataclass
class Result:
    equity: pd.Series
    weights: pd.DataFrame
    turnover: pd.Series
    trades: pd.DataFrame
    events: pd.DataFrame
    account: Account
    meta: dict = field(default_factory=dict)


def default_costs(k: float = 1.0) -> CostModel:
    return CostModel(FEE, SPREAD, SLIPPAGE).scaled(k)


def backtest(p: Prepared, s: Settings, start: pd.Timestamp | None = None, initial: float = 10_000.0,
             cost_multiple: float = 1.0) -> Result:
    r, costs = risk_settings(s), default_costs(cost_multiple)
    warm = np.isfinite(p.score).any(axis=1)
    if not warm.any():
        raise ValueError("not enough history for these settings")
    t0 = int(np.argmax(warm))
    if start is not None:
        t0 = max(t0, int(p.index.searchsorted(start)))
    n = len(p.index)
    if t0 >= n - 1:
        raise ValueError("no data after the start date")
    a = Account.new(initial, len(p.symbols))
    eq, W, turn, trades, events = np.zeros(n - t0), np.zeros((n - t0, len(p.symbols))), np.zeros(n - t0), [], []
    for t in range(t0, n):
        was = a.halted
        eq[t - t0] = e = accrue(a, p, t, r)
        if a.halted != was:
            events.append({"time": p.index[t], "rule": "liquidation", "detail": "account lost"})
        if e > 0:
            W[t - t0] = a.qty * np.nan_to_num(p.close[t]) / e
        if t == n - 1:
            break
        new, cur, ev = decide(a, p, t, r, s.direction, is_due(p.index[t], s.rebalance_hours))
        events += ev
        fills = execute(a, new, cur, p.open[t + 1], p.can_trade[t] & p.can_trade[t + 1], costs, r)
        for f in fills:
            trades.append({"time": p.index[t], "symbol": p.symbols[f.pop("i")], **f})
        if e > 0:
            turn[t - t0] = sum(f["notional"] for f in fills) / e
    idx = p.index[t0:]
    return Result(pd.Series(eq, idx), pd.DataFrame(W, idx, p.symbols), pd.Series(turn, idx),
                  pd.DataFrame(trades), pd.DataFrame(events, columns=["time", "rule", "detail"]), a)
