"""Strategy lab: signals, shared exit rules and the trade simulator (docs/PREREG_L1_lab.md)."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..data.cleaning import CleaningParams, clean_bars
from ..futures.engine import funding_per_bar
from ..futures.settings import FEE, SLIPPAGE, SPREAD
from ..math_core.volatility import ewma_variance

PLAYERS = ("breakout", "snapback", "funding", "strength", "random")
ROSTER = ("breakout", "follow", "funding", "strength", "random")  # paper lab, amendment L2
RSI_PLAYERS = ("rsi_reversal", "rsi_trend")  # amendment L3, backtest only
STOP, TARGET, HOLD = 1.0, 1.5, 24
MAX_PER_DAY = 4
RISK = 0.0025
COST = FEE + SPREAD / 2 + SLIPPAGE
DAY = 24


class Exits(NamedTuple):
    stop: float = STOP
    target: float = TARGET
    hold: int = HOLD


EXITS = Exits()
# Signal settings of the original players. Challengers change one of these or an exit (docs/PREREG_E1_evolution.md).
DEFAULTS = {"breakout": {"hours": 48, "tight": 0.5}, "follow": {"hours": 4, "size": 3.0},
            "funding": {"extreme": 0.95, "min_rate": 0.0003}, "strength": {"days": 7, "coins": 2}}


@dataclass
class Market:
    """Hourly arrays (time x coin). Row t uses only candles that closed at or before index[t]."""
    index: pd.DatetimeIndex
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    d: np.ndarray          # one day's typical move, as a fraction of price
    rate: np.ndarray       # funding settled in the candle (0 if none)
    ok: np.ndarray         # may open a trade
    side: dict[str, np.ndarray]
    strength: dict[str, np.ndarray]


def coin_flip(index: pd.DatetimeIndex, symbols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Reproducible random entries: four candidate hours a day, a coin and a side for each."""
    side = np.zeros((len(index), len(symbols)), np.int8)
    where = {t: i for i, t in enumerate(index)}
    for day in index.floor("D").unique():
        h = hashlib.sha256(f"lab-L1|{day.date()}".encode()).digest()
        hours = np.random.default_rng(int.from_bytes(h[:8], "big"))
        for hour, coin, up in zip(hours.choice(24, MAX_PER_DAY, replace=False),
                                  hours.choice(len(symbols), MAX_PER_DAY, replace=False),
                                  hours.integers(0, 2, MAX_PER_DAY)):
            i = where.get(day + pd.Timedelta(hours=int(hour)))
            if i is not None:
                side[i, coin] = 1 if up else -1
    return side, np.ones(side.shape)


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Relative Strength Index with Wilder's smoothing."""
    change = close.diff()
    up, down = (x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
                for x in (change.clip(lower=0), -change.clip(upper=0)))
    return 100 * up / (up + down)


def signal(family: str, p: dict, x: SimpleNamespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Side (+1, -1 or 0) and signal strength for every hour and coin."""
    if family == "breakout":
        hi, lo = x.high.rolling(p["hours"]).max().shift(1), x.low.rolling(p["hours"]).min().shift(1)
        width = (hi - lo) / x.close.shift(1) / x.d.shift(1)
        month = width.rolling(30 * DAY, min_periods=30 * DAY)
        tight = width < (month.median() if p["tight"] == 0.5 else month.quantile(p["tight"]))
        up, down = tight & (x.close > hi), tight & (x.close < lo)
        return (up.astype(int) - down.astype(int),
                ((x.close - hi).where(up, lo - x.close) / x.close / x.d).fillna(0))
    if family == "follow":
        n = p["hours"]
        move = np.log(x.close / x.close.shift(n)) / (x.vol1.shift(n) * math.sqrt(n))
        return np.sign(move).where(move.abs() > p["size"], 0).fillna(0), move.abs().fillna(0)
    if family == "funding":
        f = x.funding
        top = f.rolling("90D", min_periods=90).quantile(p["extreme"])
        bottom = f.rolling("90D", min_periods=90).quantile(round(1 - p["extreme"], 6))
        fs = -((f >= p["min_rate"]) & (f >= top)).astype(int) + ((f < 0) & (f <= bottom)).astype(int)
        return fs.reindex(x.idx).fillna(0), f.abs().reindex(x.idx).fillna(0)
    if family == "strength":
        week = (np.log(x.close / x.close.shift(p["days"] * DAY)) / x.d).where(x.ok)
        rank = week.rank(axis=1, method="first")
        n = week.notna().sum(axis=1)
        enough, daily = (n >= 5).to_numpy()[:, None], (x.idx.hour == 0)[:, None]
        long_, short = rank.gt(n - p["coins"], axis=0) & enough & daily, rank.le(p["coins"]) & enough & daily
        return long_.astype(int) - short.astype(int), week.abs().fillna(0)
    raise ValueError(f"unknown strategy family: {family}")


def prepare(raw: dict[str, pd.DataFrame], funding: pd.DataFrame, extra: dict | None = None) -> Market:
    """`extra` maps a challenger's name to its (family, settings)."""
    cp = CleaningParams(freq="1h", g_max=2, w_warm=72)
    c = {s: clean_bars(d, s, cp)[0] for s, d in raw.items()}
    syms = sorted(c)
    wide = lambda k: pd.DataFrame({s: c[s][k] for s in syms}).sort_index()  # noqa: E731
    close, high, low, open_ = wide("close"), wide("high"), wide("low"), wide("open")
    idx = close.index
    tradable = wide("tradable").eq(True)
    vol1 = pd.DataFrame({s: np.sqrt(ewma_variance(np.log(close[s]).diff(), 72, 72)) for s in syms})
    d = vol1 * math.sqrt(DAY)
    volume = wide("quote_volume").rolling(30 * DAY, min_periods=30 * DAY).sum() / 30
    ok = tradable & (close.notna().cumsum() >= 90 * DAY) & (volume >= 10_000_000) & (d > 0)
    side, power = {}, {}

    f = funding.reindex(columns=syms)
    fr = SimpleNamespace(high=high, low=low, close=close, d=d, vol1=vol1, ok=ok, idx=idx, funding=f)
    for name in DEFAULTS:
        side[name], power[name] = signal(name, DEFAULTS[name], fr)
    side["snapback"], power["snapback"] = -side["follow"], power["follow"]
    for name, (family, params) in (extra or {}).items():
        side[name], power[name] = signal(family, params, fr)

    x = rsi(close)
    was = x.shift(1)
    side["rsi_reversal"] = ((was <= 30) & (x > 30)).astype(int) - ((was >= 70) & (x < 70)).astype(int)
    power["rsi_reversal"] = (was - 50).abs().fillna(0)
    side["rsi_trend"] = ((was <= 70) & (x > 70)).astype(int) - ((was >= 30) & (x < 30)).astype(int)
    power["rsi_trend"] = (x - 50).abs().fillna(0)

    ok_a = ok.to_numpy(bool)
    sides = {k: np.where(ok_a, v.to_numpy(float), 0).astype(np.int8) for k, v in side.items()}
    powers = {k: v.to_numpy(float) for k, v in power.items()}
    r, powers["random"] = coin_flip(idx, syms)
    sides["random"] = np.where(ok_a, r, 0).astype(np.int8)
    return Market(idx, syms, *(x.to_numpy(float) for x in (open_, high, low, close, d)),
                  funding_per_bar(f, idx, syms), ok_a, sides, powers)


def exit_in_bar(side: int, entry: float, d: float, age: int, o: float, h: float, l: float, c: float,
                x: Exits = EXITS) -> tuple[float, str] | None:
    """Exit price and reason if the trade ends in this candle. `age` counts candles held, from 1."""
    stop, target = entry * (1 - side * x.stop * d), entry * (1 + side * x.target * d)
    worst, best = (l, h) if side > 0 else (h, l)
    if side * (worst - stop) <= 0:
        return (o if age > 1 and side * (o - stop) <= 0 else stop), "stop"
    if side * (best - target) >= 0:
        return target, "target"
    return (c, "time") if age >= x.hold else None


@dataclass
class Outcomes:
    """Result of entering every coin at every hour, on each side: arrays [2, time, coin], 0 = long, 1 = short."""
    r: np.ndarray
    gross: np.ndarray
    cost: np.ndarray
    funding: np.ndarray
    bars: np.ndarray
    reason: np.ndarray     # 0 stop, 1 target, 2 time


def outcomes(m: Market, cost: float = COST, x: Exits = EXITS) -> Outcomes:
    T, N = m.close.shape
    shape = (2, T, N)
    exit_, fund = np.full(shape, np.nan), np.zeros(shape)
    bars, reason = np.zeros(shape, np.int8), np.full(shape, -1, np.int8)
    entry = np.full((T, N), np.nan)
    entry[:-1] = m.open[1:]
    n = T - x.hold
    for j, side in enumerate((1, -1)):
        e = entry[:n]
        stop, target = e * (1 - side * x.stop * m.d[:n]), e * (1 + side * x.target * m.d[:n])
        live = np.isfinite(e) & np.isfinite(m.d[:n])
        for k in range(1, x.hold + 1):
            o, h, l, c = (x[k:n + k] for x in (m.open, m.high, m.low, m.close))
            worst, best = (l, h) if side > 0 else (h, l)
            s = live & (side * (worst - stop) <= 0)
            g = live & ~s & (side * (best - target) >= 0)
            last = live & ~s & ~g & (k == x.hold)
            gap = s & (k > 1) & (side * (o - stop) <= 0)
            for hit, px, code in ((s, np.where(gap, o, stop), 0), (g, target, 1), (last, c, 2)):
                exit_[j, :n][hit] = px[hit]
                bars[j, :n][hit] = k
                reason[j, :n][hit] = code
            live &= ~s & ~g
            fund[j, :n][live] += side * np.nan_to_num(m.rate[k:n + k])[live]  # still open at the settlement
            live &= ~last
    ratio = exit_ / entry
    gross = np.stack([ratio[0] - 1, 1 - ratio[1]])
    paid = cost * (1 + ratio)
    return Outcomes((gross - paid - fund) / (x.stop * m.d), gross, paid, fund, bars, reason)


def play(m: Market, out: Outcomes, side: np.ndarray, power: np.ndarray) -> pd.DataFrame:
    """Turn signals into trades under the daily ceiling and the one-position-per-coin rule."""
    days = m.index.floor("D").asi8
    free = np.zeros(len(m.symbols), int)
    trades, day, used = [], None, 0
    for t in np.flatnonzero(side.any(axis=1)):
        if days[t] != day:
            day, used = days[t], 0
        for i in sorted(np.flatnonzero(side[t]), key=lambda i: (-power[t, i], i)):
            j = 0 if side[t, i] > 0 else 1
            if used >= MAX_PER_DAY or t < free[i] or not np.isfinite(out.r[j, t, i]):
                continue
            used += 1
            free[i] = t + out.bars[j, t, i]
            trades.append((t, i, int(side[t, i])))
    if not trades:
        return pd.DataFrame(columns=["time", "coin", "side", "r", "gross", "cost", "funding", "bars", "reason", "d"])
    t, i, s = map(np.array, zip(*trades))
    j = (s < 0).astype(int)
    return pd.DataFrame({"time": m.index[t], "coin": np.array(m.symbols)[i], "side": s, "r": out.r[j, t, i],
                         "gross": out.gross[j, t, i], "cost": out.cost[j, t, i], "funding": out.funding[j, t, i],
                         "bars": out.bars[j, t, i], "d": m.d[t, i],
                         "reason": np.array(["stop", "target", "time"])[out.reason[j, t, i]]})


def clustered_t(r: np.ndarray, day: np.ndarray) -> float:
    """t-statistic of the mean, treating all trades opened on one day as a single event."""
    r = np.asarray(r, float)
    if len(r) < 2:
        return float("nan")
    e = pd.Series(r - r.mean()).groupby(np.asarray(day)).sum()
    g = len(e)
    se = math.sqrt(float((e ** 2).sum()) * g / max(g - 1, 1)) / len(r)
    return float(r.mean() / se) if se > 0 else float("nan")
