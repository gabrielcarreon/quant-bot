"""Public perpetual-futures candles and funding (read-only; no API keys used or accepted)."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd

from ..config import ROOT
from .settings import SYMBOLS, TIMEFRAME_HOURS

DB = ROOT / "data" / "futures.sqlite"
VENUE = "binanceusdm"
SINCE = pd.Timestamp("2019-09-01", tz="UTC")
HOUR_MS = 3_600_000


def market(base: str) -> str:
    return f"{base}/USDT:USDT"


def _connect(db) -> sqlite3.Connection:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=60)
    con.execute("CREATE TABLE IF NOT EXISTS bars (symbol TEXT, timeframe TEXT, open_ms INTEGER, open REAL, "
                "high REAL, low REAL, close REAL, volume REAL, PRIMARY KEY (symbol, timeframe, open_ms))")
    con.execute("CREATE TABLE IF NOT EXISTS funding (symbol TEXT, ts_ms INTEGER, rate REAL, "
                "PRIMARY KEY (symbol, ts_ms))")
    return con


def exchange():
    import ccxt
    return getattr(ccxt, VENUE)({"enableRateLimit": True, "timeout": 20_000})


def _page(fetch, since: int, now: int):
    """Yield rows from a time-ordered endpoint until the present."""
    while since < now:
        for attempt in range(4):
            try:
                batch = fetch(since)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        if not batch:
            return
        yield batch
        last = batch[-1]["timestamp"] if isinstance(batch[-1], dict) else batch[-1][0]
        if last < since:
            return
        since = last + 1


def update(timeframe: str, db: str | Path = DB, symbols=SYMBOLS, ex=None) -> None:
    """Append closed candles and funding since the last stored row. Any failure raises: the bot
    must not decide on partly updated data."""
    ex = ex or exchange()
    now = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)
    tf_ms = TIMEFRAME_HOURS[timeframe] * HOUR_MS
    start = int(SINCE.timestamp() * 1000)
    con = _connect(db)
    try:
        for s in symbols:
            last = con.execute("SELECT MAX(open_ms) FROM bars WHERE symbol=? AND timeframe=?",
                               (s, timeframe)).fetchone()[0]
            for batch in _page(lambda x: ex.fetch_ohlcv(market(s), timeframe, since=x, limit=1500),
                               start if last is None else last + tf_ms, now):
                con.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?)",
                                [(s, timeframe, *r[:6]) for r in batch if r[0] + tf_ms <= now])
                con.commit()
            last = con.execute("SELECT MAX(ts_ms) FROM funding WHERE symbol=?", (s,)).fetchone()[0]
            for batch in _page(lambda x: ex.fetch_funding_rate_history(market(s), since=x, limit=1000),
                               start if last is None else last + 60_000, now):
                # Settlement stamps carry a few milliseconds of jitter; round to the minute.
                con.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)",
                                [(s, round(r["timestamp"] / 60_000) * 60_000, r["fundingRate"]) for r in batch])
                con.commit()
    finally:
        con.close()


def load(timeframe: str, db: str | Path = DB, symbols=SYMBOLS, end: pd.Timestamp | None = None
         ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Candles indexed by UTC close time, and funding rates indexed by settlement time (time x symbol).
    `end` drops everything later before any calculation sees it."""
    tf_ms = TIMEFRAME_HOURS[timeframe] * HOUR_MS
    hi = int(end.timestamp() * 1000) if end is not None else 2 ** 62
    raw = {}
    con = _connect(db)
    try:
        for s in symbols:
            df = pd.read_sql_query("SELECT open_ms, open, high, low, close, volume FROM bars WHERE symbol=? AND "
                                   "timeframe=? AND open_ms + ? <= ? ORDER BY open_ms", con,
                                   params=(s, timeframe, tf_ms, hi))
            if df.empty:
                continue
            df.index = pd.to_datetime(df.pop("open_ms") + tf_ms, unit="ms", utc=True)
            df["quote_volume"] = df["volume"] * df["close"]
            raw[s] = df.astype(float)
        f = pd.read_sql_query("SELECT symbol, ts_ms, rate FROM funding WHERE ts_ms <= ?", con, params=(hi,))
    finally:
        con.close()
    fund = f.pivot(index="ts_ms", columns="symbol", values="rate").reindex(columns=symbols)
    fund.index = pd.to_datetime(fund.index, unit="ms", utc=True)
    return raw, fund.sort_index()


def last_prices(symbols=SYMBOLS, ex=None) -> dict[str, float]:
    t = (ex or exchange()).fetch_tickers([market(s) for s in symbols])
    return {s: float(t[market(s)]["last"]) for s in symbols if t.get(market(s), {}).get("last")}
