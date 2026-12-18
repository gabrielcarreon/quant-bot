"""Public OHLCV via ccxt (read-only; no API keys used or accepted)."""
from __future__ import annotations

import time
from datetime import datetime, timezone

import pandas as pd

TF_MS = {"1d": 86_400_000, "4h": 14_400_000}


def fetch_ohlcv_history(exchange_id: str, symbol: str, timeframe: str = "1d",
                        since: str = "2017-01-01", limit: int = 1000,
                        max_pages: int = 50) -> pd.DataFrame:
    """Paginated fetch. Returns bars indexed by UTC CLOSE time; the still-forming
    bar (close time in the future) is dropped. quote_volume = base volume * close
    (approximation, documented)."""
    import ccxt  # local import so the core library does not need network deps

    ex = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    tf_ms = TF_MS[timeframe]
    since_ms = int(datetime.fromisoformat(since).replace(tzinfo=timezone.utc).timestamp() * 1000)
    rows: list[list] = []
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    for _ in range(max_pages):
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not batch:
            # Before listing, or inside a suspension (e.g. XRP/USD on Coinbase 2021-2023):
            # step forward one page window and keep going until the present.
            since_ms += limit * tf_ms
            if since_ms >= now_ms:
                break
            continue
        rows.extend(batch)
        nxt = batch[-1][0] + tf_ms
        if nxt <= since_ms or nxt >= now_ms or len(batch) < 2:
            break
        since_ms = nxt
        time.sleep(ex.rateLimit / 1000)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "quote_volume"])
    df = pd.DataFrame(rows, columns=["open_ms", "open", "high", "low", "close", "volume"])
    df["close_time_utc"] = pd.to_datetime(df["open_ms"] + tf_ms, unit="ms", utc=True)
    df = df.drop(columns="open_ms").set_index("close_time_utc")
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index <= now]
    df["quote_volume"] = df["volume"] * df["close"]
    return df.astype(float)
