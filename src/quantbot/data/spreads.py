"""Order-book spread capture (plan 1.3 v2: measure spreads, don't assume them).

Records quoted spread and top-of-book depth from public order books into SQLite, so G4's
"realized costs within 1.5x modeled" can be checked against measured values.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def spread_snapshot(order_book: dict) -> dict:
    """From a ccxt-style order book {'bids': [[p, q], ...], 'asks': [[p, q], ...]}."""
    bids, asks = order_book.get("bids") or [], order_book.get("asks") or []
    if not bids or not asks:
        raise ValueError("empty order book")
    bid, bid_q = float(bids[0][0]), float(bids[0][1])
    ask, ask_q = float(asks[0][0]), float(asks[0][1])
    if ask <= bid:
        raise ValueError("crossed or locked book")
    mid = 0.5 * (bid + ask)
    return {"bid": bid, "ask": ask, "mid": mid, "spread_frac": (ask - bid) / mid,
            "bid_depth_quote": bid * bid_q, "ask_depth_quote": ask * ask_q}


def capture(db: str | Path, venue: str, symbols: list[str], exchange=None) -> list[dict]:
    if exchange is None:
        import ccxt
        exchange = getattr(ccxt, venue)({"enableRateLimit": True})
    rows = []
    ts = datetime.now(timezone.utc).isoformat()
    for s in symbols:
        try:
            snap = spread_snapshot(exchange.fetch_order_book(s, limit=5))
        except Exception as exc:
            rows.append({"ts_utc": ts, "venue": venue, "symbol": s, "error": str(exc)[:200]})
            continue
        rows.append({"ts_utc": ts, "venue": venue, "symbol": s, **snap})
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE IF NOT EXISTS spreads (ts_utc TEXT, venue TEXT, symbol TEXT, bid REAL,"
                    " ask REAL, mid REAL, spread_frac REAL, bid_depth_quote REAL, ask_depth_quote REAL,"
                    " error TEXT)")
        for r in rows:
            con.execute("INSERT INTO spreads VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (r["ts_utc"], r["venue"], r["symbol"], r.get("bid"), r.get("ask"), r.get("mid"),
                         r.get("spread_frac"), r.get("bid_depth_quote"), r.get("ask_depth_quote"),
                         r.get("error")))
    return rows
