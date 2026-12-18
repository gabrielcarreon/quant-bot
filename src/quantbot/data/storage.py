"""SQLite storage for bars (stdlib sqlite3 via pandas)."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd


def save_bars(db: str | Path, venue: str, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    out = df.reset_index().rename(columns={df.index.name or "index": "close_time_utc"})
    out["close_time_utc"] = out["close_time_utc"].astype(str)
    out.insert(0, "timeframe", timeframe)
    out.insert(0, "symbol", symbol)
    out.insert(0, "venue", venue)
    with sqlite3.connect(db) as con:
        try:
            con.execute("DELETE FROM bars WHERE venue=? AND symbol=? AND timeframe=?",
                        (venue, symbol, timeframe))
        except sqlite3.OperationalError:
            pass
        out.to_sql("bars", con, if_exists="append", index=False)


def load_bars(db: str | Path, venue: str, symbol: str, timeframe: str) -> pd.DataFrame:
    with sqlite3.connect(db) as con:
        df = pd.read_sql_query(
            "SELECT * FROM bars WHERE venue=? AND symbol=? AND timeframe=? ORDER BY close_time_utc",
            con, params=(venue, symbol, timeframe))
    df["close_time_utc"] = pd.to_datetime(df["close_time_utc"], utc=True)
    return df.drop(columns=["venue", "symbol", "timeframe"]).set_index("close_time_utc")


def list_symbols(db: str | Path, venue: str, timeframe: str) -> list[str]:
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT DISTINCT symbol FROM bars WHERE venue=? AND timeframe=? "
                           "ORDER BY symbol", (venue, timeframe)).fetchall()
    return [r[0] for r in rows]


def data_hash(panel: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for sym in sorted(panel):
        h.update(sym.encode())
        h.update(pd.util.hash_pandas_object(panel[sym], index=True).values.tobytes())
    return h.hexdigest()
