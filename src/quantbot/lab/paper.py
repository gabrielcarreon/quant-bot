"""Paper lab: hourly cycle, trade journal and weekly review. Simulated money; no order-sending code.

Each run settles open trades on newly closed candles, then opens new ones on the latest candle at the
current price. State, journal and reviews are written in one transaction.
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT
from ..execution.state_machine import RunLock
from ..futures import data
from .core import COST, MAX_PER_DAY, RISK, ROSTER, STOP, Market, clustered_t, exit_in_bar, prepare

STATE_DIR = ROOT / "runs" / "lab_paper"
BOOK = 10_000.0
MIN_TRADES = 200
FRESH = pd.Timedelta(minutes=30)   # a signal older than this is not traded
HISTORY = pd.Timedelta(days=200)


def connect(path) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=30)
    con.executescript("""
      CREATE TABLE IF NOT EXISTS trades (id INTEGER PRIMARY KEY, player TEXT, coin TEXT, side INTEGER,
        signal_bar TEXT, opened TEXT, entry REAL, d REAL, notional REAL, weight REAL, why TEXT,
        age INTEGER DEFAULT 0, funding REAL DEFAULT 0, best REAL DEFAULT 0, worst REAL DEFAULT 0,
        closed TEXT, exit REAL, reason TEXT, r REAL, pnl REAL, UNIQUE (player, coin, signal_bar));
      CREATE TABLE IF NOT EXISTS reviews (week TEXT PRIMARY KEY, payload TEXT);
      CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);""")
    con.row_factory = sqlite3.Row
    return con


def weight(r, day) -> float:
    """Size multiplier from a player's closed trades (learning rules in the pre-registration)."""
    if len(r) < MIN_TRADES:
        return 1.0
    t = clustered_t(r, day)
    return 1.5 if t >= 2 else 0.0 if t <= -2 else 0.5 if t <= -1 else 1.0


def closed_trades(con) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM trades WHERE closed IS NOT NULL ORDER BY closed, id", con)
    why = pd.DataFrame([json.loads(x) for x in df["why"]], index=df.index)
    df = pd.concat([df.drop(columns="why"), why], axis=1)
    df["day"] = pd.to_datetime(df["signal_bar"], utc=True).dt.floor("D")
    return df


def _verdict(n: int, t: float) -> str:
    if n < MIN_TRADES:
        return f"Too early: {n} of {MIN_TRADES} trades"
    if t >= 2:
        return "Working: size raised to 1.5x"
    if t <= -2:
        return "Not working: stopped"
    return "Weak: size halved" if t <= -1 else "No clear edge yet"


def review(df: pd.DataFrame, now: pd.Timestamp) -> dict:
    """What worked and what did not, with luck called luck. Pure statistics; no language model."""
    week = df[pd.to_datetime(df["closed"], utc=True) > now - pd.Timedelta(days=7)]
    players, notes, tested = {}, [], 0
    for p in ROSTER:
        g, w = df[df["player"] == p], week[week["player"] == p]
        t = clustered_t(g["r"], g["day"]) if len(g) > 1 else float("nan")
        players[p] = {"trades": len(g), "week_trades": len(w), "mean_r": float(g["r"].mean()) if len(g) else None,
                      "week_r": float(w["r"].sum()), "win_rate": float((g["r"] > 0).mean()) if len(g) else None,
                      "t": None if math.isnan(t) else t, "verdict": "Control: the bar to beat" if p == "random" else _verdict(len(g), t),
                      "weight": 1.0 if p == "random" else weight(g["r"], g["day"])}
    named = df[df["player"] != "random"]
    if len(named):
        groups = {"side": named["side"].map({1: "long", -1: "short"}), "coin": named["coin"],
                  "volatility": np.where(named["vol_high"], "high volatility", "low volatility"),
                  "BTC trend": np.where(named["with_btc"], "with BTC's 7-day trend", "against BTC's 7-day trend")}
        found = []
        for what, key in groups.items():
            for (p, name), g in named.groupby([named["player"], pd.Series(np.asarray(key), index=named.index)]):
                if len(g) < 50:
                    continue
                tested += 1
                found.append((clustered_t(g["r"], g["day"]), p, name, len(g), float(g["r"].mean())))
        # Correct for looking at many groups (Bonferroni, 5% two-sided).
        from scipy.stats import norm
        bar = norm.isf(0.025 / max(tested, 1))
        for t, p, name, n, r in sorted(found, key=lambda x: -abs(x[0])):
            if abs(t) >= bar:
                notes.append(f"{p}, {name}: {'worked' if t > 0 else 'did not work'} "
                             f"({r:+.2f}R on average over {n} trades)")
    if not notes:
        notes = ["No pattern stands out from luck yet." if tested else "Not enough trades yet to look for patterns."]
    return {"time": str(now), "players": players, "notes": notes, "groups_tested": tested}


def cycle(m: Market, prices: dict[str, float], now: pd.Timestamp, db: str | Path) -> dict:
    t = len(m.index) - 1
    bar = m.index[t]
    if now - bar > pd.Timedelta(hours=2):
        return {"status": "stale", "detail": f"latest candle closed {bar}"}
    con = connect(db)
    try:
        with con:  # one transaction
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            last = pd.Timestamp(meta["last_bar"]) if "last_bar" in meta else bar
            closed = 0
            for x in con.execute("SELECT * FROM trades WHERE closed IS NULL").fetchall():
                if x["coin"] not in m.symbols:
                    continue
                i, side, age, fund, hi, lo = (m.symbols.index(x["coin"]), x["side"], x["age"], x["funding"],
                                              x["best"], x["worst"])
                done = None
                for k in range(int(m.index.searchsorted(last, side="right")), t + 1):
                    o, h, l, c = (float(a[k, i]) for a in (m.open, m.high, m.low, m.close))
                    age += 1
                    if not np.isfinite(c):
                        continue
                    fav, bad = (h, l) if side > 0 else (l, h)
                    hi = max(hi, side * (fav / x["entry"] - 1) / x["d"])
                    lo = min(lo, side * (bad / x["entry"] - 1) / x["d"])
                    done = exit_in_bar(side, x["entry"], x["d"], age, o, h, l, c)
                    if done is None or done[1] == "time":
                        fund += side * float(m.rate[k, i])
                    if done:
                        ratio = done[0] / x["entry"]
                        r = (side * (ratio - 1) - COST * (1 + ratio) - fund) / (STOP * x["d"])
                        con.execute("UPDATE trades SET age=?, funding=?, best=?, worst=?, closed=?, exit=?, reason=?, "
                                    "r=?, pnl=? WHERE id=?", (age, fund, hi, lo, str(m.index[k]), done[0], done[1], r,
                                                              r * STOP * x["d"] * x["notional"], x["id"]))
                        closed += 1
                        break
                if done is None:
                    con.execute("UPDATE trades SET age=?, funding=?, best=?, worst=? WHERE id=?",
                                (age, fund, hi, lo, x["id"]))

            hist = closed_trades(con)
            week = bar.strftime("%G-W%V")
            if "week" in meta and meta["week"] != week:
                rev = review(hist, now)
                con.execute("INSERT OR REPLACE INTO reviews VALUES (?,?)", (meta["week"], json.dumps(rev)))
                meta["weights"] = json.dumps({p: v["weight"] for p, v in rev["players"].items()})
            weights = json.loads(meta.get("weights", "{}"))

            opened = 0
            if (bar > last or "last_bar" not in meta) and now - bar <= FRESH:
                btc = m.symbols.index("BTC") if "BTC" in m.symbols else 0
                trend = m.close[t, btc] / m.close[max(t - 168, 0), btc] - 1
                for p in ROSTER:
                    wt = weights.get(p, 1.0)
                    used = con.execute("SELECT COUNT(*) FROM trades WHERE player=? AND substr(signal_bar,1,10)=?",
                                       (p, str(bar)[:10])).fetchone()[0]
                    side, power = m.side[p][t], m.strength[p][t]
                    for i in sorted(np.flatnonzero(side), key=lambda i: (-power[i], i)):
                        coin, px = m.symbols[i], prices.get(m.symbols[i])
                        busy = con.execute("SELECT 1 FROM trades WHERE player=? AND coin=? AND closed IS NULL",
                                           (p, coin)).fetchone()
                        if wt == 0 or used >= MAX_PER_DAY or busy or not px:
                            continue
                        d = float(m.d[t, i])
                        why = {"strength": round(float(power[i]), 6), "btc_7d": round(float(trend), 4),
                               "with_btc": bool(side[i] * trend > 0), "funding_rate": float(m.rate[t, i]),
                               "vol_high": bool(d > np.nanmedian(m.d[:, i])), "hour_utc": int(bar.hour)}
                        con.execute("INSERT INTO trades (player, coin, side, signal_bar, opened, entry, d, notional, "
                                    "weight, why) VALUES (?,?,?,?,?,?,?,?,?,?)",
                                    (p, coin, int(side[i]), str(bar), str(now), float(px), d,
                                     BOOK * RISK * wt / (STOP * d), wt, json.dumps(why)))
                        used += 1
                        opened += 1
            meta |= {"last_bar": str(bar), "last_run": str(now), "week": week}
            meta.setdefault("started", str(now))
            con.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)", list(meta.items()))
        return {"status": "ok", "bar": str(bar), "opened": opened, "closed": closed}
    finally:
        con.close()


def run(state_dir: str | Path = STATE_DIR) -> dict:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(state_dir / "lab.lock"):
        ex = data.exchange()
        data.update("1h", ex=ex)
        raw, funding = data.load("1h")
        since = pd.Timestamp.now(tz="UTC") - HISTORY
        m = prepare({s: d[d.index > since] for s, d in raw.items()}, funding[funding.index > since])
        return cycle(m, data.last_prices(ex=ex), pd.Timestamp.now(tz="UTC"), state_dir / "lab.sqlite")


def view(state_dir: str | Path = STATE_DIR) -> dict:
    """Everything the dashboard shows about the lab."""
    db = Path(state_dir) / "lab.sqlite"
    if not db.exists():
        return {"started": None}
    con = connect(db)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        cols = "id, player, coin, side, opened, entry, closed, exit, reason, r, pnl, age, best, worst, why"
        rows = [dict(x) | {"why": json.loads(x["why"])} for x in
                con.execute(f"SELECT {cols} FROM trades ORDER BY id DESC LIMIT 100")]
        books = {p: BOOK + (con.execute("SELECT SUM(pnl) FROM trades WHERE player=?", (p,)).fetchone()[0] or 0)
                 for p in ROSTER}
        df = closed_trades(con)
        last = con.execute("SELECT week, payload FROM reviews ORDER BY week DESC LIMIT 1").fetchone()
        n_open = con.execute("SELECT COUNT(*) FROM trades WHERE closed IS NULL").fetchone()[0]
    finally:
        con.close()
    if "started" not in meta:
        return {"started": None}
    curve = {p: [] for p in ROSTER}
    if len(df):
        d = df.assign(date=df["closed"].str[:10]).pivot_table(index="date", columns="player", values="pnl", aggfunc="sum")
        days = pd.date_range(meta["started"][:10], df["closed"].max()[:10]).strftime("%Y-%m-%d")
        d = d.reindex(index=days, columns=list(ROSTER)).fillna(0).cumsum() + BOOK
        curve = {"dates": list(days), **{p: [round(float(v), 2) for v in d[p]] for p in ROSTER}}
    return {"started": meta["started"], "last_run": meta["last_run"], "book": BOOK, "books": books, "open": n_open,
            "trades": rows, "live": review(df, pd.Timestamp(meta["last_run"])), "curve": curve,
            "review": ({"week": last["week"], **json.loads(last["payload"])} if last else None)}
