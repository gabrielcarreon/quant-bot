"""Local performance dashboard.

    python -m quantbot.dashboard            -> http://127.0.0.1:8050

Shows the paper account (from runs/paper/) and the research-period backtests. It places
no orders. The /futures page can also save the futures bot's paper settings (configs/futures.yaml) and
run research backtests, which are logged as trials. Research series are cut at the end of the
research period, so the sealed holdout's performance is never computed or shown.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from .config import ROOT

RUNS = ROOT / "runs"
PAPER = RUNS / "paper"
BARS_DB = ROOT / "data" / "bars.sqlite"
RESEARCH_END = pd.Timestamp("2024-07-05", tz="UTC")  # holdout starts 2024-07-06: never shown
HTML = Path(__file__).with_name("dashboard.html")


def _clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def _btc_close(venue: str, start, end) -> pd.Series:
    with sqlite3.connect(BARS_DB) as con:
        df = pd.read_sql_query(
            "SELECT close_time_utc, close FROM bars WHERE venue=? AND symbol='BTC/USD' AND timeframe='1d'",
            con, params=(venue,))
    s = pd.Series(df["close"].to_numpy(float), index=pd.to_datetime(df["close_time_utc"], utc=True)).sort_index()
    return s.loc[start:end]


def _series(eq: pd.Series, btc: pd.Series) -> dict:
    eq = eq.loc[:RESEARCH_END]
    btc = btc.reindex(eq.index).ffill().dropna()
    eq = eq.reindex(btc.index)
    return {"dates": [d.strftime("%Y-%m-%d") for d in eq.index],
            "engine": list(eq / eq.iloc[0] * 100), "btc": list(btc / btc.iloc[0] * 100)}


def _stats(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = len(r) / 365
    peak = eq.cummax()
    return {"total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
            "cagr": float((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 else None,
            "sharpe": float(r.mean() / r.std() * math.sqrt(365)) if r.std() > 0 else None,
            "max_drawdown": float((1 - eq / peak).max())}


def backtests() -> list[dict]:
    out = []
    btc_dir = RUNS / "btc_2022_2024"
    if (btc_dir / "equity.csv").exists():
        eq = pd.read_csv(btc_dir / "equity.csv", index_col=0, parse_dates=True)["equity"]
        eq.index = pd.to_datetime(eq.index, utc=True)
        btc = _btc_close("coinbase", eq.index[0], RESEARCH_END)
        ser = _series(eq, btc)
        b = pd.Series(ser["btc"])
        out.append({"id": "btc", "label": "BTC only, Jan 2022 – Jul 2024", "series": ser,
                    "stats": {"engine": _stats(eq.loc[:RESEARCH_END]), "btc": _stats(b)},
                    "note": "Ad-hoc look you asked for; not a gate evaluation.", "gates": None})
    runs = sorted(p for p in RUNS.glob("2*Z") if (p / "result.json").exists())
    for p in reversed(runs):
        res = json.loads((p / "result.json").read_text(encoding="utf-8"))
        if res.get("venue") != "coinbase" or not (p / "equity_engine1.csv").exists():
            continue
        eq = pd.read_csv(p / "equity_engine1.csv", index_col=0)["equity"]
        eq.index = pd.to_datetime(eq.index, utc=True)
        btc = _btc_close("coinbase", eq.index[0], RESEARCH_END)
        ser = _series(eq, btc)
        out.append({"id": "t2", "label": "10 coins on Coinbase, 2016 – Jul 2024 (trial T2)", "series": ser,
                    "stats": {"engine": _stats(eq.loc[:RESEARCH_END]), "btc": _stats(pd.Series(ser["btc"]))},
                    "note": "Research period only; the 2024-07-06 onward holdout is sealed.",
                    "gates": {g: v for g, v in res["gates"].items() if v}})
        break
    return out


def paper() -> dict:
    db = PAPER / "paper_state.sqlite"
    if not db.exists():
        return {"started": False}
    with sqlite3.connect(db) as con:
        snaps = [json.loads(r[0]) for r in con.execute("SELECT payload FROM snapshots ORDER BY rowid")]
        st = con.execute("SELECT state, payload FROM state_log ORDER BY rowid DESC LIMIT 1").fetchone() \
            if con.execute("SELECT name FROM sqlite_master WHERE name='state_log'").fetchone() else None
    by_day = {}
    for s in snaps:
        by_day[s["decision_time"]] = s  # last snapshot per decision bar wins
    days = sorted(by_day)
    last = by_day[days[-1]] if days else {}
    fills = [f | {"decision_time": d} for d in days for f in by_day[d].get("fills", [])]
    start = (PAPER / "paper_start.txt").read_text().strip() if (PAPER / "paper_start.txt").exists() else None
    return {"started": True, "start": start, "state": st[0] if st else None,
            "state_detail": json.loads(st[1]) if st and st[1] else None,
            "equity": [{"date": d[:10], "equity": by_day[d]["equity"]} for d in days],
            "initial": 10_000.0, "last": last, "fills": fills[-50:]}


def payload() -> dict:
    return _clean({"paper": paper(), "backtests": backtests(),
                   "research_end": str(RESEARCH_END.date())})


class Handler(BaseHTTPRequestHandler):
    def _local(self) -> bool:
        """Only this machine's own pages may use the server (blocks DNS rebinding and cross-site posts)."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts})

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        from .futures import web
        action = {"/api/futures/backtest": web.run_backtest, "/api/futures/settings": web.save}.get(self.path)
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        # Read the body even when refusing, so the client gets the answer instead of a reset.
        raw = self.rfile.read(size) if 0 < size <= 2000 else b""
        if not self._local() or self.headers.get("Content-Type") != "application/json":
            return self._json(403, {"error": "Request refused."})
        if action is None:
            return self._json(404, {"error": "Not found."})
        try:
            if not raw:
                raise ValueError("bad request size")
            self._json(200, action(json.loads(raw)))
        except (ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"[:300]})

    def do_GET(self):
        if not self._local():
            self.send_error(403)
            return
        if self.path == "/api/futures":
            from .futures import web
            return self._json(200, web.state())
        if self.path == "/data.json":
            from . import site
            return self._json(200, site.payload())
        if self.path == "/lab":
            body, ctype = (ROOT / "site" / "index.html").read_bytes(), "text/html; charset=utf-8"
        elif self.path == "/futures":
            from .futures import web
            body, ctype = web.HTML.read_bytes(), "text/html; charset=utf-8"
        elif self.path.startswith("/api/data"):
            body, ctype = json.dumps(payload()).encode(), "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = HTML.read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    args = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)  # localhost only
    print(f"Dashboard: http://127.0.0.1:{args.port}  (Ctrl-C to stop)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
