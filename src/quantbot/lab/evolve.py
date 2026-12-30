"""Self-improving lab: weekly challengers, a rising bar, a live duel and promotion (docs/PREREG_E1_evolution.md).

Everything here is a formula on a fixed grid. The checks, costs, risk and sealed data are constants of the
program: nothing in this module can write to them. Simulated money only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..config import config_hash
from ..execution.state_machine import RunLock
from ..futures import data
from ..futures.research import RESEARCH_END, TRIALS
from ..research import code_hash
from ..validation.metrics import sharpe_per_bar
from ..validation.trials_log import TrialsLog
from .core import DEFAULTS, EXITS, Exits, prepare
from .paper import MIN_TRADES, STATE_DIR, closed_trades, connect

DB = "evolve.sqlite"
MAX_WEEKS = 52
FAMILIES = tuple(DEFAULTS)
EXIT_GRID = {"stop": (0.5, 0.75, 1.0, 1.5, 2.0), "target": (1.0, 1.5, 2.0, 3.0), "hold": (12, 24, 48)}
GRID = {"breakout": {"hours": (24, 36, 48, 72, 96), "tight": (0.3, 0.4, 0.5, 0.6, 0.7)},
        "follow": {"hours": (2, 3, 4, 6, 8), "size": (2.0, 2.5, 3.0, 3.5, 4.0)},
        "funding": {"extreme": (0.90, 0.925, 0.95, 0.975), "min_rate": (0.0001, 0.0002, 0.0003, 0.0005)},
        "strength": {"days": (3, 5, 7, 10, 14), "coins": (1, 2)}}
LABEL = {("breakout", "hours"): "range length (hours)", ("breakout", "tight"): "how tight the range must be",
         ("follow", "hours"): "length of the move (hours)", ("follow", "size"): "size of the move",
         ("funding", "extreme"): "how extreme funding must be", ("funding", "min_rate"): "minimum funding rate",
         ("strength", "days"): "ranking period (days)", ("strength", "coins"): "coins on each side",
         "stop": "stop distance", "target": "target distance", "hold": "time limit (hours)"}


class Registry(NamedTuple):
    roster: tuple[str, ...]                 # main lab
    testing: tuple[str, ...]                # test book: challengers and copies of their parents
    genomes: dict[str, tuple[str, dict]]    # signal settings of everything that is not an original player
    exits: dict[str, Exits]


def grid(family: str) -> dict:
    return GRID[family] | EXIT_GRID


def start(family: str) -> dict:
    return DEFAULTS[family] | EXITS._asdict()


def check(family: str, genome: dict) -> dict:
    """Refuse any setting that is not on the fixed grid."""
    g = grid(family)
    if set(genome) != set(g) or any(genome[k] not in g[k] for k in g):
        raise ValueError(f"{family}: settings outside the fixed grid: {genome}")
    return genome


def split(genome: dict) -> tuple[dict, Exits]:
    return ({k: v for k, v in genome.items() if k not in EXIT_GRID}, Exits(**{k: genome[k] for k in EXIT_GRID}))


def neighbours(family: str, genome: dict) -> list[tuple[str, dict]]:
    out = []
    for k, steps in grid(family).items():
        i = steps.index(genome[k])
        out += [(k, genome | {k: steps[j]}) for j in (i - 1, i + 1) if 0 <= j < len(steps)]
    return out


def _open(state_dir):
    con = connect(Path(state_dir) / DB)
    con.executescript("""
      CREATE TABLE IF NOT EXISTS genomes (id TEXT PRIMARY KEY, family TEXT, genome TEXT, parent TEXT, gen INTEGER,
        changed TEXT, week TEXT, status TEXT, live_since TEXT, result TEXT, duel TEXT);
      CREATE TABLE IF NOT EXISTS generations (week TEXT PRIMARY KEY, time TEXT, tried INTEGER, bar REAL, note TEXT);""")
    for f in FAMILIES:
        con.execute("INSERT OR IGNORE INTO genomes (id, family, genome, gen, status) VALUES (?,?,?,0,'champion')",
                    (f, f, json.dumps(start(f))))
    con.commit()
    return con


def _rows(con) -> list[dict]:
    rows = [dict(x) for x in con.execute("SELECT * FROM genomes ORDER BY rowid")]
    for x in rows:
        x["genome"] = check(x["family"], json.loads(x["genome"]))
        x["result"], x["duel"] = (json.loads(x[k]) if x[k] else None for k in ("result", "duel"))
    return rows


def registry(state_dir: str | Path = STATE_DIR) -> Registry:
    """Who plays now, and with which settings."""
    if not (Path(state_dir) / DB).exists():
        return Registry((*FAMILIES, "random"), (), {}, {})
    con = _open(state_dir)
    try:
        rows = _rows(con)
    finally:
        con.close()
    champion = {x["family"]: x["id"] for x in rows if x["status"] == "champion"}
    testing = []
    for x in rows:
        if x["status"] == "competing":
            testing += [x["id"], x["parent"]]
    played = [x for x in rows if x["status"] != "failed" and x["id"] not in FAMILIES]
    parts = {x["id"]: (x["family"], *split(x["genome"])) for x in played}
    return Registry((*(champion[f] for f in FAMILIES), "random"), tuple(dict.fromkeys(testing)),
                    {k: (f, p) for k, (f, p, _) in parts.items()}, {k: e for k, (_, _, e) in parts.items()})


def key(family: str, genome: dict) -> str:
    return config_hash({"lab": "E1", "family": family, "genome": genome})


def tried(log: TrialsLog) -> set[str]:
    """Every distinct lab strategy ever tested on the research data, without the random control."""
    return {x["config_hash"] for x in log.rows()
            if (p := json.loads(x["params_json"])).get("lab") and p.get("player") != "random"}


def rising_bar(n: int) -> float:
    return float(norm.isf(0.025 / max(n, 1)))


def propose(rows: list[dict], week: str) -> list[dict]:
    """One untested neighbour of each champion, picked by a hash. Families with a duel in progress wait."""
    out = []
    for f in FAMILIES:
        mine = [x for x in rows if x["family"] == f]
        if any(x["status"] == "competing" for x in mine):
            continue
        parent = next(x for x in mine if x["status"] == "champion")
        seen = [x["genome"] for x in mine]
        fresh = [(k, g) for k, g in neighbours(f, parent["genome"]) if g not in seen]
        if not fresh:
            continue
        h = hashlib.sha256(f"E1|{week}|{f}".encode()).digest()
        k, g = fresh[int.from_bytes(h[:8], "big") % len(fresh)]
        label = LABEL.get(k) or LABEL[(f, k)]
        out.append({"id": f"{f}-{len(mine) + 1}", "family": f, "genome": check(f, g), "parent": parent["id"],
                    "gen": parent["gen"] + 1, "changed": f"{label}: {parent['genome'][k]:g} to {g[k]:g}", "week": week})
    return out


def lead(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float]:
    """Difference in mean R (a minus b) and its t-statistic, treating each day as one event."""
    diff = float(a["r"].mean() - b["r"].mean())
    e = pd.concat([(a["r"] - a["r"].mean()) / len(a), -(b["r"] - b["r"].mean()) / len(b)]).groupby(
        pd.concat([a["day"], b["day"]]).to_numpy()).sum()
    g = len(e)
    se = math.sqrt(float((e ** 2).sum()) * g / max(g - 1, 1))
    return diff, diff / se if se > 0 else 0.0


def decide(rows: list[dict], trades: pd.DataFrame, now: pd.Timestamp) -> list[dict]:
    """Verdict for each duel that has enough trades. Each is judged once."""
    entered = sum(x["live_since"] is not None for x in rows)
    need = max(2.0, rising_bar(entered))
    out = []
    for x in rows:
        if x["status"] != "competing":
            continue
        since = pd.Timestamp(x["live_since"])
        t = trades[pd.to_datetime(trades["opened"], utc=True) >= since]
        a, b = t[t["player"] == x["id"]], t[t["player"] == x["parent"]]
        if min(len(a), len(b)) >= MIN_TRADES:
            diff, stat = lead(a, b)
            won = float(a["r"].mean()) > 0 and stat >= need
            out.append({"id": x["id"], "won": won, "trades": len(a), "mean_r": float(a["r"].mean()),
                        "parent_r": float(b["r"].mean()), "lead": diff, "t": stat, "need": need, "time": str(now)})
        elif now - since > pd.Timedelta(weeks=MAX_WEEKS):
            out.append({"id": x["id"], "won": False, "trades": len(a), "reason": "too few trades in a year",
                        "time": str(now)})
    return out


def screen(m, x: dict, parent: dict, t_min: float) -> tuple[dict, pd.Series]:
    from .research import evaluate
    ex, pex = split(x["genome"])[1], split(parent["genome"])[1]
    s, _, r = evaluate(m, m.side[x["id"]], m.strength[x["id"]], t_min, ex)
    base = evaluate(m, m.side[parent["id"]], m.strength[parent["id"]], t_min, pex, control=True)[0]
    s["parent_r"], s["need"] = base["mean_r"], t_min
    s["checks"]["parent"] = s["mean_r"] > base["mean_r"]
    s["survives"] = all(s["checks"].values())
    return s, r


def _research_data():
    return data.load("1h", end=RESEARCH_END)


def generation(state_dir: str | Path, now: pd.Timestamp, load=_research_data, trials=TRIALS) -> dict:
    """One weekly step: settle finished duels, then propose and screen new challengers."""
    week = now.strftime("%G-W%V")
    con = _open(state_dir)
    try:
        if con.execute("SELECT 1 FROM generations WHERE week=?", (week,)).fetchone():
            return {"status": "done this week", "week": week}
        log = TrialsLog(trials)
        if not log.verify():
            raise RuntimeError("trials log hash chain is broken: refusing to run")
        rows = _rows(con)
        verdicts = decide(rows, closed_trades(con), now)
        by_id = {x["id"]: x for x in rows}
        for v in verdicts:
            x = by_id[v["id"]]
            x["status"], x["duel"] = "champion" if v["won"] else "lost", v
            if v["won"]:
                by_id[x["parent"]]["status"] = "replaced"

        new = propose(rows, week)
        done = tried(log)
        n = len(done | {key(x["family"], x["genome"]) for x in new})
        bar = rising_bar(n)
        if new:
            raw, funding = load()
            if max(d.index[-1] for d in raw.values()) >= RESEARCH_END + pd.Timedelta(days=1):
                raise RuntimeError("sealed data reached the screen: refusing to run")
            need = {x["id"]: x for x in new} | {x["parent"]: by_id[x["parent"]] for x in new}
            m = prepare(raw, funding, {k: (x["family"], split(x["genome"])[0]) for k, x in need.items()
                                       if k not in FAMILIES})
            for x in new:
                x["result"], r = screen(m, x, by_id[x["parent"]], bar)
                x["status"] = "competing" if x["result"]["survives"] else "failed"
                x["live_since"] = str(now) if x["result"]["survives"] else None
                k = key(x["family"], x["genome"])
                if k not in done:
                    log.append(config_hash=k, params={"lab": "E1", "player": x["id"], "family": x["family"],
                                                      "genome": x["genome"]}, n_obs=len(r),
                               git_commit="code:" + code_hash()[:16], sharpe_per_bar=sharpe_per_bar(r),
                               dataset_range=f"futures 1h {r.index[0].date()}..{r.index[-1].date()}",
                               note=f"lab E1 challenger, {week}")
        idle = not new and not any(x["status"] == "competing" for x in rows)
        note = "No untested neighbours are left. Widening the grid needs a new rule amendment." if idle else ""
        with con:  # one transaction
            for v in verdicts:
                x = by_id[v["id"]]
                con.execute("UPDATE genomes SET status=?, duel=? WHERE id=?", (x["status"], json.dumps(v), v["id"]))
                if v["won"]:
                    con.execute("UPDATE genomes SET status='replaced' WHERE id=?", (x["parent"],))
            for x in new:
                con.execute("INSERT INTO genomes VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
                            (x["id"], x["family"], json.dumps(x["genome"]), x["parent"], x["gen"], x["changed"], week,
                             x["status"], x["live_since"], json.dumps(x["result"])))
            con.execute("INSERT INTO generations VALUES (?,?,?,?,?)", (week, str(now), n, bar, note))
        return {"status": "ok", "week": week, "tried": n, "bar": round(bar, 2), "note": note,
                "decided": [{"id": v["id"], "promoted": v["won"]} for v in verdicts],
                "screened": [{"id": x["id"], "changed": x["changed"], "mean_r": round(x["result"]["mean_r"], 4),
                              "t": round(x["result"]["t"], 2), "status": x["status"],
                              "failed": [k for k, ok in x["result"]["checks"].items() if not ok]} for x in new]}
    finally:
        con.close()


def run(state_dir: str | Path = STATE_DIR) -> dict:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    with RunLock(state_dir / "evolve.lock"):
        return generation(state_dir, pd.Timestamp.now(tz="UTC"))


def view(state_dir: str | Path = STATE_DIR) -> dict | None:
    """What the dashboard shows about challengers."""
    if not (Path(state_dir) / DB).exists():
        return None
    con = _open(state_dir)
    try:
        rows, t = _rows(con), closed_trades(con)
        last = con.execute("SELECT * FROM generations ORDER BY week DESC LIMIT 1").fetchone()
    finally:
        con.close()
    if last is None:
        return None
    names = ("profit", "random", "halves", "costs", "parent")
    out = []
    for x in [x for x in rows if x["gen"]][::-1]:
        s = x["result"]
        y = {k: x[k] for k in ("id", "family", "parent", "gen", "changed", "week", "status", "duel")}
        y |= {"trades": s["trades"], "mean_r": s["mean_r"], "parent_r": s["parent_r"], "t": s["t"], "need": s["need"],
              "passed": sum(bool(s["checks"][k]) for k in names)}
        if x["status"] == "competing":
            mine = t[pd.to_datetime(t["opened"], utc=True) >= pd.Timestamp(x["live_since"])]
            y["live"] = {k: {"trades": len(g := mine[mine["player"] == p]), "mean_r": float(g["r"].mean()) if len(g) else None}
                         for k, p in (("challenger", x["id"]), ("parent", x["parent"]))}
        out.append(y)
    left = {f: sum(g not in [x["genome"] for x in rows if x["family"] == f] for _, g in neighbours(
        f, next(x["genome"] for x in rows if x["family"] == f and x["status"] == "champion"))) for f in FAMILIES}
    return {"week": last["week"], "time": last["time"], "tried": last["tried"], "bar": last["bar"], "note": last["note"],
            "ideas_left": sum(left.values()), "need_trades": MIN_TRADES, "challengers": out[:40],
            "families": {x["id"]: x["family"] for x in rows}}
