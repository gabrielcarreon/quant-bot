"""L1 survival test on the research period. python -m quantbot.lab backtest"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import ROOT, config_hash
from ..futures import data
from ..futures.research import RESEARCH_END, TRIALS
from ..research import code_hash
from ..validation.metrics import sharpe_per_bar
from ..validation.trials_log import TrialsLog
from .core import COST, EXITS, PLAYERS, RISK, clustered_t, outcomes, play, prepare

OUT_ROOT = ROOT / "runs"
T_MIN = 2.24


def summary(tr: pd.DataFrame, stop: float = 1.0) -> dict:
    r = tr["r"].to_numpy()
    day = pd.DatetimeIndex(tr["time"]).floor("D")
    win, risk = r > 0, stop * tr["d"]
    return {"trades": len(r), "per_day": len(r) / max((day.max() - day.min()).days + 1, 1),
            "mean_r": float(r.mean()), "t": clustered_t(r, day), "win_rate": float(win.mean()),
            "avg_win": float(r[win].mean()), "avg_loss": float(r[~win].mean()),
            "before_costs_r": float((tr["gross"] / risk).mean()), "cost_r": float((tr["cost"] / risk).mean()),
            "funding_r": float((tr["funding"] / risk).mean()),
            "reasons": {k: float(v) for k, v in tr["reason"].value_counts(normalize=True).items()}}


def daily(tr: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    closed = (pd.DatetimeIndex(tr["time"]) + pd.to_timedelta(tr["bars"].to_numpy(), unit="h")).floor("D")
    return (tr["r"] * RISK).groupby(closed).sum().reindex(days, fill_value=0.0)


def random_means(m, out, tr: pd.DataFrame, n: int = 500, seed: int = 11) -> np.ndarray:
    """Mean R of random players that trade as often, on the same days, on random coins, hours and sides."""
    rng = np.random.default_rng(seed)
    day = m.index.floor("D")
    counts = pd.DatetimeIndex(tr["time"]).floor("D").value_counts()
    sums, taken = np.zeros(n), 0
    valid = m.ok & np.isfinite(out.r).all(axis=0)
    first = {d: i for i, d in reversed(list(enumerate(day)))}
    for d, k in counts.items():
        a = first[d]
        rows, cols = np.nonzero(valid[a:a + 24] & (day[a:a + 24] == d)[:, None])
        if len(rows) == 0:
            continue
        pick = rng.integers(0, len(rows), (n, k))
        sums += out.r[rng.integers(0, 2, (n, k)), a + rows[pick], cols[pick]].sum(axis=1)
        taken += k
    return sums / taken


def period(m) -> tuple[pd.Timestamp, pd.DatetimeIndex]:
    start = m.index[int(np.argmax(m.ok.any(axis=1)))]
    return start, pd.date_range(start.floor("D"), m.index[-1].floor("D"), freq="D")


def evaluate(m, side, power, t_min: float = T_MIN, exits=EXITS, tables=None, control: bool = False
             ) -> tuple[dict, pd.DataFrame, pd.Series]:
    """Backtest one strategy and apply the survival checks. Returns (summary, trades, daily returns)."""
    out, dear = tables or (outcomes(m, x=exits), outcomes(m, COST * 1.5, exits))
    start, days = period(m)
    tr = play(m, out, side, power)
    s = summary(tr, exits.stop)
    first = tr["time"] < start + (m.index[-1] - start) / 2
    s["halves"] = [float(tr.loc[first, "r"].mean()), float(tr.loc[~first, "r"].mean())]
    s["by_year"] = {int(y): float(g.mean()) for y, g in tr.groupby(pd.DatetimeIndex(tr["time"]).year)["r"]}
    s["dear_r"] = float(play(m, dear, side, power)["r"].mean())
    r = daily(tr, days)
    s["book_return"], s["sharpe"] = float(r.sum()), sharpe_per_bar(r) * 365 ** 0.5
    if not control:
        rnd = random_means(m, out, tr)
        s["random_95"], s["beats_random"] = float(np.quantile(rnd, .95)), float((rnd < s["mean_r"]).mean())
        s["checks"] = {"profit": s["mean_r"] > 0 and s["t"] >= t_min, "random": s["mean_r"] > s["random_95"],
                       "halves": min(s["halves"]) > 0, "costs": s["dear_r"] > 0}
        s["survives"] = all(s["checks"].values())
    return s, tr, r


def run(players=PLAYERS, tag: str = "L1", t_min: float = T_MIN) -> dict:
    out_dir = OUT_ROOT / f"lab_{tag.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, funding = data.load("1h", end=RESEARCH_END)
    m = prepare(raw, funding)
    start, days = period(m)
    log, chash = TrialsLog(TRIALS), "code:" + code_hash()[:16]
    res, curves = {}, {}
    tables = outcomes(m), outcomes(m, COST * 1.5)
    for p in players:
        s, tr, r = evaluate(m, m.side[p], m.strength[p], t_min, tables=tables, control=p == "random")
        curves[p] = (10_000 * (1 + r.cumsum())).round(2)
        key = config_hash({"lab": tag, "player": p})
        if not any((x["config_hash"], x["git_commit"]) == (key, chash) for x in log.rows()):
            log.append(config_hash=key, params={"lab": tag, "player": p}, n_obs=len(r), git_commit=chash,
                       dataset_range=f"futures 1h {days[0].date()}..{days[-1].date()}",
                       sharpe_per_bar=sharpe_per_bar(r), note=f"lab {tag} survival test")
        res[p] = s
        tr.to_csv(out_dir / f"trades_{p}.csv", index=False)
    pd.DataFrame(curves).to_csv(out_dir / "curves.csv")
    result = {"start": str(start.date()), "end": str(m.index[-1].date()), "trials": log.n_trials(), "players": res}
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
