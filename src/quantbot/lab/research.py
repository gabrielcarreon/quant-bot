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
from .core import COST, PLAYERS, RISK, clustered_t, outcomes, play, prepare

OUT_ROOT = ROOT / "runs"
T_MIN = 2.24


def summary(tr: pd.DataFrame) -> dict:
    r = tr["r"].to_numpy()
    day = pd.DatetimeIndex(tr["time"]).floor("D")
    win = r > 0
    return {"trades": len(r), "per_day": len(r) / max((day.max() - day.min()).days + 1, 1),
            "mean_r": float(r.mean()), "t": clustered_t(r, day), "win_rate": float(win.mean()),
            "avg_win": float(r[win].mean()), "avg_loss": float(r[~win].mean()),
            "before_costs_r": float((tr["gross"] / tr["d"]).mean()), "cost_r": float((tr["cost"] / tr["d"]).mean()),
            "funding_r": float((tr["funding"] / tr["d"]).mean()),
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


def run(players=PLAYERS, tag: str = "L1") -> dict:
    out_dir = OUT_ROOT / f"lab_{tag.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, funding = data.load("1h", end=RESEARCH_END)
    m = prepare(raw, funding)
    out, dear = outcomes(m), outcomes(m, COST * 1.5)
    start = m.index[int(np.argmax(m.ok.any(axis=1)))]
    days = pd.date_range(start.floor("D"), m.index[-1].floor("D"), freq="D")
    half = start + (m.index[-1] - start) / 2
    log, chash = TrialsLog(TRIALS), "code:" + code_hash()[:16]
    res, curves = {}, {}
    for p in players:
        tr = play(m, out, m.side[p], m.strength[p])
        s = summary(tr)
        first = tr["time"] < half
        s["halves"] = [float(tr.loc[first, "r"].mean()), float(tr.loc[~first, "r"].mean())]
        s["by_year"] = {int(y): float(g.mean()) for y, g in tr.groupby(pd.DatetimeIndex(tr["time"]).year)["r"]}
        s["dear_r"] = float(play(m, dear, m.side[p], m.strength[p])["r"].mean())
        r = daily(tr, days)
        s["book_return"], s["sharpe"] = float(r.sum()), sharpe_per_bar(r) * 365 ** 0.5
        curves[p] = (10_000 * (1 + r.cumsum())).round(2)
        if p != "random":
            rnd = random_means(m, out, tr)
            s["random_95"], s["beats_random"] = float(np.quantile(rnd, .95)), float((rnd < s["mean_r"]).mean())
            s["checks"] = {"profit": s["mean_r"] > 0 and s["t"] >= T_MIN, "random": s["mean_r"] > s["random_95"],
                           "halves": min(s["halves"]) > 0, "costs": s["dear_r"] > 0}
            s["survives"] = all(s["checks"].values())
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
