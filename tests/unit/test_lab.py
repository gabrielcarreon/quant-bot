import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from quantbot.lab.core import (COST, HOLD, MAX_PER_DAY, PLAYERS, clustered_t, exit_in_bar, outcomes, play,
                               ROSTER, RSI_PLAYERS, prepare, rsi)
from quantbot.lab.paper import MIN_TRADES, cycle, review, view, weight

COINS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def make(n=24 * 150, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01 01:00", periods=n, freq="1h", tz="UTC")
    raw = {}
    for s in COINS:
        c = 100 * np.exp(np.cumsum(rng.standard_t(4, n) * 0.006))
        o = np.r_[100, c[:-1]] * (1 + rng.normal(0, 0.0005, n))
        raw[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + rng.exponential(.002, n)),
                               "low": np.minimum(o, c) * (1 - rng.exponential(.002, n)), "close": c,
                               "volume": 1e7 / c, "quote_volume": 1e7}, index=idx)
    ts = pd.date_range(idx[0].ceil("8h"), idx[-1], freq="8h")
    f = pd.DataFrame(rng.normal(1e-4, 3e-4, (len(ts), len(COINS))), index=ts, columns=COINS)
    return raw, f


@pytest.fixture(scope="module")
def m():
    return prepare(*make())


@pytest.fixture(scope="module")
def out(m):
    return outcomes(m)


def test_every_player_produces_signals(m):
    for p in PLAYERS + RSI_PLAYERS:
        assert (m.side[p] == 1).any() and (m.side[p] == -1).any(), p


def test_rsi_matches_a_hand_written_version_and_crosses_the_right_way(m):
    c = m.close[:600, 0]
    up = down = 0.0
    want = [np.nan]
    for i, ch in enumerate(np.diff(c)):
        a = 1.0 if i == 0 else 1 / 14
        up, down = up + a * (max(ch, 0) - up), down + a * (max(-ch, 0) - down)
        want.append(100 * up / (up + down))
    got = rsi(pd.DataFrame(m.close, columns=m.symbols)).to_numpy()
    np.testing.assert_allclose(got[50:600, 0], want[50:], rtol=1e-9)
    was, now = np.vstack([got[:1], got[:-1]]), got
    r, t = m.side["rsi_reversal"], m.side["rsi_trend"]
    assert (was[r == 1] <= 30).all() and (now[r == 1] > 30).all()
    assert (was[r == -1] >= 70).all() and (now[r == -1] < 70).all()
    assert (now[t == 1] > 70).all() and (now[t == -1] < 30).all()


def test_signals_do_not_use_the_future():
    raw, f = make()
    cut = 24 * 140
    when = raw["AAA"].index[cut - 1]
    base = prepare(raw, f)
    for d in raw.values():
        d.iloc[cut:, :4] *= 2
    f.loc[f.index > when] = 0.02
    after = prepare(raw, f)
    for p in PLAYERS + RSI_PLAYERS:
        np.testing.assert_array_equal(base.side[p][:cut], after.side[p][:cut])
        np.testing.assert_allclose(base.strength[p][:cut], after.strength[p][:cut])


def test_outcome_table_matches_the_candle_by_candle_rule(m, out):
    """The paper lab uses exit_in_bar; the backtest uses the table. They must agree exactly."""
    rng = np.random.default_rng(0)
    seen = set()
    for t, i in zip(rng.integers(24 * 95, len(m.index) - HOLD - 1, 600), rng.integers(0, 6, 600)):
        for j, side in enumerate((1, -1)):
            e, fund = m.open[t + 1, i], 0.0
            for k in range(1, HOLD + 1):
                x = exit_in_bar(side, e, m.d[t, i], k, *(a[t + k, i] for a in (m.open, m.high, m.low, m.close)))
                if x is None or x[1] == "time":
                    fund += side * m.rate[t + k, i]
                if x:
                    break
            ratio = x[0] / e
            want = (side * (ratio - 1) - COST * (1 + ratio) - fund) / m.d[t, i]
            assert out.r[j, t, i] == pytest.approx(want) and out.bars[j, t, i] == k
            seen.add(x[1])
    assert seen == {"stop", "target", "time"}


def test_exit_rules():
    assert exit_in_bar(1, 100, .1, 1, 100, 120, 80, 100) == (90, "stop")  # both touched: stop wins
    assert exit_in_bar(1, 100, .1, 2, 85, 86, 80, 84) == (85, "stop")     # gap: filled at the open
    assert exit_in_bar(-1, 100, .1, 2, 100, 101, 84, 90) == (85, "target")
    assert exit_in_bar(1, 100, .1, 5, 100, 101, 99, 100) is None
    assert exit_in_bar(-1, 100, .1, HOLD, 100, 101, 99, 98) == (98, "time")


def test_ceiling_and_one_position_per_coin(m, out):
    everywhere = np.where(m.ok, 1, 0)
    tr = play(m, out, everywhere, np.ones(everywhere.shape))
    assert tr.groupby(tr["time"].dt.floor("D")).size().max() == MAX_PER_DAY
    for _, g in tr.groupby("coin"):
        ends = g["time"] + pd.to_timedelta(g["bars"], unit="h")
        assert (g["time"].iloc[1:].to_numpy() >= ends.iloc[:-1].to_numpy()).all()


def test_planted_edge_is_found_and_noise_is_not(m, out):
    best = np.where(out.r[0] > out.r[1], 1, -1)
    cheat = play(m, out, np.where(m.ok, best, 0), np.ones(best.shape))
    assert clustered_t(cheat["r"], cheat["time"].dt.floor("D")) > 5
    noise = play(m, out, m.side["random"], m.strength["random"])
    assert clustered_t(noise["r"], noise["time"].dt.floor("D")) < 2.24


def test_clustering_does_not_count_copies_as_evidence():
    r, day = np.array([1.0, -0.5, 0.8, 0.2]), np.arange(4)
    assert clustered_t(np.repeat(r, 50), np.repeat(day, 50)) == pytest.approx(clustered_t(r, day))


# ---- paper lab

def upto(m, t):
    """The market as it looked when candle t had just closed."""
    from dataclasses import fields
    cut = {}
    for f in fields(m):
        v = getattr(m, f.name)
        cut[f.name] = (v if f.name == "symbols" else {k: a[:t + 1] for k, a in v.items()} if isinstance(v, dict)
                       else v[:t + 1])
    return type(m)(**cut)


def step(m, t, db, late=5):
    px = {s: float(m.open[t + 1, i]) for i, s in enumerate(m.symbols)}
    return cycle(upto(m, t), px, m.index[t] + pd.Timedelta(minutes=late), db)


def test_paper_lab_matches_the_backtest(m, out, tmp_path):
    a, b = 24 * 100 - 1, 24 * 118
    for t in range(a, b):
        assert step(m, t, tmp_path / "lab.sqlite")["status"] == "ok"
    con = sqlite3.connect(tmp_path / "lab.sqlite")
    con.row_factory = sqlite3.Row
    for p in ROSTER:
        got = con.execute("SELECT * FROM trades WHERE player=? AND closed IS NOT NULL ORDER BY id", (p,)).fetchall()
        side = m.side[p].copy()
        side[:a] = 0
        side[b:] = 0
        want = play(m, out, side, m.strength[p])
        want = want[want["time"] + pd.to_timedelta(want["bars"], unit="h") < m.index[b]]
        assert len(got) == len(want) > 3, p
        key = lambda r: (r[0], r[1])  # noqa: E731
        g = sorted(((x["signal_bar"], x["coin"], x["side"], x["reason"], x["r"]) for x in got), key=key)
        w = sorted(((str(x.time), x.coin, x.side, x.reason, x.r) for x in want.itertuples()), key=key)
        for x, y in zip(g, w):
            assert x[:4] == y[:4] and x[4] == pytest.approx(y[4]), p
    v = view(tmp_path)
    json.dumps(v)
    pnl = con.execute("SELECT SUM(pnl) FROM trades WHERE player='random'").fetchone()[0]
    assert v["books"]["random"] == pytest.approx(10_000 + pnl) == pytest.approx(v["curve"]["random"][-1], abs=.01)
    assert v["review"]["players"]["strength"]["verdict"].startswith("Too early")


def test_rerun_opens_nothing_and_late_runs_do_not_chase(m, tmp_path):
    t = next(t for t in range(24 * 100, 24 * 140) if m.side["strength"][t].any())
    assert step(m, t, tmp_path / "a.sqlite")["opened"] >= 4
    assert step(m, t, tmp_path / "a.sqlite", late=20)["opened"] == 0
    assert step(m, t, tmp_path / "b.sqlite", late=45)["opened"] == 0
    assert step(m, t, tmp_path / "c.sqlite", late=180)["status"] == "stale"


def test_size_changes_only_with_enough_evidence():
    rng = np.random.default_rng(3)
    day = np.arange(MIN_TRADES)
    good = rng.normal(0.5, 1, MIN_TRADES)
    assert weight(good[:-1], day[:-1]) == 1.0
    assert weight(good, day) == 1.5 and weight(-good, day) == 0.0


def test_review_does_not_invent_patterns_from_noise():
    alarms = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        n = 1200
        when = pd.date_range("2027-01-01", periods=n, freq="1h", tz="UTC")
        df = pd.DataFrame({"player": rng.choice([p for p in ROSTER if p != "random"], n), "coin": rng.choice(COINS, n),
                           "side": rng.choice([1, -1], n), "r": rng.normal(0, 1, n), "closed": when.astype(str),
                           "day": when.floor("D"), "vol_high": rng.random(n) > .5, "with_btc": rng.random(n) > .5})
        alarms += "worked" in " ".join(review(df, when[-1])["notes"]) or "did not" in " ".join(review(df, when[-1])["notes"])
    assert alarms <= 8
