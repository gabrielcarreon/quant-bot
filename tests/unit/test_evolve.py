import json
import sqlite3

import numpy as np
import pandas as pd
import pytest
from test_lab import make, upto

from quantbot.lab import core, evolve, paper
from quantbot.lab.core import EXITS, Exits, exit_in_bar, outcomes, play, prepare
from quantbot.lab.evolve import FAMILIES, MIN_TRADES, check, decide, generation, neighbours, propose, registry, rising_bar, start
from quantbot.lab.research import evaluate
from quantbot.validation.trials_log import TrialsLog

NOW = pd.Timestamp("2027-01-04 01:00", tz="UTC")
ODD = {"b": ("breakout", {"hours": 36, "tight": 0.6}), "f": ("follow", {"hours": 3, "size": 2.5}),
       "u": ("funding", {"extreme": 0.9, "min_rate": 0.0002}), "s": ("strength", {"days": 5, "coins": 1})}


@pytest.fixture(scope="module")
def raw():
    return make()


@pytest.fixture(scope="module")
def m(raw):
    return prepare(*raw, ODD)


def champions():
    return [{"id": f, "family": f, "genome": start(f), "parent": None, "gen": 0, "status": "champion",
             "live_since": None, "result": None, "duel": None} for f in FAMILIES]


def test_the_fixed_rules_have_not_moved():
    """These are the judge. Changing one needs a dated amendment to PREREG_E1_evolution.md."""
    assert (core.COST, core.RISK, core.MAX_PER_DAY, MIN_TRADES, evolve.MAX_WEEKS) == (0.0011, 0.0025, 4, 200, 52)
    assert str(evolve.RESEARCH_END.date()) == "2024-07-05"
    assert EXITS == Exits(1.0, 1.5, 24)
    assert [round(rising_bar(n), 2) for n in (7, 11, 50)] == [2.69, 2.84, 3.29]
    assert sum(len(neighbours(f, start(f))) for f in FAMILIES) == 39


@pytest.mark.parametrize("change", [{"hold": 1000}, {"stop": 0.1}, {"cost": 0.0}, {"risk": 1.0}])
def test_settings_outside_the_grid_are_refused(change):
    with pytest.raises(ValueError):
        check("breakout", start("breakout") | change)


def test_a_challenger_changes_exactly_one_setting_by_one_step():
    for f in FAMILIES:
        for k, g in neighbours(f, start(f)):
            steps = evolve.grid(f)[k]
            assert [x for x in g if g[x] != start(f)[x]] == [k]
            assert abs(steps.index(g[k]) - steps.index(start(f)[k])) == 1


def test_ideas_never_repeat_and_run_out():
    rows, weeks = champions(), 0
    while new := propose(rows, f"W{weeks}"):
        assert len(new) <= 4
        rows += [x | {"status": "failed", "live_since": None} for x in new]
        weeks += 1
    seen = [(x["family"], json.dumps(x["genome"], sort_keys=True)) for x in rows]
    assert len(seen) == len(set(seen)) == 4 + 39 and len({x["id"] for x in rows}) == len(rows)
    assert propose(champions(), "W1") == propose(champions(), "W1")


def test_changed_signals_do_not_use_the_future(raw, m):
    cut = 24 * 140
    data = {k: d.copy() for k, d in raw[0].items()}
    when = data["AAA"].index[cut - 1]
    for d in data.values():
        d.iloc[cut:, :4] *= 2
    f = raw[1].copy()
    f.loc[f.index > when] = 0.02
    after = prepare(data, f, ODD)
    for k in ODD:
        assert m.side[k].any()
        np.testing.assert_array_equal(m.side[k][:cut], after.side[k][:cut])
        np.testing.assert_allclose(m.strength[k][:cut], after.strength[k][:cut])


def test_changed_exits_agree_between_table_and_candle_rule(m):
    rng = np.random.default_rng(0)
    for x in (Exits(0.5, 3.0, 48), Exits(2.0, 1.0, 12)):
        out = outcomes(m, x=x)
        for t, i in zip(rng.integers(24 * 95, len(m.index) - 50, 150), rng.integers(0, 6, 150)):
            for j, side in enumerate((1, -1)):
                for k in range(1, x.hold + 1):
                    hit = exit_in_bar(side, m.open[t + 1, i], m.d[t, i], k,
                                      *(a[t + k, i] for a in (m.open, m.high, m.low, m.close)), x)
                    if hit:
                        break
                assert out.bars[j, t, i] == k
                assert out.gross[j, t, i] == pytest.approx(side * (hit[0] / m.open[t + 1, i] - 1))


def test_test_book_matches_the_backtest_with_changed_rules(m, tmp_path):
    ex = {"b": Exits(0.75, 2.0, 48), "f": Exits(1.5, 1.0, 12), "s": Exits(2.0, 3.0, 24)}
    a, b = 24 * 100 - 1, 24 * 116
    for t in range(a, b):
        px = {s: float(m.open[t + 1, i]) for i, s in enumerate(m.symbols)}
        paper.cycle(upto(m, t), px, m.index[t] + pd.Timedelta(minutes=5), tmp_path / "x.sqlite", tuple(ex), ex, learn=False)
    con = sqlite3.connect(tmp_path / "x.sqlite")
    for p, x in ex.items():
        side = m.side[p].copy()
        side[:a] = side[b:] = 0
        want = play(m, outcomes(m, x=x), side, m.strength[p])
        want = want[want["time"] + pd.to_timedelta(want["bars"], unit="h") < m.index[b]]
        got = con.execute("SELECT signal_bar, coin, reason, r, notional * d FROM trades WHERE player=? AND closed IS NOT NULL", (p,)).fetchall()
        w = sorted((str(y.time), y.coin, y.reason, y.r) for y in want.itertuples())
        assert len(got) == len(w) > 3
        for g, y in zip(sorted(got), w):
            assert g[:3] == y[:3] and g[3] == pytest.approx(y[3]) and g[4] == pytest.approx(25 / x.stop)
    assert not con.execute("SELECT * FROM reviews").fetchall()


def test_screen_passes_a_planted_edge_and_rejects_noise(m):
    x = Exits(1.0, 1.5, 24)
    out = outcomes(m, x=x)
    best = np.where(m.ok, np.where(out.r[0] > out.r[1], 1, -1), 0)
    assert evaluate(m, best, np.ones(best.shape), rising_bar(50), x)[0]["survives"]
    assert not any(evaluate(m, m.side[k], m.strength[k], rising_bar(50), x)[0]["survives"] for k in ODD)


def duel(a_mean, b_mean, n=220, m_=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = champions() + [{"id": "breakout-2", "family": "breakout", "genome": neighbours("breakout", start("breakout"))[0][1],
                           "parent": "breakout", "gen": 1, "status": "competing", "live_since": str(NOW), "result": None, "duel": None}]
    parts = []
    for p, mean, k in (("breakout-2", a_mean, n), ("breakout", b_mean, m_ or n)):
        when = NOW + pd.to_timedelta(np.arange(k) * 12, unit="h")
        parts.append(pd.DataFrame({"player": p, "opened": when.astype(str), "day": when.floor("D"), "r": rng.normal(mean, 1, k)}))
    return decide(rows, pd.concat(parts), NOW + pd.Timedelta(days=130))


def test_duel_promotes_only_a_clear_positive_winner():
    assert duel(0.6, -0.2)[0]["won"]
    assert not duel(-0.3, -1.3)[0]["won"]          # better than the parent, still losing money
    assert sum(duel(0.1, 0.1, seed=s)[0]["won"] for s in range(100)) <= 7
    assert duel(3, -3, n=199) == [] and duel(3, -3, m_=199) == []


def test_trades_from_before_the_duel_do_not_count():
    rows = champions() + [{"id": "follow-2", "family": "follow", "genome": start("follow"), "parent": "follow", "gen": 1,
                           "status": "competing", "live_since": str(NOW), "result": None, "duel": None}]
    old = NOW - pd.Timedelta(days=9)
    t = pd.DataFrame({"player": ["follow-2"] * 300 + ["follow"] * 300, "opened": str(old), "day": old.floor("D"), "r": 1.0})
    assert decide(rows, t, NOW) == []
    late = decide(rows, t, NOW + pd.Timedelta(weeks=53))
    assert not late[0]["won"]


@pytest.fixture
def forced(monkeypatch):
    """Let every breakout challenger through the screen, so the later stages can be exercised."""
    real = evolve.screen

    def fake(m, x, parent, t_min):
        s, r = real(m, x, parent, t_min)
        s["survives"] = x["family"] == "breakout"
        return s, r
    monkeypatch.setattr(evolve, "screen", fake)


def seed_log(p):
    log = TrialsLog(p)
    for i in range(7):
        log.append(config_hash=f"old{i}", params={"lab": "L", "player": f"p{i}"}, dataset_range="x", sharpe_per_bar=0, n_obs=1)
    log.append(config_hash="ctl", params={"lab": "L", "player": "random"}, dataset_range="x", sharpe_per_bar=0, n_obs=1)
    log.append(config_hash="fut", params={"aggressiveness": 3}, dataset_range="x", sharpe_per_bar=0, n_obs=1)
    return log


def test_full_loop_from_idea_to_promotion_to_next_generation(raw, tmp_path, forced):
    trials = tmp_path / "trials.csv"
    log = seed_log(trials)
    go = lambda now: generation(tmp_path, now, load=lambda: raw, trials=trials)  # noqa: E731
    first = go(NOW)
    assert first["tried"] == 11 and first["bar"] == 2.84 and len(first["screened"]) == 4
    assert log.n_trials() == 13 and log.verify()
    assert go(NOW + pd.Timedelta(days=1))["status"] == "done this week" and log.n_trials() == 13
    reg = registry(tmp_path)
    assert reg.roster == (*FAMILIES, "random") and reg.testing == ("breakout-2", "breakout")

    con = paper.connect(tmp_path / evolve.DB)
    rng = np.random.default_rng(1)
    for p, mean in (("breakout-2", 0.8), ("breakout", -0.4)):
        for i in range(210):
            t = str(NOW + pd.Timedelta(hours=8 * i + 1))
            con.execute("INSERT INTO trades (player, coin, signal_bar, opened, closed, r, why) VALUES (?,?,?,?,?,?,'{}')",
                        (p, "AAA", t, t, t, rng.normal(mean, 1)))
    con.commit()
    later = go(NOW + pd.Timedelta(weeks=11))
    assert later["decided"] == [{"id": "breakout-2", "promoted": True}] and later["tried"] == 15
    reg = registry(tmp_path)
    assert reg.roster[0] == "breakout-2" and "breakout-2" in reg.genomes and "breakout-2" in reg.exits
    rows = {x["id"]: x for x in evolve.view(tmp_path)["challengers"]}
    child = rows["breakout-3"]
    assert child["parent"] == "breakout-2" and child["gen"] == 2      # it builds on its own improvement
    assert evolve.view(tmp_path)["families"]["breakout-3"] == "breakout"
    json.dumps(evolve.view(tmp_path))


def test_main_lab_switches_to_the_new_champion_and_still_settles_the_old_one(m, tmp_path):
    db, day = tmp_path / "lab.sqlite", pd.Timedelta(minutes=5)
    t = next(t for t in range(24 * 100, 24 * 140) if m.side["breakout"][t].any())
    px = lambda t: {s: float(m.open[t + 1, i]) for i, s in enumerate(m.symbols)}  # noqa: E731
    paper.cycle(upto(m, t), px(t), m.index[t] + day, db, ("breakout",))
    for k in range(t + 1, t + 200):
        paper.cycle(upto(m, k), px(k), m.index[k] + day, db, ("b",), {"b": Exits(0.5, 1.5, 12)})
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM trades WHERE player='breakout' AND closed IS NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM trades WHERE player='b'").fetchone()[0] > 0


def test_refuses_a_broken_log_and_sealed_data(raw, tmp_path):
    trials = tmp_path / "trials.csv"
    seed_log(trials)
    late = {k: d.set_axis(d.index + pd.Timedelta(days=1200)) for k, d in raw[0].items()}
    with pytest.raises(RuntimeError, match="sealed"):
        generation(tmp_path, NOW, load=lambda: (late, raw[1]), trials=trials)
    trials.write_text(trials.read_text().replace("p3", "p9"))
    with pytest.raises(RuntimeError, match="broken"):
        generation(tmp_path, NOW, load=lambda: raw, trials=trials)
    con = sqlite3.connect(tmp_path / evolve.DB)
    assert con.execute("SELECT COUNT(*) FROM generations").fetchone()[0] == 0


def test_tampered_settings_stop_the_lab_instead_of_trading(tmp_path):
    evolve._open(tmp_path).close()
    con = sqlite3.connect(tmp_path / evolve.DB)
    con.execute("UPDATE genomes SET genome=? WHERE id='follow'", (json.dumps(start("follow") | {"hold": 5000}),))
    con.commit()
    with pytest.raises(ValueError):
        registry(tmp_path)


def test_test_book_failure_does_not_stop_the_main_lab(m, tmp_path, monkeypatch):
    monkeypatch.setattr(paper.data, "exchange", lambda: None)
    monkeypatch.setattr(paper.data, "update", lambda *a, **k: None)
    monkeypatch.setattr(paper.data, "load", lambda *a, **k: ({}, pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))))
    monkeypatch.setattr(paper.data, "last_prices", lambda **k: {})
    monkeypatch.setattr(paper, "prepare", lambda *a: m)
    monkeypatch.setattr(evolve, "registry", lambda d: evolve.Registry(("random",), ("x",), {}, {}))

    def cycle(*a, learn=True):
        if not learn:
            raise RuntimeError("boom")
        return {"status": "ok"}
    monkeypatch.setattr(paper, "cycle", cycle)
    assert paper.run(tmp_path) == {"status": "ok", "test_book": {"status": "error", "detail": "RuntimeError: boom"}}
