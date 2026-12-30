import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from quantbot.futures.engine import (Account, accrue, backtest, band, default_costs, execute,
                                     funding_per_bar, prepare, signal_strength, size)
from quantbot.futures.paper import run_cycle, view
from quantbot.futures.settings import LEVELS, Settings, load_settings, risk_settings, save_settings


def make_raw(n=420, seed=0, freq="1D", drift=(0.004, -0.004, 0.0)):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-02", periods=n, freq=freq, tz="UTC")
    raw = {}
    for s, d in zip(["AAA", "BBB", "CCC"], drift):
        c = 100 * np.exp(np.cumsum(rng.normal(d, 0.03, n)))
        o = np.r_[100, c[:-1]]
        raw[s] = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99,
                               "close": c, "volume": 1e9 / c, "quote_volume": 1e9}, index=idx)
    return raw


def make_funding(raw, rate=0.0001):
    d = next(iter(raw.values())).index
    return pd.DataFrame(rate, index=pd.date_range(d[0], d[-1], freq="8h"), columns=list(raw))


FAST = Settings(trend_speed="fast")


@pytest.fixture(scope="module")
def prep():
    raw = make_raw()
    return prepare(raw, make_funding(raw), FAST)


# ---- settings

@pytest.mark.parametrize("bad", [dict(aggressiveness=0), dict(aggressiveness=11), dict(aggressiveness=2.5),
                                 dict(aggressiveness=True), dict(timeframe="5m"), dict(trend_speed="x"),
                                 dict(rebalance_hours=4), dict(rebalance_hours=5, timeframe="1h"),
                                 dict(direction="up"), dict(leverage=100)])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        Settings.from_dict(bad)


def test_settings_roundtrip(tmp_path):
    s = Settings(7, "4h", "slow", 12, "short_only")
    save_settings(s, tmp_path / "f.yaml")
    assert load_settings(tmp_path / "f.yaml") == s


def test_every_risk_limit_rises_with_aggressiveness():
    rs = [risk_settings(Settings(aggressiveness=a)) for a in LEVELS]
    for k in ("sigma_target", "max_leverage", "w_max", "dd_max", "delta"):
        v = [getattr(r, k) for r in rs]
        assert all(x < y for x, y in zip(v, v[1:])), k


# ---- accounting

def test_short_profits_when_price_falls():
    a, r = Account.new(1000.0, 1), risk_settings(Settings(5))
    free = default_costs(0)
    execute(a, np.array([-0.5]), np.zeros(1), np.array([100.0]), np.ones(1, bool), free, r)
    assert a.qty[0] == pytest.approx(-5)
    assert a.equity(np.array([90.0])) == pytest.approx(1050)
    assert a.equity(np.array([110.0])) == pytest.approx(950)


def test_positive_funding_charges_longs_and_pays_shorts(prep):
    r = risk_settings(FAST)
    for sign in (1, -1):
        a = Account.new(10_000.0, 3)
        a.qty[0] = sign * 1000 / prep.close[300, 0]
        a.cash -= sign * 1000
        before = a.equity(prep.close[300])
        accrue(a, prep, 300, r, np.array([0.001, 0, 0]))
        assert a.equity(prep.close[300]) - before == pytest.approx(-sign * 1.0)


def test_funding_goes_to_the_bar_it_settles_in():
    idx = pd.date_range("2021-01-02", periods=3, freq="1D", tz="UTC")
    f = pd.DataFrame({"A": [1.0, 2.0, 4.0]}, index=pd.to_datetime(
        ["2021-01-02 00:00", "2021-01-02 08:00", "2021-01-03 00:00"], utc=True))
    assert funding_per_bar(f, idx, ["A"])[:, 0].tolist() == [0.0, 6.0, 0.0]


def test_liquidation_uses_the_worst_price_inside_the_bar(prep):
    r = risk_settings(Settings(10))
    t, i = 300, 0
    a = Account.new(1000.0, 3)
    a.qty[i] = 5000 / prep.close[t, i]
    a.cash -= 5000
    low = prep.low.copy()
    low[t, i] = prep.close[t, i] * 0.75  # closes unchanged, but trades 25% lower inside the bar
    from dataclasses import replace
    accrue(a, replace(prep, low=low), t, r, np.zeros(3))
    assert a.halted == "liquidated" and a.equity(prep.close[t]) == 0 and not a.qty.any()


def test_equity_reconciles_with_trades_funding_and_costs(prep):
    res = backtest(prep, Settings(5, trend_speed="fast"))
    a = res.account
    signed = np.where(res.trades["side"] == "buy", 1, -1) * res.trades["qty"]
    cash = 10_000 - (signed * res.trades["price"]).sum() - res.trades["fee"].sum() - a.funding_paid
    assert cash == pytest.approx(a.cash)
    assert res.equity.iloc[-1] == pytest.approx(a.equity(prep.close[-1]))


# ---- decisions

def test_hysteresis_and_direction():
    s = np.array([0.05, 0.05, -0.05, -0.5, np.nan])
    side = np.array([0, 1, 1, 1, 1])
    assert signal_strength(s, side, 0.1, "both").tolist() == [0, 0.05, 0, -0.5, 0]
    assert signal_strength(s, side, 0.1, "long_only").tolist() == [0, 0.05, 0, 0, 0]
    assert signal_strength(s, side, 0.1, "short_only").tolist() == [0, 0, 0, -0.5, 0]


def test_band_is_symmetric_for_shorts():
    t = np.array([0.10, 0.10, 0.10, 0.0, 0.10, 0.10])
    c = np.array([0.00, 0.09, 0.20, 0.1, -0.1, 0.20])
    want = [0.08, 0.09, 0.12, 0.0, 0.08, 0.12]
    assert band(t, c, 0.02, False) == pytest.approx(want)
    assert band(-t, -c, 0.02, False) == pytest.approx([-x for x in want])
    assert band(t, c, 0.02, True)[5] == pytest.approx(0.10)


def test_leverage_and_coin_caps_hold():
    for level in LEVELS:
        r = risk_settings(Settings(level))
        w = size(np.array([1, -1, 1, -1, 1, 1.0]), np.full(6, 0.05), 1.0, np.full((6, 6), np.nan), r)
        assert np.abs(w).max() <= r.w_max + 1e-12 and np.abs(w).sum() <= r.max_leverage + 1e-12
        assert (w != 0).sum() == r.max_positions


def test_trades_both_ways_and_direction_setting_is_respected(prep):
    both = backtest(prep, FAST).weights
    assert both["AAA"].max() > 0 and both["BBB"].min() < 0
    assert backtest(prep, Settings(trend_speed="fast", direction="long_only")).weights.min().min() >= 0
    assert backtest(prep, Settings(trend_speed="fast", direction="short_only")).weights.max().max() <= 0


def test_aggressiveness_scales_size_not_timing(prep):
    lo, hi = (backtest(prep, Settings(a, trend_speed="fast"), cost_multiple=0) for a in (3, 5))
    n = 60
    ratio = (hi.weights.abs().sum(axis=1) / lo.weights.abs().sum(axis=1)).iloc[1:n].dropna()
    assert ratio.median() == pytest.approx(2.0, rel=0.05)


def test_kill_switch_flattens_and_stays_flat(prep):
    a = Account.new(10_000.0, 3)
    a.peak = 20_000.0
    from quantbot.futures.engine import decide
    a.qty[0] = 10.0
    new, cur, ev = decide(a, prep, 300, risk_settings(FAST), "both", True)
    assert a.halted == "kill_switch" and not new.any() and ev[0]["rule"] == "kill switch"


def test_no_lookahead():
    raw = make_raw()
    cut = 380
    f = make_funding(raw)
    full = backtest(prepare(raw, f, FAST), FAST)
    later = {k: d.copy() for k, d in raw.items()}
    for d in later.values():
        d.iloc[cut:, :4] *= 3.0
    f2 = f.copy()
    f2.loc[f2.index > next(iter(raw.values())).index[cut - 1]] = 0.05
    changed = backtest(prepare(later, f2, FAST), FAST)
    end = next(iter(raw.values())).index[cut - 1]
    pd.testing.assert_series_equal(full.equity.loc[:end], changed.equity.loc[:end])


@pytest.mark.parametrize("hours", [24, 72])
def test_decisions_only_on_schedule(hours):
    raw = make_raw(n=6 * 220, freq="4h", drift=(0.001, -0.001, 0.0))
    s = Settings(3, "4h", "fast", hours)
    res = backtest(prepare(raw, make_funding(raw), s), s)
    stops = set(res.events.loc[res.events["rule"] == "trailing stop", "time"])
    extra = [t for t in res.trades["time"] if int(t.timestamp()) % (hours * 3600) and t not in stops]
    assert len(res.trades) and not extra


# ---- paper account

def cycle(raw, f, upto, db, s=FAST, minutes=20, px=None):
    part = {k: d.iloc[:upto] for k, d in raw.items()}
    now = part["AAA"].index[-1] + pd.Timedelta(minutes=minutes)
    px = px or {k: float(d["open"].iloc[upto]) for k, d in raw.items()}
    return run_cycle(s, part, f[f.index <= now], px, now, db)


def test_paper_matches_backtest_when_run_every_bar(tmp_path):
    raw = make_raw()
    f = make_funding(raw)
    db = tmp_path / "p.sqlite"
    for k in range(300, 340):
        out = cycle(raw, f, k, db)
        assert out["status"] == "ok"
    res = backtest(prepare({k: d.iloc[:340] for k, d in raw.items()}, f, FAST), FAST,
                   start=raw["AAA"].index[299])
    st = json.loads(sqlite3.connect(db).execute("SELECT payload FROM account").fetchone()[0])["account"]
    tr = res.trades[res.trades["time"] <= pd.Timestamp(out["bar"])]
    signed = np.where(tr["side"] == "buy", 1, -1) * tr["qty"]
    assert tr["time"].nunique() > 3
    for sym, q in signed.groupby(tr["symbol"]).sum().items():
        assert st["qty"][sym] == pytest.approx(q, abs=1e-9)
    assert st["costs_paid"] == pytest.approx(res.account.costs_paid - (
        res.trades[res.trades["time"] > pd.Timestamp(out["bar"])]["fee"].sum()), rel=1e-6)


def test_rerun_on_the_same_bar_does_not_trade_again(tmp_path):
    raw = make_raw()
    f = make_funding(raw)
    first = cycle(raw, f, 300, tmp_path / "paper.sqlite")
    again = cycle(raw, f, 300, tmp_path / "paper.sqlite", minutes=60)
    assert first["fills"] and not again["fills"]
    assert again["funding_paid"] == first["funding_paid"]
    seen = view(tmp_path)
    assert len(seen["equity"]) == 2 and len(seen["fills"]) == len(first["fills"])


def test_missed_days_pay_funding_but_make_one_decision(tmp_path):
    raw = make_raw()
    f = make_funding(raw, 0.001)
    db = tmp_path / "p.sqlite"
    cycle(raw, f, 300, db)
    out = cycle(raw, f, 305, db)
    assert out["funding_paid"] != 0
    assert len({x["symbol"] for x in out["fills"]}) == len(out["fills"])


def test_stale_data_and_missing_price_change_nothing(tmp_path):
    raw = make_raw()
    f = make_funding(raw)
    db = tmp_path / "p.sqlite"
    cycle(raw, f, 300, db)
    before = sqlite3.connect(db).execute("SELECT payload FROM account").fetchone()
    assert cycle(raw, f, 301, db, minutes=60 * 24 * 3)["status"] == "stale"
    assert cycle(raw, f, 301, db, px={"CCC": 1.0})["status"] == "error"
    assert sqlite3.connect(db).execute("SELECT payload FROM account").fetchone() == before
