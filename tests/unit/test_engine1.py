"""Phase 1 and Phase 2 tests: signals, sizing, band, risk, backtester invariants."""
import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from quantbot.backtest.costs import CostModel
from quantbot.backtest.engine import Backtester
from quantbot.backtest.runner import run_engine1
from quantbot.config import load_config
from quantbot.data.cleaning import clean_bars
from quantbot.math_core.volatility import rogers_satchell_bar_variance, wilder_atr
from quantbot.portfolio.rebalance import band_rebalance, band_width
from quantbot.portfolio.sizing import apply_hysteresis, select_top, target_weights
from quantbot.risk.limits import RiskParams, r1_trailing_stop, r3_multiplier
from quantbot.strategies.panel import build_panel
from quantbot.strategies.tsmom import compute_features
from tests.conftest import make_bars

A = 365


def small_cfg(**over):
    cfg = load_config()
    cfg["signal"]["horizons"] = [10, 20, 40]
    cfg["universe"]["warmup"] = 10
    cfg["volatility"]["floor_min_periods"] = 30
    for path, v in over.items():
        d = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = v
    return cfg


def make_panel(n=500, k=4, seed=0, cfg=None, drifts=None):
    cfg = cfg or small_cfg()
    cleaned = {}
    names = ["BTC/USD", "ETH/USD", "LTC/USD", "XRP/USD", "ADA/USD", "SOL/USD"][:k]
    for j, s in enumerate(names):
        d = drifts[j] if drifts else 0.001 * (j - 1)
        cleaned[s], _ = clean_bars(make_bars(n=n, seed=seed + j, drift=d, vol=0.03), s)
    l_min = max(cfg["signal"]["horizons"]) + cfg["universe"]["warmup"]
    return build_panel(cleaned, v_min=0, l_min=l_min), cfg


# ---------------- Phase 1: signals -----------------

def test_signal_bounds():
    panel, cfg = make_panel()
    f = compute_features(panel, cfg, A)
    v = f.s_ts.to_numpy()
    v = v[np.isfinite(v)]
    assert v.size and (v > -1).all() and (v < 1).all()


def test_lookahead_invariance_features():
    panel, cfg = make_panel(n=300)
    full = compute_features(panel, cfg, A)
    for cut in [120, 200, 260]:
        end = panel.index[cut]
        part = compute_features(panel.truncate(end), cfg, A)
        pd.testing.assert_frame_equal(full.score.loc[:end], part.score, check_freq=False)
        pd.testing.assert_frame_equal(full.sigma_bar.loc[:end], part.sigma_bar, check_freq=False)


@settings(max_examples=15, deadline=None)
@given(cut=st.integers(min_value=60, max_value=299))
def test_lookahead_invariance_property(cut):
    panel, cfg = make_panel(n=300, k=3)
    full = compute_features(panel, cfg, A).score
    part = compute_features(panel.truncate(panel.index[cut]), cfg, A).score
    pd.testing.assert_frame_equal(full.iloc[: cut + 1], part, check_freq=False)


def test_scale_invariance_of_signals():
    cfg = small_cfg()
    a, _ = clean_bars(make_bars(n=300, seed=1), "BTC/USD")
    b = a.copy()
    for c in ["open", "high", "low", "close"]:
        b[c] = b[c] * 123.4
    pa = build_panel({"BTC/USD": a}, 0, 50)
    pb = build_panel({"BTC/USD": b}, 0, 50)
    fa, fb = compute_features(pa, cfg, A), compute_features(pb, cfg, A)
    np.testing.assert_allclose(fa.score.to_numpy(), fb.score.to_numpy(), atol=1e-10, equal_nan=True)


def test_time_shift_invariance():
    """Prepending history leaves signals unchanged once warm-up is complete
    (only the expanding vol floor differs, so compare with the floor disabled)."""
    cfg = small_cfg(**{"volatility.floor_quantile": 0.0})
    bars = make_bars(n=400, seed=5)
    a, _ = clean_bars(bars, "BTC/USD")
    b, _ = clean_bars(bars.iloc[100:], "BTC/USD")
    fa = compute_features(build_panel({"BTC/USD": a}, 0, 50), cfg, A).score
    fb = compute_features(build_panel({"BTC/USD": b}, 0, 50), cfg, A).score
    # EWMA initial condition decays as lambda^k; compare far from the start.
    tail = fb.index[-50:]
    np.testing.assert_allclose(fa.loc[tail].to_numpy(), fb.loc[tail].to_numpy(), atol=1e-3)


def test_rogers_satchell_hand_example():
    o, h, l, c = 100.0, 110.0, 95.0, 105.0
    exp = math.log(h / c) * math.log(h / o) + math.log(l / c) * math.log(l / o)
    got = rogers_satchell_bar_variance(*(pd.Series([x]) for x in (o, h, l, c)))
    assert got.iloc[0] == pytest.approx(exp, abs=1e-15)


def test_wilder_atr_definition():
    h = pd.Series([10, 11, 12, 11, 13, 14.0])
    l = pd.Series([9, 10, 10, 10, 11, 12.0])
    c = pd.Series([9.5, 10.5, 11, 10.5, 12.5, 13.0])
    atr = wilder_atr(h, l, c, n=3)
    tr = [max(11 - 10, abs(11 - 9.5), abs(10 - 9.5)), max(2, abs(12 - 10.5), abs(10 - 10.5)),
          max(1, abs(11 - 11), abs(10 - 11))]
    assert atr.iloc[3] == pytest.approx(np.mean(tr))
    tr4 = max(2, abs(13 - 10.5), abs(11 - 10.5))
    assert atr.iloc[4] == pytest.approx(np.mean(tr) + (tr4 - np.mean(tr)) / 3)


# ---------------- Phase 2: portfolio and band -----------------

def test_hysteresis():
    S = np.array([0.05, 0.05, 0.2, -0.1, np.nan])
    held = np.array([True, False, False, True, True])
    np.testing.assert_allclose(apply_hysteresis(S, held, 0.1), [0.05, 0.0, 0.2, 0.0, 0.0])


def test_select_top_deterministic():
    s = np.array([0.5, 0.5, 0.2, 0.9])
    out = select_top(s, 2, ["B", "A", "C", "D"])
    assert out[3] == 0.9 and out[1] == 0.5 and out[0] == 0 and out[2] == 0


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(-1, 1), min_size=1, max_size=8),
       st.lists(st.floats(0.05, 3.0), min_size=8, max_size=8),
       st.floats(0.25, 1.0), st.floats(0.05, 2.0))
def test_no_leverage_long_only_property(scores, vols, regime, target):
    s = np.maximum(np.array(scores), 0)
    sig = np.array(vols[: len(scores)])
    w = target_weights(s, sig, regime, target, 0.35)
    assert (w >= 0).all() and w.sum() <= 1 + 1e-12 and (w <= 0.35 + 1e-12).all()


def test_portfolio_vol_check_scales_down():
    s = np.array([1.0, 1.0])
    sig = np.array([0.5, 0.5])
    cov = np.array([[0.25, 0.25], [0.25, 0.25]]) * 4  # perfectly correlated, vol 1.0
    w = target_weights(s, sig, 1.0, 0.2, 1.0, cov_ann=cov)
    port = math.sqrt(w @ cov @ w)
    assert port == pytest.approx(1.25 * 0.2)


def test_kelly_cap_only_when_kappa_given():
    s, sig = np.array([0.5]), np.array([0.4])
    assert target_weights(s, sig, 1, 0.2, 1.0)[0] == pytest.approx(0.25)
    assert target_weights(s, sig, 1, 0.2, 1.0, kelly_c=0.25, kappa=0.4)[0] == pytest.approx(0.125)


def test_band_moves_to_nearest_edge():
    d = 0.02
    # below band -> lower edge (v1 sign error would give 0.12)
    assert band_rebalance(np.array([0.10]), np.array([0.0]), d)[0] == pytest.approx(0.08)
    # above band -> upper edge
    assert band_rebalance(np.array([0.10]), np.array([0.20]), d)[0] == pytest.approx(0.12)
    # inside band -> no trade
    assert band_rebalance(np.array([0.10]), np.array([0.115]), d)[0] == pytest.approx(0.115)
    # exit to zero never blocked
    assert band_rebalance(np.array([0.0]), np.array([0.01]), d)[0] == 0.0
    # risk reduction bypasses band and goes all the way
    assert band_rebalance(np.array([0.10]), np.array([0.115]), d, risk_reduction=True)[0] == pytest.approx(0.10)
    # tiny target from cash: no entry
    assert band_rebalance(np.array([0.015]), np.array([0.0]), d)[0] == 0.0
    assert band_width(0.00225) == pytest.approx(0.0225)


def test_risk_functions():
    p = RiskParams()
    assert r3_multiplier(0.05, p) == 1.0
    assert r3_multiplier(0.175, p) == pytest.approx(0.5)
    assert r3_multiplier(0.40, p) == 0.25
    assert r1_trailing_stop(88.0, 100.0, 4.0, 3.0) and not r1_trailing_stop(92.0, 100.0, 3.0, 3.0)


# ---------------- Phase 2: backtester invariants -----------------

def run(panel, cfg, costs=None, scores=None, **kw):
    feats = compute_features(panel, cfg, A)
    from quantbot.strategies.regime import regime_multiplier
    reg = regime_multiplier(panel, cfg)
    bt = Backtester(cfg, A, costs)
    return bt.run(panel, feats.score if scores is None else scores, feats.sigma_ann, reg, feats.atr,
                  feats.log_ret, **kw), feats


def test_cash_fee_conservation():
    panel, cfg = make_panel(n=500)
    res, _ = run(panel, cfg, start=60)
    eq = res.equity.to_numpy()
    d_eq = np.diff(eq)
    expected = (res.market_pnl - res.fees - res.slippage).to_numpy()[1:]
    np.testing.assert_allclose(d_eq, expected, atol=1e-7)
    assert len(res.trades) > 0


def test_invariants_and_determinism():
    panel, cfg = make_panel(n=500)
    a, _ = run(panel, cfg, start=60)
    b, _ = run(panel, cfg, start=60)
    pd.testing.assert_series_equal(a.equity, b.equity)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    assert (a.weights.to_numpy() >= -1e-12).all()
    assert (a.exposure <= 1 + 1e-9).all()


def test_cost_monotonicity():
    panel, cfg = make_panel(n=500)
    base = CostModel.from_cfg(cfg)
    eqs = [run(panel, cfg, costs=base.scaled(k), start=60)[0].equity.iloc[-1] for k in [0, 1, 2, 3]]
    assert all(x >= y - 1e-9 for x, y in zip(eqs, eqs[1:]))


def test_zero_cost_constant_weight_equals_buy_and_hold():
    cfg = small_cfg(**{"sizing.w_max": 1.0, "sizing.sigma_target": 100.0, "regime.enabled": False,
                       "sizing.max_positions": 1, "risk.dd_max": 10.0, "risk.dd1": 9.0, "risk.dd2": 9.5,
                       "risk.loss_day_floor": 10.0, "risk.max_order_frac": 1.0,
                       "rebalance.delta_min": 0.0, "rebalance.k_delta": 0.0})
    a, _ = clean_bars(make_bars(n=200, seed=3), "BTC/USD")
    panel = build_panel({"BTC/USD": a}, 0, 0)
    scores = pd.DataFrame(1.0, index=panel.index, columns=panel.symbols)
    res, _ = run(panel, cfg, costs=CostModel(0, 0, 0), scores=scores, start=40, use_r1=False)
    entry = panel.open["BTC/USD"].iloc[41]
    expected = cfg["backtest"]["initial_equity"] * panel.close["BTC/USD"].iloc[-1] / entry
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-9)


def test_execution_lag_no_same_bar_profit():
    """A signal that perfectly knows bar t's own return must not earn it (fills at t+1 open).
    The same signal shifted one bar into the future WOULD profit: proves the test is sensitive."""
    cfg = small_cfg(**{"regime.enabled": False, "signal.s_entry": 0.0, "risk.dd_max": 10.0,
                       "risk.dd1": 9.0, "risk.dd2": 9.5, "risk.loss_day_floor": 10.0,
                       "rebalance.delta_min": 0.0, "rebalance.k_delta": 0.0})
    panel, _ = make_panel(n=600, k=1, cfg=cfg, drifts=[0.0])
    sym = panel.symbols[0]
    same_bar = (panel.close[sym] > panel.open[sym]).astype(float).to_frame(sym)
    next_bar = same_bar.shift(-1).fillna(0.0)
    c0 = CostModel(0, 0, 0)
    honest, _ = run(panel, cfg, costs=c0, scores=same_bar, start=60, use_r1=False)
    cheat, _ = run(panel, cfg, costs=c0, scores=next_bar, start=60, use_r1=False)
    assert cheat.equity.iloc[-1] > 5 * honest.equity.iloc[-1]
    r = honest.returns.to_numpy()
    t_stat = r.mean() / r.std(ddof=1) * math.sqrt(r.size)
    assert t_stat < 3.0


def test_kill_switch_halts_and_stays_halted():
    cfg = small_cfg(**{"regime.enabled": False, "risk.dd_max": 0.10, "sizing.w_max": 1.0,
                       "sizing.sigma_target": 5.0, "risk.max_order_frac": 1.0})
    bars = make_bars(n=400, seed=2, drift=0.004, vol=0.01)
    bars.iloc[300:, :4] = bars.iloc[300:, :4] * np.exp(-0.05 * np.arange(1, 101))[:, None]
    a, _ = clean_bars(bars, "BTC/USD")
    panel = build_panel({"BTC/USD": a}, 0, 50)
    res, _ = run(panel, cfg, start=60, use_r1=False)
    assert res.halted_at is not None
    assert "R4" in set(res.risk_events["rule"])
    after = res.weights.loc[res.halted_at:].iloc[2:]
    assert (after.to_numpy() == 0).all()


def test_stale_asset_keeps_position_without_orders():
    """R5: while an asset is untradable, its held position is kept and no orders are sent."""
    cfg = small_cfg(**{"regime.enabled": False})
    panel, _ = make_panel(n=500, k=2, cfg=cfg, drifts=[0.006, 0.006])
    sym = panel.symbols[0]
    base, _ = run(panel, cfg, start=60, use_r1=False)
    held = base.weights[sym] > 0.02
    assert held.any()
    a = held[held].index[len(held[held]) // 2]  # a bar where the asset is genuinely held
    b = panel.index[panel.index.get_loc(a) + 20]
    panel.tradable.loc[a:b, sym] = False
    res, _ = run(panel, cfg, start=60, use_r1=False)
    tr = res.trades
    window = tr[(tr["symbol"] == sym) & (tr["decision_time"].between(a, b))]
    assert window.empty
    assert (res.weights.loc[a:b, sym] > 0).all()


def test_engine_level_lookahead_with_gaps_and_listings():
    """Full pipeline (eligibility, regime, ATR, sizing, band, risk, execution): equity on any
    truncated panel equals the full-panel equity over the overlap."""
    cfg = small_cfg()
    cleaned = {}
    for j, (s, start) in enumerate([("BTC/USD", "2020-01-02"), ("ETH/USD", "2020-03-01"),
                                    ("LTC/USD", "2020-05-01")]):
        bars = make_bars(n=420, seed=10 + j, start=start, drift=0.002, vol=0.03)
        bars = bars.drop(bars.index[[150, 151]])          # short gap (filled)
        bars = bars.drop(bars.index[250:256])             # long gap (untradable)
        cleaned[s], _ = clean_bars(bars, s)
    panel = build_panel(cleaned, v_min=0, l_min=50)
    full = run_engine1(panel, cfg, benchmarks=False)
    s0 = full.strategy.equity.index[0]
    for cut in ["2020-08-15", "2020-11-01", "2021-01-20"]:
        part = run_engine1(panel.truncate(pd.Timestamp(cut, tz="UTC")), cfg, benchmarks=False,
                           start=int(panel.index.get_loc(s0)))
        common = part.strategy.equity.index
        pd.testing.assert_series_equal(full.strategy.equity.loc[common], part.strategy.equity,
                                       check_freq=False)


def test_run_engine1_with_benchmarks():
    panel, cfg = make_panel(n=500)
    out = run_engine1(panel, cfg)
    assert {"voltarget_bh", "hist_mean_null", "equal_weight_bh", "btc_bh", "cash"} <= set(out.benchmarks)
    assert len(out.strategy.returns) > 100
