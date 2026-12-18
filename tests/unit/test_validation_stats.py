import math

import numpy as np
import pytest

from quantbot.validation.bootstrap import bootstrap_ci
from quantbot.validation.metrics import max_drawdown, summarize, sharpe_per_bar, annualized_sharpe
from quantbot.validation.pbo import pbo_cscv
from quantbot.validation.psr_dsr import (
    dsr, expected_max_sharpe, min_track_record_length, psr, psr_from_returns,
)
from quantbot.validation.trials_log import TrialsLog
from quantbot.validation.walkforward import preregistered_split, walk_forward_folds


def test_psr_symmetry_and_normal_case():
    assert psr(0.1, 0.1, 500) == pytest.approx(0.5)
    # normal returns: denominator sqrt(1 + SR^2/2)
    sr, T = 0.1, 252
    expected = 0.5 * (1 + math.erf(sr * math.sqrt(T - 1) / math.sqrt(1 + sr**2 / 2) / math.sqrt(2)))
    assert psr(sr, 0.0, T) == pytest.approx(expected, abs=1e-12)


def test_psr_penalizes_negative_skew_fat_tails():
    assert psr(0.1, 0.0, 252, skew=-2, kurt_raw=10) < psr(0.1, 0.0, 252)


def test_dsr_decreases_with_trials():
    vals = [dsr(0.1, 1000, 0.002, n) for n in [1, 2, 10, 100, 1000]]
    assert all(a > b for a, b in zip(vals, vals[1:]))
    assert dsr(0.1, 1000, 0.002, 1) == pytest.approx(psr(0.1, 0.0, 1000))


def test_expected_max_sharpe_grows_with_n():
    assert expected_max_sharpe(0.01, 10) < expected_max_sharpe(0.01, 100)


def test_mintrl_consistent_with_psr():
    sr, alpha = 0.08, 0.05
    n = min_track_record_length(sr, 0.0, alpha=alpha)
    assert psr(sr, 0.0, int(math.ceil(n))) >= 1 - alpha - 1e-9


def test_psr_from_returns_matches_manual():
    rng = np.random.default_rng(0)
    r = 0.001 + 0.01 * rng.standard_normal(1000)
    assert 0 <= psr_from_returns(r) <= 1


def test_metrics_basic():
    r = np.array([0.1, -0.5, 0.2])
    assert max_drawdown(r) == pytest.approx(0.5)
    s = summarize(__import__("pandas").Series(np.r_[r, r, r]), A=365)
    assert s["max_drawdown"] >= 0.5
    assert annualized_sharpe(r, 365) == pytest.approx(sharpe_per_bar(r) * math.sqrt(365))


def test_walk_forward_no_overlap_with_embargo():
    folds = walk_forward_folds(3000, train_len=730, test_len=120, embargo=90)
    assert folds
    for f in folds:
        assert f.test_start - f.train_end - 1 == 90
    for a, b in zip(folds, folds[1:]):
        assert b.test_start == a.test_end + 1  # contiguous, non-overlapping
    anchored = walk_forward_folds(3000, 730, 120, 90, scheme="anchored")
    assert all(f.train_start == 0 for f in anchored)


def test_preregistered_split():
    s = preregistered_split(1000, 0.2, embargo=10)
    assert s.holdout_start == 800 and s.research_end == 789


def test_trials_log_append_only(tmp_path):
    log = TrialsLog(tmp_path / "trials.csv")
    log.append(config_hash="a", params={"x": 1}, dataset_range="r", sharpe_per_bar=0.05, n_obs=10)
    log.append(config_hash="b", params={"x": 2}, dataset_range="r", sharpe_per_bar=0.04, n_obs=10)
    assert log.verify() and log.n_trials() == 2
    text = log.path.read_text().replace("0.05", "0.09")
    log.path.write_text(text)
    assert not log.verify()
    with pytest.raises(RuntimeError):
        log.append(config_hash="c", params={}, dataset_range="r", sharpe_per_bar=0, n_obs=1)


def test_pbo_noise_vs_signal():
    rng = np.random.default_rng(1)
    noise = 0.01 * rng.standard_normal((1600, 20))
    assert 0.2 < pbo_cscv(noise, S=10)["pbo"] < 0.8  # pure noise: ~0.5
    signal = noise.copy()
    signal[:, 0] += 0.004  # one genuinely better strategy
    assert pbo_cscv(signal, S=10)["pbo"] < 0.1


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(2)
    r = 0.001 + 0.02 * rng.standard_normal(800)
    lo, hi = bootstrap_ci(r, n_boot=300)
    assert lo < sharpe_per_bar(r) < hi
    assert bootstrap_ci(r, n_boot=300) == (lo, hi)  # deterministic with seed


def test_dsr_matches_published_example():
    """Bailey & Lopez de Prado (2014) worked example: annual SR 2.5 over 1250 days,
    annual variance of trial Sharpes 0.5, skew -3, raw kurtosis 10."""
    sr = 2.5 / math.sqrt(250)
    v = 0.5 / 250
    assert expected_max_sharpe(v, 100) == pytest.approx(0.113172, abs=1e-6)
    assert dsr(sr, 1250, v, 100, skew=-3, kurt_raw=10) == pytest.approx(0.900397, abs=1e-5)
    assert dsr(sr, 1250, v, 46, skew=-3, kurt_raw=10) == pytest.approx(0.9505, abs=1e-4)


def test_haircut_sharpe_matches_harvey_liu_example():
    """Harvey & Liu (2015): T=240 months, annual SR 0.75, N=200 -> p_S~0.0008, p_M~0.15, SR~0.32."""
    from quantbot.validation.psr_dsr import haircut_sharpe
    out = haircut_sharpe(0.75 / math.sqrt(12), 240, 200, 12)
    assert out["p_single"] == pytest.approx(0.0008, abs=2e-4)
    assert out["p_multiple"] == pytest.approx(0.15, abs=0.02)
    assert out["haircut_sr_ann"] == pytest.approx(0.32, abs=0.02)
    assert haircut_sharpe(0.75 / math.sqrt(12), 240, 1, 12)["haircut_sr_ann"] == pytest.approx(0.75)


def test_gates_and_signature():
    from quantbot.validation.gates import evaluate_g1, evaluate_g2, verify_signature
    m = dict(sharpe=0.8, sharpe_vt=0.6, mdd=0.2, mdd_vt=0.3, sharpe_null=0.3, sharpe_2x=0.5,
             max_year_pnl_share=0.4, max_asset_pnl_share=0.45)
    rep = evaluate_g1(m)
    assert rep.passed
    doc = rep.signed()
    assert verify_signature(doc)
    doc["passed"] = False
    assert not verify_signature(doc)
    assert not evaluate_g1({**m, "sharpe": 0.55}).passed  # below VT, no signed trade-off
    g2 = dict(oos_sharpe=0.6, wfe=0.7, dsr=0.97, pbo=0.2, n_variants=12, mintrl=300, oos_len=900,
              oos_mdd=0.2, ret_2x=0.1, n_trials=12, trial_budget=45)
    assert not evaluate_g2(g2).passed  # PBO 0.2 > 0.05
    assert evaluate_g2({**g2, "pbo": 0.01}).passed
    assert evaluate_g2({**g2, "n_variants": 5}).passed  # PBO not gated below 10 variants


def test_holdout_touched_once(tmp_path):
    from quantbot.validation.gates import HoldoutAccessError, HoldoutGuard
    g = HoldoutGuard(tmp_path / "holdout.json")
    w = "bitstamp|1d|holdout>=2024-07-06"
    g.request(w, "cfg", "G3 evaluation")
    with pytest.raises(HoldoutAccessError):
        g.request(w, "cfg", "second look after a data refresh")
    g.request("bitstamp|1d|holdout>=2027-01-01", "cfg", "new unseen window")  # only a new window is allowed
    assert g.accesses(w) == 1
