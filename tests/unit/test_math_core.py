import math

import numpy as np
import pandas as pd
import pytest

from quantbot.math_core.returns import log_returns
from quantbot.math_core.stats import robust_z
from quantbot.math_core.volatility import (
    annualization_factor, ewma_recursion, ewma_variance, garman_klass_bar_variance,
    lambda_from_halflife, sizing_volatility,
)


def test_lambda_halflife():
    assert lambda_from_halflife(30) == pytest.approx(0.97716, abs=1e-5)
    assert lambda_from_halflife(1) == pytest.approx(0.5)


def test_ewma_matches_explicit_weighted_sum():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(200) ** 2
    lam, w0 = 0.94, 30
    out = ewma_recursion(x, lam, w0)
    t0 = w0 - 1
    v0 = x[:w0].mean()
    for t in [t0, t0 + 1, 100, 199]:
        k = np.arange(t0 + 1, t + 1)
        explicit = lam ** (t - t0) * v0 + (1 - lam) * np.sum(lam ** (t - k) * x[k])
        assert out[t] == pytest.approx(explicit, rel=0, abs=1e-12)
    assert np.isnan(out[: t0]).all()


def test_ewma_skip_carries_state():
    x = np.ones(50)
    skip = np.zeros(50, bool)
    skip[40] = True
    x2 = x.copy()
    x2[40] = 1e6
    a = ewma_recursion(x2, 0.9, 10, skip)
    assert a[40] == a[39]


def test_gk_hand_example():
    o, h, l, c = 100.0, 110.0, 95.0, 105.0
    expected = 0.5 * math.log(h / l) ** 2 - (2 * math.log(2) - 1) * math.log(c / o) ** 2
    got = garman_klass_bar_variance(pd.Series([o]), pd.Series([h]), pd.Series([l]), pd.Series([c]))
    assert got.iloc[0] == pytest.approx(expected, abs=1e-15)


def test_annualization():
    assert annualization_factor("crypto", "1d") == 365
    assert annualization_factor("crypto", "4h") == 2190
    assert annualization_factor("equity", "1d") == 252
    with pytest.raises(ValueError):
        annualization_factor("fx", "1m")


def test_scale_invariance_of_vol(bars):
    r1 = log_returns(bars["close"])
    r2 = log_returns(bars["close"] * 37.5)
    np.testing.assert_allclose(ewma_variance(r1, 30).to_numpy(), ewma_variance(r2, 30).to_numpy(),
                               rtol=1e-10, equal_nan=True)


def test_vol_truncation_invariance(bars):
    r = log_returns(bars["close"])
    full = ewma_variance(r, 30)
    for cut in [40, 120, 333]:
        part = ewma_variance(r.iloc[:cut], 30)
        pd.testing.assert_series_equal(full.iloc[:cut], part)


def test_sizing_vol_floor_point_in_time(bars):
    r = log_returns(bars["close"])
    v = ewma_variance(r, 30)
    s_full = sizing_volatility(v, None)
    s_part = sizing_volatility(v.iloc[:200], None)
    pd.testing.assert_series_equal(s_full.iloc[:200], s_part)
    assert (s_full.dropna() > 0).all()


def test_robust_z_degenerate_is_zero():
    assert np.all(robust_z(np.array([1.0, 1.0, 1.0, 1.0])) == 0)
    z = robust_z(np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert z[-1] > 3
