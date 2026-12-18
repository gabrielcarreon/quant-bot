import numpy as np
import pandas as pd
import pytest

from quantbot.data.cleaning import CleaningParams, clean_bars, ohlc_valid
from quantbot.data.storage import load_bars, save_bars
from quantbot.data.universe import eligibility
from tests.conftest import make_bars


def test_ohlc_validity_flags_bad_bar(bars):
    bad = bars.copy()
    bad.iloc[5, bad.columns.get_loc("high")] = bad["low"].iloc[5] * 0.5
    bad.iloc[6, bad.columns.get_loc("close")] = -1
    ok = ohlc_valid(bad)
    assert not ok.iloc[5] and not ok.iloc[6] and ok.drop(ok.index[[5, 6]]).all()


def test_duplicates_keep_last(bars):
    dup = pd.concat([bars.iloc[:10], bars.iloc[[9]].assign(close=bars["close"].iloc[9] * 1.0001)])
    out, rep = clean_bars(dup, "X")
    assert rep.n_duplicates == 1
    assert out["close"].iloc[9] == pytest.approx(bars["close"].iloc[9] * 1.0001)


def test_short_gap_forward_filled_and_flagged(bars):
    gapped = bars.drop(bars.index[[50, 51]])
    out, rep = clean_bars(gapped, "X", CleaningParams(g_max=2))
    assert rep.n_filled == 2
    assert out["is_filled"].iloc[50] and out["is_filled"].iloc[51]
    prev = bars["close"].iloc[49]
    for c in ["open", "high", "low", "close"]:
        assert out[c].iloc[50] == prev and out[c].iloc[51] == prev
    assert out["volume"].iloc[50] == 0


def test_gap_fill_never_uses_future(bars):
    """Filled values must be identical whether or not later data exists."""
    gapped = bars.drop(bars.index[[100, 101]])
    full, _ = clean_bars(gapped, "X")
    trunc, _ = clean_bars(gapped.iloc[:102], "X")  # ends right after the gap
    pd.testing.assert_series_equal(full["close"].iloc[:101], trunc["close"].iloc[:101])


def test_long_gap_marks_untradable_until_warm(bars):
    gapped = bars.drop(bars.index[100:105])  # 5-bar gap > g_max
    out, rep = clean_bars(gapped, "X", CleaningParams(g_max=2, w_warm=10))
    # causal rule: first g_max missing bars are filled, the rest are a long gap
    assert rep.n_filled == 2 and rep.n_long_gap_bars == 3
    assert out["is_filled"].iloc[100:102].all() and not out["is_valid"].iloc[102:105].any()
    assert not out["tradable"].iloc[100:114].any()  # filled bars are never tradable either
    assert out["tradable"].iloc[114]  # 10th real bar after gap
    assert out["tradable"].iloc[:100].all()


def test_outliers_flagged_not_deleted(bars):
    spiky = bars.copy()
    spiky.iloc[200, :4] = spiky.iloc[200, :4] * 3.0
    spiky.iloc[200, spiky.columns.get_loc("open")] = spiky["close"].iloc[199]
    spiky.iloc[200, spiky.columns.get_loc("low")] = spiky["close"].iloc[199] * 0.99
    out, rep = clean_bars(spiky, "X")
    assert out["is_outlier"].iloc[200]
    assert out["close"].iloc[200] == spiky["close"].iloc[200]


def test_requires_utc_index(bars):
    with pytest.raises(ValueError):
        clean_bars(bars.tz_localize(None), "X")


def test_universe_uses_only_past(bars):
    a, _ = clean_bars(bars, "A")
    b, _ = clean_bars(make_bars(seed=1, start="2020-06-01", n=200), "B")
    el = eligibility({"A": a, "B": b}, v_min=0, l_min=60)
    assert not el.loc[:"2020-07-29", "B"].any()  # B listed 2020-06-01, needs 60 bars
    assert el.loc[b.index[-1], "B"]
    # truncation invariance
    for cut in ["2020-07-15", "2020-08-20", "2020-10-01"]:
        el_trunc = eligibility({"A": a.loc[:cut], "B": b.loc[:cut]}, v_min=0, l_min=60)
        pd.testing.assert_frame_equal(el.loc[:cut], el_trunc, check_freq=False)


def test_liquidity_filter(bars):
    a, _ = clean_bars(bars, "A")
    el = eligibility({"A": a}, v_min=1e12, l_min=10)
    assert not el["A"].any()


def test_storage_roundtrip(tmp_path, bars):
    db = tmp_path / "t.sqlite"
    save_bars(db, "v", "AAA/USDT", "1d", bars)
    save_bars(db, "v", "AAA/USDT", "1d", bars)  # idempotent overwrite
    back = load_bars(db, "v", "AAA/USDT", "1d")
    assert len(back) == len(bars)
    np.testing.assert_allclose(back["close"].to_numpy(), bars["close"].to_numpy())


def test_gap_classification_is_causal(bars):
    """How bar 100 is treated must not depend on whether the gap later turns out long."""
    short, _ = clean_bars(bars.drop(bars.index[[100, 101]]), "X")
    long_, _ = clean_bars(bars.drop(bars.index[100:105]), "X")
    for col in ["is_filled", "is_valid", "tradable", "close"]:
        assert short[col].iloc[100] == long_[col].iloc[100], col


def test_filled_bars_not_tradable(bars):
    out, _ = clean_bars(bars.drop(bars.index[[50]]), "X")
    assert out["is_filled"].iloc[50] and not out["tradable"].iloc[50] and out["tradable"].iloc[51]
