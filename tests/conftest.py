import numpy as np
import pandas as pd
import pytest


def make_bars(n=400, seed=0, start="2020-01-02", drift=0.0005, vol=0.03, price0=100.0):
    """Deterministic synthetic daily OHLCV indexed by UTC close time."""
    rng = np.random.default_rng(seed)
    r = drift + vol * rng.standard_normal(n)
    close = price0 * np.exp(np.cumsum(r))
    open_ = np.concatenate([[price0], close[:-1]])
    spread = np.abs(rng.standard_normal(n)) * vol * 0.5
    high = np.maximum(open_, close) * np.exp(spread)
    low = np.minimum(open_, close) * np.exp(-spread)
    vol_ = 1000 + rng.random(n) * 100
    idx = pd.date_range(start, periods=n, freq="1D", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": vol_, "quote_volume": vol_ * close}, index=idx)


@pytest.fixture
def bars():
    return make_bars()
