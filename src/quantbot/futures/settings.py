"""Owner-adjustable settings for the futures bot, and their translation into engine parameters.

Aggressiveness changes position size only. Time settings are in days or hours, never in bars, so
changing the candle size does not silently change the length of the trend being followed.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from ..config import CONFIG_DIR

SETTINGS_PATH = CONFIG_DIR / "futures.yaml"
SYMBOLS = ["BTC", "ETH", "XRP", "LTC", "BCH", "LINK", "XLM", "ADA", "SOL", "DOGE"]

TIMEFRAME_HOURS = {"1h": 1, "4h": 4, "1d": 24}
SPEEDS = {  # trend horizons in days
    "fast": (7, 14, 28, 56, 112),
    "normal": (14, 28, 56, 112, 224),
    "slow": (28, 56, 112, 224, 336),
}
REBALANCE_HOURS = (1, 4, 8, 12, 24, 72, 168)
DIRECTIONS = ("both", "long_only", "short_only")

# level: (annual volatility target, max position value / equity, kill-switch drawdown)
LEVELS = {
    1: (0.10, 0.50, 0.15), 2: (0.15, 0.75, 0.22), 3: (0.20, 1.00, 0.30), 4: (0.30, 1.50, 0.35),
    5: (0.40, 2.00, 0.40), 6: (0.55, 2.50, 0.45), 7: (0.70, 3.00, 0.50), 8: (0.90, 3.50, 0.55),
    9: (1.15, 4.25, 0.60), 10: (1.50, 5.00, 0.65),
}


@dataclass(frozen=True)
class Settings:
    aggressiveness: int = 3
    timeframe: str = "1d"
    trend_speed: str = "normal"
    rebalance_hours: int = 24
    direction: str = "both"

    def __post_init__(self):
        a = self.aggressiveness
        if isinstance(a, bool) or not isinstance(a, int) or a not in LEVELS:
            raise ValueError("aggressiveness must be a whole number from 1 to 10")
        if self.timeframe not in TIMEFRAME_HOURS:
            raise ValueError(f"timeframe must be one of {', '.join(TIMEFRAME_HOURS)}")
        if self.trend_speed not in SPEEDS:
            raise ValueError(f"trend_speed must be one of {', '.join(SPEEDS)}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}")
        if isinstance(self.rebalance_hours, bool) or self.rebalance_hours not in REBALANCE_HOURS:
            raise ValueError(f"rebalance_hours must be one of {', '.join(map(str, REBALANCE_HOURS))}")
        if self.rebalance_hours % TIMEFRAME_HOURS[self.timeframe]:
            raise ValueError(f"rebalance_hours must be a multiple of the {self.timeframe} candle size")

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        if not isinstance(d, dict):
            raise ValueError("settings must be a set of names and values")
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown setting: {', '.join(sorted(unknown))}")
        return cls(**d)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def bars_per_day(self) -> int:
        return 24 // TIMEFRAME_HOURS[self.timeframe]


def load_settings(path: str | Path = SETTINGS_PATH) -> Settings:
    return Settings.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def save_settings(s: Settings, path: str | Path = SETTINGS_PATH) -> None:
    text = f"""# Futures bot settings (paper trading only). Edit here or on the dashboard's futures page.
# The paper bot uses new values from its next run.

aggressiveness: {s.aggressiveness}      # 1 (calm) to 10 (extreme); changes position size only
timeframe: {s.timeframe}          # candle size: 1h, 4h or 1d
trend_speed: {s.trend_speed}    # fast, normal or slow
rebalance_hours: {s.rebalance_hours}    # hours between decisions: {", ".join(map(str, REBALANCE_HOURS))}
direction: {s.direction}        # both, long_only or short_only
"""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class RiskSettings:
    sigma_target: float
    max_leverage: float
    w_max: float
    dd_max: float
    dd1: float
    dd2: float
    g_min: float
    day_loss: float
    delta: float
    k_stop: float
    max_positions: int = 5
    port_vol_tolerance: float = 1.25
    s_entry: float = 0.10
    maintenance: float = 0.02
    min_notional: float = 10.0


FEE, SPREAD, SLIPPAGE = 0.0005, 0.0002, 0.0005


def risk_settings(s: Settings) -> RiskSettings:
    vol, lev, dd = LEVELS[s.aggressiveness]
    c_side = FEE + SPREAD / 2 + SLIPPAGE
    return RiskSettings(
        sigma_target=vol, max_leverage=lev, w_max=0.35 * lev, dd_max=dd, dd1=dd / 3, dd2=dd * 5 / 6,
        g_min=0.25, day_loss=max(0.03, 3 * vol / math.sqrt(365)),
        # The no-trade band scales with size, so aggressiveness does not change how often it trades.
        delta=max(0.02, 10 * c_side) * vol / 0.20,
        # ATR is measured on one candle; sqrt(bars per day) converts the stop to daily distance.
        k_stop=3.0 * math.sqrt(s.bars_per_day))


def engine_config(s: Settings) -> dict:
    """Parameters for the shared Engine 1 feature code, converted from days to bars."""
    b = s.bars_per_day
    horizons = [d * b for d in SPEEDS[s.trend_speed]]
    return {
        "cleaning": {"freq": {"1h": "1h", "4h": "4h", "1d": "1D"}[s.timeframe], "g_max": 2,
                     "w_warm": 30 * b, "outlier_k": 10.0, "outlier_window": 90},
        "universe": {"v_min_quote": 10_000_000 / b, "vol_window": 30 * b, "warmup": 30 * b},
        "volatility": {"halflife": 30 * b, "init_window": 30 * b, "floor_quantile": 0.05,
                       "floor_min_periods": 60 * b, "use_range_estimator": True},
        "signal": {"horizons": horizons, "alpha_xsec": 0.0, "xsec_max_h": 28 * b},
        "regime": {"enabled": True, "short_halflife": 10 * b, "long_halflife": 90 * b, "m_min": 0.25},
        "risk": {"atr_n": 14 * b},
    }
