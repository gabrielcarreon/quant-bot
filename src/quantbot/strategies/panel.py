"""Wide (time x symbol) panel built from per-symbol cleaned bars."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.universe import eligibility


@dataclass
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    is_filled: pd.DataFrame
    tradable: pd.DataFrame
    eligible: pd.DataFrame

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    def truncate(self, end) -> "Panel":
        return Panel(*(getattr(self, f).loc[:end] for f in
                       ["open", "high", "low", "close", "is_filled", "tradable", "eligible"]))


def build_panel(cleaned: dict[str, pd.DataFrame], v_min: float, l_min: int,
                vol_window: int = 30) -> Panel:
    syms = sorted(cleaned)
    def wide(col, fill=None):
        df = pd.DataFrame({s: cleaned[s][col] for s in syms}).sort_index()
        return df if fill is None else df.fillna(fill).astype(bool)
    el = eligibility(cleaned, v_min=v_min, l_min=l_min, vol_window=vol_window)
    close = wide("close")
    return Panel(open=wide("open"), high=wide("high"), low=wide("low"), close=close,
                 is_filled=wide("is_filled", False), tradable=wide("tradable", False),
                 eligible=el.reindex(index=close.index, columns=syms).fillna(False).astype(bool))
