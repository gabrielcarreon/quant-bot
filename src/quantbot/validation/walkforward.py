"""Section 4.4: walk-forward splits with embargo, and the pre-registered data split."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int  # inclusive
    test_start: int
    test_end: int  # inclusive

    @property
    def train(self) -> range:
        return range(self.train_start, self.train_end + 1)

    @property
    def test(self) -> range:
        return range(self.test_start, self.test_end + 1)


def walk_forward_folds(
    n: int,
    train_len: int,
    test_len: int,
    embargo: int,
    scheme: str = "rolling",
    step: int | None = None,
    start: int = 0,
) -> list[Fold]:
    """Indices are bar positions in [start, n). Train [a, t_k], test (t_k+E, t_k+E+L_test].

    Guarantees: test segments contiguous, non-overlapping, and separated from their
    training window by `embargo` bars.
    """
    if scheme not in {"rolling", "anchored"}:
        raise ValueError("scheme must be rolling or anchored")
    step = step or test_len
    folds: list[Fold] = []
    t_k = start + train_len - 1
    while True:
        ts = t_k + embargo + 1
        te = ts + test_len - 1
        if te >= n:
            break
        tr_s = start if scheme == "anchored" else t_k - train_len + 1
        folds.append(Fold(tr_s, t_k, ts, te))
        t_k += step
    return folds


@dataclass(frozen=True)
class DataSplit:
    research_end: int  # inclusive; walk-forward lives in [0, research_end]
    holdout_start: int  # final holdout [holdout_start, n)


def preregistered_split(n: int, holdout_frac: float = 0.2, embargo: int = 0) -> DataSplit:
    """Final holdout = last `holdout_frac` of bars; an embargo gap separates it from research data."""
    h0 = int(round(n * (1.0 - holdout_frac)))
    return DataSplit(research_end=h0 - embargo - 1, holdout_start=h0)
