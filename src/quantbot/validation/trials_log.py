"""Section 4.3: append-only, hash-chained trials log.

Every row stores sha256(prev_hash + row payload). Editing or deleting any earlier
row breaks the chain, which `verify` detects.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["timestamp_utc", "git_commit", "config_hash", "params_json", "dataset_range",
          "sharpe_per_bar", "n_obs", "note", "prev_hash", "hash"]
GENESIS = "0" * 64


def _row_hash(prev: str, payload: dict) -> str:
    body = json.dumps({k: payload[k] for k in FIELDS[:-2]}, sort_keys=True, default=str)
    return hashlib.sha256((prev + body).encode()).hexdigest()


class TrialsLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def verify(self) -> bool:
        prev = GENESIS
        for row in self.rows():
            if row["prev_hash"] != prev or _row_hash(prev, row) != row["hash"]:
                return False
            prev = row["hash"]
        return True

    def append(self, *, config_hash: str, params: dict, dataset_range: str,
               sharpe_per_bar: float, n_obs: int, git_commit: str = "nogit", note: str = "") -> dict:
        if not self.verify():
            raise RuntimeError("trials log hash chain broken: refusing to append")
        rows = self.rows()
        prev = rows[-1]["hash"] if rows else GENESIS
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "config_hash": config_hash,
            "params_json": json.dumps(params, sort_keys=True, default=str),
            "dataset_range": dataset_range,
            "sharpe_per_bar": repr(float(sharpe_per_bar)),
            "n_obs": str(int(n_obs)),
            "note": note,
            "prev_hash": prev,
        }
        row["hash"] = _row_hash(prev, row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    def n_trials(self) -> int:
        return len(self.rows())

    def sharpes(self) -> list[float]:
        return [float(r["sharpe_per_bar"]) for r in self.rows()]
