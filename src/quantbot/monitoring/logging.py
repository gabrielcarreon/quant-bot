"""Structured logging with secret redaction.

Any environment variable whose NAME looks secret (KEY, SECRET, TOKEN, PASSWORD, PASSPHRASE)
has its VALUE replaced by [REDACTED] in every log record.
"""
from __future__ import annotations

import json
import logging
import os
import re

SECRET_NAME = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSPHRASE)", re.IGNORECASE)


def secret_values() -> list[str]:
    vals = [v for k, v in os.environ.items() if SECRET_NAME.search(k) and v and len(v) >= 4]
    return sorted(set(vals), key=len, reverse=True)


def redact(text: str) -> str:
    for v in secret_values():
        text = text.replace(v, "[REDACTED]")
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        return redact(json.dumps(payload, default=str))


def get_logger(name: str = "quantbot") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(RedactingFormatter())
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger
