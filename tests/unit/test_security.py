import logging
from pathlib import Path

import pytest

from quantbot.config import run_mode
from quantbot.monitoring.logging import RedactingFormatter, redact

ROOT = Path(__file__).resolve().parents[2]


def test_logs_redact_secret_env_values(monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER_API_SECRET", "sup3r-s3cret-value")
    assert "sup3r" not in redact("key=sup3r-s3cret-value")
    rec = logging.LogRecord("x", logging.INFO, "f", 1, "using %s", ("sup3r-s3cret-value",), None)
    assert "sup3r-s3cret-value" not in RedactingFormatter().format(rec)


def test_gitignore_contains_env():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in lines


def test_env_example_has_no_values():
    for line in (ROOT / ".env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            assert value == "" or name == "QUANTBOT_MODE"


def test_run_mode_refuses_live(monkeypatch):
    monkeypatch.setenv("QUANTBOT_MODE", "live")
    with pytest.raises(RuntimeError):
        run_mode()
    monkeypatch.setenv("QUANTBOT_MODE", "paper")
    assert run_mode() == "paper"
