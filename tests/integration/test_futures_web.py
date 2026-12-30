import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from quantbot.dashboard import Handler
from quantbot.futures import web
from quantbot.futures.settings import Settings, load_settings, save_settings

GOOD = {"aggressiveness": 6, "timeframe": "4h", "trend_speed": "slow", "rebalance_hours": 8, "direction": "both"}


@pytest.fixture
def call(tmp_path, monkeypatch):
    path = tmp_path / "futures.yaml"
    save_settings(Settings(), path)
    monkeypatch.setattr(web, "save_settings", lambda s: save_settings(s, path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]

    def go(body, host=f"127.0.0.1:{port}", ctype="application/json", origin=None, method="POST",
           url="/api/futures/settings"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        h = {"Host": host, "Content-Type": ctype} | ({"Origin": origin} if origin else {})
        c.request(method, url, json.dumps(body) if body is not None else None, h)
        return c.getresponse().status, load_settings(path)

    yield go
    srv.shutdown()
    srv.server_close()


def test_save_settings(call):
    assert call(GOOD) == (200, Settings.from_dict(GOOD))


@pytest.mark.parametrize("body", [GOOD | {"aggressiveness": 50}, GOOD | {"live": True}, [], "x"])
def test_bad_settings_are_not_saved(call, body):
    assert call(body) == (400, Settings())


@pytest.mark.parametrize("kw", [dict(host="evil.example"), dict(origin="http://evil.example"),
                                dict(ctype="text/plain")])
def test_other_sites_cannot_change_settings(call, kw):
    assert call(GOOD, **kw) == (403, Settings())


def test_foreign_host_cannot_read(call):
    assert call(None, host="evil.example", method="GET", url="/api/futures")[0] == 403
