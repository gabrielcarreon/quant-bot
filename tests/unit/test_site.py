import http.server
import threading

import pytest

from quantbot import site


@pytest.fixture
def server():
    made = []

    def start(code, location=None):
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(code)
                if location:
                    self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        s = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}"
    yield start
    for s in made:
        s.shutdown()
        s.server_close()


@pytest.mark.parametrize("code,location,locked", [
    (200, None, False), (404, None, False), (500, None, False), (401, None, True),
    (302, "https://vercel.com/sso-api?url=x", True), (302, "https://example.com/", False),
    (302, "https://vercel.com.evil.example/", False)])
def test_only_a_real_login_wall_counts_as_locked(server, code, location, locked):
    assert site.is_locked(server(code, location)) is locked


def test_unreachable_site_counts_as_not_locked():
    assert site.is_locked("http://127.0.0.1:9") is False


def test_open_site_gets_no_data(server, tmp_path, monkeypatch):
    f = tmp_path / "url.txt"
    f.write_text(server(200))
    monkeypatch.setattr(site, "URL_FILE", f)
    monkeypatch.setattr(site, "build", lambda: pytest.fail("built data for an open site"))
    monkeypatch.setattr(site.subprocess, "run", lambda *a, **k: pytest.fail("uploaded to an open site"))
    assert site.publish() == 1


def test_publish_is_skipped_until_set_up(tmp_path, monkeypatch):
    monkeypatch.setattr(site, "URL_FILE", tmp_path / "none.txt")
    assert site.publish() == 0
