"""Online dashboard: builds site/data.json and publishes the static page to Vercel.

    python -m quantbot.site build | publish

Publishing first checks, as an anonymous visitor, that the site is locked. If it is not, nothing is uploaded.
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from .config import ROOT
from .futures.web import clean

SITE = ROOT / "site"
URL_FILE = SITE / ".vercel" / "dashboard_url.txt"
CLI = "vercel@69"


def payload() -> dict:
    from .dashboard import paper
    from .futures.paper import view as futures_view
    from .lab.paper import view as lab_view
    spot, fut = paper(), futures_view()
    tests = {}
    for tag in ("l1", "l2", "l3"):
        f = ROOT / "runs" / f"lab_{tag}" / "result.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            tests |= {p: {"mean_r": s["mean_r"], "trades": s["trades"], "before_costs_r": s["before_costs_r"],
                          "survives": s.get("survives"), "start": r["start"], "end": r["end"]}
                      for p, s in r["players"].items()}
    last = spot.get("last") or {}
    return clean({
        "generated": str(pd.Timestamp.now(tz="UTC")), "lab": lab_view(), "lab_tests": tests,
        "spot": {"started": spot.get("start"), "state": spot.get("state"), "equity": spot.get("equity", []),
                 "scores": last.get("scores"), "fills": spot.get("fills", [])[-20:]},
        "futures": {"started": fut["started"]} | ({k: fut[k] for k in ("equity", "fills")} | {
            "halted": fut["last"]["halted"], "coins": fut["last"]["coins"]} if fut["started"] else {})})


def build() -> Path:
    out = SITE / "data.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload(), default=str), encoding="utf-8")
    tmp.replace(out)
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def is_locked(url: str) -> bool:
    """True only if a visitor without a login is turned away. Any doubt counts as not locked."""
    try:
        urllib.request.build_opener(_NoRedirect).open(url, timeout=20)
    except urllib.error.HTTPError as e:
        host = urlparse(e.headers.get("Location") or "").hostname or ""
        return e.code == 401 or (e.code in (302, 303, 307) and host == "vercel.com")
    except OSError:
        return False
    return False


def publish() -> int:
    if not URL_FILE.exists():
        print("Online dashboard is not set up; skipping. Run setup_online_dashboard.ps1 to set it up.")
        return 0
    url = URL_FILE.read_text(encoding="utf-8").strip()
    if not is_locked(url) or not is_locked(url.rstrip("/") + "/data.json"):
        print(f"NOT published: {url} is not confirmed as locked. In Vercel, open the project's Settings, "
              "Deployment Protection, and set Vercel Authentication to All Deployments.")
        return 1
    build()
    p = subprocess.run(["npx.cmd" if sys.platform == "win32" else "npx", "--yes", CLI, "deploy", "--prod", "--yes"],
                       cwd=SITE, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    print("published" if p.returncode == 0 else f"publish failed: {p.stderr[-500:]}")
    return p.returncode


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        print(build())
    elif cmd == "publish":
        sys.exit(publish())
    else:
        sys.exit("usage: python -m quantbot.site build | publish")
