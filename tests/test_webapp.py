"""Smoke tests for AI_GeoDetect web server endpoints and static security."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("numpy")

WEBAPP_DIR = Path(__file__).resolve().parents[1] / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from server import Handler  # noqa: E402


def _start_test_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def test_webapp_health_and_index():
    httpd, port = _start_test_server()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data == {"status": "ok"}

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_webapp_path_traversal_blocked():
    httpd, port = _start_test_server()
    try:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/static/../../README.md", timeout=5)
            assert False, "Expected HTTPError 403 or 404"
        except urllib.error.HTTPError as err:
            assert err.code in (403, 404)
    finally:
        httpd.shutdown()
        httpd.server_close()
