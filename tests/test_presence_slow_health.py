"""A /health that is slower than the probe timeout is not an offline server.

SGLang's /health runs a generation check and answers in 1-2 s while the
scheduler is busy, longer than PRESENCE_TIMEOUT. The probe treated that
timeout like a refused connection, skipped /v1/models, and marked a
serving lane offline.
"""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from onecli._vendor import dropins


class _SlowHealth(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            time.sleep(0.6)
            body = b""
        else:
            body = json.dumps({"data": [{"id": "m"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowHealth)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def _clean():
    dropins._PRESENCE_CACHE.clear()
    dropins._LISTING_CACHE.clear()
    yield
    dropins._PRESENCE_CACHE.clear()
    dropins._LISTING_CACHE.clear()


@pytest.mark.parametrize("wire", ["openai", "anthropic"])
def test_slow_health_with_answering_models_is_present(server, wire):
    lane = {"base": f"{server}/v1", "wire": wire}
    assert dropins.probe_present(lane, timeout=0.2) is True


def test_refused_connection_is_still_offline():
    lane = {"base": "http://127.0.0.1:9/v1", "wire": "openai"}
    assert dropins.probe_present(lane, timeout=0.2) is False
