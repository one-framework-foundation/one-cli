"""A long prompt gets a first-frame wait sized to its prefill, not the idle limit.

Regression: an ~84K-token prompt on a local SGLang server needed ~2.5 min before
its first frame; the flat 120s socket timeout abandoned it, and two blind
re-sends each read the whole prompt again from zero.
"""

from __future__ import annotations

import pytest

from onecli.providers import base
from onecli.providers.base import StreamIdle


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("ONECLI_STREAM_IDLE_TIMEOUT", "ONECLI_PREFILL_TPS"):
        monkeypatch.delenv(name, raising=False)


def test_a_large_prompt_gets_a_longer_first_frame_budget():
    assert base.first_frame_seconds(84_000) > 300


def test_a_small_prompt_keeps_the_idle_floor_and_the_cap_holds():
    assert base.first_frame_seconds(2_000) == base.STREAM_IDLE_SECONDS
    assert base.first_frame_seconds(10_000_000) == base.FIRST_FRAME_CAP_SECONDS


def test_declared_prefill_rate_and_idle_override_steer_the_budget(monkeypatch):
    monkeypatch.setenv("ONECLI_PREFILL_TPS", "100")
    assert base.first_frame_seconds(60_000) == 600
    monkeypatch.setenv("ONECLI_STREAM_IDLE_TIMEOUT", "900")
    assert base.first_frame_seconds(60_000) == 900


def test_between_frame_idle_stays_at_the_idle_limit():
    """Once the first line is in, a later silence is reported at 120s."""
    def lines():
        yield b": ok"
        raise TimeoutError("timed out")
    with pytest.raises(StreamIdle, match="no data for 120s") as err:
        list(base.sse_payloads(lines(), idle_seconds=120,
                               first_frame=(400.0, 100_000)))
    assert not err.value.no_retry


def test_the_first_line_drops_the_socket_to_the_idle_limit():
    seen = []

    def lines():
        yield b": ok"
        yield b"data: [DONE]"
    list(base.sse_payloads(lines(), idle_seconds=120,
                           on_first_line=lambda: seen.append(1)))
    assert seen == [1]

    class Sock:
        timeout = None

        def settimeout(self, value):
            self.timeout = value

    class Resp:
        class fp:
            class raw:
                _sock = Sock()
    base.set_read_timeout(Resp, 120)
    assert Resp.fp.raw._sock.timeout == 120


def _run_stalling(stall):
    calls = []

    def run(on_delta):
        calls.append(1)
        raise stall
    with pytest.raises(StreamIdle) as err:
        base.stream_with_idle_retry(run, lambda k, c: None)
    return calls, err.value


def test_a_large_prompt_first_frame_timeout_is_not_blind_retried():
    stall = base.idle_error(TimeoutError("timed out"), 336.0, 84_000)
    calls, err = _run_stalling(stall)
    assert len(calls) == 1
    assert "not retried" in str(err) and "336s" in str(err)


def test_a_small_prompt_first_frame_timeout_is_still_retried():
    stall = base.idle_error(TimeoutError("timed out"), 120.0, 2_000)
    calls, err = _run_stalling(stall)
    assert len(calls) == base.MAX_IDLE_RETRIES + 1


def test_a_silent_first_frame_inside_the_stream_reports_the_prefill_budget():
    def lines():
        raise TimeoutError("timed out")
        yield b""
    with pytest.raises(StreamIdle, match="before the first frame") as err:
        list(base.sse_payloads(lines(), idle_seconds=120,
                               first_frame=(336.0, 84_000)))
    assert err.value.no_retry


def test_a_real_socket_waits_out_prefill_then_holds_the_idle_limit(monkeypatch):
    """Over a real socket: headers after 1.5s pass (prefill budget), a 1.5s gap
    after the first frame does not (idle limit 0.5s)."""
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from onecli.providers.openai_wire import OpenAIWire

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(1.5)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices": [{"index": 0, "delta": {"reasoning_content": "x"}}]}\n\n')
            self.wfile.flush()
            time.sleep(1.5)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ONECLI_STREAM_IDLE_TIMEOUT", "0.5")
    monkeypatch.setenv("ONECLI_PREFILL_TPS", "1")
    wire = OpenAIWire(f"http://127.0.0.1:{server.server_address[1]}/v1", "m")
    try:
        with pytest.raises(StreamIdle, match="no data for 0s|no data for 1s"):
            wire._stream({"model": "m", "messages": [], "stream": True},
                         lambda k, c: None)
    finally:
        server.shutdown()
