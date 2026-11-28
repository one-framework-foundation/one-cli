"""A connected endpoint that sends no body still gives a useful final answer."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from onecli.agent import Agent
from onecli.config import Backend
from onecli.providers import build


@pytest.mark.parametrize("stream", [False, True])
def test_silent_endpoint_ends_with_retryable_answer(tmp_path, monkeypatch, stream):
    class Silent(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            time.sleep(0.3)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Silent)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ONECLI_STREAM_IDLE_TIMEOUT", "0.05")
    backend = Backend("silent", "silent", f"http://127.0.0.1:{server.server_port}",
                      prefill_timeout_s=0.1)
    wire = build(backend)
    try:
        result = Agent(wire, str(tmp_path), stream=stream).run("answer")
    finally:
        server.shutdown()
    assert result.stopped == "error"
    assert "did not respond within" in result.text
    assert "0.1s" in result.text
    assert "retry" in result.text
    assert wire.prefill_timeout_s == 0.1


def test_prefill_progress_and_partial_text_survive_stall(tmp_path, monkeypatch):
    from onecli import agent as agent_module
    from onecli.providers.base import PrefillTimeout

    monkeypatch.setattr(agent_module, "PREFILL_PROGRESS_SECONDS", 0.01)
    seen = []

    class PartialWire:
        def chat(self, messages, tools, *, temperature=None, max_tokens=None, on_delta=None):
            time.sleep(0.03)
            on_delta("text", "Partial answer")
            error = PrefillTimeout("stream idle: timed out")
            error.waited = 0.1
            raise error

    result = Agent(PartialWire(), str(tmp_path), stream=True,
                   on_event=lambda kind, data: seen.append((kind, data))).run("answer")
    assert result.text == "Partial answer"
    assert any(kind == "prefill_wait" and data["prompt_tokens"] > 0
               for kind, data in seen)


def test_dropin_prefill_budget_stays_local(tmp_path, monkeypatch):
    from onecli import config
    monkeypatch.setattr(config, "validate_model", lambda *args: None)
    path = tmp_path / "slow.env"
    path.write_text("ONE_PROVIDER_MODEL=slow\nONE_PROVIDER_BASE_URL=http://127.0.0.1:9999\n"
                    "ONE_PROVIDER_PREFILL_TIMEOUT_S=1800\n")
    backend = config._backend_from_env(path)
    assert backend.prefill_timeout_s == 1800
    wire = build(backend)
    assert wire.prefill_timeout_s == 1800
    assert wire.timeout >= 1800
    assert "prefill_timeout_s" not in wire.extra_body


def test_prefill_event_is_structured_and_content_free():
    import io
    import json
    from onecli.events import emitter
    out = io.StringIO()
    emitter(stream=out, step=lambda: 2)("prefill_wait", {
        "waited_s": 15.0, "prompt_tokens": 12000, "prompt": "private"})
    assert json.loads(out.getvalue()) == {
        "e": "progress", "step": 2, "kind": "prefill_wait",
        "waited_s": 15.0, "prompt_tokens": 12000}


def test_partial_text_includes_completed_tool_evidence():
    from onecli.agent import Step, _salvage_error
    from onecli.providers.base import Turn
    steps = [Step(index=1, turn=Turn(text="Partial answer"),
                  tool_results=[("read", "answer is 42")])]
    result = _salvage_error(steps)
    assert "Partial answer" in result
    assert "read: answer is 42" in result
