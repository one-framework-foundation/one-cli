"""A self-hosted server is never asked to decode to its context edge.

SGLang with EAGLE speculative decoding leaked KV slots on a request that ran
to the edge of its window, and its idle check then killed the server. The
server here applies SGLang's own admission rule (prompt + max_tokens must fit
context_len, refusal text copied from a live SGLang) and counts tokens the
way a server does, with template framing and denser than one-cli's estimate,
so a ceiling that only fits the estimate is refused here as it is there.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from onecli import context as ctx
from onecli import fallback
from onecli.agent import Agent
from onecli.providers.openai_wire import OpenAIWire

MODEL = "served-model"
FRAMING = 100        # what a live SGLang counted for a bare "hi": 101 tokens
CHARS_PER_TOKEN = 3.0  # code tokenizes denser than one-cli's 4-char estimate


def server_count(body: dict, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    chars = sum(len(json.dumps(m.get("content"))) for m in body["messages"])
    chars += len(json.dumps(body.get("tools") or []))
    return FRAMING + int(chars / chars_per_token)


class SGLangLike:
    """Admission, refusals and usage the way SGLang does them."""

    def __init__(self, window: int | None = 16384, chars_per_token: float = CHARS_PER_TOKEN,
                 admits_all: bool = False):
        self.window = window
        self.admits_all = admits_all    # llama.cpp-style: no admission check
        self.chars_per_token = chars_per_token
        self.requests: list[dict] = []
        self.edge_decodes = 0
        self.replies: list[dict] = []   # scripted {"text", "finish"} for turns
        self.down_with = 0              # answer every chat with this status
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, payload):
                raw = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path != "/v1/models":
                    return self._send(404, {"error": "not found"})
                entry = {"id": MODEL, "root": MODEL}
                if server.window:
                    entry["max_model_len"] = server.window
                self._send(200, {"object": "list", "data": [entry]})

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    # SGLang serves no llama.cpp /apply-template or /tokenize.
                    return self._send(404, {"error": "not found"})
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._send(*server.answer(body))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def answer(self, body: dict) -> tuple[int, dict]:
        inp, asked = server_count(body, self.chars_per_token), body.get("max_tokens")
        summary = body["messages"][0].get("content") == ctx.SUMMARY_INSTRUCTION
        self.requests.append({"input": inp, "max_tokens": asked, "summary": summary,
                              "stream_options": body.get("stream_options")})
        if self.down_with:
            return self.down_with, {"object": "error", "message": "unavailable"}
        window = self.window or 16384
        if inp > window:
            return 400, {"object": "error", "message": (
                f"The input ({inp} tokens) is longer than the model's context "
                f"length ({window} tokens).")}
        if asked is not None and inp + asked > window and not self.admits_all:
            return 400, {"object": "error", "code": 400, "message": (
                f"Requested token count exceeds the model's maximum context length "
                f"of {window} tokens. You requested a total of {inp + asked} tokens: "
                f"{inp} tokens from the input messages and {asked} tokens for the "
                "completion. Please reduce the number of tokens in the input "
                "messages or the completion to fit within the limit.")}
        if summary:
            reply = {"text": "summary of the earlier work", "finish": "stop"}
        elif self.window and (asked is None or inp + asked > window - 256):
            # Decoding ran to the edge: the request that crashed the server.
            self.edge_decodes += 1
            reply = {"text": "", "finish": "length"}
        else:
            reply = self.replies.pop(0) if self.replies else {"text": "ok", "finish": "stop"}
        return 200, {"choices": [{"index": 0, "finish_reason": reply["finish"],
                                  "message": {"role": "assistant", "content": reply["text"]}}],
                     "usage": {"prompt_tokens": inp, "completion_tokens": 1,
                               "total_tokens": inp + 1}}

    def turns(self) -> list[dict]:
        return [r for r in self.requests if not r["summary"]]

    def down(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    s = SGLangLike()
    yield s
    s.down()


def agent_for(server, tmp_path, **kw) -> Agent:
    kw.setdefault("context_window", 16384)
    return Agent(OpenAIWire(server.base, MODEL), str(tmp_path), stream=False, **kw)


CODE = "def f(x):\n    return [i * x for i in range(10)]\n" * 600   # ~29k chars


def test_no_request_decodes_to_the_edge_or_is_refused(server, tmp_path):
    result = agent_for(server, tmp_path).run("review this:\n" + CODE)
    assert result.stopped == "answered", result.error
    assert server.edge_decodes == 0
    final = server.turns()[-1]
    assert final["input"] + final["max_tokens"] <= server.window - 256


def test_an_estimate_below_the_server_count_retries_from_the_server_count(tmp_path):
    # Unmeasured, one-cli estimates 2 chars/token; this server counts 1.5, so
    # the first ceiling is refused, and the retry is taken from the count the
    # refusal named.
    server = SGLangLike(chars_per_token=1.5)
    events = []
    agent = agent_for(server, tmp_path, on_event=lambda k, d: events.append((k, d)))
    result = agent.run("review this:\n" + CODE[:12000])
    server.down()
    assert result.stopped == "answered", result.error
    edge = [d for k, d in events if k == "edge_ceiling"]
    assert edge, "expected the first ceiling to be refused and retried"
    assert edge[0]["input_tokens"] + edge[0]["max_tokens"] <= server.window - 256


def test_a_window_the_server_did_not_report_never_caps(tmp_path):
    unprobed = SGLangLike(window=None)
    try:
        agent_for(unprobed, tmp_path).run("hi")
        assert unprobed.turns()[0]["max_tokens"] is None
    finally:
        unprobed.down()


def test_a_fallback_lane_is_capped_by_its_own_server(server, tmp_path):
    small = SGLangLike(window=8192)
    try:
        server.down_with = 503
        chain = fallback.Chain(rungs=[
            fallback.Rung(name="big", provider=OpenAIWire(server.base, MODEL)),
            fallback.Rung(name="small", provider=OpenAIWire(small.base, MODEL))])
        result = Agent(chain=chain, workspace=str(tmp_path), stream=False,
                       context_window=16384).run("review this:\n" + CODE[:9000])
        assert result.stopped == "answered", result.error
        asked = small.turns()[-1]
        assert asked["input"] + asked["max_tokens"] <= 8192 - 256
        assert small.edge_decodes == 0
    finally:
        small.down()


def test_a_turn_cut_off_by_the_window_compacts_before_retrying(server, tmp_path):
    earlier = []
    for i in range(8):
        earlier += [{"role": "user", "content": f"step {i}\n" + CODE[:3000]},
                    {"role": "assistant", "content": f"done {i}"}]
    server.replies = [{"text": "", "finish": "length"}]
    events = []
    agent = agent_for(server, tmp_path, on_event=lambda k, d: events.append(k))
    result = agent.run("continue", messages=earlier)
    assert result.stopped == "answered", result.error
    assert "compact" in events
    first, retry = server.turns()[0], server.turns()[-1]
    assert retry["max_tokens"] > first["max_tokens"]


def test_the_summary_call_is_capped_too(server, tmp_path):
    agent = agent_for(server, tmp_path)
    agent._summarize([{"role": "user", "content": CODE[:20000]}])
    summary = [r for r in server.requests if r["summary"]][0]
    assert summary["max_tokens"] is not None
    assert summary["input"] + summary["max_tokens"] <= server.window - 256


def test_a_streamed_request_asks_for_usage():
    body = {}
    wire = OpenAIWire("http://127.0.0.1:1/v1", MODEL)
    wire._stream = lambda b, on_delta, **_: body.update(b) or {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    wire.chat([{"role": "user", "content": "hi"}], on_delta=lambda *a: None)
    assert body["stream_options"] == {"include_usage": True}


LEAK = "The user said hi. Wait - let me reread it. Hmm, interesting."


class SplittingStream:
    """A qwen3-parser server streaming scripted turns as SSE.

    A turn cut off before the close tag arrives with all of its reasoning in
    `content` and none in `reasoning_content`, as SGLang sends it.
    """

    def __init__(self, turns):
        self.turns = list(turns)
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                reasoning, content, finish = server.turns.pop(0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frames = [{"reasoning_content": reasoning}] if reasoning else []
                frames += [{"content": w + " "} for w in content.split()]
                for delta in frames:
                    self.wfile.write(b"data: " + json.dumps(
                        {"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n")
                self.wfile.write(b"data: " + json.dumps({"choices": [
                    {"index": 0, "delta": {}, "finish_reason": finish}]}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"


def test_reasoning_cut_off_before_its_close_tag_never_reaches_the_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("ONECLI_WIRE_SHAPES", str(tmp_path / "shapes.json"))
    server = SplittingStream([("thinking", "hello", "stop"),
                              (None, LEAK, "length"), ("short", "the answer", "stop")])
    shown = []
    try:
        Agent(OpenAIWire(server.base, MODEL), str(tmp_path), stream=True).run("hi")
        # A new process: what the first one learned comes from disk.
        result = Agent(OpenAIWire(server.base, MODEL), str(tmp_path), stream=True,
                       on_event=lambda k, d: (k == "text_delta" and d["kind"] == "text"
                                              and shown.append(d["chunk"]))).run("hi")
    finally:
        server.httpd.shutdown()
    assert result.stopped == "answered", result.error
    assert "reread" not in "".join(shown) and "reread" not in result.text
    assert "the answer" in "".join(shown)
    assert "the answer" in result.text


def test_a_fallback_lane_gets_its_own_ceiling_on_the_first_request(tmp_path):
    # The primary reports no window, so its turn is uncapped; the fallback
    # admits anything and decodes to its edge if asked to.
    primary, local = SGLangLike(window=None), SGLangLike(window=8192, admits_all=True)
    try:
        primary.down_with = 503
        chain = fallback.Chain(rungs=[
            fallback.Rung(name="hosted", provider=OpenAIWire(primary.base, MODEL)),
            fallback.Rung(name="local", provider=OpenAIWire(local.base, MODEL))])
        result = Agent(chain=chain, workspace=str(tmp_path), stream=False,
                       context_window=16384, max_steps=6).run("review this:\n" + CODE[:9000])
        assert result.stopped == "answered", result.error
        assert local.edge_decodes == 0
        first = local.turns()[0]
        assert first["max_tokens"] is not None
        assert first["input"] + first["max_tokens"] <= 8192 - 256
    finally:
        primary.down()
        local.down()


def test_reasoning_that_never_closes_stops_on_the_cut_off_bound(tmp_path, monkeypatch):
    monkeypatch.setenv("ONECLI_WIRE_SHAPES", str(tmp_path / "shapes.json"))
    server = SplittingStream([("thinking", "hello", "stop")] + [(None, LEAK, "length")] * 20)
    try:
        Agent(OpenAIWire(server.base, MODEL), str(tmp_path), stream=True).run("hi")
        result = Agent(OpenAIWire(server.base, MODEL), str(tmp_path), stream=True,
                       max_steps=12).run("hi")
    finally:
        server.httpd.shutdown()
    assert result.stopped in ("truncated", "empty"), result.stopped
    assert 20 - len(server.turns) <= 4
    assert "reread" not in (result.text or "")
