"""`ONE_PROVIDER_TOOLS=none`: a backend whose model cannot drive tools.

Measured on a 1.7B model: offered one-cli's tool schemas it called a tool on
every input - a plain greeting became a web search - while the same prompts
with no tools in the request came back as a plain greeting. Denying the call
afterwards is too late, so a declared tool-incapable backend is sent no tool
schemas at all and answers in one plain chat turn.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from onecli import config, providers

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def endpoint():
    """An OpenAI-wire endpoint that records every request body and greets."""
    bodies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, payload, status=200):
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._send({"object": "list", "data": [{"id": "tiny-chat"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if not self.path.endswith("/chat/completions"):
                # llama.cpp-style prompt counting (/apply-template), not a turn.
                self._send({"prompt": ""})
                return
            bodies.append(body)
            if any(m.get("content") == "Reject this request" for m in body["messages"]):
                self._send({"error": {"message": "private upstream detail"}}, status=401)
                return
            self._send({"id": "x", "object": "chat.completion", "model": "tiny-chat",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant",
                                                 "content": "Hello! How can I help?"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", bodies
    finally:
        server.shutdown()


def _run(tmp_path, base, declare, *, prompt="Hello there", extra=(), code=0,
         system_prompt=True):
    # Argv as a chat host passes it, explicit response gate included.
    home = tmp_path / "profile"
    (home / ".one-providers").mkdir(parents=True)
    lines = ["ONE_PROVIDER_MODEL=tiny-chat", f"OPENAI_BASE_URL={base}",
             "ONE_PROVIDER_CONTEXT_WINDOW=32768"]
    if declare:
        lines.append(f"ONE_PROVIDER_TOOLS={declare}")
    (home / ".one-providers" / "tiny.env").write_text("\n".join(lines) + "\n")
    system = tmp_path / "system.md"
    system.write_text("You are a friendly assistant. A greeting gets a greeting back.")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ONE_", "OPENAI_", "ANTHROPIC_"))}
    env.update(HOME=str(home), ONECLI_NO_UPDATE_CHECK="1", ONE_CLI_RESTART_WAIT_S="0",
               ONE_CLI_HOOK_CONTEXT="off", ONE_CLI_CORPUS=str(tmp_path / "corpus"),
               ONE_CLI_ANALYSIS_DIR=str(tmp_path / "analysis"))
    system_args = ["--system-file", str(system)] if system_prompt else []
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "one"), "--json", "-p", "-m", "tiny",
         "--no-fallback", "--response-gate", "prompt", "--no-project-context", *system_args,
         "-w", str(tmp_path), *extra],
        input=prompt, env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == code, (proc.stdout[-1000:], proc.stderr[-1000:])
    return json.loads(proc.stdout)


def test_declared_chat_only_backend_sends_no_tools(tmp_path, endpoint):
    base, bodies = endpoint
    result = _run(tmp_path, base, "none")
    assert result["text"] == "Hello! How can I help?"
    assert result["tools"] is False
    assert result["tool_calls"] == 0
    assert len(bodies) == 1, "one plain chat turn, no assessment call"
    body = bodies[0]
    assert "tools" not in body and "tool_choice" not in body
    assert "response_format" not in body
    # Only the operator's system prompt and the user's words: no tool-loop
    # framing (first-response gate, progress prompt) rides along.
    sent = [m["content"] for m in body["messages"]]
    assert sent[-1] == "Hello there"
    assert not any("tool" in str(c).lower() for c in sent)


def test_undeclared_backend_still_offers_tools(tmp_path, endpoint):
    base, bodies = endpoint
    result = _run(tmp_path, base, None)
    assert result["tools"] is True
    assert any(body.get("tools") for body in bodies)


def test_headless_no_tools_keeps_stdin_literal_on_tool_capable_provider(tmp_path, endpoint):
    base, bodies = endpoint
    prompt = 'Rewrite this sentence about "Idea City" and @reference.txt.'
    (tmp_path / "reference.txt").write_text("private reference contents")
    result = _run(tmp_path, base, None, prompt=prompt,
                  extra=("--no-tools", "--read-only", "--max-steps", "1"), system_prompt=False)
    assert result["text"] == "Hello! How can I help?"
    assert result["stopped"] == "answered"
    assert result["tools"] is False and result["tool_calls"] == 0
    assert len(bodies) == 1
    assert "tools" not in bodies[0] and "tool_choice" not in bodies[0]
    messages = bodies[0]["messages"]
    assert [m["content"] for m in messages if m["role"] == "user"] == [prompt]
    assert "private reference contents" not in str(messages)
    assert "You work by calling tools" not in str(messages)


def test_zero_step_http_failure_writes_sanitized_attribution(tmp_path, endpoint):
    base, bodies = endpoint
    result = _run(tmp_path, base, None, prompt="Reject this request", code=2,
                  extra=("--response-gate", "off", "--max-steps", "2", "--no-stream"))
    assert result["stopped"] == "error"
    assert len(bodies) == 1
    state = tmp_path / "profile" / ".one-cli"
    run_path = state / "runs" / f"{result['session']}.json"
    record = json.loads(run_path.read_text())
    assert record["nodes"][0]["steps"] == 0
    assert record["retries"] == 0
    assert record["failure"] == {"stage": "provider_http", "http_status": 401}
    transcript_path = state / "sessions" / f"{result['session']}.jsonl"
    rows = [json.loads(line) for line in transcript_path.read_text().splitlines()]
    run = next(row for row in rows if row["kind"] == "run")
    assert run["failure"] == record["failure"]
    assert "private upstream detail" not in json.dumps([record, run])
    assert base not in json.dumps(record["failure"])


@pytest.mark.parametrize("parse", [providers.OpenAIWire._to_turn,
                                    providers.AnthropicWire._to_turn])
def test_malformed_success_response_has_response_stage(parse):
    from onecli.providers.base import failure_metadata

    with pytest.raises(providers.ProviderError) as error:
        parse(["private upstream detail"])
    assert failure_metadata(error.value) == {"stage": "provider_response"}


@pytest.mark.parametrize("value,expected", [
    ("none", False), ("off", False), (" None ", False),
    ("", True), ("yes", True)])
def test_tools_declaration_parsing(tmp_path, value, expected):
    path = tmp_path / "lane.env"
    path.write_text(f"ONE_PROVIDER_MODEL=m\nOPENAI_BASE_URL=http://127.0.0.1:9/v1\n"
                    f"ONE_PROVIDER_TOOLS={value}\n")
    backend = config._backend_from_env(path)
    assert backend.tools is expected
    assert providers.build(backend).chat_only is (not expected)


def test_chat_only_wire_drops_schemas_even_when_offered(monkeypatch):
    """The wire is the last line: a caller that still passes tools sends none."""
    from onecli.providers import anthropic_wire
    sent: list[dict] = []

    def capture(*args):
        sent.append(args[-1])
        raise providers.ProviderError("stop here")

    schema = {"type": "function", "function": {
        "name": "web_search", "description": "search",
        "parameters": {"type": "object", "properties": {}}}}
    extra = {"tools": [schema], "tool_choice": "auto"}
    openai = providers.OpenAIWire("http://127.0.0.1:9/v1", "m", extra_body={
        **extra, "functions": [schema["function"]], "function_call": "auto"})
    monkeypatch.setattr(openai, "_post", capture)
    anthropic = providers.AnthropicWire("http://127.0.0.1:9", "m", extra_body={
        **extra, "mcp_servers": [{"name": "fixture"}]})
    monkeypatch.setattr(anthropic_wire, "serialize", capture)
    for provider in (openai, anthropic):
        provider.chat_only = True
        with pytest.raises(providers.ProviderError):
            provider.chat([{"role": "user", "content": "hi"}], tools=[schema],
                          max_tokens=64)
    assert len(sent) == 2
    assert sent[0].keys().isdisjoint({"tools", "tool_choice", "functions", "function_call"})
    assert sent[1].keys().isdisjoint({"tools", "tool_choice", "mcp_servers"})
