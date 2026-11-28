"""No message list a local server renders may end on an assistant tool_calls turn.

llama-server reads a list whose last message is an assistant turn as a
prefill to continue. When that turn holds tool calls it refuses with 400
"Cannot continue an assistant message that contains tool calls.". The
gemma4-family one-bench run (2026-11) logged two such refusals per tool
round. They were the token-count probe (/apply-template), sent while the
round's first tool result was sized: the history then ends on the turn that
asked for the tool. The probe swallowed the 400, so result sizing silently
fell back to the character estimate.

These tests build the history each path really sends and check every list
handed to the server, both the chat requests and the count probes.
"""
from __future__ import annotations

from onecli import context as ctx
from onecli.agent import Agent
from onecli.providers.base import ProviderError, ToolCall, Turn


def _dangling(messages: list[dict]) -> bool:
    last = messages[-1] if messages else {}
    return last.get("role") == "assistant" and bool(last.get("tool_calls"))


class LlamaCounter:
    """Stands in for llama-server's /apply-template + /tokenize count.

    Refuses a list ending on an assistant tool_calls turn the way the server
    does (served_token_count turns the 400 into None) and otherwise counts
    four characters per token.
    """

    def __init__(self):
        self.calls: list[list[dict]] = []
        self.refused = 0

    def __call__(self, messages: list[dict]) -> int | None:
        self.calls.append([dict(m) for m in messages])
        if _dangling(messages):
            self.refused += 1
            return None
        return ctx.history_tokens(messages)


class LlamaServer:
    """Scripted chat turns; answers summarize calls; refuses dangling lists."""

    def __init__(self, turns: list[Turn]):
        self.turns = list(turns)
        self.seen: list[list[dict]] = []

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=4096):
        self.seen.append([dict(m) for m in messages])
        if _dangling(messages):
            raise ProviderError(
                'HTTP 400: {"error":{"code":400,"message":"Cannot continue an '
                'assistant message that contains tool calls."}}')
        if messages[0].get("content") == ctx.SUMMARY_INSTRUCTION:
            return Turn(text="summary of the earlier work")
        if not self.turns:
            raise ProviderError("script exhausted")
        return self.turns.pop(0)


def _agent(provider, tmp_path, **kwargs) -> tuple[Agent, LlamaCounter]:
    agent = Agent(provider, str(tmp_path), **kwargs)
    counter = LlamaCounter()
    agent.tracker.counter = counter
    return agent, counter


def test_tool_round_never_asks_the_server_to_count_a_dangling_turn(tmp_path):
    (tmp_path / "a.txt").write_text("hello\n")
    server = LlamaServer([
        Turn(tool_calls=[ToolCall(id="t1", name="read", arguments={"path": "a.txt"})]),
        Turn(text="the file says hello"),
    ])
    agent, counter = _agent(server, tmp_path)

    result = agent.run("read a.txt")

    assert result.stopped == "answered", result.error
    assert counter.calls, "the server count was never consulted; the test proves nothing"
    assert counter.refused == 0, [m[-1] for m in counter.calls if _dangling(m)]
    assert not any(_dangling(m) for m in server.seen)


def test_parallel_calls_never_count_a_dangling_turn(tmp_path):
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "b.txt").write_text("b\n")
    server = LlamaServer([
        Turn(tool_calls=[ToolCall(id="t1", name="read", arguments={"path": "a.txt"}),
                         ToolCall(id="t2", name="read", arguments={"path": "b.txt"})]),
        Turn(text="both read"),
    ])
    agent, counter = _agent(server, tmp_path)

    result = agent.run("read both")

    assert result.stopped == "answered", result.error
    assert counter.refused == 0
    assert not any(_dangling(m) for m in server.seen)


def _long_history() -> list[dict]:
    out = [{"role": "system", "content": "you are ada"}]
    for i in range(24):
        out.append({"role": "assistant" if i % 2 else "user", "content": f"turn {i} " + "w" * 400})
    return out


def test_cutoff_retry_and_make_room_send_no_dangling_turn(tmp_path):
    """The cutoff_retry path compacts through _make_room after a tool round."""
    (tmp_path / "a.txt").write_text("hello\n")
    server = LlamaServer([
        Turn(tool_calls=[ToolCall(id="t1", name="read", arguments={"path": "a.txt"})]),
        Turn(text="cut off mid-wr", finish_reason="length"),
        Turn(text="", finish_reason="length"),
        Turn(text="done"),
    ])
    agent, counter = _agent(server, tmp_path, max_steps=6, context_window=32768)
    # A served window makes every ceiling the room left at the edge, so the
    # cut-off is the window's and _make_room really compacts.
    agent._served_window = lambda: 32768
    events: list[str] = []
    agent.on_event = lambda kind, data: events.append(kind)

    result = agent.run("write it", messages=_long_history())

    assert "cutoff_retry" in events and "empty_retry" in events and "compact" in events, events
    assert result.stopped == "answered", result.error
    assert counter.refused == 0, [m[-1] for m in counter.calls if _dangling(m)]
    assert not any(_dangling(m) for m in server.seen)


def test_estimate_counts_the_prefix_and_estimates_the_dangling_turn():
    history = [
        {"role": "user", "content": "read a.txt"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "t1", "type": "function",
                         "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}]},
    ]
    seen: list[list[dict]] = []

    def counter(messages):
        seen.append(messages)
        return None if _dangling(messages) else 5000

    tracker = ctx.ContextTracker(window=32768, counter=counter)
    tracker.measured = True

    # The server's count of what it can render still wins over the estimate,
    # and the trailing turn it cannot render is added on top.
    assert tracker.estimate(history) >= 5000 + ctx.history_tokens(history[-1:])
    assert seen and not any(_dangling(m) for m in seen)
