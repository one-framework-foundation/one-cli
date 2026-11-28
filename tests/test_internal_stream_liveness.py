from onecli.agent import Agent
from onecli.providers.base import Turn


def test_streamed_model_call_reports_activity(tmp_path):
    class SlowWire:
        def __init__(self):
            self.streamed = False

        def chat(self, messages, tools, *, temperature=None, max_tokens=None,
                 on_delta=None):
            self.streamed = on_delta is not None
            if on_delta:
                on_delta("thinking", "still decoding")
            return Turn(text="The answer")

    wire = SlowWire()
    seen = []
    result = Agent(wire, str(tmp_path), stream=True,
                   on_event=lambda kind, data: seen.append(kind)).run("answer")
    assert wire.streamed
    assert result.text == "The answer"
    assert "text_delta" in seen


def test_slow_sse_stream_reports_private_liveness(tmp_path, monkeypatch):
    """Slow reasoning and keepalives keep the parent informed without leaking text."""
    import io
    import json
    import time

    from onecli.events import emitter
    from onecli.providers.openai_wire import OpenAIWire

    body = {}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def __iter__(self):
            time.sleep(0.04)  # prefill
            yield b': connected\n'
            for _ in range(4):
                time.sleep(0.04)
                yield (b'data: {"choices":[{"delta":{"reasoning_content":'
                       b'"private thought"}}]}\n')
            yield b'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}]}\n'
            yield b'data: [DONE]\n'

    def open_stream(self, req, timeout):
        body.update(json.loads(req.data))
        return Stream()

    monkeypatch.setattr(OpenAIWire, "_open", open_stream)
    monkeypatch.setattr("onecli.config.validate_model", lambda *args: None)
    wire = OpenAIWire("http://localhost:8917", "slow", timeout=1)
    out = io.StringIO()
    event = emitter(stream=out, step=lambda: 1, include_text=True)
    result = Agent(wire, str(tmp_path), stream=True, on_event=event).run("answer")
    events = [json.loads(line) for line in out.getvalue().splitlines()]
    assert body["stream"] is True
    assert result.text == "Answer"
    assert any(item["e"] == "progress" for item in events)
    assert any(item["e"] == "text_delta" for item in events)
    assert "private thought" not in out.getvalue()
