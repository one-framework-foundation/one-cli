"""A model that keeps asking for one refused call is stopped, not looped."""
from onecli import agent as agentlib
from onecli.agent import Agent
from onecli.guard import ReadOnlyGuard
from onecli.providers.base import ToolCall, Turn


class Insists:
    """Asks for the same refused write forever, like the run 5 fixture."""
    def __init__(self):
        self.calls = 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        return Turn(tool_calls=[ToolCall(id=f"w{self.calls}", name="write",
                                         arguments={"path": "x", "content": "y"})])


def test_repeated_refusal_stops_the_run(tmp_path):
    provider = Insists()
    result = Agent(provider, str(tmp_path), max_steps=200, guard=ReadOnlyGuard()).run("write x")
    assert provider.calls == agentlib.MAX_REPEATED_DENIALS
    assert result.stopped == "denied"
    assert "write" in result.error and "3 times in a row" in result.error
    assert not (tmp_path / "x").exists()


def test_varied_refusals_do_not_trip_the_cap(tmp_path):
    class Varies(Insists):
        def chat(self, *args, **kwargs):
            self.calls += 1
            if self.calls > 4:
                return Turn(text="giving up")
            return Turn(tool_calls=[ToolCall(id=f"w{self.calls}", name="write",
                                             arguments={"path": f"x{self.calls}", "content": "y"})])
    result = Agent(Varies(), str(tmp_path), max_steps=200, guard=ReadOnlyGuard()).run("write")
    assert result.stopped == "answered" and result.text == "giving up"
