"""The human's request stays the newest user turn.

A 1.7B model answered the progress-policy text appended after a greeting, and
a text-only cutoff was told to "continue the task with tools".
"""
from __future__ import annotations

from onecli import progress_policy as progress
from onecli import response_gate as response_policy
from onecli.agent import Agent
from onecli.providers.base import Turn

from tests.test_onecli_agent import ScriptedProvider


def _last_user(messages):
    return [m for m in messages if m.get("role") == "user"][-1]["content"]


def test_controls_sit_before_the_request(tmp_path):
    provider = ScriptedProvider([Turn(text="fine, thanks")])
    Agent(provider, str(tmp_path), response_gate="prompt",
          progress_policy={"enabled": True}).run("Hey, how are you")
    sent = provider.seen[0]
    assert _last_user(sent) == "Hey, how are you"
    contents = [m.get("content") for m in sent]
    assert progress.PROMPT in contents and response_policy.PROMPT in contents


def test_resumed_turn_keeps_the_new_request_last(tmp_path):
    provider = ScriptedProvider([Turn(text="one"), Turn(text="two")])
    agent = Agent(provider, str(tmp_path), progress_policy={"enabled": True})
    first = agent.run("first question")
    agent.run("second question", first.messages)
    assert _last_user(provider.seen[1]) == "second question"


def test_text_only_cutoff_asks_for_a_short_reply_not_tools(tmp_path):
    provider = ScriptedProvider([Turn(text="I see the request...", finish_reason="length"),
                                 Turn(text="Doing well.")])
    result = Agent(provider, str(tmp_path)).run("Hey, how are you")
    assert result.text == "Doing well."
    nudge = provider.seen[1][-1]["content"]
    assert "cut off" in nudge and "with tools" not in nudge
