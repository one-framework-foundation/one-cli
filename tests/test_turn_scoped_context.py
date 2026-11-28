"""Hook context and one-cli's own notes belong to the turn they arrived with.

Measured on a 1.7B model with a 32k window: a resumed session
carried three earlier UserPromptSubmit blocks (23k, 14k and 24k chars, each
saved inside its CONTEXT_FRAME) plus the progress and acknowledgment notes.
They were re-sent on every turn: 18155 prompt tokens for "How are you today",
answered with the stale hook content under a "Short reply:" prefix.
"""

from __future__ import annotations

import copy
import io
import json

import pytest

from onecli import cli, config, fallback, hooks, session
from onecli import progress_policy as progress
from onecli import response_gate
from onecli.agent import Agent
from onecli.providers import Turn


def _framed(context: str, prompt: str) -> str:
    return hooks.CONTEXT_FRAME.format(context=context, prompt=prompt)


class _Wire:
    def __init__(self):
        self.seen = []

    def chat(self, messages, tools, **kwargs):
        self.seen.append(copy.deepcopy(messages))
        return Turn(text="fine, thanks")


def _history():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": _framed("[reminder] open item x" * 50, "Hey there")},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": progress.PROMPT},
        {"role": "user", "content": response_gate.PROMPT},
        {"role": "user", "content": _framed("stale block", "Yo dude")},
        {"role": "assistant", "content": "yo"},
    ]


def test_unframe_returns_the_typed_prompt():
    assert hooks.unframe(_framed("ctx\nmore", "How are you")) == "How are you"
    assert hooks.unframe("plain") == "plain"
    # Without the exact framing line it is the user's own text, kept as is.
    pasted = "<hook-context>\nx\n</hook-context>\nsomething else"
    assert hooks.unframe(pasted) == pasted
    blocks = [{"type": "text", "text": _framed("ctx", "look")}, {"type": "image_url"}]
    assert hooks.unframe(blocks) == [{"type": "text", "text": "look"}, {"type": "image_url"}]


def test_earlier_hook_context_is_dropped_and_the_current_turn_keeps_its_own():
    wire = _Wire()
    current = _framed("fresh context", "How are you today")
    Agent(provider=wire, workspace=".").run(current, _history())
    (request,) = wire.seen
    users = [m["content"] for m in request if m["role"] == "user"]
    assert users[:2] == ["Hey there", "Yo dude"]
    assert users[-1] == current
    assert sum("<hook-context>" in str(m["content"]) for m in request) == 1


def test_the_acknowledgment_note_does_not_accumulate():
    wire = _Wire()
    history = [{"role": "system", "content": "sys"}]
    for prompt in ("one", "two", "three"):
        history = Agent(provider=wire, workspace=".",
                        response_gate="prompt").run(prompt, history).messages
    assert [m["content"] for m in wire.seen[-1]].count(response_gate.PROMPT) == 1


def test_a_host_owned_voice_drops_both_notes_including_saved_copies():
    wire = _Wire()
    agent = Agent(provider=wire, workspace=".", response_gate="prompt",
                  progress_policy={"enabled": True}, host_context=True)
    result = agent.run("How are you today", _history())
    for messages in (wire.seen[0], result.messages):
        contents = [m["content"] for m in messages]
        assert progress.PROMPT not in contents
        assert response_gate.PROMPT not in contents


def test_without_the_host_both_notes_are_still_sent():
    wire = _Wire()
    Agent(provider=wire, workspace=".", response_gate="prompt",
          progress_policy={"enabled": True}).run("hi")
    contents = [m["content"] for m in wire.seen[0]]
    assert progress.PROMPT in contents and response_gate.PROMPT in contents
    assert contents[-1] == "hi"


# -- through the real CLI entry ----------------------------------------------

@pytest.fixture
def harness(tmp_path, monkeypatch):
    wire = _Wire()
    backend = config.Backend(name="fixture", model="fixture",
                             base_url="http://fixture.invalid/v1", source="flag")
    monkeypatch.setattr(config, "resolve", lambda **kw: backend)
    monkeypatch.setattr(cli, "_context_settings", lambda *a: {
        "chain": fallback.Chain([fallback.Rung("fixture", wire, "fixture")]),
        "autocompact": False})
    for name in ("_guards", "_spawner", "_mcp"):
        monkeypatch.setattr(cli, name, lambda *a: None)
    monkeypatch.setattr(cli, "_presets", lambda *a: {})
    monkeypatch.setattr(cli, "_banner", lambda *a: "")
    monkeypatch.setattr(session, "SESSION_DIR", tmp_path / "sessions")
    monkeypatch.setattr(cli.joblib, "JOB_DIR", tmp_path / "jobs")
    monkeypatch.setattr(cli.spilllib, "SPILL_DIR", tmp_path / "spill")
    monkeypatch.setattr(hooks, "settings_paths", lambda *a, **kw: [])
    monkeypatch.setenv("ONE_PROGRESS_POLICY", json.dumps({"enabled": True}))
    session.append("resumed01", {"kind": "messages", "messages": _history()})
    args = ["--workspace", str(tmp_path), "--no-stream", "--no-fallback", "--quiet",
            "--json", "--response-gate", "prompt", "-r", "resumed01",
            "How are you today"]
    return args, wire


def test_cli_resume_under_no_project_context(harness, capsys):
    args, wire = harness
    assert cli.main(["--no-project-context", *args]) == 0
    capsys.readouterr()
    (request,) = wire.seen
    contents = [m["content"] for m in request]
    assert "<hook-context>" not in str(contents)
    assert progress.PROMPT not in contents and response_gate.PROMPT not in contents
    assert [m["content"] for m in request if m["role"] == "user"] == [
        "Hey there", "Yo dude", "How are you today"]


def test_cli_resume_keeps_the_notes_for_ordinary_use(harness, capsys):
    args, wire = harness
    assert cli.main(args) == 0
    capsys.readouterr()
    contents = [m["content"] for m in wire.seen[0]]
    assert "<hook-context>" not in str(contents)
    assert contents.count(progress.PROMPT) == 1
    assert contents.count(response_gate.PROMPT) == 1


# -- a caller's per-turn context (--turn-context-file) -------------------------

def test_turn_context_unframes_like_hook_context_and_nested_frames_peel():
    framed = hooks.frame_turn_context("notes\npending work", "How are you")
    assert framed.startswith("<turn-context>\nnotes\npending work\n</turn-context>\n")
    assert hooks.unframe(framed) == "How are you"
    assert hooks.unframe(hooks.frame_turn_context("notes", _framed("hook", "hi"))) == "hi"
    assert hooks.frame_turn_context("  \n", "hi") == "hi"
    pasted = "<turn-context>\nx\n</turn-context>\nsomething else"
    assert hooks.unframe(pasted) == pasted


def test_cli_turn_context_rides_one_turn_and_is_not_saved_into_the_next(
        harness, capsys, tmp_path):
    args, wire = harness
    sent = []
    for turn, prompt in enumerate(("How are you today", "And tomorrow?")):
        context = tmp_path / f"ctx{turn}.md"
        context.write_text(f"[pending work snapshot {turn}]\n" + "note " * 400,
                           encoding="utf-8")
        assert cli.main(["--no-project-context", "--turn-context-file", str(context),
                         *args[:-1], prompt]) == 0
        capsys.readouterr()
        sent.append([m["content"] for m in wire.seen[-1] if m["role"] == "user"])
    # The turn it was given for: framed ahead of the prompt.
    assert sent[0][-1] == hooks.frame_turn_context(
        (tmp_path / "ctx0.md").read_text(encoding="utf-8"), "How are you today")
    # The next turn: the earlier one is what the user typed, and only the
    # current context is on the wire.
    assert sent[1][:-1] == ["Hey there", "Yo dude", "How are you today"]
    assert "pending work snapshot 0" not in str(sent[1])
    assert "[pending work snapshot 1]" in sent[1][-1]
    # And the saved session carries no stale copy either.
    saved = session.load_messages("resumed01")
    assert "pending work snapshot 0" not in json.dumps(saved)
    assert [m["content"] for m in saved if m["role"] == "user"][:3] == [
        "Hey there", "Yo dude", "How are you today"]


def test_cli_turn_context_needs_a_one_shot_prompt(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    context = tmp_path / "ctx.md"
    context.write_text("x", encoding="utf-8")
    assert cli.main(["--chat", "--turn-context-file", str(context)]) == 2
    assert "one-shot prompt" in capsys.readouterr().err
