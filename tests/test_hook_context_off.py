"""ONE_CLI_HOOK_CONTEXT=off: hooks run, their context does not reach the model.

A host process that already assembled and budget-fitted the context (via
--system-file) cannot afford a second copy stacked on top: on a 32k-window
local lane the UserPromptSubmit and SessionStart stdout alone filled the window
and clipped every reply. The switch withholds that stdout and nothing else -
the hooks still run, a refusal still stops the turn, and the tool-event and
Stop hooks that carry the guards behave exactly as before.

Real scripts on disk, as in test_hooks.py; `paths=` keeps the user's own
settings out.
"""

from __future__ import annotations

import copy
import json
import shlex
import sys
import textwrap

import pytest

from onecli import cli, config, fallback, hooks, session
from onecli.agent import Agent
from onecli.providers import Turn
from onecli.providers.base import ToolCall


@pytest.fixture
def off(monkeypatch):
    monkeypatch.setenv(hooks.HOOK_CONTEXT_ENV, "off")


def _script(tmp_path, name: str, body: str) -> str:
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + textwrap.dedent(body).strip() + "\n")
    path.chmod(0o755)
    return str(path)


def _hookset(tmp_path, block: dict) -> hooks.HookSet:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"hooks": block}))
    return hooks.build(str(tmp_path), paths=[str(path)])


def _one(script: str) -> list:
    return [{"hooks": [{"type": "command", "command": script}]}]


@pytest.mark.parametrize("value,expect", [
    (None, True), ("", True), ("on", True),
    ("off", False), ("OFF", False), ("0", False), ("false", False), ("no", False),
])
def test_the_switch_reads_the_environment(value, expect):
    env = {} if value is None else {hooks.HOOK_CONTEXT_ENV: value}
    assert hooks.context_injection_enabled(env) is expect


def test_userpromptsubmit_runs_but_its_context_is_withheld(tmp_path, off):
    marker = tmp_path / "ran"
    script = _script(tmp_path, "h.sh", f'touch {marker}\necho "[reminder] open obligations"')
    built = _hookset(tmp_path, {"UserPromptSubmit": _one(script)})
    notes = []

    prompt, reason = hooks.submit_prompt(built, "Yo dude", notes.append)

    assert marker.exists()
    assert (prompt, reason) == ("Yo dude", "")
    assert len(notes) == 1 and "withheld" in notes[0] and hooks.HOOK_CONTEXT_ENV in notes[0]


def test_sessionstart_runs_but_its_context_is_withheld(tmp_path, off):
    marker = tmp_path / "ran"
    script = _script(tmp_path, "h.sh", f'touch {marker}\necho "branch: x"')
    outcome = _hookset(tmp_path, {"SessionStart": _one(script)}).session_start()

    assert marker.exists()
    assert outcome.context_text == ""
    assert any("withheld" in a for a in outcome.advisories)


def test_a_userpromptsubmit_refusal_still_blocks(tmp_path, off):
    script = _script(tmp_path, "h.sh", 'echo "secret in prompt" >&2\nexit 2')
    prompt, reason = hooks.submit_prompt(
        _hookset(tmp_path, {"UserPromptSubmit": _one(script)}), "my key")
    assert prompt is None and reason == "secret in prompt"


def test_an_envelope_refusal_still_blocks(tmp_path, off):
    script = _script(tmp_path, "h.sh",
                     """echo '{"decision":"block","reason":"not today"}'""")
    prompt, reason = hooks.submit_prompt(
        _hookset(tmp_path, {"UserPromptSubmit": _one(script)}), "go")
    assert prompt is None and reason == "not today"


def test_without_the_switch_context_is_still_injected(tmp_path, monkeypatch):
    monkeypatch.delenv(hooks.HOOK_CONTEXT_ENV, raising=False)
    script = _script(tmp_path, "h.sh", 'echo "[carrier] be terse"')
    prompt, _ = hooks.submit_prompt(
        _hookset(tmp_path, {"UserPromptSubmit": _one(script)}), "fix it")
    assert prompt == hooks.CONTEXT_FRAME.format(context="[carrier] be terse",
                                                prompt="fix it")


# -- the guards keep firing ------------------------------------------------

class _Provider:
    def __init__(self, calls=1):
        self.calls = calls

    def chat(self, history, schemas, **kw):
        if self.calls > 0:
            self.calls -= 1
            return Turn(text="", tool_calls=[ToolCall(
                id="call-1", name="bash", arguments={"command": "echo hi"})])
        return Turn(text="done", tool_calls=[])


def test_tool_event_and_stop_hooks_fire_unchanged_with_the_switch_on(tmp_path, off):
    pre_seen, post_seen, stop_seen = (tmp_path / n for n in ("pre", "post", "stop"))
    pre = _script(tmp_path, "pre.sh", f'touch {pre_seen}\necho "no shell today" >&2\nexit 2')
    post = _script(tmp_path, "post.sh", f'touch {post_seen}\necho "check output" >&2\nexit 2')
    stop = _script(tmp_path, "stop.sh", f'touch {stop_seen}\nexit 0')
    built = _hookset(tmp_path, {"PreToolUse": _one(pre), "Stop": _one(stop)})
    assert built.inject_context is False

    result = Agent(provider=_Provider(), workspace=str(tmp_path), hooks=built).run("go")
    assert pre_seen.exists() and stop_seen.exists()
    assert result.denied == [("bash", "no shell today")]

    built = _hookset(tmp_path, {"PostToolUse": _one(post)})
    result = Agent(provider=_Provider(), workspace=str(tmp_path), hooks=built).run("go")
    assert post_seen.exists()
    assert "[PostToolUse] check output" in result.steps[0].tool_results[0][1]


# -- through the real CLI entry ----------------------------------------------

@pytest.fixture
def harness(tmp_path, monkeypatch):
    seen = []

    class Wire:
        def chat(self, messages, tools, **kwargs):
            seen.append(copy.deepcopy(messages))
            return Turn(text="fixture answer")

    backend = config.Backend(name="fixture", model="fixture",
                             base_url="http://fixture.invalid/v1", source="flag")
    monkeypatch.setattr(config, "resolve", lambda **kw: backend)
    monkeypatch.setattr(cli, "_context_settings", lambda *a: {
        "chain": fallback.Chain([fallback.Rung("fixture", Wire(), "fixture")]),
        "autocompact": False})
    for name in ("_guards", "_spawner", "_mcp"):
        monkeypatch.setattr(cli, name, lambda *a: None)
    monkeypatch.setattr(cli, "_presets", lambda *a: {})
    monkeypatch.setattr(cli, "_response_gate", lambda *a, **kw: "off")
    monkeypatch.setattr(cli, "_banner", lambda *a: "")
    monkeypatch.setattr(session, "SESSION_DIR", tmp_path / "sessions")
    monkeypatch.setattr(cli.joblib, "JOB_DIR", tmp_path / "jobs")
    monkeypatch.setattr(cli.spilllib, "SPILL_DIR", tmp_path / "spill")
    script = tmp_path / "hook.py"
    log = tmp_path / "fired.log"
    script.write_text(
        "import json,sys\np=json.load(sys.stdin)\n"
        f"open({str(log)!r},'a').write(p['hook_event_name']+'\\n')\n"
        "print('sentinel-' + p['hook_event_name'])\n")
    command = shlex.join([sys.executable, str(script)])
    settings = tmp_path / "hooks.json"
    settings.write_text(json.dumps({"hooks": {
        "SessionStart": _one(command), "UserPromptSubmit": _one(command)}}))
    monkeypatch.setattr(hooks, "settings_paths", lambda *a, **kw: [str(settings)])
    policy = tmp_path / "system.md"
    policy.write_text("host-assembled policy")
    args = ["--workspace", str(tmp_path), "--system-file", str(policy),
            "--no-project-context", "--no-stream", "--no-fallback", "--quiet",
            "--json", "Yo dude"]
    return args, seen, log


def test_cli_sends_only_the_host_context_with_the_switch(harness, off, capsys):
    args, seen, log = harness
    assert cli.main(args) == 0
    capsys.readouterr()

    assert log.read_text().split() == ["SessionStart", "UserPromptSubmit"]
    (request,) = seen
    assert "sentinel-" not in str(request)
    assert "<hook-context>" not in str(request)
    assert "onecli-session-start-context" not in request[0]["content"]
    assert "host-assembled policy" in request[0]["content"]
    assert request[-1] == {"role": "user", "content": "Yo dude"}


def test_cli_still_injects_without_the_switch(harness, monkeypatch, capsys):
    monkeypatch.delenv(hooks.HOOK_CONTEXT_ENV, raising=False)
    args, seen, _ = harness
    assert cli.main(args) == 0
    capsys.readouterr()
    (request,) = seen
    assert "sentinel-SessionStart" in request[0]["content"]
    assert "sentinel-UserPromptSubmit" in request[-1]["content"]
