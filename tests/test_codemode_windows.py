"""Code mode starts and talks to its program on every platform, Windows too."""

from __future__ import annotations

import subprocess

import pytest

from onecli import codemode
from onecli import tools as toolkit

pytestmark = pytest.mark.windows


def test_a_program_reads_through_the_binding_on_this_platform(tmp_path):
    """Windows has no pass_fds; the socket must still reach the program."""
    (tmp_path / "a.txt").write_text("hello\n")
    calls = []

    def call_tool(name, args):
        calls.append((name, args))
        return toolkit.run(name, args, str(tmp_path)), False

    out = codemode.execute('print("GOT", "hello" in one.read(path="a.txt"))',
                           str(tmp_path), call_tool, timeout=30)
    assert "GOT True" in out.output, out.output
    assert calls == [("read", {"path": "a.txt"})]
    assert out.exit_code == 0


def test_a_start_failure_is_a_clean_result_and_closes_the_output(tmp_path, monkeypatch):
    """Popen raised AssertionError for pass_fds on Windows, past `except OSError`,
    and left the output file open, which locked the temp folder."""
    seen = {}

    def refuse(*args, **kwargs):
        seen["stdout"] = kwargs["stdout"]
        raise AssertionError("pass_fds not supported on Windows.")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    out = codemode.execute("print(1)", str(tmp_path), lambda n, a: ("", False), timeout=5)
    assert out.exit_code == -1
    assert out.output.startswith("error: could not start the program:")
    assert seen["stdout"].closed
