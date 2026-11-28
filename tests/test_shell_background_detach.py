"""A command that backgrounds a child without redirecting it returns once its
own shell has exited, instead of blocking on the child's inherited pipes."""
import time

import pytest

from onecli.tools import shell


@pytest.fixture(autouse=True)
def _reap():
    yield
    shell.reap()


@pytest.mark.parametrize("reader", ["selected", "threaded"])
def test_a_backgrounded_child_does_not_hold_the_call(tmp_path, monkeypatch, reader):
    if reader == "selected" and shell.sys.platform == "win32":
        pytest.skip("selectors do not take pipes on Windows")
    read = getattr(shell, f"_read_{reader}")
    monkeypatch.setattr(shell, "_read_pipes", lambda: read)
    started = time.monotonic()
    out = shell.bash(str(tmp_path), "echo before; sleep 20 &", timeout=60)
    elapsed = time.monotonic() - started
    assert elapsed < 10, elapsed
    assert out.startswith("exit 0")
    assert "before" in out
    assert "left a process running in the background" in out
    reaped = shell.reap()
    assert len(reaped) == 1 and "sleep 20" in reaped[0]


def test_output_written_before_the_quiet_grace_is_kept(tmp_path):
    out = shell.bash(str(tmp_path), "(sleep 0.1; echo late) & echo early", timeout=30)
    assert "early" in out and "late" in out


def test_a_plain_command_leaves_nothing_running(tmp_path):
    out = shell.bash(str(tmp_path), "echo done", timeout=30)
    assert out == "exit 0\ndone"
    assert shell.reap() == []
