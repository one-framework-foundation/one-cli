"""T6: process trees on Windows, exercised on Linux by substituting the
Windows pieces (sys.platform, no os.killpg, a recorded taskkill)."""
import os
import subprocess
import sys
import time
import types

import pytest

from onecli import jobs, proctree, shellrun
from onecli.tools import shell


@pytest.fixture
def windows(monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        return types.SimpleNamespace(returncode=calls_rc.pop(0) if calls_rc else 0)

    calls_rc: list[int] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(os, "killpg", raising=False)
    monkeypatch.setattr(proctree.subprocess, "run", fake_run)
    monkeypatch.setattr(proctree, "windows_process_exists", lambda pid: True)
    return types.SimpleNamespace(calls=calls, rc=calls_rc)


def test_new_group_on_windows_is_a_process_group(windows):
    assert proctree.group_kwargs() == {"creationflags": 0x200}


def test_kill_group_ends_the_tree_with_taskkill(windows):
    proctree.kill_group(4242)
    proctree.kill_group(4243, force=False)
    assert windows.calls == [["taskkill", "/T", "/F", "/PID", "4242"],
                             ["taskkill", "/T", "/F", "/PID", "4243"]]


def test_kill_group_reports_a_gone_tree(windows):
    windows.rc.append(128)
    with pytest.raises(ProcessLookupError):
        proctree.kill_group(4242)


def test_group_alive_asks_windows_not_killpg(windows):
    assert shell._group_alive(4242)


def test_stop_process_on_windows_uses_taskkill(windows):
    proc = types.SimpleNamespace(wait=lambda timeout=None: 0)
    jobs.stop_process(proc, 4242)
    assert windows.calls and all(c[:3] == ["taskkill", "/T", "/F"] for c in windows.calls)


def test_posix_kwargs_unchanged():
    if sys.platform == "win32":
        pytest.skip("POSIX path")
    assert proctree.group_kwargs() == {"start_new_session": True}


def test_posix_timeout_kills_the_child_too(tmp_path):
    if sys.platform == "win32":
        pytest.skip("POSIX path")
    pidfile = tmp_path / "child"
    with pytest.raises(subprocess.TimeoutExpired):
        shellrun.run_shell(f"sleep 60 & echo $! > {pidfile}; wait", cwd=str(tmp_path), timeout=1)
    child = int(pidfile.read_text())
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("child of the timed-out shell survived")
