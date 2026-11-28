"""The shell tools read their pipes without select() on Windows.

Windows select() takes only sockets, so reading a pipe through selectors
failed every bash and powershell call with WinError 10038. The thread reader
that replaces it runs here on every platform; the real-shell tests run only
on Windows, and do not stub `_execute`.
"""
import shutil
import subprocess
import sys
import types

import pytest

from onecli import proctree, shells
from onecli.tools import shell

def windows_only(test):
    """Runs a real Windows shell; part of the Windows CI job (`-m windows`)."""
    skip = pytest.mark.skipif(sys.platform != "win32", reason="runs a real Windows shell")
    return pytest.mark.windows(skip(test))


@pytest.fixture
def threaded(monkeypatch):
    """The Windows pipe reader, on whatever host runs the test."""
    monkeypatch.setattr(shell, "_read_pipes", lambda: shell._read_threaded)


def run_python(tmp_path, source, timeout=20):
    return shell._execute([sys.executable, "-c", source], str(tmp_path), source, timeout)


def test_windows_reads_pipes_with_threads(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert shell._read_pipes() is shell._read_threaded


def test_thread_reader_keeps_stdout_stderr_and_exit(tmp_path, threaded):
    out = run_python(tmp_path, "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)")
    assert out == "exit 3\nout\nerr"


def test_thread_reader_folds_crlf_and_cr(tmp_path, threaded):
    out = run_python(tmp_path, "import sys; sys.stdout.buffer.write(b'a\\r\\nb\\rc\\n')")
    assert out == "exit 0\na\nb\nc"


def test_thread_reader_times_out_and_kills(tmp_path, threaded):
    out = run_python(tmp_path, "import time; print('started', flush=True); time.sleep(30)", timeout=1)
    assert out.startswith("error: command timed out after 1s")


def test_thread_reader_caps_runaway_output(tmp_path, threaded, monkeypatch):
    monkeypatch.setattr(shell, "OUTPUT_CAP", 4096)
    out = run_python(tmp_path, "import sys\nwhile True: sys.stdout.write('y' * 1024)")
    assert "output exceeded 4096 bytes; the command was killed" in out
    assert out.split("\n")[1] == "y" * 4096


@pytest.fixture
def taskkill(monkeypatch):
    """A Windows kill_group whose taskkill answers rc/stderr."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(proctree, "_JOBS", {})

    def answer(rc, stderr=b"", leader_alive=False):
        monkeypatch.setattr(proctree.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, rc, b"", stderr))
        monkeypatch.setattr(proctree, "windows_process_exists", lambda pid: leader_alive)
    return answer


def test_a_partial_taskkill_whose_leader_is_gone_succeeds(taskkill):
    taskkill(255, b"ERROR: The process with PID 7 (child process of PID 5) could not be terminated.")
    proctree.kill_group(5)


def test_a_failed_taskkill_names_its_code_and_message(taskkill):
    taskkill(255, b"ERROR: Access is denied.", leader_alive=True)
    with pytest.raises(OSError, match=r"taskkill 5 failed: rc 255: ERROR: Access is denied\."):
        proctree.kill_group(5)


def test_a_job_object_kills_children_after_the_leader_exits(taskkill, monkeypatch):
    killed = []
    monkeypatch.setitem(proctree._JOBS, 5, 99)
    monkeypatch.setattr(proctree, "_job_active", lambda job: True)
    monkeypatch.setattr(proctree, "_job_terminate", killed.append)
    taskkill(128)  # The leader alone is gone: taskkill would say "not found".
    assert proctree.group_alive(5)
    proctree.kill_group(5)
    assert killed == [99]


def test_an_empty_job_object_is_a_gone_group(taskkill, monkeypatch):
    monkeypatch.setitem(proctree._JOBS, 5, 99)
    monkeypatch.setattr(proctree, "_job_active", lambda job: False)
    assert not proctree.group_alive(5)
    with pytest.raises(ProcessLookupError):
        proctree.kill_group(5)


def test_a_job_left_running_is_named_and_reaped(taskkill, monkeypatch):
    """Windows has no pgid to find a command's leftovers by: its Job Object
    is the record, and reap() terminates and closes it."""
    killed, closed = [], []
    monkeypatch.setitem(proctree._JOBS, 5, 99)
    monkeypatch.setattr(proctree, "_job_active", lambda job: job not in killed)
    monkeypatch.setattr(proctree, "_job_pids", lambda job: [7])
    monkeypatch.setattr(proctree, "windows_process_exists", lambda pid: pid == 7)
    monkeypatch.setattr(proctree, "_job_terminate", killed.append)
    monkeypatch.setattr(proctree, "_job_close", closed.append)
    monkeypatch.setattr(shell, "_LEFT_RUNNING", {})
    member = shell._member(5)
    assert member == "5:99"
    assert shell._same(member) and not shell._same("5:0")
    shell._LEFT_RUNNING[5] = ("sleep 60 &", member)
    assert shell.reap() == ["pgid 5 (sleep 60 &)"]
    assert killed == [99] and closed == [99] and 5 not in proctree._JOBS


@windows_only
def test_the_powershell_tool_runs_for_real(tmp_path):
    out = shell.powershell(str(tmp_path), "Write-Output hi; [Console]::Error.WriteLine('err'); exit 3")
    assert out == "exit 3\nhi\nerr"


@windows_only
def test_the_powershell_tool_times_out(tmp_path):
    out = shell.powershell(str(tmp_path), "Start-Sleep -Seconds 30", timeout=2)
    assert out.startswith("error: command timed out after 2s")


@windows_only
def test_the_powershell_tool_kills_a_child_that_outlives_the_timeout(tmp_path):
    ready = tmp_path / "ready"
    child = tmp_path / "child.py"
    child.write_text(f"import os, time; open({str(ready)!r}, 'w').write(str(os.getpid())); time.sleep(60)")
    command = (f"Start-Process -NoNewWindow -FilePath '{sys.executable}' -ArgumentList '\"{child}\"'; "
               "Start-Sleep -Seconds 30")
    out = shell.powershell(str(tmp_path), command, timeout=5)
    assert out.startswith("error: command timed out")
    assert not proctree.windows_process_exists(int(ready.read_text()))


@windows_only
def test_the_bash_tool_runs_for_real(tmp_path):
    path, reason = shells.find_bash()
    if path is None:
        pytest.skip(reason)
    assert shell.bash(str(tmp_path), "echo hi; echo err >&2; exit 3") == "exit 3\nhi\nerr"


# -- hooks, guards and done-checks (shellrun) -------------------------------


@pytest.fixture
def shellrun_on_windows(monkeypatch):
    """shellrun as Windows sees it, with this host's bash standing in for Git Bash.

    On real Windows `shutil.which("bash")` can be the WSL launcher in System32,
    so there the real bash_path (Git Bash, never WSL) stays in place."""
    from onecli import shellrun
    monkeypatch.setattr(shellrun, "sys", types.SimpleNamespace(platform="win32"))
    if sys.platform != "win32":
        monkeypatch.setattr(shells, "bash_path", lambda: shutil.which("bash"))
    return shellrun


@pytest.mark.skipif(not shutil.which("bash"), reason="needs a bash")
def test_a_hook_command_runs_in_bash_not_cmd(shellrun_on_windows):
    """cmd.exe reads `; exit 2` as text, so a refusing hook exited 0 and the
    refused call ran. `[[` is bash-only: /bin/sh or cmd would not exit 2."""
    proc = shellrun_on_windows.run_shell("echo refused >&2; [[ a == a ]] && exit 2",
                                         timeout=10, input="{}")
    assert proc.returncode == 2
    assert proc.stderr.strip() == "refused"


def test_no_bash_means_the_hook_cannot_run(shellrun_on_windows, monkeypatch):
    def missing():
        raise shells.ShellUnavailable("no non-WSL bash on this Windows host")
    monkeypatch.setattr(shells, "bash_path", missing)
    with pytest.raises(OSError, match="non-WSL bash"):
        shellrun_on_windows.run_shell("exit 0", timeout=10)
