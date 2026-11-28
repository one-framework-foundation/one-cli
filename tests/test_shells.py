"""one-cli never starts WSL: bare `bash` on Windows is the WSL launcher.

A stuck WSL VM hangs every shell call. These fake a Windows host, so
they run on every platform.
"""
import sys

import pytest

from onecli import jobs, shells
from onecli.evals import corpus
from onecli.tools import shell

WSL_BASH = r"C:\Windows\System32\bash.exe"
GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"


@pytest.fixture
def windows(monkeypatch):
    """A Windows host whose PATH holds the given bash files, and pwsh."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")

    def install(*bashes):
        monkeypatch.setattr(shells, "_candidates", lambda name: list(bashes))
        monkeypatch.setattr(shells.os.path, "isfile", lambda p: p in bashes)
        monkeypatch.setattr(shells, "powershell_path", lambda: r"C:\pwsh\pwsh.exe")
    return install


def test_the_resolver_refuses_the_system32_wsl_launcher(windows):
    windows(WSL_BASH)
    with pytest.raises(shells.ShellUnavailable, match="WSL launcher"):
        shells.bash_path()


def test_the_resolver_refuses_a_windowsapps_alias(windows):
    alias = r"C:\Users\t\AppData\Local\Microsoft\WindowsApps\bash.exe"
    windows(alias)
    with pytest.raises(shells.ShellUnavailable, match="WindowsApps"):
        shells.bash_path()


def test_the_resolver_skips_wsl_for_a_real_bash_later_on_path(windows):
    windows(WSL_BASH, GIT_BASH)
    assert shells.bash_path() == GIT_BASH


def test_the_powershell_tool_runs_powershell_on_windows(windows, monkeypatch):
    windows()
    seen = []
    monkeypatch.setattr(shell, "_execute", lambda argv, *a: seen.append(argv) or "exit 0")
    assert shell.powershell(".", "Get-ChildItem") == "exit 0"
    assert seen == [[r"C:\pwsh\pwsh.exe", "-NoProfile", "-NonInteractive", "-Command", "Get-ChildItem"]]


def test_the_bash_tool_refuses_wsl_by_name_and_runs_nothing(windows, monkeypatch):
    windows(WSL_BASH)
    monkeypatch.setattr(shell, "_execute", lambda *a: pytest.fail("ran a command"))
    out = shell.bash(".", "echo hi")
    assert out.startswith("error:") and "WSL launcher" in out and "powershell" in out


def test_a_background_job_runs_powershell_on_windows(windows):
    windows(WSL_BASH)
    assert shells.job_argv("echo one")[:4] == [r"C:\pwsh\pwsh.exe", "-NoProfile", "-NonInteractive", "-Command"]


def test_job_start_reports_a_missing_shell_and_leaves_no_log(tmp_path, monkeypatch):
    def none(command):
        raise shells.ShellUnavailable("no shell here")
    monkeypatch.setattr(shells, "job_argv", none)
    store = jobs.JobStore("s1", root=tmp_path / "jobs")
    out = jobs.job_start(str(tmp_path), "echo one", jobs=store)
    assert out == "error: could not start job: no shell here"
    assert not list((tmp_path / "jobs").rglob("*.log"))


def test_the_oracle_never_runs_solve_sh_through_wsl(windows, monkeypatch):
    windows(WSL_BASH)
    monkeypatch.setattr(corpus, "_run", lambda *a, **k: pytest.fail("ran solve.sh"))

    class Task:
        name = "t"
        solution = "solve.sh"

        def setup(self, workspace):
            pass

        def grade(self, workspace, transcript):
            return type("Grade", (), {"ok": False})()

    result = corpus.oracle(Task())
    assert not result.admitted and "WSL launcher" in result.detail


def test_posix_bash_tests_skip_on_windows_with_the_reason(windows):
    windows(WSL_BASH)
    conftest = sys.modules["conftest"]
    assert "WSL launcher" in conftest._posix_bash_skip("win32")
    assert conftest._posix_bash_skip("linux") is None
