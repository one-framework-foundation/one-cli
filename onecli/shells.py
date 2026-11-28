"""Which shell runs a command, resolved in one place.

On Windows a bare `bash` resolves to C:\\Windows\\System32\\bash.exe, the WSL
launcher, and one-cli must never depend on WSL: a stuck WSL VM hangs every
shell call. So on Windows a bash is accepted
only when it is not a WSL launcher (a Git for Windows bash, say), and a missing
one fails loudly with its reason instead of falling back to WSL. Shell and job
commands on Windows run through PowerShell: pwsh when installed, else the
built-in powershell.exe.
"""
from __future__ import annotations

import os
import shutil
import sys


class ShellOutput(str):
    """Tool output with the exit status supplied by the process runner."""

    exit_code: int | None

    def __new__(cls, text: str, exit_code: int | None) -> ShellOutput:
        result = super().__new__(cls, text)
        result.exit_code = exit_code
        return result

    def __reduce__(self) -> tuple[type[ShellOutput], tuple[str, int | None]]:
        return type(self), (str(self), self.exit_code)


class ShellUnavailable(RuntimeError):
    """No acceptable shell; the message names why."""


def wsl_launcher(path: str) -> str:
    """Why `path` is a WSL launcher, "" when it is not one.

    The launchers live in %SystemRoot%\\System32 (bash.exe, wsl.exe) and in a
    WindowsApps directory (the Store's App Execution Aliases).
    """
    def norm(p: str) -> str:
        # Windows paths compare case-insensitively with either separator.
        return p.replace("/", "\\").lower().rstrip("\\")
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    if norm(path).startswith(norm(root) + "\\system32\\"):
        return f"{path} is the WSL launcher under %SystemRoot%\\System32"
    if "\\windowsapps\\" in norm(path):
        return f"{path} is a WSL App Execution Alias under WindowsApps"
    return ""


def _candidates(name: str) -> list[str]:
    """Every `name` on PATH, in PATH order."""
    found = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        hit = shutil.which(name, path=entry)
        if hit and hit not in found:
            found.append(hit)
    return found


def find_bash() -> tuple[str | None, str]:
    """(path, "") for a usable bash, or (None, reason) when there is none."""
    if sys.platform != "win32":
        path = shutil.which("bash")
        return (path, "") if path else (None, "no bash on PATH")
    refused = []
    program_files = os.environ.get("ProgramFiles") or r"C:\Program Files"
    for path in _candidates("bash") + [os.path.join(program_files, "Git", "bin", "bash.exe")]:
        if not os.path.isfile(path):
            continue
        reason = wsl_launcher(path)
        if reason:
            refused.append(reason)
            continue
        return path, ""
    why = "; ".join(refused) if refused else "no bash on PATH"
    return None, f"no non-WSL bash on this Windows host ({why}); one-cli never uses WSL"


def bash_path() -> str:
    path, reason = find_bash()
    if path is None:
        raise ShellUnavailable(reason)
    return path


def powershell_path() -> str:
    for name in ("pwsh", "powershell"):
        path = shutil.which(name)
        if path:
            return path
    raise ShellUnavailable("neither pwsh nor powershell.exe is on PATH")


def powershell_argv(command: str) -> list[str]:
    return [powershell_path(), "-NoProfile", "-NonInteractive", "-Command", command]


def bash_argv(command: str) -> list[str]:
    """The bash tool's command line: pipefail, login shell."""
    return [bash_path(), "-o", "pipefail", "-lc", command]


def job_argv(command: str) -> list[str]:
    """A background job: PowerShell on Windows, a login bash elsewhere."""
    if sys.platform == "win32":
        return powershell_argv(command)
    return [bash_path(), "-lc", command]
