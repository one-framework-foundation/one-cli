"""Shell commands with a timeout that stops the whole process tree."""
from __future__ import annotations

import subprocess
import sys

from onecli import proctree, shells


def run_shell(command: str, *, timeout: float, cwd: str | None = None,
              input: str | None = None) -> subprocess.CompletedProcess:
    """`subprocess.run(command, shell=True, capture_output=True)` that stops it all.

    On timeout `subprocess.run` kills only the shell; `sleep 999 &` or a dev
    server it started keeps running after the caller has moved on. Here the
    command gets its own session and the whole session is killed. Raises
    `subprocess.TimeoutExpired` like `run`. Output decodes leniently.

    For unattended commands (done-check, hooks, guards): without `input` the
    command reads /dev/null, and its own session has no controlling terminal.
    Commands a person typed at the prompt keep their terminal and do not use this.
    """
    argv, shell = _argv(command)
    proc = subprocess.Popen(
        argv, shell=shell, cwd=cwd, text=True, encoding="utf-8", errors="replace",
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, **proctree.group_kwargs(),
    )
    completed = False
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
        completed = True
    finally:
        if not completed:
            try:
                proctree.kill_group(proc.pid)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe:
                    pipe.close()
    return subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)


def _argv(command: str) -> tuple[str | list[str], bool]:
    """Popen's command and shell flag. Hooks, guards and done-checks are
    written for a POSIX shell (`...; exit 2`). On Windows shell=True would hand
    them to cmd.exe, which reads `;` as text, so `exit 2` never runs and a
    refusing hook exits 0. There they run in the same non-WSL bash as the bash
    tool; with none, the command cannot run (OSError), which fails closed."""
    if sys.platform != "win32":
        return command, True
    try:
        return [shells.bash_path(), "-c", command], False
    except shells.ShellUnavailable as exc:
        raise OSError(str(exc)) from exc
