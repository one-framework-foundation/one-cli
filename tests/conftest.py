"""Test isolation, platform skips, and shared fixtures."""
import os
import signal
import sys

import pytest

# Reject fake children with a broadcast or init PID before cleanup can send
# a real signal to the test host's processes.
_real_kill = os.kill
# On Windows os.kill with signal 0 or 1 is GenerateConsoleCtrlEvent: Ctrl+C or
# Ctrl+Break to every process on the console, the test runner included. A POSIX
# liveness probe `os.kill(pid, 0)` there aborts the whole run.
_CONSOLE_EVENTS = (signal.CTRL_C_EVENT, signal.CTRL_BREAK_EVENT) if sys.platform == "win32" else ()


def _guarded_kill(pid, sig):
    if pid in (-1, 0, 1):
        raise RuntimeError(f"test refused os.kill({pid}, {sig}): broadcast or init target")
    if sig in _CONSOLE_EVENTS:
        raise RuntimeError(f"test refused os.kill({pid}, {sig}): a console control event on Windows")
    return _real_kill(pid, sig)


os.kill = _guarded_kill

# Windows has no process groups and no os.killpg.
if hasattr(os, "killpg"):
    _real_killpg = os.killpg

    def _guarded_killpg(pgid, sig):
        if pgid <= 1:
            raise RuntimeError(f"test refused os.killpg({pgid}, {sig}): kill(-{pgid}) reaches every process")
        return _real_killpg(pgid, sig)

    os.killpg = _guarded_killpg


# Test modules that import a POSIX-only module at import time, so on Windows
# collection itself fails and aborts the run. The values identify the Windows
# porting tasks that can restore collection.
_POSIX_ONLY_SUITES = {
    # Real Unix pseudo-terminals; pure renderer tests also run on Windows.
    "test_terminal_mouse_split.py": "T4",
    "test_terminal_readline.py": "T4",
    # T7: these read `os.getuid()`, which Windows does not have.
    "test_preflight.py": "T7",
    "test_workspace_permissions.py": "T7",
}



def _ignored_on(platform):
    return list(_POSIX_ONLY_SUITES) if platform == "win32" else []


collect_ignore = _ignored_on(sys.platform)


def pytest_report_header(config):
    if collect_ignore:
        return [f"windows: not collected, POSIX-only until {task}: {name}"
                for name, task in _POSIX_ONLY_SUITES.items()]


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "posix_bash: runs a real POSIX bash; skipped on Windows when only the WSL launcher exists")
    config.addinivalue_line(
        "markers", "curses_ui: drives the curses terminal UI; skipped where `_curses` is missing (Windows, until T4)")
    config.addinivalue_line(
        "markers", "symlink: creates a symlink; skipped where this account may not (Windows without the privilege)")


def _posix_bash_skip(platform):
    """The skip reason for `posix_bash` tests, None when they can run.

    On Windows a bare `bash` is the WSL launcher, and a stuck WSL hung these
    tests instead of failing them. They run only against a non-WSL bash.
    """
    if platform != "win32":
        return None
    from onecli import shells
    path, reason = shells.find_bash()
    return None if path else reason


def _curses_skip():
    """The skip reason for `curses_ui` tests, None when `_curses` imports."""
    import importlib.util
    if importlib.util.find_spec("_curses") is not None:
        return None
    return "the terminal UI is built on curses, which this Python lacks; ported in T4"


SYMLINK_SKIP = "symlink creation needs SeCreateSymbolicLinkPrivilege (admin token or Developer Mode)"


def _symlink_skip(platform=sys.platform):
    """The skip reason for `symlink` tests, None when this account can make one.

    Windows grants symlink creation only to an elevated token or with Developer
    Mode on; a service account such as NETWORK SERVICE gets WinError 1314. Probe
    once with a real link rather than guess from the platform.
    """
    if platform != "win32":
        return None
    import tempfile
    with tempfile.TemporaryDirectory(prefix="one-symlink-probe-") as tmp:
        target = os.path.join(tmp, "target")
        open(target, "w").close()
        try:
            os.symlink(target, os.path.join(tmp, "link"))
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                return SYMLINK_SKIP
            raise
    return None


def pytest_collection_modifyitems(config, items):
    skips = {}
    symlink_reason = _symlink_skip()
    if symlink_reason is not None:
        skips["symlink"] = pytest.mark.skip(reason=symlink_reason)
    bash_reason = _posix_bash_skip(sys.platform)
    if bash_reason is not None:
        skips["posix_bash"] = pytest.mark.skip(reason=f"needs POSIX bash: {bash_reason}")
    curses_reason = _curses_skip()
    if curses_reason is not None:
        skips["curses_ui"] = pytest.mark.skip(reason=curses_reason)
    for item in items:
        for keyword, skip in skips.items():
            if keyword in item.keywords:
                item.add_marker(skip)




# Replace state paths bound to the operator's home when modules import.
_HOME_PATHS = {
    "onecli.inputline": ["HISTORY"],
    "onecli.orc": ["RUN_DIR"],
    "onecli.jobs": ["JOB_DIR"],
    "onecli.session": ["SESSION_DIR"],
    "onecli.serving.serve": ["LOG_DIR"],
    "onecli.spill": ["SPILL_DIR"],
    "onecli.update": ["STATE_DIR", "CACHE", "CONFIG"],
    "onecli.chat": ["HISTORY_FILE"],
    "onecli.serving.tune": ["LEDGER"],
    "onecli.config": ["PROVIDER_DIR"],
    "onecli.relay.server": ["RELAY_HOME", "RELAY_TOKENS"],
    "onecli.tasks": ["TASK_DIR"],
    "onecli.serving.catalog": ["USER_CATALOG"],
    "onecli.evals.corpus": ["DEFAULT_ROOT"],
    "onecli.evals.modeleval.runner": ["DEFAULT_ROOT"],
    "onecli.senses.logbook": ["LOG_PATH"],
}


def _HOME_ENV(home):
    """Env overrides that point home-derived paths at the throwaway home."""
    return {"ONE_SENSES_LOG": str(home / ".one-cli" / "senses_log.jsonl")}


_REAL_HOME_PATHS = {}  # (module, attr) -> import-time value, captured once


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    """Point HOME and every home-derived state path at a fresh directory."""
    import importlib
    from pathlib import Path

    real_home = Path(os.path.expanduser("~"))
    home = tmp_path_factory.mktemp("home")
    for name, attrs in _HOME_PATHS.items():
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        for attr in attrs:
            value = _REAL_HOME_PATHS.setdefault((name, attr), getattr(module, attr))
            monkeypatch.setattr(module, attr, type(value)(home / Path(value).relative_to(real_home)))
    # Only after the imports above, which bind their paths to the real home.
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for key, value in _HOME_ENV(home).items():
        monkeypatch.setenv(key, value)
    from onecli import checkpoints
    monkeypatch.setattr(checkpoints, "ROOT", str(home / ".one-cli" / "checkpoints"))
    return home
