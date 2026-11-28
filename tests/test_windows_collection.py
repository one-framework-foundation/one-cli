"""Every test module that cannot import on Windows is kept out of collection there."""
import subprocess
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent

# Imports every test module in a fresh interpreter with the POSIX-only pieces a
# Windows Python lacks removed, and prints the ones that fail to import. fcntl
# stays: without it product code switches to msvcrt, which Linux cannot load.
_PROBE = r"""
import importlib.util, os, sys
from pathlib import Path
# windows-curses supplies curses on Windows; only termios stays absent.
for name in ("termios",):
    sys.modules[name] = None
for name in ("getuid", "geteuid", "getgid", "getegid"):
    if hasattr(os, name):
        delattr(os, name)
tests = Path(sys.argv[1])
sys.path[:0] = [str(tests), str(tests.parent)]
for path in sorted(tests.glob("test_*.py")):
    spec = importlib.util.spec_from_file_location("probe_" + path.stem, path)
    try:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    except (ImportError, AttributeError):
        print(path.name)
"""


def _conftest():
    conftest = TESTS / "conftest.py"
    return next(m for m in list(sys.modules.values())
                if getattr(m, "__file__", None) and Path(m.__file__) == conftest)


def test_collect_ignore_only_on_windows():
    conftest = _conftest()
    assert conftest._ignored_on("linux") == []
    assert sorted(conftest._ignored_on("win32")) == sorted(conftest._POSIX_ONLY_SUITES)


def test_modules_failing_to_import_on_windows_are_not_collected():
    out = subprocess.run([sys.executable, "-c", _PROBE, str(TESTS)],
                         capture_output=True, text=True, timeout=300, check=True).stdout
    failing = set(out.split())
    ignored = set(_conftest()._ignored_on("win32"))
    assert failing == ignored


def test_symlink_tests_skip_only_when_the_account_cannot_link(monkeypatch):
    conftest = _conftest()
    assert conftest._symlink_skip("linux") is None

    def refused(src, dst, *a, **k):
        exc = OSError(22, "A required privilege is not held by the client")
        exc.winerror = 1314
        raise exc

    monkeypatch.setattr(conftest.os, "symlink", refused)
    assert conftest._symlink_skip("win32") == conftest.SYMLINK_SKIP

    def other(src, dst, *a, **k):
        raise OSError(13, "access denied")

    # Any other failure is a real error, never a quiet skip.
    monkeypatch.setattr(conftest.os, "symlink", other)
    import pytest
    with pytest.raises(OSError):
        conftest._symlink_skip("win32")
