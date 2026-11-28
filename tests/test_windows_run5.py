"""Windows fixes from full run 5, exercised on Linux by substituting the
Windows pieces (ntpath, no O_NOFOLLOW, no getuid)."""
import ntpath
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from onecli import checkpoints, permissions, secureio
from onecli.sandbox import shell


@pytest.fixture
def windows_paths(monkeypatch):
    fake_os = types.SimpleNamespace(path=ntpath)
    monkeypatch.setattr(permissions, "os", fake_os)
    monkeypatch.setattr(permissions, "resolve_path", lambda ws, p: ntpath.join(ws, p))


def test_roots_guard_allows_a_windows_subpath(windows_paths):
    guard = permissions.RootsGuard(roots=[r"C:\Users\T\ws"], workspace=r"C:\Users\T\ws")
    assert guard.check("read", {"path": "x"}, mutating=False).allowed
    assert guard.check("read", {"path": r"c:\users\t\WS\sub\y"}, mutating=False).allowed
    assert not guard.check("read", {"path": r"C:\Users\T\ws2\y"}, mutating=False).allowed
    assert not guard.check("read", {"path": r"D:\ws\y"}, mutating=False).allowed


def test_roots_guard_posix_prefix_is_not_containment(tmp_path):
    ws = tmp_path / "ws"
    guard = permissions.RootsGuard(roots=[str(ws)], workspace=str(ws))
    assert guard.check("read", {"path": "x"}, mutating=False).allowed
    assert not guard.check("read", {"path": str(tmp_path / "ws2" / "x")}, mutating=False).allowed


def test_alive_sends_no_signal_on_windows(monkeypatch):
    sent, asked = [], []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(checkpoints, "_windows_process_exists", lambda pid: asked.append(pid) or True)
    assert checkpoints._alive(4242)
    assert sent == [] and asked == [4242]


def test_snapshot_copy_and_artifact_without_o_nofollow(monkeypatch, tmp_path):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.setattr(os, "supports_dir_fd", set())
    src, dest = tmp_path / "src", tmp_path / "dest"
    (src / "d").mkdir(parents=True)
    (src / "d" / "f.txt").write_text("hi")
    dest.mkdir()
    shell._copy(src, dest, 1 << 20, 100)
    assert (dest / "d" / "f.txt").read_text() == "hi"
    result = shell.SandboxResult(0, "", dest)
    assert shell.read_artifact(result, "d/f.txt") == b"hi"


def test_private_walk_mkdir_0o777_and_icacls_on_created_parents(monkeypatch, tmp_path):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "fchmod", raising=False)
    monkeypatch.delattr(os, "getuid", raising=False)
    monkeypatch.setattr(os, "supports_dir_fd", set())
    monkeypatch.setattr(secureio, "_made_private", set())
    secureio._current_sid.cache_clear()
    sid = "S-1-5-21-1-2-3-1001"
    modes, calls = [], []
    real_mkdir = os.mkdir

    def mkdir(path, mode=0o777, **kw):
        modes.append((str(path), mode))
        return real_mkdir(path, mode, **kw)

    def run(argv, **kwargs):
        calls.append(argv)
        out = f'"pc\\\\u","{sid}"\r\n' if argv[0] == "whoami" else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    monkeypatch.setattr(os, "mkdir", mkdir)
    monkeypatch.setattr(secureio, "_run", run)
    (tmp_path / "have").mkdir()
    with secureio.directory(tmp_path / "have" / "a" / "b", create=True, private=True):
        pass
    secureio._current_sid.cache_clear()
    have = tmp_path / "have"
    modes = [(path, mode) for path, mode in modes if Path(path).is_relative_to(have) and Path(path) != have]
    assert modes == [(str(tmp_path / "have" / "a"), 0o777), (str(tmp_path / "have" / "a" / "b"), 0o777)]
    icacls = [argv[1] for argv in calls if argv[0] == "icacls"]
    assert icacls == [str(tmp_path / "have" / "a"), str(tmp_path / "have" / "a" / "b")]


def test_suite_home_is_isolated(_isolated_home):
    from onecli import session
    assert checkpoints.backup_root().startswith(str(_isolated_home))
    assert Path(session.SESSION_DIR).is_relative_to(_isolated_home)
    assert Path.home() == _isolated_home
