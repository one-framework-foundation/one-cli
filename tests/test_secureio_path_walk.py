"""secureio without O_NOFOLLOW, O_DIRECTORY or dir_fd, as on Windows.

Runs on Linux with those features removed from os, so the path walk is
exercised everywhere CI runs.
"""
import os
import subprocess

import pytest

from onecli import secureio


@pytest.fixture
def windows_os(monkeypatch):
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
    monkeypatch.delattr(os, "fchmod", raising=False)
    monkeypatch.setattr(os, "supports_dir_fd", set())


def test_read_write_and_replace(windows_os, tmp_path):
    target = tmp_path / "a" / "b.txt"
    with secureio.text_file(target, "w", private=True) as fh:
        fh.write("one")
    with secureio.text_file(target) as fh:
        assert fh.read() == "one"
    secureio.replace_text(target, "two")
    assert target.read_text() == "two"
    assert [p.name for p in target.parent.iterdir()] == ["b.txt"]
    secureio.atomic_write_text(target, "three", private=True)
    assert target.read_text() == "three"


@pytest.mark.symlink
def test_symlink_leaf_refused(windows_os, tmp_path):
    real = tmp_path / "real.txt"
    real.write_text("secret")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(OSError):
        with secureio.text_file(link) as fh:
            fh.read()
    with pytest.raises(OSError):
        secureio.replace_text(link, "overwrite")
    assert real.read_text() == "secret" and link.is_symlink()


@pytest.mark.symlink
def test_symlinked_parent_refused(windows_os, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linkdir").symlink_to(real)
    with pytest.raises(OSError):
        with secureio.text_file(tmp_path / "linkdir" / "new.txt", "w") as fh:
            fh.write("x")
    with pytest.raises(OSError):
        secureio.replace_text(tmp_path / "linkdir" / "new.txt", "x")
    assert list(real.iterdir()) == []


def test_job_log_created_without_dir_fd(windows_os, tmp_path):
    with secureio.directory(tmp_path / "jobs", create=True, private=True) as parent:
        fd = secureio.open_in(parent, "j1.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
    assert (tmp_path / "jobs" / "j1.log").is_file()


SID = "S-1-5-21-1111-2222-3333-1001"


@pytest.fixture
def icacls(windows_os, monkeypatch):
    """Windows: no getuid, so private storage goes through whoami and icacls."""
    monkeypatch.delattr(os, "getuid", raising=False)
    monkeypatch.setattr(secureio, "_made_private", set())
    clear = getattr(getattr(secureio, "_current_sid", None), "cache_clear", lambda: None)
    clear()
    calls = []

    def run(argv, **kwargs):
        assert "shell" not in kwargs and isinstance(argv, list)
        calls.append(argv)
        if argv[0] == "whoami":
            return subprocess.CompletedProcess(argv, 0, f'"desktop\\\\user","{SID}"\r\n', "")
        if run.fail:
            raise subprocess.CalledProcessError(5, argv, "", "Access is denied.")
        return subprocess.CompletedProcess(argv, 0, "", "")

    run.fail = False
    monkeypatch.setattr(secureio, "_run", run)
    yield calls, run
    clear()


def test_private_storage_is_restricted_to_the_current_sid(icacls, tmp_path):
    calls, _ = icacls
    target = tmp_path / "state" / "history"
    with secureio.text_file(target, "w", private=True) as fh:
        fh.write("x")
    assert calls == [
        ["whoami", "/user", "/fo", "csv", "/nh"],
        ["icacls", str(tmp_path / "state"), "/inheritance:r", "/grant:r", f"*{SID}:(OI)(CI)F"],
        ["icacls", str(target), "/inheritance:r", "/grant:r", f"*{SID}:F"],
    ]


def test_repeated_private_appends_run_icacls_once_per_path(icacls, tmp_path):
    """Every session append opens the file privately; icacls costs ~70 ms on
    Windows, so a path this process already restricted is not restricted again."""
    calls, _ = icacls
    target = tmp_path / "sessions" / "s.jsonl"
    for line in ("a", "b", "c"):
        with secureio.text_file(target, "a", private=True) as fh:
            fh.write(line)
    assert target.read_text() == "abc"
    assert [argv[1] for argv in calls if argv[0] == "icacls"] == [str(target.parent), str(target)]


def test_an_existing_file_made_elsewhere_is_still_restricted(icacls, tmp_path):
    calls, _ = icacls
    (tmp_path / "sessions").mkdir()
    with secureio.directory(tmp_path / "sessions", private=True):
        pass
    target = tmp_path / "sessions" / "s.jsonl"
    target.write_text("made by another tool\n")
    with secureio.text_file(target, "a", private=True) as fh:
        fh.write("x")
    assert ["icacls", str(target), "/inheritance:r", "/grant:r", f"*{SID}:F"] in calls


def test_icacls_failure_refuses_private_write(icacls, tmp_path):
    _, run = icacls
    run.fail = True
    with pytest.raises(PermissionError, match="current user"):
        with secureio.text_file(tmp_path / "secret", "w", private=True) as fh:
            fh.write("x")
    with pytest.raises(PermissionError, match="current user"):
        secureio.atomic_write_text(tmp_path / "job.json", "{}", private=True)
    assert not (tmp_path / "job.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="fake whoami/icacls are POSIX shell scripts")
def test_privacy_calls_ignore_a_faked_subprocess(windows_os, monkeypatch, tmp_path):
    """A test that fakes subprocess.run or Popen must not answer for icacls."""
    bin_dir, log = tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    for name, out in (("whoami", f'"desktop\\\\user","{SID}"'), ("icacls", "")):
        exe = bin_dir / name
        exe.write_text(f'#!/bin/sh\necho "{name} $*" >> "{log}"\necho \'{out}\'\n')
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delattr(os, "getuid", raising=False)
    monkeypatch.setattr(secureio, "_made_private", set())
    secureio._current_sid.cache_clear()

    def fake(*args, **kwargs):
        raise AssertionError("secureio went through the faked subprocess")

    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setattr(subprocess, "Popen", fake)
    try:
        with secureio.text_file(tmp_path / "state" / "history", "w", private=True) as fh:
            fh.write("x")
    finally:
        secureio._current_sid.cache_clear()
    assert log.read_text().splitlines() == [
        "whoami /user /fo csv /nh",
        f"icacls {tmp_path / 'state'} /inheritance:r /grant:r *{SID}:(OI)(CI)F",
        f"icacls {tmp_path / 'state' / 'history'} /inheritance:r /grant:r *{SID}:F",
    ]


@pytest.mark.symlink
def test_existing_state_root_is_made_private(icacls, monkeypatch, tmp_path):
    """Path walk: an existing (here symlinked) state root gets the same ACL
    the descriptor walk gives it with fchmod."""
    calls, _ = icacls
    home, target = tmp_path / "home", tmp_path / "dotfiles-state"
    home.mkdir()
    target.mkdir()
    (home / ".one-cli").symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(secureio.Path, "home", classmethod(lambda cls: home))
    with secureio.text_file(home / ".one-cli" / "sessions" / "rc.jsonl", "a", private=True) as fh:
        fh.write("x")
    assert [argv[1] for argv in calls if argv[0] == "icacls"][:2] == [
        str(target), str(target / "sessions")]
