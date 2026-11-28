"""Callers of secureio outside secureio, on both routes: the descriptor walk
(POSIX) and the path walk used where os lacks O_NOFOLLOW, dir_fd and pread.
"""
import os

import pytest

from onecli import secureio, session, skills
from onecli.tools import fs, search


@pytest.fixture(params=["descriptor", "path"])
def route(request, monkeypatch):
    if request.param == "descriptor" and not secureio._descriptor_walk():
        pytest.skip("no descriptor walk on this platform")
    if request.param == "path":
        monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
        monkeypatch.delattr(os, "O_DIRECTORY", raising=False)
        monkeypatch.delattr(os, "fchmod", raising=False)
        monkeypatch.delattr(os, "pread", raising=False)
        monkeypatch.setattr(os, "supports_dir_fd", set())
    assert secureio._descriptor_walk() == (request.param == "descriptor")
    return request.param


def test_session_append_after_partial_line(route, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "SESSION_DIR", tmp_path / "sessions")
    session.append("s1", {"kind": "meta", "title": "a"})
    with open(session.path_for("s1"), "a") as fh:
        fh.write('{"partial"')
    session.append("s1", {"kind": "meta", "title": "b"})
    lines = session.path_for("s1").read_text().splitlines()
    assert lines[1] == '{"partial"' and '"title": "b"' in lines[2]


def test_pread_fallback_keeps_position(route, tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abcdef")
    fd = os.open(path, os.O_RDONLY)
    try:
        os.lseek(fd, 2, os.SEEK_SET)
        assert session._pread(fd, 1, 4) == b"e"
        assert os.lseek(fd, 0, os.SEEK_CUR) == 2
    finally:
        os.close(fd)


def test_save_and_load_draft(route, tmp_path, monkeypatch):
    monkeypatch.setattr(session, "SESSION_DIR", tmp_path / "sessions")
    session.append("s1", {"kind": "meta"})
    session.save_draft("s1", "one")
    session.save_draft("s1", "two")
    assert session.load_draft("s1") == "two"
    assert sorted(p.name for p in (tmp_path / "sessions").iterdir()) == ["s1.draft.json", "s1.jsonl"]


@pytest.mark.symlink
def test_ls_marks_directories_and_not_symlinks(route, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "sub")
    assert fs.ls(str(tmp_path)).splitlines() == ["sub/", "a.txt", "link"]


@pytest.mark.symlink
def test_restricted_glob_skips_symlinked_dirs(route, tmp_path):
    (tmp_path / "d" / "e").mkdir(parents=True)
    (tmp_path / "d" / "e" / "x.py").write_text("")
    (tmp_path / "wt-copy").mkdir()
    (tmp_path / "wt-copy" / "y.py").write_text("")
    (tmp_path / "loop").symlink_to(tmp_path / "d")
    out = search._restricted_glob(tmp_path, "**/*.py", {"pattern": "**/*.py"}, [])
    assert "x.py" in out and "y.py" not in out and "loop" not in out


def test_project_skills_discovered(route, tmp_path):
    ws = tmp_path / "ws"
    skill = ws / ".one-cli" / "skills" / "hello"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: hello\ndescription: hi\n---\n")
    found = skills.discover(str(ws), home=str(tmp_path / "home"), trust_project=True)
    assert found["hello"].description == "hi"
