"""Independent-review regressions against the checkpoint architecture."""

import io
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from onecli import chat, commands
from onecli.checkpoints import CheckpointManager


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo)


@pytest.fixture(autouse=True)
def private_storage(tmp_path, monkeypatch):
    original = os.path.expanduser
    monkeypatch.setattr(os.path, "expanduser", lambda path:
                        str(tmp_path / "backups") if path.startswith("~/.one-cli/checkpoints")
                        else original(path))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "Test")
    (root / "file").write_text("committed")
    git(root, "add", "file")
    git(root, "commit", "-qm", "initial")
    return root


def test_diff_reports_new_untracked_files_without_reading_contents(repo):
    (repo / ".gitignore").write_text("*.ignored\n")
    (repo / "existing.txt").write_text("already present")
    git(repo, "add", ".gitignore", "existing.txt")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    (repo / "new output.txt").write_text("private file contents")
    (repo / "cache.ignored").write_text("ignored data")
    (repo / ".env").write_text("sensitive data")
    before = (repo / ".git/index").read_bytes()

    result = commands.dispatch("/diff", SimpleNamespace(checkpoints=manager)).text

    assert "new output.txt" in result
    assert "1 sensitive filename hidden" in result
    for text in ("workspace clean", "existing.txt", "cache.ignored", ".env",
                 "private file contents", "sensitive data"):
        assert text not in result
    assert (repo / ".git/index").read_bytes() == before


def test_diff_ignores_unchanged_preexisting_untracked_file(repo):
    (repo / "before.txt").write_text("preexisting")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    before = (repo / ".git/index").read_bytes()

    result = commands.dispatch("/diff", SimpleNamespace(checkpoints=manager)).text

    assert "workspace clean" in result
    assert manager.get_diff_stat() == ""
    assert (repo / ".git/index").read_bytes() == before


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ignores the C filesystem locale")
def test_diff_uses_the_same_filename_encoding_as_capture(repo):
    (repo / os.fsdecode(b"\xc3\xa9.txt")).write_text("preexisting")
    env = dict(os.environ, LC_ALL="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0")
    output = subprocess.check_output([
        sys.executable, "-c", "\n".join([
            "import sys",
            "from types import SimpleNamespace",
            "from onecli import checkpoints",
            "from onecli.commands import dispatch",
            "checkpoints.ROOT = sys.argv[2]",
            "manager = checkpoints.CheckpointManager(sys.argv[1])",
            "assert manager.create_checkpoint()",
            "print(dispatch('/diff', SimpleNamespace(checkpoints=manager)).text)",
        ]), str(repo), str(repo.parent / "backups"),
    ], env=env, text=True)

    assert "workspace clean" in output


def test_diff_preserves_split_index_files(repo):
    git(repo, "config", "core.splitIndex", "true")
    git(repo, "update-index", "--split-index")
    (repo / "before.txt").write_text("preexisting")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    git_dir = repo / ".git"
    index = (git_dir / "index").read_bytes()
    shared = {path.name: path.read_bytes() for path in git_dir.glob("sharedindex.*")}
    assert shared

    assert "workspace clean" in manager.get_diff()
    assert (git_dir / "index").read_bytes() == index
    assert {path.name: path.read_bytes() for path in git_dir.glob("sharedindex.*")} == shared


def test_diff_reports_preexisting_untracked_edits_and_real_index_changes(repo):
    (repo / "before.txt").write_text("preexisting\n")
    (repo / "removed.txt").write_text("removed\n")
    (repo / ".gitignore").write_text("*.ignored\n")
    git(repo, "add", ".gitignore")
    (repo / "cache.ignored").write_text("ignored before")
    (repo / ".env").write_text("sensitive before")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    (repo / "before.txt").write_text("edited\x1b]0;hidden-title\x07\n")
    (repo / "removed.txt").unlink()
    (repo / "file").write_text("tracked edit\n")
    (repo / "staged.txt").write_text("staged addition\n")
    git(repo, "add", "staged.txt")
    (repo / "cache.ignored").write_text("ignored after")
    (repo / ".env").write_text("sensitive after")
    before = (repo / ".git/index").read_bytes()
    output = io.StringIO()

    assert chat.dispatch(SimpleNamespace(checkpoints=manager, err=output), "/diff")

    result = output.getvalue()
    for line in ("+edited", "-preexisting", "+++ /dev/null", "-removed",
                 "+tracked edit", "+staged addition"):
        assert line in result
    for hidden in ("\x1b", "\x07", "hidden-title", "cache.ignored", ".env", "sensitive"):
        assert hidden not in result
    assert (repo / ".git/index").read_bytes() == before


@pytest.mark.parametrize(("old_path", "new_path"), [
    ("change", "change/child"), ("change/child", "change"),
])
def test_diff_preserves_staged_paths_that_overlap_preexisting_untracked_paths(
    repo, old_path, new_path,
):
    old, new = repo / old_path, repo / new_path
    old.parent.mkdir(exist_ok=True)
    old.write_text("preexisting\n")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    old.unlink()
    if old.parent != repo:
        old.parent.rmdir()
    new.parent.mkdir(exist_ok=True)
    new.write_text("staged replacement\n")
    git(repo, "add", new_path)
    git(repo, "rm", "--cached", "file")
    before = (repo / ".git/index").read_bytes()

    result = commands.dispatch("/diff", SimpleNamespace(checkpoints=manager)).text

    assert f"--- a/{old_path}\n+++ /dev/null" in result
    assert f"--- /dev/null\n+++ b/{new_path}" in result
    assert "--- a/file\n+++ /dev/null" in result
    assert (repo / "file").is_file()
    assert (repo / ".git/index").read_bytes() == before


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_capture_reads_flagged_worktree_content_and_preserves_index(repo, flag):
    git(repo, "update-index", flag, "file")
    (repo / "file").write_text("preexisting unstaged work")
    original_index = (repo / ".git/index").read_bytes()
    original_flags = git(repo, "ls-files", "-v", "--", "file")
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    assert (repo / ".git/index").read_bytes() == original_index
    (repo / "file").write_text("agent edit")
    result = manager.rollback()
    assert result.success, result.error
    assert (repo / "file").read_text() == "preexisting unstaged work"
    assert git(repo, "show", ":file") == b"committed"
    assert git(repo, "ls-files", "-v", "--", "file") == original_flags
    assert (repo / ".git/index").read_bytes() == original_index


@pytest.mark.parametrize("target", ["root", "ancestor"])
@pytest.mark.parametrize("kind", [pytest.param("symlink", marks=pytest.mark.symlink), "directory"])
def test_substituted_workspace_or_ancestor_is_refused_before_mutation(tmp_path, target, kind):
    parent = tmp_path / "parent"
    workspace = parent / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "file").write_text("original")
    manager = CheckpointManager(str(workspace))
    assert manager.create_checkpoint()
    replaced = workspace if target == "root" else parent
    replaced.rename(tmp_path / "original-location")
    if kind == "symlink":
        destination = tmp_path / "outside"
        destination.mkdir()
        replaced.symlink_to(destination, target_is_directory=True)
    else:
        replaced.mkdir()
        destination = replaced
    outside = destination if target == "root" else destination / "workspace"
    outside.mkdir(exist_ok=True)
    (outside / "file").write_text("outside original")
    (outside / "unique").write_text("outside unique")
    result = manager.rollback()
    assert not result.success
    assert (outside / "file").read_text() == "outside original"
    assert (outside / "unique").read_text() == "outside unique"
    assert manager.list_checkpoints(), "refusal must retain the checkpoint"


@pytest.mark.symlink
def test_retargeted_initial_workspace_symlink_is_refused(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    (original / "file").write_text("original")
    link = tmp_path / "link"
    link.symlink_to(original, target_is_directory=True)
    manager = CheckpointManager(str(link))
    assert manager.create_checkpoint()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_text("outside")
    link.unlink()
    link.symlink_to(outside, target_is_directory=True)
    assert not manager.rollback().success
    assert (outside / "file").read_text() == "outside"


def test_git_subdirectory_refuses_incomplete_index_contract(repo):
    sub = repo / "sub"
    sub.mkdir()
    (sub / "file").write_text("staged before")
    git(repo, "add", "sub/file")
    (sub / "file").write_text("unstaged before")
    original_index = (repo / ".git/index").read_bytes()
    manager = CheckpointManager(str(sub))
    # Until scoped index merging preserves all entry flags/stages, no checkpoint
    # is safer than a filesystem-only checkpoint promising successful Git undo.
    assert manager.create_checkpoint() is None
    assert not manager.rollback().success
    assert (repo / ".git/index").read_bytes() == original_index
    assert (sub / "file").read_text() == "unstaged before"


@pytest.mark.symlink
def test_git_root_replacement_is_refused(repo, tmp_path):
    manager = CheckpointManager(str(repo))
    assert manager.create_checkpoint()
    moved = tmp_path / "original-repository"
    repo.rename(moved)
    outside = tmp_path / "outside"
    outside.mkdir()
    git(outside, "init", "-q")
    (outside / "file").write_text("outside")
    repo.symlink_to(outside, target_is_directory=True)
    assert not manager.rollback().success
    assert (outside / "file").read_text() == "outside"
