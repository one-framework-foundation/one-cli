"""The bounded shell stops its command through proctree, so Windows can too."""
import subprocess
import sys

import pytest

from onecli.sandbox import shell


@pytest.mark.skipif(sys.platform == "win32", reason="runs a POSIX sleep in place of bwrap")
def test_timeout_kills_the_command_tree_through_proctree(tmp_path, monkeypatch):
    real_popen = subprocess.Popen
    killed = []
    monkeypatch.setattr(shell.subprocess, "Popen",
                        lambda argv, **kw: real_popen(["/bin/sh", "-c", "sleep 30"], **kw))
    real_kill = shell.proctree.kill_group
    monkeypatch.setattr(shell.proctree, "kill_group",
                        lambda pgid, force=True: (killed.append(pgid), real_kill(pgid, force)))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = shell._launch(tmp_path, workspace, "ignored", 0.3, 1024)
    assert result.timed_out
    assert killed, "the timeout did not go through proctree.kill_group"
