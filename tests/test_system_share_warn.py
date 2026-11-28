"""The system prompt alone past 80% of the window warns on stderr."""

from onecli import cli


def test_warns_when_system_prompt_fills_window(capsys):
    assert cli._warn_system_share("x" * 60000, 16384)
    err = capsys.readouterr().err
    assert "16384-token context window" in err and "system prompt" in err


def test_quiet_under_threshold_or_unknown(capsys):
    assert not cli._warn_system_share("x" * 60000, 200000)
    assert not cli._warn_system_share("x" * 60000, None)
    assert not cli._warn_system_share("", 16384)
    assert capsys.readouterr().err == ""


def test_composed_prompt_without_system_flag_warns(tmp_path, monkeypatch, capsys):
    """The check reads the prompt actually sent (project context included),
    not the --system flag: with no flag and a big CLAUDE.md it must warn."""
    from argparse import Namespace
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("project rule line. " * 4000)
    args = Namespace(system=None, system_file=None, workspace=str(tmp_path),
                     no_project_context=False, trust_project_config=False)
    cli._checked_system(args, "default", None, 16384)
    assert "16384-token context window" in capsys.readouterr().err


def test_count_is_conservative_not_the_floor(capsys):
    # 30000 chars: ~7500 tok at the 4-char floor (46%), ~15000 conservatively.
    assert cli._warn_system_share("x" * 30000, 16384)
