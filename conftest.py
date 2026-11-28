"""Put the repo root on sys.path so `tests/` can import `onecli` uninstalled.

The CLI is run from a checkout (`scripts/one`), not from a wheel, so the tests
have to import the package the same way the entrypoint does.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _isolated_corpus(monkeypatch, tmp_path):
    """No test reads the operator's real corpus.

    `bench.suite("all")` includes every task on disk under ONE_CLI_CORPUS, so
    without this a green suite turns red the moment someone adds a task to
    their own machine - and a test asserting a task count would be asserting
    something about that machine. Tests that want a corpus set the variable
    themselves; this only guarantees the default is empty and disposable.
    """
    monkeypatch.setenv("ONE_CLI_CORPUS", str(tmp_path / "empty-corpus"))


@pytest.fixture(autouse=True)
def _isolate_parent_progress(monkeypatch):
    """Tests must not publish into the invoking detached job's signal file."""
    monkeypatch.delenv("BG_SIGNALS", raising=False)


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch):
    """No test asks PyPI for a release; tests/test_update.py opts back in."""
    monkeypatch.setenv("ONECLI_NO_UPDATE_CHECK", "1")


@pytest.fixture(autouse=True)
def _isolated_run_analysis(monkeypatch, tmp_path):
    monkeypatch.setenv("ONE_CLI_ANALYSIS_DIR", str(tmp_path / "analysis"))


@pytest.fixture(autouse=True)
def _no_restart_wait(monkeypatch):
    """No test waits out a 'restarting' server; tests/test_restart_wait.py opts in."""
    monkeypatch.setenv("ONE_CLI_RESTART_WAIT_S", "0")


# Suites built on Linux-only machinery (bubblewrap/cgroups sandbox, POSIX
# terminals, local model serving). On Windows they are skipped, not failed;
# the plan's later tasks shrink this list.
_POSIX_ONLY_SUITES = ("sandbox", "bounded", "quota", "serving", "pty")

# Single tests that need POSIX machinery the port has not reached yet, by file and
# test function. The hook and guard tests hand a .sh script to the shell: cmd.exe
# opens it with the .sh file association (an editor) and `bash` is WSL, so they
# run nothing real on Windows until the shell tool moves to PowerShell (T5).
# os.kill(pid, 0) is CTRL_C_EVENT on Windows, not a liveness probe (T6).
_T5 = "needs a POSIX shell (not yet ported to Windows)"
_T6 = "needs POSIX signals and process groups (not yet ported to Windows)"
_POSIX_ONLY_TESTS = {
    "test_hooks.py": (_T5, (
        "test_a_hanging_hook_fails_closed_loudly",
        "test_a_hook_that_never_relents_hits_the_refusal_cap",
        "test_a_matcher_miss_does_not_run_the_hook",
        "test_informational_events_cannot_refuse_anything",
        "test_other_exit_codes_block_enforcement",
        "test_posttooluse_exit_2_is_feedback_not_a_block",
        "test_posttooluse_gets_the_tool_response_on_stdin",
        "test_pretooluse_exit_0_allows",
        "test_pretooluse_exit_2_blocks_and_stderr_is_the_reason",
        "test_sessionstart_stdout_is_injected_as_context",
        "test_stop_exit_2_refuses_the_stop",
        "test_stop_hook_active_is_true_after_the_first_refusal",
        "test_subagentstop_is_its_own_event",
        "test_the_first_refusal_wins_and_later_hooks_do_not_run",
        "test_the_prompt_reaches_the_hook_on_stdin",
        "test_userpromptsubmit_exit_0_stdout_becomes_context",
        "test_userpromptsubmit_exit_2_blocks_the_prompt",
        "test_the_loop_blocks_a_call_a_pretooluse_hook_refuses",
        "test_the_loop_appends_posttooluse_feedback_to_the_result",
        "test_a_stop_refusal_keeps_the_loop_going_then_gives_up",
    )),
    "test_guard.py": (_T5, (
        "test_a_hanging_guard_fails_closed_loudly",
        "test_exit_0_allows",
        "test_exit_2_blocks_and_stderr_becomes_the_reason",
        "test_first_denial_wins_and_later_guards_do_not_run",
        "test_other_exit_codes_block_loudly",
        "test_the_guard_receives_the_payload_on_stdin",
    )),
    "test_permission_bypasses.py": (_T5, ("test_guards_and_hooks_see_job_start_as_bash",
                                          "test_chat_honours_guard_programs")),
    "test_broadcast_kill_guard.py": (_T6, ("test_real_targets_still_work",)),
}


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "windows: must pass on native Windows; the Windows CI job runs `-m windows`")


def pytest_collection_modifyitems(config, items):
    if sys.platform != "win32":
        return
    skip = pytest.mark.skip(reason="Linux-only suite, out of scope on Windows")
    for item in items:
        if any(part in item.path.name for part in _POSIX_ONLY_SUITES):
            item.add_marker(skip)
            continue
        reason, names = _POSIX_ONLY_TESTS.get(item.path.name, (None, ()))
        if item.originalname in names:
            item.add_marker(pytest.mark.skip(reason=reason))
