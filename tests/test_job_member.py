"""job_member reports a Windows tree as left running only when one of the
pids its Job Object lists is really alive. Faked so it runs everywhere."""
import pytest

from onecli import proctree


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setitem(proctree._JOBS, 4242, 77)
    monkeypatch.setattr(proctree, "_job_active", lambda job: True)
    return monkeypatch


def test_a_job_whose_listed_processes_have_exited_has_no_member(job):
    job.setattr(proctree, "_job_pids", lambda j: [4242, 5000])
    job.setattr(proctree, "windows_process_exists", lambda pid: False)
    assert proctree.job_member(4242) == ""


def test_a_job_with_a_live_process_names_its_member(job):
    job.setattr(proctree, "_job_pids", lambda j: [4242, 5000])
    job.setattr(proctree, "windows_process_exists", lambda pid: pid == 5000)
    assert proctree.job_member(4242) == "4242:77"


def test_an_unanswerable_pid_query_is_not_a_member(job):
    def fail(j):
        raise OSError("query refused")
    job.setattr(proctree, "_job_pids", fail)
    assert proctree.job_member(4242) == ""


def test_an_untracked_pid_has_no_member():
    assert proctree.job_member(999999) == ""
