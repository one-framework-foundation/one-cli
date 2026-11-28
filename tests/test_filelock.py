"""onecli.filelock serialises separate processes on POSIX and Windows."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.windows

ROOT = Path(__file__).resolve().parents[1]

# Each worker takes the lock, reads a counter, sleeps so the other worker is
# sure to be waiting, and writes counter+1. Without mutual exclusion both read
# the same value and one increment is lost.
_WORKER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from onecli import filelock
    lock_path, counter = Path(sys.argv[1]), Path(sys.argv[2])
    for _ in range(5):
        with open(lock_path, "a") as fh:
            filelock.lock(fh)
            value = int(counter.read_text() or 0)
            time.sleep(0.02)
            counter.write_text(str(value + 1))
            filelock.unlock(fh)
""")


def test_two_processes_contend_on_the_lock(tmp_path):
    lock_path, counter = tmp_path / "x.lock", tmp_path / "counter"
    counter.write_text("0")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    procs = [subprocess.Popen([sys.executable, "-c", _WORKER, str(lock_path), str(counter)], env=env)
             for _ in range(2)]
    assert [p.wait(timeout=60) for p in procs] == [0, 0]
    assert counter.read_text() == "10"


def test_lock_accepts_a_raw_descriptor(tmp_path):
    from onecli import filelock
    fd = os.open(tmp_path / "y.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        filelock.lock(fd)
        filelock.unlock(fd)
    finally:
        os.close(fd)
