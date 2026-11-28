"""Exclusive whole-file locks that work on POSIX and Windows.

POSIX uses `fcntl.flock`. Windows has no flock; `msvcrt.locking` locks a byte
range instead, so every caller locks byte 0 of the same file, which gives the
same mutual exclusion. Both release when the descriptor is closed.
"""
from __future__ import annotations

import os
import time

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt


def _fd(target) -> int:
    return target if isinstance(target, int) else target.fileno()


def lock(target) -> None:
    """Block until this process holds the exclusive lock on `target`."""
    fd = _fd(target)
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    while True:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            # LK_LOCK gives up after ten seconds; a blocking lock must not.
            time.sleep(0.01)


def unlock(target) -> None:
    fd = _fd(target)
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
