"""Read one line from a stream with a deadline, on POSIX and Windows.

POSIX waits with `select`. Windows `select` only accepts sockets, so a console,
pipe or file there is read by one daemon thread per stream that feeds a queue;
a timed-out wait leaves the line in the queue for the next call instead of
losing it, which keeps the read abandonable like the `select` path.
"""
from __future__ import annotations

import queue
import select
import sys
import threading

_readers: dict[int, queue.Queue[str]] = {}
_lock = threading.Lock()


def readline(stream, timeout: float) -> str | None:
    """A line, "" at EOF, or None when `timeout` seconds pass with no line."""
    if sys.platform != "win32":
        ready, _, _ = select.select([stream], [], [], max(0.0, timeout))
        return stream.readline() if ready else None
    lines = _queue(stream)
    try:
        line = lines.get(timeout=max(0.0, timeout))
    except queue.Empty:
        return None
    if line == "":
        lines.put("")  # EOF stays EOF for every later caller
    return line


def _queue(stream) -> queue.Queue[str]:
    with _lock:
        lines = _readers.get(id(stream))
        if lines is None:
            lines = _readers[id(stream)] = queue.Queue()
            threading.Thread(target=_pump, args=(stream, lines), daemon=True,
                             name="one-lineread").start()
        return lines


def _pump(stream, lines: queue.Queue[str]) -> None:
    while True:
        try:
            line = stream.readline()
        except (OSError, ValueError):
            line = ""
        lines.put(line)
        if not line:
            return
