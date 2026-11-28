"""Read a child's pipes together, with a deadline, on POSIX and Windows.

POSIX waits on the pipes with `selectors`. Windows `select` takes only sockets
(WinError 10038 on a pipe), so there each pipe gets a daemon thread that feeds
a queue. Callers see one interface either way.

`detach` hands the pipes to background drainers, for a command whose leader
exited while something it started still holds the pipes open: the caller stops
waiting, the drainers read and drop whatever the child writes later (so it is
never blocked on a full pipe or killed by a closed one), and close each pipe at
its end of file.
"""
from __future__ import annotations

import collections
import os
import queue
import selectors
import sys
import threading
from typing import IO


class Reader:
    def __init__(self, pipes: dict[str, IO[bytes]], threaded: bool | None = None):
        self._pipes = dict(pipes)
        self._open = set(self._pipes)
        self._detached = False
        self._threaded = sys.platform == "win32" if threaded is None else threaded
        if self._threaded:
            self._got: queue.Queue[tuple[str, bytes]] = queue.Queue()
            self._discard = threading.Event()
            self._lock = threading.Lock()
            self._ended: set[str] = set()  # pumps that reached end of file
            for name, pipe in self._pipes.items():
                threading.Thread(target=self._pump, args=(name, pipe), daemon=True,
                                 name="one-pipereader").start()
        else:
            self._ready: collections.deque[tuple[str, bytes]] = collections.deque()
            self._sel = selectors.DefaultSelector()
            for name, pipe in self._pipes.items():
                self._sel.register(pipe, selectors.EVENT_READ, name)

    @property
    def open(self) -> bool:
        """Whether any pipe has not reached end of file."""
        return bool(self._open)

    def get(self, timeout: float) -> tuple[str, bytes] | None:
        """The next (pipe name, data); data is b"" once per pipe at end of file.
        None when `timeout` seconds pass with nothing to read."""
        timeout = max(0.0, timeout)
        if self._threaded:
            try:
                item = self._got.get(timeout=timeout)
            except queue.Empty:
                return None
        else:
            if not self._ready:
                for key, _ in self._sel.select(timeout=timeout):
                    data = os.read(key.fd, 65536)
                    if not data:
                        self._sel.unregister(key.fileobj)
                    self._ready.append((key.data, data))
            if not self._ready:
                return None
            item = self._ready.popleft()
        if not item[1]:
            self._open.discard(item[0])
        return item

    def _pump(self, name: str, pipe: IO[bytes]) -> None:
        fd = pipe.fileno()
        try:
            while data := os.read(fd, 65536):
                if not self._discard.is_set():
                    self._got.put((name, data))
        except OSError:
            pass  # The pipe was closed under us after a kill.
        self._got.put((name, b""))
        with self._lock:
            self._ended.add(name)
            if self._discard.is_set():
                pipe.close()

    def detach(self) -> None:
        """Stop delivering; drain the open pipes in the background and close
        them at end of file. `close` no longer touches them."""
        self._detached = True
        if self._threaded:
            with self._lock:
                self._discard.set()
                # A pump that ended before the flag was set closed nothing.
                for name in self._ended:
                    self._pipes[name].close()
            return
        self._sel.close()
        for name, pipe in self._pipes.items():
            if name in self._open:
                threading.Thread(target=_drain, args=(pipe,), daemon=True,
                                 name="one-pipedrain").start()
            else:
                pipe.close()

    def close(self, pipes: bool = True) -> None:
        """Stop reading and close the pipes, unless `detach` handed them on.

        pipes=False leaves them to the caller, which must close them only once
        nothing writes them any more: a reader thread may still be in a read.
        """
        if self._detached:
            return
        if not self._threaded:
            self._sel.close()
        if pipes:
            for pipe in self._pipes.values():
                pipe.close()


def _drain(pipe: IO[bytes]) -> None:
    fd = pipe.fileno()
    try:
        while os.read(fd, 65536):
            pass
    except OSError:
        pass
    pipe.close()
