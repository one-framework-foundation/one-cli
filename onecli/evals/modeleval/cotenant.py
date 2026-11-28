"""Who else is on the box: co-tenant snapshots, busy-server detection, the host lock.

A decode number on a shared, bandwidth-bound box is only meaningful next to a
record of what else was running. Every speed row carries a snapshot taken just
before and just after it.

Isolation is enforced in code, not by convention:

* HostLock is a reader-writer lock on a file. Correctness requests take it
  shared, one request at a time; a speed sample takes it exclusive, so no
  other modeleval request runs during a speed sample, on any port. A turnstile
  stops a stream of correctness requests from starving the speed phase.
* A server this tool did not start (an older script, a second operator) does
  not take the lock. Before a speed sample the preflight asks every other test
  server whether it is generating; if one still is after `wait_s`, the phase
  is refused with SpeedRefused rather than measured dirty.
* A generating server outside the test port range (the production router) is
  not ours to pause: the row runs and is flagged `contended` with its name.

Loads are serialized host-wide, not per process. On unified memory (GB10) a
model claims its memory only as it loads, so a MemAvailable check is true only
until the next loader reads the same number. load_lock() is one flock per host,
the same file other lock-taking loaders on the host take (GPU_ADMISSION_LOCK), held
from the memory check until the server answers /health. Two modeleval runs, or
modeleval and any other loader that takes it, can no longer both pass admission
on the same free memory.
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

from onecli.evals.modeleval import client

try:
    import fcntl
except ImportError:  # pragma: no cover - the lock needs a Unix host
    fcntl = None  # type: ignore[assignment]

TEST_PORTS = range(18600, 18800)
LOAD_LOCK = "/run/lock/one-gpu-admission.lock"


class SpeedRefused(RuntimeError):
    pass


class LoadLockUnavailable(RuntimeError):
    pass


def _nvidia(query: list[str]) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", *query, "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def gpu_apps() -> list[dict[str, Any]]:
    apps = []
    for row in _nvidia(["--query-compute-apps=pid,process_name,used_memory"]):
        if len(row) >= 3 and row[0].isdigit():
            apps.append({"pid": int(row[0]), "name": os.path.basename(row[1]),
                         "mib": int(row[2]) if row[2].isdigit() else None})
    return apps


def gpu_util() -> int | None:
    rows = _nvidia(["--query-gpu=utilization.gpu"])
    return int(rows[0][0]) if rows and rows[0][0].isdigit() else None


def mem_available_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        pass
    return None


def discover_servers() -> list[dict[str, Any]]:
    """Every llama-server process on this host with its port, from /proc."""
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if not argv or not os.path.basename(argv[0].decode(errors="replace")).startswith("llama-server"):
            continue
        args = [a.decode(errors="replace") for a in argv]
        port = 8080
        for i, a in enumerate(args[:-1]):
            if a == "--port":
                port = int(args[i + 1]) if args[i + 1].isdigit() else port
        found.append({"pid": int(d.name), "port": port, "test": port in TEST_PORTS})
    return found


def server_generating(url: str) -> bool | None:
    """True while a server has a request in flight; None when it cannot tell."""
    try:
        status, text = client.get_text(f"{url}/slots", timeout=3)
        if status == 200:
            import json
            slots = json.loads(text)
            if isinstance(slots, list):
                return any(s.get("is_processing") for s in slots)
        status, text = client.get_text(f"{url}/metrics", timeout=3)
        if status == 200:
            m = re.search(r"^llamacpp:requests_processing\s+([0-9.]+)", text, re.M)
            if m:
                return float(m.group(1)) > 0
    except (OSError, ValueError):
        return None
    return None


def generating_servers(exclude_port: int | None = None,
                       servers: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    busy = []
    for s in servers if servers is not None else discover_servers():
        if s["port"] == exclude_port:
            continue
        url = s.get("url") or f"http://127.0.0.1:{s['port']}"
        if server_generating(url):
            busy.append(s)
    return busy


def snapshot(exclude_port: int | None = None,
             servers: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    load = os.getloadavg()
    return {"t": round(time.time(), 1), "loadavg": [round(x, 2) for x in load],
            "cpus": os.cpu_count(), "mem_available_gb": mem_available_gb(),
            "gpu_util": gpu_util(), "gpu_apps": gpu_apps(),
            "generating": generating_servers(exclude_port, servers)}


def speed_preflight(own_port: int, wait_s: float = 600, poll_s: float = 5,
                    servers: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Wait for other test servers to go idle; refuse if they do not.

    Returns the snapshot to store on the row; `contended` lists generating
    servers outside the test range, which the row runs beside and names."""
    deadline = time.time() + wait_s
    while True:
        snap = snapshot(own_port, servers)
        tests = [s for s in snap["generating"] if s.get("test")]
        if not tests:
            snap["contended"] = [s for s in snap["generating"] if not s.get("test")]
            return snap
        if time.time() >= deadline:
            ports = ", ".join(str(s["port"]) for s in tests)
            raise SpeedRefused(f"another test server is generating (port {ports}); "
                               f"a speed sample now would measure the queue")
        time.sleep(poll_s)


class HostLock:
    """Reader-writer file lock with a turnstile so writers are not starved."""

    def __init__(self, root: str | Path):
        d = Path(root) / "locks"
        d.mkdir(parents=True, exist_ok=True)
        self.lock_path = d / "host.lock"
        self.gate_path = d / "host.turnstile"

    @contextlib.contextmanager
    def _flock(self, path: Path, mode: int) -> Iterator[None]:
        if fcntl is None:
            yield
            return
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, mode)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @contextlib.contextmanager
    def shared(self) -> Iterator[None]:
        with self._flock(self.gate_path, fcntl.LOCK_EX if fcntl else 0):
            pass
        with self._flock(self.lock_path, fcntl.LOCK_SH if fcntl else 0):
            yield

    @contextlib.contextmanager
    def exclusive(self) -> Iterator[None]:
        with self._flock(self.gate_path, fcntl.LOCK_EX if fcntl else 0):
            with self._flock(self.lock_path, fcntl.LOCK_EX if fcntl else 0):
                yield


def load_lock_path() -> str:
    return os.environ.get("GPU_ADMISSION_LOCK") or LOAD_LOCK


@contextlib.contextmanager
def load_lock(log: Any = None) -> Iterator[str]:
    """Hold the host-wide model-load lock; yields its path.

    Opened read-only (flock needs no write access) so loaders running as
    different users share one file whoever created it."""
    path = load_lock_path()
    if fcntl is None:
        raise LoadLockUnavailable("the host load lock needs fcntl (a Unix host)")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CREAT, 0o666)
    except OSError as exc:
        raise LoadLockUnavailable(
            f"cannot open the host load lock {path}: {exc}; set GPU_ADMISSION_LOCK "
            f"to a path every model loader on this host can read") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if log:
                log(f"waiting for the host load lock {path}: another model is loading")
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield path
    finally:
        os.close(fd)  # closing the descriptor releases the flock
