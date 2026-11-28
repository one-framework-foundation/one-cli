"""llama-server lifecycle for one arm: admit, start, ready, warm up, tear down, prove.

A warm-up that fails is an error for the arm, never a silent continue: a
swallowed warm-up turns into a false red later. A teardown is proven, not
assumed: the pid is gone, the port refuses connections and the pid no longer
holds GPU memory. An unproven teardown stops the worker before its next arm.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from onecli.evals.modeleval import client, cotenant
from onecli.evals.modeleval.spec import Arm


class ArmError(RuntimeError):
    pass


class TeardownUnproven(RuntimeError):
    pass


def command(arm: Arm) -> list[str]:
    cmd = [*arm.launcher, arm.server_bin, "-m", arm.model, "--host", "127.0.0.1",
           "--port", str(arm.port), "--alias", arm.alias, "-c", str(arm.ctx),
           "-np", str(arm.slots), "--jinja", "--metrics", "--slots"]
    if arm.template:
        cmd += ["--chat-template-file", arm.template]
    return cmd + list(arm.flags)


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def admit(arm: Arm, headroom_gb: float = 10, wait_s: float = 900) -> dict[str, Any]:
    """Wait until the host has room for this model; refuse a busy port."""
    if port_open(arm.port):
        raise ArmError(f"port {arm.port} is already in use; pick a free port for {arm.name}")
    need = arm.model_gb + headroom_gb
    deadline = time.time() + wait_s
    while True:
        avail = cotenant.mem_available_gb()
        if avail is None or avail >= need:
            return {"mem_available_gb": avail, "need_gb": need}
        if time.time() >= deadline:
            raise ArmError(f"{avail} GB available, {arm.name} needs {need} GB")
        time.sleep(10)


# Every server this process started and has not yet stopped. The runner kills
# them on SIGTERM, Ctrl-C and exit so an interrupted run leaves no ghost holding
# unified memory (the server runs in its own session, out of the terminal's
# process group, so it would otherwise outlive us).
_LIVE: dict[int, subprocess.Popen[bytes]] = {}
_LIVE_LOCK = threading.Lock()


def start(arm: Arm, log_path: Path) -> subprocess.Popen[bytes]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "ab")
    try:
        proc = subprocess.Popen(command(arm), stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
    finally:
        fh.close()
    with _LIVE_LOCK:
        _LIVE[proc.pid] = proc
    return proc


def live_pids() -> list[int]:
    with _LIVE_LOCK:
        return sorted(_LIVE)


def kill_all() -> list[int]:
    """SIGKILL every server this process started and has not stopped yet."""
    with _LIVE_LOCK:
        procs = list(_LIVE.values())
        _LIVE.clear()
    killed = []
    for proc in procs:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                killed.append(proc.pid)
            except (ProcessLookupError, PermissionError):
                pass
    return killed


def wait_ready(arm: Arm, proc: subprocess.Popen[bytes] | None, timeout: float = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise ArmError(f"llama-server exited with {proc.returncode} before ready")
        try:
            status, _ = client.get_text(f"{arm.url}/health", timeout=3)
            if status == 200:
                return round(time.time() - t0, 1)
        except OSError:
            pass
        time.sleep(2)
    raise ArmError(f"llama-server not ready after {timeout}s")


def warmup(arm: Arm) -> dict[str, Any]:
    body = client.chat_body([{"role": "user", "content": "Say OK."}], 16,
                            {"temperature": 0, "seed": 1}, think=False, model=arm.alias)
    r = client.chat(arm.url, body, timeout=600)
    if r["http"] != 200 or not r["completion_tokens"]:
        raise ArmError(f"warm-up failed: http {r['http']} tokens {r['completion_tokens']} "
                       f"{r.get('error', '')}")
    return {"wall_s": r["wall_s"], "tokens": r["completion_tokens"]}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(") ", 1)[1][0] != "Z"
    except (OSError, IndexError):
        return True


def prove_gone(pid: int, port: int, wait_s: float = 30) -> dict[str, Any]:
    """Evidence that a server is gone and its memory released, polled up to wait_s."""
    deadline = time.time() + wait_s
    while True:
        proof = {"pid_gone": not _alive(pid), "port_free": not port_open(port),
                 "gpu_released": all(a["pid"] != pid for a in cotenant.gpu_apps())}
        proof["proven"] = all(proof.values())
        if proof["proven"] or time.time() >= deadline:
            return proof
        time.sleep(1)


def stop(proc: subprocess.Popen[bytes], port: int) -> dict[str, Any]:
    t0 = time.time()
    with _LIVE_LOCK:
        _LIVE.pop(proc.pid, None)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=30)
    proof = prove_gone(proc.pid, port)
    proof["wall_s"] = round(time.time() - t0, 1)
    if not proof["proven"]:
        raise TeardownUnproven(f"pid {proc.pid} port {port}: {proof}")
    return proof
