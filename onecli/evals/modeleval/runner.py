"""one-modeleval: speed, quality, tool calling and agent ability of served models.

    one-modeleval run arms.json [--arm NAME] [--workers N] [--no-cache]
    one-modeleval report RUN_DIR [--rescore]
    one-modeleval check arms.json        # resolve hashes and builds, start nothing

Each arm runs: admit (port free, memory available) -> start -> ready ->
verified warm-up -> speed (exclusive host lock) -> quality, tools, agent and
onebench concurrently (shared lock, per request) -> teardown with proof.
`--workers N` runs N arms side by side on their own ports; their speed samples
still never overlap anything this tool sends.
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import queue
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from onecli.evals.modeleval import cotenant, phases, report, server, spec, tasks
from onecli.evals.modeleval.cache import ResultCache

DEFAULT_ROOT = Path.home() / ".one-cli" / "modeleval"
CORRECTNESS = ("quality", "tools", "agent", "onebench")


def _timed(timing: dict[str, Any], name: str, fn: Callable[[], Any]) -> Any:
    t0 = time.time()
    try:
        return fn()
    finally:
        timing[name] = {"start": round(t0, 1), "end": round(time.time(), 1),
                        "wall_s": round(time.time() - t0, 1)}


def run_arm(arm: spec.Arm, ctx_base: dict[str, Any], run_dir: Path,
            log: Callable[[str], None]) -> dict[str, Any]:
    """Run one arm end to end. Raises TeardownUnproven after recording it."""
    rec: dict[str, Any] = {"arm": arm.to_dict(), "fingerprint_hash": arm.fingerprint_hash(),
                           "status": "ok", "error": "", "server": {}, "teardown": {},
                           "timing": {}, "phases": {}}
    timing = rec["timing"]
    ctx = phases.Ctx(arm=arm, log=lambda m: log(f"[{arm.name}] {m}"), **ctx_base)
    proc = None
    t_arm = time.time()
    try:
        # Admission reads MemAvailable and a model claims its memory only as it
        # loads, so the check and the load run under one host-wide lock: no other
        # worker, modeleval run or lock-taking loader passes admission meanwhile.
        loading = (contextlib.nullcontext() if arm.attach
                   else cotenant.load_lock(ctx.log))
        with loading:
            if not arm.attach:
                rec["server"]["admit"] = server.admit(arm)
                proc = server.start(arm, run_dir / "logs" / f"{arm.name}.server.log")
                rec["server"]["pid"] = proc.pid
                rec["server"]["command"] = server.command(arm)
            rec["server"]["ready_s"] = _timed(timing, "load",
                                              lambda: server.wait_ready(arm, proc))
        with ctx.lock.shared():  # a warm-up is a request; never during a speed sample
            rec["server"]["warmup"] = server.warmup(arm)
        if "speed" in arm.phases:
            rec["phases"]["speed"] = _timed(
                timing, "speed", lambda: phases.speed(ctx, proc.pid if proc else None))
        jobs = {
            "quality": lambda: phases.quality(ctx),
            "tools": lambda: phases.tools(ctx),
            "agent": lambda: phases.agent(ctx),
            "onebench": lambda: phases.onebench(ctx, run_dir),
        }
        todo = [p for p in CORRECTNESS if p in arm.phases]
        if len(todo) > 1 and arm.slots < len(todo):
            ctx.log(f"slots={arm.slots} < {len(todo)} concurrent phases: requests queue at "
                    f"the server, so the phases overlap only partly (set slots to {len(todo)})")
        with ThreadPoolExecutor(max_workers=max(1, len(todo))) as ex:
            futs = {p: ex.submit(_timed, timing, p, jobs[p]) for p in todo}
            for p, f in futs.items():
                try:
                    rec["phases"][p] = f.result()
                except Exception as exc:  # noqa: BLE001 - one phase failing is a row
                    rec["phases"][p] = {"verdict": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
                    rec["status"] = "partial"
    except (server.ArmError, cotenant.SpeedRefused, cotenant.LoadLockUnavailable,
            spec.SpecError) as exc:
        rec["status"], rec["error"] = "error", f"{type(exc).__name__}: {exc}"
        log(f"[{arm.name}] {rec['error']}")
    except Exception as exc:  # noqa: BLE001 - an arm that crashes is a recorded error
        rec["status"], rec["error"] = "error", f"unexpected {type(exc).__name__}: {exc}"
        log(f"[{arm.name}] {rec['error']}")
    finally:
        if proc is not None:
            try:
                rec["teardown"] = _timed(timing, "teardown", lambda: server.stop(proc, arm.port))
            except server.TeardownUnproven as exc:
                rec["teardown"] = {"proven": False, "error": str(exc)}
                rec["status"] = "teardown-unproven"
        timing["arm"] = {"wall_s": round(time.time() - t_arm, 1)}
    return rec


def run(arms: list[spec.Arm], root: Path, workers: int = 1, use_cache: bool = True,
        speed_wait_s: float = 600, log: Callable[[str], None] = print) -> dict[str, Any]:
    if workers > 1:
        ports = [a.port for a in arms if not a.attach]
        if len(set(ports)) != len(ports):
            raise spec.SpecError("arms that run side by side need distinct ports")
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = root / "runs" / run_id
    cache = ResultCache(root / "cache", enabled=use_cache)
    ctx_base = {"cache": cache, "lock": cotenant.HostLock(root), "root": run_dir,
                "speed_wait_s": speed_wait_s}
    rep: dict[str, Any] = {"schema": report.SCHEMA, "run_id": run_id, "started": time.time(),
                           "host": socket.gethostname(), "taskset_sha256": tasks.TASKSET_SHA256,
                           "harness_sha256": report.harness_sha256(), "arms": []}
    pending: queue.Queue[spec.Arm] = queue.Queue()
    for a in arms:
        pending.put(a)
    results: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    def worker() -> None:
        while True:
            try:
                arm = pending.get_nowait()
            except queue.Empty:
                return
            try:
                spec.resolve(arm)
            except spec.SpecError as exc:
                with lock:
                    results[arm.name] = {"arm": arm.to_dict(), "status": "error",
                                         "error": str(exc), "phases": {}, "timing": {}}
                continue
            log(f"[{arm.name}] start ({arm.model_gb} GB, build {arm.build})")
            try:
                rec = run_arm(arm, ctx_base, run_dir, log)
            except BaseException as exc:  # noqa: BLE001 - the report keeps every arm
                rec = {"arm": arm.to_dict(), "status": "error", "phases": {}, "timing": {},
                       "error": f"worker crashed: {type(exc).__name__}: {exc}"}
                with lock:
                    results[arm.name] = rec
                raise
            with lock:
                results[arm.name] = rec
            if rec["status"] == "teardown-unproven":
                log(f"[{arm.name}] teardown unproven; this worker stops before its next arm")
                return

    threads = [threading.Thread(target=worker) for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    while not pending.empty():
        a = pending.get_nowait()
        results[a.name] = {"arm": a.to_dict(), "status": "skipped", "phases": {}, "timing": {},
                           "error": "not run: a worker stopped on an unproven teardown"}
    rep["arms"] = [results[a.name] for a in arms if a.name in results]
    rep["ended"] = time.time()
    rep["cache"] = {"hits": cache.hits, "misses": cache.misses}
    j, m = report.write(rep, run_dir)
    log(f"report: {j}\n        {m}")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="one-modeleval", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run the arms in a spec file.")
    r.add_argument("spec")
    r.add_argument("--arm", action="append", default=[], help="Only this arm. Repeatable.")
    r.add_argument("--workers", type=int, default=1, help="Arms run side by side.")
    r.add_argument("--no-cache", action="store_true", help="Regenerate every request.")
    r.add_argument("--speed-wait", type=float, default=600,
                   help="Seconds to wait for other test servers to go idle before a speed sample.")
    r.add_argument("--root", default=str(DEFAULT_ROOT))
    c = sub.add_parser("check", help="Resolve hashes and builds; start nothing.")
    c.add_argument("spec")
    p = sub.add_parser("report", help="Re-render a run's markdown, optionally rescoring.")
    p.add_argument("run_dir")
    p.add_argument("--rescore", action="store_true",
                   help="Re-run the current checkers on the stored answers.")
    a = ap.parse_args(argv)

    if a.cmd == "report":
        d = Path(a.run_dir)
        rep = json.loads((d / "report.json").read_text())
        if a.rescore:
            print(f"rescored: {report.rescore(rep)} verdicts changed", file=sys.stderr)
        report.write(rep, d)
        print(report.markdown(rep))
        return 0
    arms = spec.load(a.spec)
    if getattr(a, "arm", None):
        arms = [x for x in arms if x.name in a.arm]
        if not arms:
            print("no arm matched", file=sys.stderr)
            return 2
    if a.cmd == "check":
        for arm in arms:
            spec.resolve(arm)
            print(json.dumps({"name": arm.name, **arm.fingerprint(),
                              "fingerprint": arm.fingerprint_hash()[:16]}))
        return 0
    atexit.register(server.kill_all)

    def _term(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _term)
    try:
        rep = run(arms, Path(a.root), a.workers, not a.no_cache, a.speed_wait)
    except BaseException:
        killed = server.kill_all()
        if killed:
            print(f"interrupted: killed servers {killed}", file=sys.stderr)
        raise
    bad = [x for x in rep["arms"] if x["status"] != "ok"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
