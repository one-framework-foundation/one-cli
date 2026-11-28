"""one-modeleval against a fake llama-server: verdicts, speed isolation, cache keys,
teardown proof and the report schema."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from onecli.evals.modeleval import cotenant, phases, report, runner, server, spec
from onecli.evals.modeleval.cache import ResultCache, cache_key, cacheable


class Fake:
    """A stdlib stand-in for llama-server's HTTP surface."""

    def __init__(self, mode: str = "ok", generating: bool = False):
        self.mode = mode
        self.generating = generating
        self.chat_requests = 0
        self.props: dict[str, Any] | None = None
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _send(self, code: int, obj: Any, ctype: str = "application/json") -> None:
                data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._send(200, {"data": [{"id": "modeleval"}]})
                elif self.path == "/slots":
                    self._send(200, [{"id": 0, "is_processing": fake.generating}])
                elif self.path == "/props" and fake.props is not None:
                    self._send(200, fake.props)
                else:
                    self._send(404, {})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    self._send(200, {"tokens": [1] * len(body["content"].split())})
                elif self.path == "/completion":
                    n = body["n_predict"]
                    timings = {} if fake.mode == "no_timings" else {"timings": {
                        "prompt_n": 10, "prompt_per_second": 900.0,
                        "predicted_n": n, "predicted_per_second": 50.0}}
                    done = json.dumps({"content": "", **timings}).encode()
                    self._send(200, b'data: {"content": "x"}\n\ndata: ' + done + b"\n\n",
                               "text/event-stream")
                elif self.path == "/v1/chat/completions":
                    fake.chat_requests += 1
                    if fake.mode == "bad_body":
                        self._send(200, b"<html>proxy error</html>", "text/html")
                    else:
                        self._send(200, fake.answer(body))
                else:
                    self._send(404, {})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def answer(self, body: dict[str, Any]) -> dict[str, Any]:
        mt = body["max_tokens"]
        msg: dict[str, Any] = {"role": "assistant", "content": "OK"}
        finish, tokens = "stop", 3
        if self.mode == "trunc":
            # A thinking model that never got to its answer: all reasoning, no content.
            msg = {"role": "assistant", "content": "", "reasoning_content": "hmm " * 50}
            finish, tokens = "length", mt
        elif body.get("tools") and self.mode == "ok":
            msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": "Utrecht",
                                                                "unit": "celsius"})}}]
            msg["content"] = ""
        return {"choices": [{"message": msg, "finish_reason": finish}],
                "usage": {"completion_tokens": tokens, "prompt_tokens": 20},
                "timings": {"predicted_per_second": 42.0}}

    def close(self) -> None:
        self.httpd.shutdown()


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def make_ctx(tmp_path: Path, url: str, **arm_kw: Any) -> phases.Ctx:
    arm = spec.Arm(name="t", base=url, model_sha256="c" * 64, template_sha256="a" * 64,
                   build="1 (abc)", think=["off"], seeds=[], speed_reps=1, depths=[64],
                   **arm_kw)
    return phases.Ctx(arm=arm, cache=ResultCache(tmp_path / "cache"),
                      lock=cotenant.HostLock(tmp_path), root=tmp_path / "run",
                      log=lambda m: None, speed_wait_s=0)


# ------------------------------------------------------------- TRUNC verdict

def test_verdict_truncated_is_trunc_not_fail():
    assert phases.verdict(False, {"http": 200, "truncated": True}) == "TRUNC"
    assert phases.verdict(False, {"http": 200, "truncated": False}) == "FAIL"
    assert phases.verdict(True, {"http": 200, "truncated": True}) == "PASS"
    assert phases.verdict(False, {"http": 0, "truncated": False}) == "ERROR"


def test_truncated_answers_render_as_trunc_in_the_report(tmp_path):
    f = Fake(mode="trunc")
    try:
        ctx = make_ctx(tmp_path, f.url)
        q = phases.quality(ctx)
    finally:
        f.close()
    run = q["off"]["runs"][0]
    assert run["counts"]["TRUNC"] == run["counts"]["of"] == 25
    assert run["counts"]["FAIL"] == 0
    assert all(r["finish_reason"] == "length" and r["truncated"] for r in run["rows"])
    rep = {"schema": report.SCHEMA, "run_id": "r", "host": "h", "taskset_sha256": "0" * 64,
           "harness_sha256": "0" * 64, "cache": {"hits": 0, "misses": 0},
           "arms": [{"arm": ctx.arm.to_dict(), "status": "ok", "phases": {"quality": q},
                     "timing": {}}]}
    md = report.markdown(rep)
    assert "| t | off | greedy | 2048 | 0/25 | 0 | 25 | 0 | 0 |" in md


# ---------------------------------------------------------- speed isolation

def test_speed_refuses_while_another_test_server_generates(tmp_path, fake, monkeypatch):
    busy = Fake(generating=True)
    try:
        monkeypatch.setattr(cotenant, "discover_servers", lambda: [
            {"pid": 1, "port": fake.port, "test": True, "url": fake.url},
            {"pid": 2, "port": busy.port, "test": True, "url": busy.url}])
        ctx = make_ctx(tmp_path, fake.url, port=fake.port)
        with pytest.raises(cotenant.SpeedRefused):
            phases.speed(ctx)
    finally:
        busy.close()


def test_speed_runs_beside_a_foreign_server_and_flags_it(tmp_path, fake, monkeypatch):
    prod = Fake(generating=True)
    try:
        monkeypatch.setattr(cotenant, "discover_servers", lambda: [
            {"pid": 2, "port": prod.port, "test": False, "url": prod.url}])
        ctx = make_ctx(tmp_path, fake.url, port=fake.port)
        sp = phases.speed(ctx)
    finally:
        prod.close()
    row = sp["rows"][0]
    assert row["decode_tps"] == 50.0 and prod.port in row["contended"]
    assert "gpu_apps" in row["cotenant_before"] and "loadavg" in row["cotenant_after"]
    assert sp["summary"]["64"]["contended"] == 1


def test_speed_proceeds_when_other_test_servers_are_idle(tmp_path, fake, monkeypatch):
    idle = Fake(generating=False)
    try:
        monkeypatch.setattr(cotenant, "discover_servers", lambda: [
            {"pid": 2, "port": idle.port, "test": True, "url": idle.url}])
        sp = phases.speed(make_ctx(tmp_path, fake.url, port=fake.port))
    finally:
        idle.close()
    assert sp["rows"][0]["contended"] == [] and sp["summary"]["64"]["truncated"] == 0


# ------------------------------------------------------------------ cache

def test_cache_key_changes_with_the_template_hash(tmp_path, fake):
    ctx_a = make_ctx(tmp_path, fake.url)
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
            "temperature": 0, "seed": 42}
    first = phases.generate(ctx_a, body)
    again = phases.generate(ctx_a, body)
    assert (first["cached"], again["cached"]) == (False, True)
    assert fake.chat_requests == 1

    ctx_b = make_ctx(tmp_path, fake.url)
    ctx_b.arm.template_sha256 = "b" * 64  # same weights, re-issued template
    assert cache_key(body, ctx_a.arm.fingerprint()) != cache_key(body, ctx_b.arm.fingerprint())
    other = phases.generate(ctx_b, body)
    assert other["cached"] is False and fake.chat_requests == 2


def test_unseeded_sampling_is_never_cached():
    assert not cacheable({"temperature": 1.0})
    assert cacheable({"temperature": 1.0, "seed": 3}) and cacheable({"temperature": 0})


def test_pytest_timing_is_normalised_for_agent_cache_hits():
    assert phases.normalize_tool_output("3 passed in 0.05s") == \
        phases.normalize_tool_output("3 passed in 1.27s")


# ---------------------------------------------------------------- teardown

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_teardown_is_proven_only_when_pid_and_port_are_gone():
    port = _free_port()
    code = ("import socket,time;s=socket.socket();s.bind(('127.0.0.1',%d));s.listen();"
            "print('up',flush=True);time.sleep(60)" % port)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                            start_new_session=True)
    assert proc.stdout is not None and proc.stdout.readline().strip() == b"up"
    live = server.prove_gone(proc.pid, port, wait_s=0)
    assert live["proven"] is False and live["port_free"] is False
    proof = server.stop(proc, port)
    assert proof["proven"] and proof["pid_gone"] and proof["port_free"]


# ------------------------------------------------------- run, report, rescore

def test_attach_run_writes_schema_report_and_rescores(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(cotenant, "discover_servers", lambda: [])
    arm = spec.Arm(name="attached", base=fake.url, model_sha256="c" * 64, think=["off"],
                   seeds=[7], phases=["speed", "quality", "tools"], depths=[64], speed_reps=2)
    rep = runner.run([arm], tmp_path, log=lambda m: None, speed_wait_s=0)
    run_dir = tmp_path / "runs" / rep["run_id"]
    saved = json.loads((run_dir / "report.json").read_text())
    assert saved["schema"] == "one-modeleval/1" and saved["arms"][0]["status"] == "ok"
    a = saved["arms"][0]
    assert a["arm"]["template_sha256"] == "embedded"
    assert set(a["phases"]) == {"speed", "quality", "tools"}
    assert [r["sampling"] for r in a["phases"]["quality"]["off"]["runs"]] == ["greedy", "seed7"]
    assert a["phases"]["tools"]["by_case"]["single"] == 2
    assert a["phases"]["speed"]["summary"]["64"]["decode_tps"]["n"] == 2
    md = (run_dir / "report.md").read_text()
    for header in ("## Speed", "## Quality", "## Tool calling", "## Phase wall time"):
        assert header in md
    assert all("trunc" in t for t in md.split("\n## ")[2:5])

    # A checker fix rescoring stored answers, with no new request.
    before = fake.chat_requests
    row = a["phases"]["quality"]["off"]["runs"][0]["rows"][0]
    row["answer"], row["verdict"] = "garbage", "PASS"
    assert report.rescore(saved) >= 1 and row["verdict"] == "FAIL"
    assert fake.chat_requests == before

    # The second run is served from the cache.
    rep2 = runner.run([arm], tmp_path, log=lambda m: None, speed_wait_s=0)
    assert rep2["cache"]["misses"] == 0 and rep2["cache"]["hits"] > 0


def test_spec_rejects_a_mismatched_template_hash(tmp_path):
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{{ messages }}")
    arm = spec.Arm(name="x", base="http://127.0.0.1:1", template=str(tpl),
                   template_sha256="0" * 64)
    with pytest.raises(spec.SpecError, match="template sha256"):
        spec.resolve(arm)
    arm.template_sha256 = "auto"
    assert len(spec.resolve(arm).template_sha256) == 64


def test_onebench_presence_probe_catches_an_alias_mismatch(fake):
    arm = spec.Arm(name="x", base=fake.url, alias="other-name")
    assert "not alias" in phases.presence(arm)
    arm.alias = "modeleval"
    assert phases.presence(arm) == ""


# ------------------------------------------------- review findings (PR 350)

def _report_with(arm: spec.Arm, phases_: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"schema": report.SCHEMA, "run_id": "r", "host": "h", "taskset_sha256": "0" * 64,
            "harness_sha256": "0" * 64, "cache": {"hits": 0, "misses": 0},
            "arms": [{"arm": arm.to_dict(), "status": "partial", "phases": phases_,
                      "timing": {}, **extra}]}


def test_report_and_rescore_survive_a_phase_that_raised(tmp_path, fake):
    """A crashed phase is stored as an ERROR dict; rendering and rescoring the
    report must not crash on it, or one bad phase loses the whole report."""
    ctx = make_ctx(tmp_path, fake.url)
    err = {"verdict": "ERROR", "error": "RuntimeError: boom"}
    rep = _report_with(ctx.arm, {"quality": dict(err), "speed": dict(err),
                                 "tools": dict(err), "agent": dict(err),
                                 "onebench": dict(err)})
    md = report.markdown(rep)
    assert "ERROR: RuntimeError: boom" in md
    assert report.rescore(rep) == 0


def test_rescore_recomputes_the_tool_case_tally(tmp_path, fake):
    ctx = make_ctx(tmp_path, fake.url)
    t = phases.tools(ctx)
    assert t["by_case"]["single"] == 1
    row = next(r for r in t["rows"] if r["case"] == "single")
    row["tool_calls"] = []  # as if the stored call had been malformed all along
    report.rescore(_report_with(ctx.arm, {"tools": t}))
    assert row["verdict"] == "FAIL" and t["by_case"]["single"] == 0


def test_a_truncated_reply_does_not_pass_the_no_tool_case():
    cut = {"http": 200, "content": "", "tool_calls": [], "truncated": True}
    ok, _, _ = phases.score_tools("no_tool", cut)
    assert ok is False and phases.verdict(ok, cut) == "TRUNC"
    done = {**cut, "content": "144", "truncated": False}
    assert phases.score_tools("no_tool", done)[0] is True


def test_an_unidentified_attached_server_is_never_cached(tmp_path, fake):
    """Without a weights sha256 the model behind a URL can change between runs;
    replaying old answers would credit the new model with the old one's work."""
    ctx = make_ctx(tmp_path, fake.url)
    ctx.arm.model_sha256 = "auto"
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
            "temperature": 0, "seed": 42}
    assert not ctx.arm.identified
    assert phases.generate(ctx, body)["cached"] is False
    assert phases.generate(ctx, body)["cached"] is False
    assert fake.chat_requests == 2


def test_an_attached_arm_pins_the_served_template_and_build(fake):
    fake.props = {"build_info": "b7000-abc123", "chat_template": "{{ messages }}"}
    arm = spec.resolve(spec.Arm(name="a", base=fake.url))
    assert arm.build == "b7000-abc123"
    tpl_a = arm.template_sha256
    assert len(tpl_a) == 64 and arm.host == "127.0.0.1"
    fake.props = {"build_info": "b7000-abc123", "chat_template": "{{ messages }}!"}
    arm_b = spec.resolve(spec.Arm(name="a", base=fake.url))
    assert arm_b.template_sha256 != tpl_a
    assert arm.fingerprint_hash() != arm_b.fingerprint_hash()


def test_a_stream_without_timings_is_an_error_not_a_zero(tmp_path, monkeypatch):
    f = Fake(mode="no_timings")
    try:
        monkeypatch.setattr(cotenant, "discover_servers", lambda: [])
        sp = phases.speed(make_ctx(tmp_path, f.url, port=f.port))
    finally:
        f.close()
    assert sp["rows"][0]["decode_tps"] is None and "error" in sp["rows"][0]
    assert sp["summary"]["64"]["errors"] == 1 and sp["summary"]["64"]["decode_tps"].get("n", 0) == 0


def test_a_non_json_200_is_an_error_row_not_a_crash(tmp_path):
    f = Fake(mode="bad_body")
    try:
        r = phases.generate(make_ctx(tmp_path, f.url), {"messages": [], "max_tokens": 8})
    finally:
        f.close()
    assert r["http"] == 0 and r["finish_reason"] == "bad_body"
    assert phases.verdict(False, r) == "ERROR"


def test_agent_budget_zero_means_no_wall_budget(tmp_path, fake):
    ctx = make_ctx(tmp_path, fake.url, agent_max_steps=1, agent_budget_s=0)
    g = phases.agent(ctx)
    assert fake.chat_requests >= 1 and g["finished_by"] != "budget"
    fake.chat_requests = 0
    ctx = make_ctx(tmp_path / "b", fake.url, agent_budget_s=1e-9)
    g = phases.agent(ctx)
    assert g["finished_by"] == "budget" and fake.chat_requests == 0


def test_an_unexpected_crash_in_an_arm_is_recorded(tmp_path, fake, monkeypatch):
    def boom(arm: spec.Arm) -> dict[str, Any]:
        raise KeyError("surprise")

    monkeypatch.setattr(server, "warmup", boom)
    arm = spec.Arm(name="crashy", base=fake.url, model_sha256="c" * 64, phases=["quality"])
    ctx_base = {"cache": ResultCache(tmp_path / "c"), "lock": cotenant.HostLock(tmp_path),
                "root": tmp_path, "speed_wait_s": 0}
    rec = runner.run_arm(arm, ctx_base, tmp_path, lambda m: None)
    assert rec["status"] == "error" and "KeyError" in rec["error"]


def test_a_worker_that_dies_still_leaves_its_arm_in_the_report(tmp_path, fake, monkeypatch):
    def dies(*a: Any, **k: Any) -> dict[str, Any]:
        raise MemoryError("worker died")

    monkeypatch.setattr(runner, "run_arm", dies)
    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    arm = spec.Arm(name="lost", base=fake.url, phases=["quality"])
    rep = runner.run([arm], tmp_path, log=lambda m: None, speed_wait_s=0)
    assert [a["arm"]["name"] for a in rep["arms"]] == ["lost"]
    assert rep["arms"][0]["status"] == "error" and "MemoryError" in rep["arms"][0]["error"]
    md = (tmp_path / "runs" / rep["run_id"] / "report.md").read_text()
    assert "| lost | error |" in md


def test_a_never_started_arm_shows_no_teardown_verdict(tmp_path):
    arm = spec.Arm(name="ns", model="/m.gguf", server_bin="/s")
    md = report.markdown(_report_with(arm, {}, teardown={}))
    assert "| - |" in md.split("## Arms")[1].split("\n\n")[1] and "UNPROVEN" not in md


def test_kill_all_reaps_servers_left_by_an_interrupted_run(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "command", lambda arm: [
        sys.executable, "-c", "import time; time.sleep(60)"])
    proc = server.start(spec.Arm(name="k", base=""), tmp_path / "k.log")
    assert proc.pid in server.live_pids()
    assert server.kill_all() == [proc.pid]
    assert proc.wait(timeout=10) != 0 and proc.pid not in server.live_pids()


# ------------------------------------------------------- host-wide load lock

def _hold_lock(path: Path) -> subprocess.Popen[str]:
    """A second process (another modeleval run, gpu-admit-run.py) mid-load."""
    code = ("import fcntl, os, sys; fd = os.open(sys.argv[1], os.O_RDONLY | os.O_CREAT, 0o666); "
            "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); sys.stdin.read()")
    p = subprocess.Popen([sys.executable, "-c", code, str(path)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held"
    return p


def test_admission_waits_for_a_load_in_another_process(tmp_path, monkeypatch):
    """The memory check and the load hold one host-wide flock, so a second
    process mid-load keeps this arm out of admission until it releases."""
    lock = tmp_path / "gpu-admission.lock"
    monkeypatch.setenv("GPU_ADMISSION_LOCK", str(lock))
    admitted = threading.Event()

    class Proc:
        pid = 4242

    def admit(arm: spec.Arm) -> dict[str, Any]:
        admitted.set()
        return {"mem_available_gb": 100.0, "need_gb": 10.0}

    monkeypatch.setattr(server, "admit", admit)
    monkeypatch.setattr(server, "start", lambda arm, log_path: Proc())
    monkeypatch.setattr(server, "command", lambda arm: ["llama-server"])
    monkeypatch.setattr(server, "wait_ready", lambda arm, proc: 0.0)
    monkeypatch.setattr(server, "warmup", lambda arm: {"ok": True})
    monkeypatch.setattr(server, "stop", lambda proc, port: {"proven": True})
    arm = spec.Arm(name="local", model="/m.gguf", model_gb=1.0, phases=[])
    assert not arm.attach
    ctx_base = {"cache": ResultCache(tmp_path / "c"), "lock": cotenant.HostLock(tmp_path),
                "root": tmp_path, "speed_wait_s": 0}
    logs: list[str] = []
    holder = _hold_lock(lock)
    out: dict[str, Any] = {}
    t = threading.Thread(target=lambda: out.update(
        rec=runner.run_arm(arm, ctx_base, tmp_path, logs.append)))
    t.start()
    try:
        assert not admitted.wait(1.0), "admitted while another process held the load lock"
        assert any("waiting for the host load lock" in m for m in logs)
    finally:
        holder.stdin.close()
        holder.wait(5)
    t.join(10)
    assert admitted.is_set() and out["rec"]["status"] == "ok"


def test_an_unopenable_load_lock_is_a_recorded_error_not_a_silent_skip(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_ADMISSION_LOCK", str(tmp_path / "missing-dir" / "x.lock"))
    monkeypatch.setattr(server, "admit", lambda arm: pytest.fail("admitted without the lock"))
    arm = spec.Arm(name="local", model="/m.gguf", model_gb=1.0, phases=[])
    ctx_base = {"cache": ResultCache(tmp_path / "c"), "lock": cotenant.HostLock(tmp_path),
                "root": tmp_path, "speed_wait_s": 0}
    rec = runner.run_arm(arm, ctx_base, tmp_path, lambda m: None)
    assert rec["status"] == "error" and "GPU_ADMISSION_LOCK" in rec["error"]
