"""The eval phases: speed, quality, tools, agent, onebench.

Every scored row gets one verdict:

    PASS   the checker accepted the answer
    FAIL   a complete answer that the checker rejected
    TRUNC  the generation hit max_tokens before a passing answer appeared; the
           model was cut off, not proven wrong, and the score is a floor
    ERROR  the request never produced a generation (http or transport error)

Raw generations are kept (in the cache and on the row), so `rescore` re-runs
the checkers on stored answers after a checker fix without new requests.
"""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from onecli.evals.modeleval import client, cotenant, tasks
from onecli.evals.modeleval.cache import ResultCache, cache_key, cacheable
from onecli.evals.modeleval.spec import Arm

THINK = {"off": False, "on": True, "default": None}


@dataclass
class Ctx:
    arm: Arm
    cache: ResultCache
    lock: cotenant.HostLock
    root: Path
    log: Callable[[str], None] = print
    speed_wait_s: float = 600


def verdict(passed: bool, r: dict[str, Any]) -> str:
    if r.get("http") != 200:
        return "ERROR"
    if passed:
        return "PASS"
    if r.get("truncated"):
        return "TRUNC"
    return "FAIL"


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    out = {"PASS": 0, "FAIL": 0, "TRUNC": 0, "ERROR": 0}
    for r in rows:
        out[r["verdict"]] += 1
    out["of"] = len(rows)
    out["cached"] = sum(1 for r in rows if r.get("cached"))
    return out


def spread(values: list[float]) -> dict[str, Any]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean": round(statistics.fmean(vals), 2),
            "sd": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
            "min": round(min(vals), 2), "max": round(max(vals), 2)}


def generate(ctx: Ctx, body: dict[str, Any]) -> dict[str, Any]:
    """One chat request through the cache and the shared side of the host lock.

    The cache is used only for an identified arm (weights pinned by sha256) and a
    reproducible request (greedy or seeded)."""
    key = cache_key(body, ctx.arm.fingerprint())
    use_cache = ctx.arm.identified and cacheable(body)
    if use_cache:
        hit = ctx.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True, "key": key}
    with ctx.lock.shared():
        r = client.chat(ctx.arm.url, body, timeout=ctx.arm.request_timeout_s)
    if use_cache:
        ctx.cache.put(key, r)
    return {**r, "cached": False, "key": key}


def samplings(arm: Arm) -> list[tuple[str, dict[str, Any]]]:
    """Greedy once, then one run per seed at the model's recommended sampling."""
    out = [("greedy", {"temperature": 0, "seed": arm.greedy_seed})]
    out += [(f"seed{s}", dict(arm.sampling, seed=s)) for s in arm.seeds]
    return out


# ------------------------------------------------------------------ quality

def quality_jobs() -> list[tuple[str, str, str, Any, str | None]]:
    jobs: list[tuple[str, str, str, Any, str | None]] = [
        (n, c, p, chk, None) for n, c, p, chk in tasks.QUALITY]
    for name, (prompt, test) in tasks.CODE_TESTS.items():
        jobs.append((name, "coding", prompt, None, test))
    jobs.append(("json_schema", "json", "Invent a fictional software engineer. Fill "
                 "name, age and languages.", "schema", None))
    return jobs


_JOBS = {j[0]: j for j in quality_jobs()}


def score_quality(task: str, answer: str) -> bool:
    _, _, _, chk, test = _JOBS[task]
    if test:
        return tasks.run_py(tasks.code_block(answer), test)
    if chk == "schema":
        d = tasks.first_json(answer)
        return (isinstance(d, dict) and set(d) == {"name", "age", "languages"}
                and isinstance(d["age"], int) and isinstance(d["languages"], list))
    try:
        return bool(chk(answer))
    except Exception:  # noqa: BLE001 - a checker crash on odd output is a fail
        return False


def quality(ctx: Ctx) -> dict[str, Any]:
    arm = ctx.arm
    out: dict[str, Any] = {}
    for mode in arm.think:
        max_tokens = arm.max_tokens.get(mode, 2048)
        runs: list[dict[str, Any]] = []
        for sname, samp in samplings(arm):
            def one(job: tuple[str, str, str, Any, str | None]) -> dict[str, Any]:
                name, cat, prompt, chk, _ = job
                extra = None
                if chk == "schema":
                    extra = {"response_format": {"type": "json_schema", "json_schema": {
                        "name": "p", "schema": tasks.SCHEMA}}}
                body = client.chat_body([{"role": "user", "content": prompt}], max_tokens,
                                        samp, think=THINK[mode], extra=extra, model=arm.alias)
                r = generate(ctx, body)
                ans = tasks.strip_think(r["content"])
                ok = r["http"] == 200 and score_quality(name, ans)
                return {"task": name, "cat": cat, "verdict": verdict(ok, r),
                        "truncated": r["truncated"], "finish_reason": r["finish_reason"],
                        "tokens": r["completion_tokens"], "reasoning_chars": len(r["reasoning"]),
                        "wall_s": r["wall_s"], "decode_tps": r["decode_tps"], "answer": ans,
                        "cached": r["cached"], "key": r["key"], "error": r.get("error")}
            with ThreadPoolExecutor(max_workers=max(1, arm.quality_concurrency)) as ex:
                rows = list(ex.map(one, quality_jobs()))
            c = counts(rows)
            ctx.log(f"  quality[{mode}/{sname}] {c['PASS']}/{c['of']} trunc={c['TRUNC']} "
                    f"err={c['ERROR']} cached={c['cached']}")
            runs.append({"sampling": sname, "params": samp, "max_tokens": max_tokens,
                         "counts": c, "rows": rows})
        seeded = [r["counts"]["PASS"] for r in runs if r["sampling"] != "greedy"]
        out[mode] = {"runs": runs, "seed_pass": spread([float(x) for x in seeded])}
    return out


# -------------------------------------------------------------------- tools

_CASES = {c[0]: c for c in tasks.TOOL_CASES}


def tool_cases(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {case: sum(1 for x in rows if x["case"] == case and x["verdict"] == "PASS")
            for case in _CASES}


def score_tools(case: str, r: dict[str, Any]) -> tuple[bool, str, list[Any]]:
    calls, bad = tasks.parse_calls(r)
    ok = not bad and bool(_CASES[case][2](calls))
    if ok and not calls and r.get("truncated"):
        # "Make no call" is satisfied by a reply cut off before it said anything;
        # that is a truncation, not a pass.
        ok = False
    return ok, bad, calls


def tools(ctx: Ctx) -> dict[str, Any]:
    arm = ctx.arm
    mode = "off" if "off" in arm.think else arm.think[0]
    max_tokens = arm.max_tokens.get(mode, 2048)
    jobs = [(c, p, sn, sp) for c, p, _ in tasks.TOOL_CASES for sn, sp in samplings(arm)]

    def one(job: tuple[str, str, str, dict[str, Any]]) -> dict[str, Any]:
        case, prompt, sname, samp = job
        body = client.chat_body([{"role": "user", "content": prompt}], max_tokens, samp,
                                tools=tasks.TOOLS, think=THINK[mode], model=arm.alias)
        r = generate(ctx, body)
        ok, bad, calls = score_tools(case, r)
        return {"case": case, "sampling": sname, "verdict": verdict(ok, r), "malformed": bad,
                "calls": calls, "tool_calls": r["tool_calls"], "content": r["content"],
                "http": r["http"], "truncated": r["truncated"],
                "finish_reason": r["finish_reason"], "wall_s": r["wall_s"],
                "cached": r["cached"], "key": r["key"], "error": r.get("error")}

    with ThreadPoolExecutor(max_workers=max(1, arm.quality_concurrency)) as ex:
        rows = list(ex.map(one, jobs))
    # Round trip: hand the tool result back and expect a final answer that uses it.
    samp = {"temperature": 0, "seed": arm.greedy_seed}
    msgs: list[dict[str, Any]] = [{"role": "user", "content":
                                   "What's the weather in Utrecht right now? Use celsius."}]
    r1 = generate(ctx, client.chat_body(msgs, max_tokens, samp, tools=tasks.TOOLS,
                                        think=THINK[mode], model=arm.alias))
    rt = {"verdict": verdict(False, r1), "note": "no tool call in turn 1"}
    if r1["tool_calls"]:
        tc = r1["tool_calls"][0]
        msgs += [{"role": "assistant", "content": r1["content"] or "", "tool_calls": [tc]},
                 {"role": "tool", "tool_call_id": tc.get("id", "c1"), "content":
                  json.dumps({"city": "Utrecht", "temp_c": 13.5, "sky": "drizzle"})}]
        r2 = generate(ctx, client.chat_body(msgs, max_tokens, samp, tools=tasks.TOOLS,
                                            think=THINK[mode], model=arm.alias))
        txt = tasks.strip_think(r2["content"])
        ok = "13" in txt and not r2["tool_calls"]
        rt = {"verdict": verdict(ok, r2), "note": txt[:200] or f"tool_calls={r2['tool_calls']}"}
    c = counts(rows)
    c["malformed"] = sum(1 for x in rows if x["malformed"])
    by_case = tool_cases(rows)
    ctx.log(f"  tools[{mode}] {c['PASS']}/{c['of']} trunc={c['TRUNC']} malformed={c['malformed']}")
    return {"think": mode, "max_tokens": max_tokens, "counts": c, "by_case": by_case,
            "round_trip": rt, "rows": rows}


# -------------------------------------------------------------------- agent

_PYTEST_TIME = re.compile(r"\bin \d+\.\d+s\b")


def normalize_tool_output(text: str) -> str:
    """Strip run-to-run noise (pytest wall time) so an identical agent state
    makes an identical next request, and therefore a cache hit."""
    return _PYTEST_TIME.sub("in 0.00s", text)


def agent(ctx: Ctx) -> dict[str, Any]:
    arm = ctx.arm
    mode = arm.agent_think
    scratch = ctx.root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    ws = Path(tempfile.mkdtemp(prefix=f"agent-{arm.name}-", dir=scratch))
    try:
        return _agent_loop(ctx, ws, mode)
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def _agent_loop(ctx: Ctx, ws: Path, mode: str) -> dict[str, Any]:
    arm = ctx.arm
    for k, v in tasks.REPO.items():
        (ws / k).parent.mkdir(parents=True, exist_ok=True)
        (ws / k).write_text(v)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a coding agent working in a small Python "
         "repository. You can only act through the provided tools. Work step by step: read "
         "what you need, make changes with write_file, and verify with run_tests."},
        {"role": "user", "content": "Complete every item in TODO.md."}]
    steps = malformed = stalls = http_err = loop_events = trunc = turn = 0
    best_pass = regressions = last_prompt = cached = 0
    history: list[tuple[Any, str]] = []
    timeline: list[dict[str, Any]] = []
    prev: dict[str, bool] = {}
    t0 = time.time()
    finished_by = "max_steps"
    while steps < arm.agent_max_steps:
        if arm.agent_budget_s and time.time() - t0 >= arm.agent_budget_s:
            # A wall budget counts queueing behind the concurrent phases too, so
            # it is off by default: max_steps is the deterministic bound.
            finished_by = "budget"
            break
        turn += 1
        body = client.chat_body(msgs, arm.agent_max_tokens, dict(arm.sampling, seed=7 + turn),
                                tools=tasks.AGENT_TOOLS, think=THINK[mode], model=arm.alias)
        r = generate(ctx, body)
        cached += bool(r["cached"])
        if r["http"] != 200:
            http_err += 1
            timeline.append({"turn": turn, "http": r["http"], "err": (r.get("error") or "")[:200]})
            if http_err >= 3:
                finished_by = "http_errors"
                break
            continue
        trunc += bool(r["truncated"])
        last_prompt = r["prompt_tokens"]
        calls = r["tool_calls"]
        if not calls:
            status, _ = tasks.pytest_status(ws)
            if (ws / "SUMMARY.md").exists() and all(status.values()):
                finished_by = "done"
                break
            stalls += 1
            if stalls > 4:
                finished_by = "stalled"
                break
            msgs.append({"role": "assistant", "content": r["content"] or ""})
            msgs.append({"role": "user", "content": "Not finished yet: keep going using the "
                         "tools. " + ("Some tests still fail." if not all(status.values())
                                      else "Tests pass; now write SUMMARY.md.")})
            continue
        msgs.append({"role": "assistant", "content": r["content"] or "", "tool_calls": calls})
        for c in calls:
            steps += 1
            fn = c.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError
                res = normalize_tool_output(tasks.run_tool(ws, fn.get("name"), args))
            except (json.JSONDecodeError, ValueError):
                malformed += 1
                args, res = {}, "ERROR: arguments were not a JSON object"
            if res.startswith("ERROR: unknown tool"):
                malformed += 1
            history.append((fn.get("name"), json.dumps(args, sort_keys=True)[:400]))
            if len(history) >= 3 and history[-1] == history[-2] == history[-3]:
                loop_events += 1
            msgs.append({"role": "tool", "tool_call_id": c.get("id") or f"c{steps}",
                         "content": res})
            if fn.get("name") in ("write_file", "run_tests"):
                status, _ = tasks.pytest_status(ws)
                npass = sum(status.values())
                regressions += sum(1 for f, ok in prev.items() if ok and not status.get(f))
                prev = status
                best_pass = max(best_pass, npass)
                timeline.append({"step": steps, "tool": fn.get("name"), "pass": npass,
                                 "prompt_tokens": last_prompt, "t": round(time.time() - t0, 1)})
        if loop_events >= 3:
            finished_by = "loop"
            break
    status, _ = tasks.pytest_status(ws)
    final = sum(status.values())
    complete = final == tasks.N_TEST_FILES and (ws / "SUMMARY.md").exists()
    if complete:
        v = "PASS"
    elif http_err >= 3:
        v = "ERROR"
    elif trunc:
        v = "TRUNC"  # at least one turn was cut off: the result is a floor
    else:
        v = "FAIL"
    out: dict[str, Any] = {"think": mode, "verdict": v, "finished_by": finished_by, "tests_passed": final,
           "of": tasks.N_TEST_FILES, "best_pass": best_pass, "complete": complete,
           "steps": steps, "turns": turn, "malformed": malformed, "stalls": stalls,
           "loop_events": loop_events, "regressions": regressions, "http_errors": http_err,
           "truncated_turns": trunc, "cached_turns": cached, "final_prompt_tokens": last_prompt,
           "wall_s": round(time.time() - t0, 1), "timeline": timeline}
    ctx.log(f"  agent[{mode}] {final}/{tasks.N_TEST_FILES} {finished_by} trunc_turns={trunc}")
    return out


# -------------------------------------------------------------------- speed

WORDS = ("river stone market lantern quiet engine harvest ledger copper window "
         "signal garden thunder pocket mirror violet anchor meadow cable forest "
         "orbit candle rumor willow velvet static marble falcon vessel ember "
         "circuit tundra saddle beacon canyon pillow riddle harbor "
         "glacier shadow compass lattice ivory cobalt walnut prism").split()


def filler(base: str, n_tokens: int) -> str:
    rnd = random.Random(n_tokens)
    words = " ".join(rnd.choice(WORDS) for _ in range(4000))
    per = len(client.tokenize(base, words)) / 4000
    need = int(n_tokens / per)
    return "Summarize the following notes.\n" + " ".join(
        rnd.choice(WORDS) for _ in range(need)) + "\nSummary:"


def speed(ctx: Ctx, own_pid: int | None = None) -> dict[str, Any]:
    """Speed samples under the exclusive host lock, each with a co-tenant record."""
    arm = ctx.arm
    rows = []
    for depth in arm.depths:
        prompt = filler(arm.url, depth)
        for rep in range(arm.speed_reps):
            with ctx.lock.exclusive():
                before = cotenant.speed_preflight(arm.port, wait_s=ctx.speed_wait_s)
                try:
                    r = client.stream_completion(arm.url, prompt, arm.speed_n_predict)
                except Exception as exc:  # noqa: BLE001 - a failed sample is a recorded row
                    r = {"error": f"{type(exc).__name__}: {exc}"[:300]}
                after = cotenant.snapshot(arm.port)
            r.update({"depth": depth, "rep": rep, "cotenant_before": before,
                      "cotenant_after": after,
                      "contended": [s["port"] for s in before["contended"] + after["generating"]],
                      "truncated": bool(r.get("decode_n") is not None
                                        and r["decode_n"] < arm.speed_n_predict)})
            if own_pid:
                r["gpu_mib"] = next((a["mib"] for a in after["gpu_apps"]
                                     if a["pid"] == own_pid), None)
            rows.append(r)
            ctx.log(f"  speed depth={depth} rep={rep} decode={r.get('decode_tps')} "
                    f"prefill={r.get('prefill_tps')} contended={r['contended'] or '-'}")
    summary = {}
    for depth in arm.depths:
        mine = [x for x in rows if x["depth"] == depth and "error" not in x]
        summary[str(depth)] = {
            "decode_tps": spread([x["decode_tps"] for x in mine]),
            "prefill_tps": spread([x["prefill_tps"] for x in mine]),
            "ttft_s": spread([x["ttft_s"] for x in mine if x.get("ttft_s") is not None]),
            "errors": sum(1 for x in rows if x["depth"] == depth and "error" in x),
            "truncated": sum(1 for x in mine if x["truncated"]),
            "contended": sum(1 for x in mine if x["contended"])}
    return {"n_predict": arm.speed_n_predict, "reps": arm.speed_reps, "summary": summary,
            "rows": rows}


# ----------------------------------------------------------------- onebench

def write_provider(arm: Arm, d: Path) -> Path:
    """A provider file for one-bench, generated from the spec so its model id is
    the alias the server answers to."""
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{arm.alias}.env"
    p.write_text("\n".join([
        f"ONE_PROVIDER_MODEL={arm.alias}", f"ONE_PROVIDER_LABEL={arm.name}",
        f"OPENAI_BASE_URL={arm.url}/v1", "OPENAI_API_KEY=none",
        f"ONE_PROVIDER_CONTEXT_WINDOW={arm.ctx}",
        f"ONE_PROVIDER_PARAMS={json.dumps(arm.sampling)}", ""]))
    return p


def presence(arm: Arm) -> str:
    """'' when /v1/models lists the alias, else the reason one-bench would crash."""
    try:
        ids = [m.get("id") for m in client.get_json(f"{arm.url}/v1/models").get("data", [])]
    except (OSError, ValueError) as exc:
        return f"/v1/models unreachable: {exc}"
    return "" if arm.alias in ids else f"/v1/models lists {ids}, not alias {arm.alias!r}"


def onebench(ctx: Ctx, run_dir: Path) -> dict[str, Any]:
    arm = ctx.arm
    why = presence(arm)
    if why:
        return {"verdict": "ERROR", "error": f"presence probe failed: {why}"}
    out = run_dir / "onebench" / arm.name
    write_provider(arm, out / "providers")
    env = dict(os.environ, ONE_PROVIDERS_DIR=str(out / "providers"))
    cmd = [sys.executable, "-m", "onecli.evals.bench", arm.alias, "--suite", arm.onebench_suite,
           "--no-local", "-j", "1", "--timeout", str(arm.onebench_timeout), "--out", str(out)]
    t0 = time.time()
    # one-bench cells hold the server for minutes; the shared lock keeps speed
    # samples of other arms from running under them.
    with ctx.lock.shared():
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    rows = []
    rows_path = out / "rows.jsonl"
    if rows_path.is_file():
        rows = [json.loads(x) for x in rows_path.read_text().splitlines() if x.strip()]
    passed = sum(1 for r in rows if r.get("ok"))
    return {"verdict": "PASS" if rows and passed == len(rows) else ("ERROR" if not rows else "FAIL"),
            "passed": passed, "of": len(rows), "exit": p.returncode,
            "wall_s": round(time.time() - t0, 1), "stderr_tail": p.stderr[-800:],
            "rows": [{k: r.get(k) for k in ("task", "ok", "steps", "seconds", "stopped", "why")}
                     for r in rows]}
