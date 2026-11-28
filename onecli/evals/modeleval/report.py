"""One JSON report schema and its markdown renderer.

Schema `one-modeleval/1`:

    {"schema": "one-modeleval/1", "run_id", "started", "ended", "host",
     "taskset_sha256", "harness_sha256", "cache": {"hits", "misses"},
     "arms": [{"arm": <spec>, "fingerprint_hash", "status", "error",
               "server": {"admit", "ready_s", "warmup"}, "teardown": {...},
               "timing": {phase: {"start", "end", "wall_s"}},
               "phases": {"speed": ..., "quality": {think: ...}, "tools": ...,
                          "agent": ..., "onebench": ...}}]}

Every table has a trunc column. TRUNC is never folded into FAIL: a truncated
row means the model was cut off and the score is a floor.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from onecli.evals.modeleval import phases, tasks

SCHEMA = "one-modeleval/1"


def harness_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()


def _sp(s: dict[str, Any]) -> str:
    if not s or not s.get("n"):
        return "-"
    return f"{s['mean']} ± {s['sd']}"


def _mm(s: dict[str, Any]) -> str:
    if not s or not s.get("n"):
        return "-"
    return f"{s['min']}–{s['max']}"


def failed(phase: Any) -> bool:
    """A phase that raised is stored as {"verdict": "ERROR", "error": ...}."""
    return isinstance(phase, dict) and "error" in phase and phase.get("verdict") == "ERROR"


def _quality_modes(q: Any) -> list[tuple[str, dict[str, Any]]]:
    if failed(q) or not isinstance(q, dict):
        return []
    return [(k, m) for k, m in q.items() if isinstance(m, dict) and "runs" in m]


def rescore(report: dict[str, Any]) -> int:
    """Re-run the checkers on stored answers in place. Returns rows changed."""
    changed = 0
    for a in report.get("arms", []):
        ph = a.get("phases", {})
        for _, mode in _quality_modes(ph.get("quality")):
            for run in mode["runs"]:
                for row in run["rows"]:
                    if row["verdict"] == "ERROR":
                        continue
                    ok = phases.score_quality(row["task"], row["answer"])
                    v = phases.verdict(ok, {"http": 200, "truncated": row["truncated"]})
                    changed += v != row["verdict"]
                    row["verdict"] = v
                run["counts"] = phases.counts(run["rows"])
            seeded = [r["counts"]["PASS"] for r in mode["runs"] if r["sampling"] != "greedy"]
            mode["seed_pass"] = phases.spread([float(x) for x in seeded])
        t = ph.get("tools")
        if t and "rows" in t:
            for row in t["rows"]:
                if row["verdict"] == "ERROR":
                    continue
                ok, bad, calls = phases.score_tools(row["case"], row)
                v = phases.verdict(ok, row)
                changed += v != row["verdict"]
                row.update(verdict=v, malformed=bad, calls=calls)
            mal = sum(1 for x in t["rows"] if x["malformed"])
            t["counts"] = {**phases.counts(t["rows"]), "malformed": mal}
            t["by_case"] = phases.tool_cases(t["rows"])
    report["rescored_taskset_sha256"] = tasks.TASKSET_SHA256
    return changed


def markdown(report: dict[str, Any]) -> str:
    out = [f"# Model eval {report['run_id']}", "",
           f"host `{report['host']}` · schema `{report['schema']}` · task set "
           f"`{report['taskset_sha256'][:12]}` · harness `{report['harness_sha256'][:12]}` · "
           f"cache {report['cache']['hits']} hits / {report['cache']['misses']} misses", ""]
    arms = report["arms"]

    out += ["## Arms", "", "| arm | status | weights | template | build | flags | teardown |",
            "|---|---|---|---|---|---|---|"]
    for a in arms:
        s = a["arm"]
        td = a.get("teardown") or {}
        if s.get("base"):
            tds = "attach"
        elif not td:
            tds = "-"  # never started, so nothing to tear down
        else:
            tds = "proven" if td.get("proven") else "UNPROVEN"
        out.append(f"| {s['name']} | {a['status']} | `{s['model_sha256'][:12]}` | "
                   f"`{s['template_sha256'][:12]}` | {s['build']} | `{' '.join(s['flags'])}` | {tds} |")
    errs = [a for a in arms if a.get("error")]
    for a in errs:
        out.append(f"\n**{a['arm']['name']}**: {a['error']}")

    def phase_errors(name: str) -> list[str]:
        return [f"| {a['arm']['name']} | ERROR: {a['phases'][name]['error'][:200]} |"
                for a in arms if failed(a.get("phases", {}).get(name))]

    speed = [(a, a["phases"]["speed"]) for a in arms
             if "speed" in a.get("phases", {}) and not failed(a["phases"]["speed"])]
    if speed or phase_errors("speed"):
        out += ["", "## Speed (tok/s, mean ± sd over reps)", "",
                "| arm | depth | decode | decode min–max | prefill | TTFT s | n | trunc | contended |",
                "|---|---|---|---|---|---|---|---|---|"]
        for a, sp in speed:
            for depth, d in sp["summary"].items():
                out.append(f"| {a['arm']['name']} | {depth} | {_sp(d['decode_tps'])} | "
                           f"{_mm(d['decode_tps'])} | {_sp(d['prefill_tps'])} | {_sp(d['ttft_s'])} | "
                           f"{d['decode_tps'].get('n', 0)} | {d['truncated']} | {d['contended']} |")
        out += phase_errors("speed")

    qual = [(a, _quality_modes(a["phases"]["quality"])) for a in arms
            if "quality" in a.get("phases", {})]
    if qual:
        out += ["", "## Quality", "",
                "| arm | think | sampling | max_tokens | pass | fail | trunc | error | cached |",
                "|---|---|---|---|---|---|---|---|---|"]
        for a, q in qual:
            for mode, m in q:
                for run in m["runs"]:
                    c = run["counts"]
                    out.append(f"| {a['arm']['name']} | {mode} | {run['sampling']} | "
                               f"{run['max_tokens']} | {c['PASS']}/{c['of']} | {c['FAIL']} | "
                               f"{c['TRUNC']} | {c['ERROR']} | {c['cached']} |")
                if m["seed_pass"].get("n"):
                    out.append(f"| {a['arm']['name']} | {mode} | seeds mean ± sd | | "
                               f"{_sp(m['seed_pass'])} ({_mm(m['seed_pass'])}) | | | | |")
        out += phase_errors("quality")

    tl = [(a, a["phases"]["tools"]) for a in arms if "tools" in a.get("phases", {})]
    if tl:
        out += ["", "## Tool calling", "",
                "| arm | pass | trunc | malformed | error | round trip | per case |",
                "|---|---|---|---|---|---|---|"]
        for a, t in tl:
            if "counts" not in t:
                out.append(f"| {a['arm']['name']} | - | - | - | {t.get('error', '')} | - | - |")
                continue
            c = t["counts"]
            cases = " ".join(f"{k}={v}" for k, v in t["by_case"].items())
            out.append(f"| {a['arm']['name']} | {c['PASS']}/{c['of']} | {c['TRUNC']} | "
                       f"{c['malformed']} | {c['ERROR']} | {t['round_trip']['verdict']} | {cases} |")

    ag = [(a, a["phases"]["agent"]) for a in arms if "agent" in a.get("phases", {})]
    if ag:
        out += ["", "## Long-horizon agent", "",
                "| arm | verdict | tests | finished by | steps | trunc turns | malformed | "
                "regressions | cached turns | wall s |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for a, g in ag:
            if "tests_passed" not in g:
                out.append(f"| {a['arm']['name']} | ERROR | - | {g.get('error', '')} | | | | | | |")
                continue
            out.append(f"| {a['arm']['name']} | {g['verdict']} | {g['tests_passed']}/{g['of']} | "
                       f"{g['finished_by']} | {g['steps']} | {g['truncated_turns']} | "
                       f"{g['malformed']} | {g['regressions']} | {g['cached_turns']} | {g['wall_s']} |")

    ob = [(a, a["phases"]["onebench"]) for a in arms if "onebench" in a.get("phases", {})]
    if ob:
        out += ["", "## one-bench", "", "| arm | verdict | passed | trunc | wall s |",
                "|---|---|---|---|---|"]
        for a, o in ob:
            trunc = sum(1 for r in o.get("rows", []) if r.get("stopped") == "length")
            out.append(f"| {a['arm']['name']} | {o.get('verdict', 'ERROR')} | {o.get('passed', 0)}/"
                       f"{o.get('of', 0)} | {trunc} | {o.get('wall_s', '-')} |")

    out += ["", "## Phase wall time (s)", "", "| arm | " + " | ".join(
        ["load", "speed", "quality", "tools", "agent", "onebench", "teardown", "arm total"]) + " |",
            "|---" * 9 + "|"]
    for a in arms:
        t = a.get("timing", {})
        cells = [str(t.get(k, {}).get("wall_s", "-")) for k in
                 ("load", "speed", "quality", "tools", "agent", "onebench", "teardown", "arm")]
        out.append(f"| {a['arm']['name']} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def write(report: dict[str, Any], run_dir: Path) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    j, m = run_dir / "report.json", run_dir / "report.md"
    j.write_text(json.dumps(report, indent=1, default=str))
    m.write_text(markdown(report))
    return j, m
