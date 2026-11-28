"""Declarative arm specs: everything that decides a model's output, pinned.

An arm is one served model configuration. Its JSON spec names the weights and
their sha256, the chat template and its sha256, the server binary and its build,
the flags, the host and the port. The fingerprint of those fields keys the
result cache, so a different template or build never reuses another arm's
answers.

    {"defaults": {"server_bin": "/opt/llama.cpp/bin/llama-server", "host": "box-a",
                  "flags": ["-fa", "on", "-ngl", "99"], "seeds": [1, 2, 3]},
     "arms": [{"name": "model-a", "model": "/models/a.gguf", "model_sha256": "auto",
               "template": "/models/a.jinja", "template_sha256": "auto", "port": 18680}]}

"auto" hashes the file (memoised by path, size and mtime). A declared hash that
does not match the file is an error, never a warning.

An arm with `base` attaches to a server someone else runs. Its build and chat
template come from the server's /props; its weights cannot be hashed from here,
so unless the spec declares `model_sha256` the arm is not identified and its
answers are never cached. The base URL is part of the fingerprint, so two
attached servers never share answers.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import urllib.parse
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PHASES = ("speed", "quality", "tools", "agent", "onebench")
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


class SpecError(ValueError):
    pass


@dataclass
class Arm:
    name: str
    model: str = ""
    model_sha256: str = "auto"
    template: str = ""
    template_sha256: str = "auto"
    server_bin: str = ""
    build: str = "auto"
    flags: list[str] = field(default_factory=list)
    launcher: list[str] = field(default_factory=list)
    host: str = field(default_factory=socket.gethostname)
    port: int = 18680
    base: str = ""
    alias: str = "modeleval"
    ctx: int = 131072
    slots: int = 1
    model_gb: float = 0.0
    phases: list[str] = field(default_factory=lambda: list(PHASES[:4]))
    think: list[str] = field(default_factory=lambda: ["off", "on"])
    max_tokens: dict[str, int] = field(default_factory=lambda: {"off": 2048, "on": 16384})
    agent_think: str = "off"
    agent_max_tokens: int = 4096
    agent_max_steps: int = 60
    agent_budget_s: int = 0
    sampling: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_SAMPLING))
    greedy_seed: int = 42
    seeds: list[int] = field(default_factory=lambda: [1000, 1001, 1002, 1003])
    depths: list[int] = field(default_factory=lambda: [512, 8192, 32768])
    speed_reps: int = 3
    speed_n_predict: int = 128
    quality_concurrency: int = 1
    onebench_suite: str = "hard"
    onebench_timeout: int = 240
    request_timeout_s: int = 3600

    @property
    def attach(self) -> bool:
        """An arm with `base` set talks to a server someone else runs."""
        return bool(self.base)

    @property
    def url(self) -> str:
        return self.base.rstrip("/") if self.base else f"http://127.0.0.1:{self.port}"

    @property
    def identified(self) -> bool:
        """True when the weights are pinned by a real sha256. Only then are this
        arm's answers cached: an unknown model must never replay old answers."""
        return len(self.model_sha256) == 64 and all(c in "0123456789abcdef"
                                                     for c in self.model_sha256)

    def fingerprint(self) -> dict[str, Any]:
        """The fields that change what the model generates. Port, phases and
        timing knobs are left out on purpose: they do not change an answer.
        `base` is in it so two attached servers never share a key."""
        return {"model_sha256": self.model_sha256, "template_sha256": self.template_sha256,
                "build": self.build, "flags": self.flags, "ctx": self.ctx,
                "slots": self.slots, "host": self.host, "base": self.base}

    def fingerprint_hash(self) -> str:
        blob = json.dumps(self.fingerprint(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_MEMO: dict[tuple[str, int, int], str] = {}


def sha256_file(path: str) -> str:
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _MEMO:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        _MEMO[key] = h.hexdigest()
    return _MEMO[key]


def server_build(server_bin: str) -> str:
    """The `version: N (commit)` line a llama-server binary prints."""
    try:
        p = subprocess.run([server_bin, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SpecError(f"cannot run {server_bin} --version: {exc}") from exc
    for line in (p.stdout + p.stderr).splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip()
    raise SpecError(f"{server_bin} --version printed no version line")


def _pin(declared: str, actual: str, what: str, arm: str) -> str:
    if declared not in ("", "auto") and declared != actual:
        raise SpecError(f"arm {arm}: {what} is {actual}, spec declares {declared}")
    return actual


def served_props(url: str) -> dict[str, Any]:
    """llama-server's /props: build_info and chat_template of a running server."""
    from onecli.evals.modeleval import client
    try:
        props = client.get_json(f"{url}/props", timeout=10)
    except (OSError, ValueError):
        return {}
    return props if isinstance(props, dict) else {}


def resolve(arm: Arm) -> Arm:
    """Fill every "auto" from the real file or binary and check declared values."""
    if arm.attach:
        props = served_props(arm.url)
        if props.get("build_info"):
            arm.build = _pin(arm.build, str(props["build_info"]), "build", arm.name)
        elif arm.build == "auto":
            arm.build = "unknown"
        if not arm.template and props.get("chat_template"):
            served = hashlib.sha256(str(props["chat_template"]).encode()).hexdigest()
            arm.template_sha256 = _pin(arm.template_sha256, served, "template sha256", arm.name)
    else:
        for need in ("model", "server_bin"):
            if not getattr(arm, need):
                raise SpecError(f"arm {arm.name}: '{need}' is required unless 'base' is set")
    if arm.model and Path(arm.model).is_file():
        arm.model_sha256 = _pin(arm.model_sha256, sha256_file(arm.model), "model sha256", arm.name)
        if not arm.model_gb:
            arm.model_gb = round(os.path.getsize(arm.model) / 1e9, 1)
    elif arm.model:
        raise SpecError(f"arm {arm.name}: model file not found: {arm.model}")
    if arm.template:
        if not Path(arm.template).is_file():
            raise SpecError(f"arm {arm.name}: template file not found: {arm.template}")
        arm.template_sha256 = _pin(arm.template_sha256, sha256_file(arm.template),
                                   "template sha256", arm.name)
    elif arm.template_sha256 == "auto":
        arm.template_sha256 = "embedded"
    if arm.attach and arm.host == socket.gethostname():
        arm.host = urllib.parse.urlparse(arm.base).hostname or arm.host
    if arm.server_bin and not arm.attach:
        arm.build = _pin(arm.build, server_build(arm.server_bin), "build", arm.name)
    for p in arm.phases:
        if p not in PHASES:
            raise SpecError(f"arm {arm.name}: unknown phase {p!r} (known: {', '.join(PHASES)})")
    return arm


def load(path: str | Path) -> list[Arm]:
    data = json.loads(Path(path).read_text())
    known = {f.name for f in fields(Arm)}
    defaults = data.get("defaults", {})
    arms = []
    for raw in data.get("arms", []):
        merged = {**defaults, **raw}
        unknown = set(merged) - known
        if unknown:
            raise SpecError(f"unknown arm keys: {', '.join(sorted(unknown))}")
        arms.append(Arm(**merged))
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise SpecError("arm names must be unique")
    return arms
