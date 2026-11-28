"""Stdlib HTTP client for a llama-server: chat, raw streamed completion, tokenize.

Every chat result carries finish_reason and a truncated flag. A generation that
hit max_tokens is truncated even when the server reports finish_reason "stop".
"""
from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from typing import Any


def _post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def get_json(url: str, timeout: float = 5) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def get_text(url: str, timeout: float = 5) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def chat_body(messages: list[dict[str, Any]], max_tokens: int, sampling: dict[str, Any],
              tools: list[dict[str, Any]] | None = None, think: bool | None = None,
              extra: dict[str, Any] | None = None, model: str = "modeleval") -> dict[str, Any]:
    body: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    body.update(sampling)
    if tools:
        body["tools"] = tools
        body["parallel_tool_calls"] = True
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
    if extra:
        body.update(extra)
    return body


def chat(base: str, body: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
    t0 = time.time()
    empty = {"content": "", "reasoning": "", "tool_calls": [], "truncated": False,
             "completion_tokens": 0, "prompt_tokens": 0, "decode_tps": None}
    try:
        status, raw = _post(f"{base}/v1/chat/completions", body, timeout)
    except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
        return {**empty, "http": 0, "error": f"{type(exc).__name__}: {exc}"[:500],
                "finish_reason": "conn_error", "wall_s": round(time.time() - t0, 2)}
    wall = round(time.time() - t0, 2)
    if status != 200:
        return {**empty, "http": status, "error": raw[:500].decode(errors="replace"),
                "finish_reason": "http_error", "wall_s": wall}
    try:
        d = json.loads(raw)
        ch = d["choices"][0]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        # A 200 with a body that is not a chat completion is a transport error,
        # recorded on the row, never a crash that loses the whole phase.
        return {**empty, "http": 0, "error": f"bad response body: {exc}; {raw[:300]!r}",
                "finish_reason": "bad_body", "wall_s": wall}
    msg = ch.get("message") or {}
    usage = d.get("usage") or {}
    ct = usage.get("completion_tokens") or 0
    tm = d.get("timings") or {}
    tps = tm.get("predicted_per_second")
    return {
        "http": 200,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "truncated": ch.get("finish_reason") == "length" or ct >= body["max_tokens"],
        "completion_tokens": ct,
        "prompt_tokens": usage.get("prompt_tokens") or 0,
        "wall_s": wall,
        "decode_tps": round(tps, 1) if tps else None,
    }


def tokenize(base: str, text: str) -> list[int]:
    status, raw = _post(f"{base}/tokenize", {"content": text}, 120)
    if status != 200:
        raise RuntimeError(f"/tokenize returned http {status}")
    return list(json.loads(raw)["tokens"])


def stream_completion(base: str, prompt: str, n_predict: int = 128,
                      timeout: float = 3600) -> dict[str, Any]:
    """Raw /completion with ignore_eos and no prompt cache: a clean speed sample."""
    body = {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True,
            "cache_prompt": False, "temperature": 0, "stream": True}
    req = urllib.request.Request(f"{base}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b"data: "):
                continue
            d = json.loads(line[6:])
            if ttft is None and d.get("content"):
                ttft = time.time() - t0
            if d.get("timings"):
                timings = d["timings"]
    out: dict[str, Any] = {"ttft_s": round(ttft, 3) if ttft else None, "wall_s": round(time.time() - t0, 2)}
    if not timings.get("predicted_per_second"):
        # No timings means no measurement. A 0 here would enter the mean as a
        # real (and terrible) decode rate.
        return {**out, "error": "stream ended without timings", "decode_tps": None, "prefill_tps": None}
    return {**out, "prompt_n": timings.get("prompt_n"),
            "prefill_tps": round(timings.get("prompt_per_second") or 0, 1),
            "decode_n": timings.get("predicted_n"),
            "decode_tps": round(timings["predicted_per_second"], 1)}
