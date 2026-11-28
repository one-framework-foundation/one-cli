"""What every wire must hand back, so the agent loop never branches on provider."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Callable
from urllib.error import HTTPError, URLError

from onecli import __version__, lanehealth


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict
    # Opaque per-call fields the wire sent alongside id/type/function and that
    # the server expects back verbatim on the next request. Gemini 3 signs its
    # reasoning and rejects a follow-up whose tool call lost the signature
    # ("Function call is missing a thought_signature in functionCall parts"),
    # but nothing here is google-shaped: whatever extra keys arrived are
    # carried and re-emitted, and a wire that sent none leaves the request
    # unchanged.
    extra: dict = field(default_factory=dict)


@dataclass
class Turn:
    """One assistant turn, normalised.

    `text` is what a human should read, `thinking` is the reasoning trace when
    the model emits one separately (v4-flash and the qwen thinking models do),
    and `tool_calls` is what the agent loop acts on. Keeping thinking in its own
    field is deliberate: concatenating every content field is how callers end up
    printing a model's scratchpad at a user.

    `usage` keeps the provider's own fields and adds two canonical ones, set
    by each wire because only the wire knows its provider's shape:
    `prompt_tokens` is every input token the request processed, cache reads
    included, and `cache_read_tokens` is how many of those were cache reads.
    """

    text: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    request_effort: dict = field(default_factory=dict)
    # Fields of the assistant message the server expects back verbatim on the
    # next request, as ToolCall.extra is for one call. DeepSeek in thinking
    # mode answers 400 "The reasoning_content in the thinking mode must be
    # passed back to the API" when a tool turn's reasoning is dropped
    # A wire that needs nothing echoed leaves it empty.
    echo: dict = field(default_factory=dict)
    # Reasoning cut off before its close tag, moved out of `text`: the turn is
    # unfinished, not empty, and is retried on the cut-off bound.
    cut_thinking: bool = False


class ProviderError(RuntimeError):
    """A transport or protocol failure. Never raised for a model simply saying no."""
    partial_text: str = ""


class ProviderResponseError(ProviderError):
    """The provider replied with an invalid or error response."""


def http_error_detail(detail: str) -> str:
    """Keep API diagnostics useful without forwarding gateway HTML to chat.

    Retry classification uses the original body. Only the final displayed
    message is normalized; JSON and plain-text quota/parameter errors retain
    their established semantics.
    """
    if re.match(r"[\s\ufeff]*<(?:!doctype\s+html|html|head|body)(?:\s|>)", detail, re.I):
        return "endpoint or gateway returned an HTML error page"
    return detail


# Substrings that mark a failure worth retrying somewhere else: the endpoint is
# busy, rate-limited, broken or unreachable. A model declining a task is not in
# this list and never can be - a refusal comes back as a normal Turn and never
# reaches ProviderError at all.
TRANSIENT_MARKERS = (
    "http 429", "http 500", "http 502", "http 503", "http 504", "http 529",
    "rate limit", "rate_limit", "overload", "overloaded", "capacity",
    "too many requests", "timed out", "timeout", "cannot reach",
    "temporarily unavailable", "service unavailable", "connection reset",
    "stream truncated",
)


def is_transient(error: object) -> bool:
    """Is this failure the endpoint's fault right now, rather than the request's?

    A spent CREDENTIAL counts. It is not transient in the "come back in ten
    seconds" sense - an OpenRouter key with `limit: 0` will 403 forever - but it
    is the endpoint's fault and not the request's, and the only useful response
    is the same one: take this turn to the next rung. Before this, a
    `HTTP 403 ... Key limit exceeded (total limit)` was classified as a bad
    request, skipped the chain entirely and reached the user as a raw traceback
    with a live spare lane sitting unused underneath it.
    """
    text = str(error).lower()
    if any(marker in text for marker in TRANSIENT_MARKERS):
        return True
    return lanehealth.is_quota_exhausted(text)


# A wire calls this as content arrives: kind is "text", "thinking", or "tool".
# The second argument is a chunk, never the accumulated string. Only "text"
# belongs on the answer channel; thinking and tool fragments provide progress.
OnDelta = Callable[[str, str], None]


# Two limits guard a streaming request, because a stream can stall two ways.
# Silence - no bytes at all, e.g. a half-open connection - is caught by the
# socket read timeout, set to STREAM_IDLE_SECONDS. Any line resets it: thinking
# frames, keepalive comments and pings all prove the connection is alive, and a
# reasoning model can think for minutes without a text frame. A server that
# only ever sends keepalives is caught by STREAM_CONTENT_SECONDS: that long
# without a content frame (thinking counts) and the request is abandoned.
# A backend that accepts the connection and then sends nothing must still be
# abandoned, rather than leaving the run waiting on a socket forever.
STREAM_IDLE_SECONDS = 120.0
STREAM_CONTENT_SECONDS = 600.0
# A third limit guards the one failure the idle and content limits cannot see:
# a stream that keeps emitting genuine content frames steadily but never ends.
# Both limits above reset on every content frame, so a model that produces
# tokens without pause runs for as long as it keeps producing - a single call
# ran past 800s on a local backend while every frame looked healthy, and the
# turn-level wall-clock budget cannot interrupt it because that check only runs between
# steps. STREAM_TOTAL_SECONDS caps the wall-clock duration of one streaming
# call from its first frame; past it the call is abandoned with a clear error
# rather than left to run silently to the turn budget. It is not retried: a
# re-send reads the whole prompt again and would only hit the cap a second
# time. The default is deliberately generous - longer than the content limit
# and the prefill cap - so it clips only a runaway generation, never ordinary
# long reasoning.
STREAM_TOTAL_SECONDS = 1800.0


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        value = float(raw) if raw.strip() else default
    except ValueError:
        return default
    return value if value > 0 else default


def stream_idle_seconds() -> float:
    """No-bytes limit, overridable with ONECLI_STREAM_IDLE_TIMEOUT (seconds)."""
    return _env_seconds("ONECLI_STREAM_IDLE_TIMEOUT", STREAM_IDLE_SECONDS)


def stream_content_seconds() -> float:
    """No-content limit, overridable with ONECLI_STREAM_CONTENT_TIMEOUT."""
    return max(_env_seconds("ONECLI_STREAM_CONTENT_TIMEOUT", STREAM_CONTENT_SECONDS),
               stream_idle_seconds())


def stream_total_seconds() -> float:
    """Total per-call wall-clock cap, overridable with ONECLI_STREAM_TOTAL_TIMEOUT.

    Kept at or above the content limit: a cap below it could abandon a stream
    the content limit considers healthy on its very first stall."""
    return max(_env_seconds("ONECLI_STREAM_TOTAL_TIMEOUT", STREAM_TOTAL_SECONDS),
               stream_content_seconds())


# Before the first frame the server is reading the prompt (prefill), and that
# time grows with the prompt: an 84K-token prompt took about 2.5 min on a local
# SGLang server, so a flat 120s limit abandoned every attempt. The wait for the
# first frame therefore scales with the request size, at a deliberately low
# prefill rate, between the idle limit and FIRST_FRAME_CAP_SECONDS. A hosted
# provider answers long before the budget, so the only cost is a slower verdict
# on a dead server. ONECLI_PREFILL_TPS declares a lane's measured rate.
PREFILL_TOKENS_PER_SECOND = 250.0
FIRST_FRAME_CAP_SECONDS = 1200.0
# Characters per token for the size estimate: JSON-serialised chat is denser
# than prose, and an overestimate only lengthens the wait.
CHARS_PER_TOKEN = 3.0


def prefill_tokens_per_second() -> float:
    return _env_seconds("ONECLI_PREFILL_TPS", PREFILL_TOKENS_PER_SECOND)


def estimate_prompt_tokens(body: object) -> int:
    """Tokens in a serialised request body; a streamed body counts as none."""
    size = len(body) if isinstance(body, (bytes, str)) else 0
    return int(size / CHARS_PER_TOKEN)


def first_frame_seconds(prompt_tokens: int, configured: float | None = None) -> float:
    """How long to wait for the first byte of a reply to a prompt this size."""
    if configured is not None:
        return configured
    floor = stream_idle_seconds()
    scaled = prompt_tokens / prefill_tokens_per_second()
    return max(floor, min(scaled, FIRST_FRAME_CAP_SECONDS))


def set_read_timeout(resp: object, seconds: float) -> None:
    """Shorten a streaming response's socket timeout once the first frame is in.

    urllib exposes the socket only through private attributes; when they are
    missing the response keeps its open-time timeout, which errs long."""
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    if sock is not None:
        sock.settimeout(seconds)


class StreamIdle(ProviderError):
    """The stream stopped carrying content. "timed out" keeps it transient.

    `no_retry` marks a stall that re-sending cannot cure: a first frame that
    did not arrive inside a budget already scaled to a large prompt, where a
    retry would only read the whole prompt again from zero."""

    def __init__(self, message: str, no_retry: bool = False):
        super().__init__(message)
        self.no_retry = no_retry
        self.waited = 0.0


class PrefillTimeout(StreamIdle):
    """The model sent no first response within its prefill budget."""


class StreamTruncated(ProviderError):
    """The stream closed without a terminal marker ([DONE], finish_reason,
    message_stop): what arrived is a fragment, never an answer. "stream
    truncated" keeps it transient, so the fallback chain may carry the turn."""


def failure_metadata(error: ProviderError) -> dict:
    """Describe a terminal provider failure without copying upstream text."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, HTTPError):
            return {"stage": "provider_http", "http_status": cause.code}
        if isinstance(cause, (StreamIdle, StreamTruncated)):
            return {"stage": "provider_prefill" if isinstance(cause, PrefillTimeout)
                    else "provider_stream"}
        if isinstance(cause, (URLError, OSError)):
            return {"stage": "provider_transport"}
        if isinstance(cause, (ProviderResponseError, json.JSONDecodeError)):
            return {"stage": "provider_response"}
        cause = cause.__cause__
    return {"stage": "provider_request"}


def truncated(url: str) -> StreamTruncated:
    return StreamTruncated(f"stream truncated: {url} closed the stream without a "
                           "terminal marker (no [DONE], finish or stop reason)")


# How many times a stalled stream is re-sent before the failure is raised. Each
# retry is a full new request, so the bound is also the cost bound.
MAX_IDLE_RETRIES = 2


def first_frame_stall(waited: float, prompt_tokens: int) -> StreamIdle:
    """The stall raised when no first frame arrived within `waited` seconds."""
    message = (f"stream idle: no response for {waited:.0f}s "
               f"(socket timed out before the first frame, ~{prompt_tokens} "
               "prompt tokens)")
    if waited <= stream_idle_seconds():
        error = PrefillTimeout(message)
        error.waited = waited
        return error
    error = PrefillTimeout(
        f"{message}; not retried: the budget was already scaled to the prompt "
        "size and a re-send reads the whole prompt again; for a slower "
        "server set ONECLI_PREFILL_TPS lower or ONECLI_STREAM_IDLE_TIMEOUT higher", no_retry=True)
    error.waited = waited
    return error


def idle_error(exc: BaseException, waited: float,
               prompt_tokens: int = 0) -> StreamIdle | None:
    """A StreamIdle for a socket timeout raised while opening the stream."""
    if isinstance(exc, StreamIdle):
        return exc
    if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
        return first_frame_stall(waited, prompt_tokens)
    return None


def stream_with_idle_retry(run: Callable[[OnDelta], dict], on_delta: OnDelta,
                           on_retry: Callable[[], None] | None = None) -> dict:
    """Run one streaming request, re-sending it when it stalls or is cut off.

    The retry is only safe while no answer text or tool-call fragment has
    reached the caller: replaying those would show the reader half an answer
    twice. Thinking is progress only, so a stall mid-reasoning is retried. Past
    the bound, or after visible output, the stall is raised - never waited out.
    """
    for attempt in range(MAX_IDLE_RETRIES + 1):
        shown: list[str] = []

        def tracked(kind: str, chunk: str) -> None:
            if kind != "thinking":
                shown.append(kind)
            on_delta(kind, chunk)

        activity = getattr(on_delta, "wire_activity", None)
        if activity is not None:
            setattr(tracked, "wire_activity", activity)

        try:
            return run(tracked)
        except (StreamIdle, StreamTruncated) as exc:
            if shown or attempt == MAX_IDLE_RETRIES or getattr(exc, "no_retry", False):
                exc.args = (f"{exc}; gave up after {attempt + 1} attempt(s)",)
                raise
            if on_retry is not None:
                on_retry()
    raise AssertionError("unreachable")


# A data frame that only proves the connection is alive, not that the model is
# producing anything. Anthropic sends these as `data:` lines between content
# frames: a frame whose only key is the event type carries no content.
def _carries_content(frame: dict) -> bool:
    return bool(set(frame) - {"type", "event"})


def sse_payloads(lines: Iterable[bytes | str], idle_seconds: float | None = None,
                 content_seconds: float | None = None,
                 total_seconds: float | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 on_done: Callable[[], None] | None = None,
                 first_frame: tuple[float, int] | None = None,
                 on_first_line: Callable[[], None] | None = None,
                 on_line: Callable[[], None] | None = None) -> Iterator[dict]:
    """Yield the decoded JSON of every `data:` line, stopping at `[DONE]`.

    Comment lines, blank keepalives and `event:` lines are skipped rather than
    parsed: both wires send them and neither carries content. A `data:` line
    that is not JSON is a protocol failure and must arrive as a ProviderError
    carrying the payload, because a bare JSONDecodeError three frames deep tells
    an operator nothing about which endpoint misbehaved.

    With `idle_seconds`, a socket read timeout becomes StreamIdle. With
    `content_seconds`, a stream that keeps the line alive with keepalives but
    sends no content frame for that long raises StreamIdle too. With
    `total_seconds`, a stream that keeps producing content frames but never
    ends is abandoned once its total wall-clock duration from the first frame
    exceeds that cap - the one runaway the idle and content limits cannot see,
    because both reset on every content frame. It is raised no_retry: a re-send
    reads the whole prompt again and would only hit the same cap. `on_done` is
    called when `[DONE]` arrives, so a wire can tell a finished stream from one
    whose connection simply closed. `first_frame` is (seconds waited, prompt
    tokens) for a timeout before any line, which is a prefill stall rather than
    a stalled stream; `on_first_line` runs when the first line arrives, so the
    wire can drop the socket timeout from the prefill budget to the idle limit.
    """
    last_content = clock()
    stream_started = clock()
    started = False
    stream = iter(lines)
    while True:
        try:
            raw = next(stream)
        except StopIteration:
            return
        except TimeoutError as exc:
            if idle_seconds is None:
                raise
            if not started and first_frame is not None:
                raise first_frame_stall(*first_frame) from exc
            raise StreamIdle(f"stream idle: no data for {idle_seconds:.0f}s "
                             "(socket read timed out)") from exc
        if not started:
            started = True
            if on_first_line is not None:
                on_first_line()
        if on_line is not None:
            on_line()
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = text.strip()
        parsed = None
        if line.startswith("data:"):
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                if on_done is not None:
                    on_done()
                return
            try:
                parsed = json.loads(payload)
            except ValueError as exc:
                raise ProviderError(f"malformed SSE payload ({exc}): {payload[:400]}") from exc
        if total_seconds is not None and clock() - stream_started > total_seconds:
            raise StreamIdle(
                f"stream over budget: still producing after {total_seconds:.0f}s "
                "total; the per-call wall-clock cap was reached "
                "(ONECLI_STREAM_TOTAL_TIMEOUT)", no_retry=True)
        if parsed is not None and not (isinstance(parsed, dict)
                                       and not _carries_content(parsed)):
            last_content = clock()
        elif content_seconds is not None and clock() - last_content > content_seconds:
            raise StreamIdle(f"stream idle: only keepalives for {content_seconds:.0f}s, "
                             "no content frame; the request timed out")
        if isinstance(parsed, dict):
            yield parsed


# Every wire sends this. urllib's default `Python-urllib/3.x` is on Cloudflare's
# blocked-signature list, so an endpoint sitting behind Cloudflare answers a
# perfectly valid request with `403 error code: 1010` and no JSON body - the
# same request from curl succeeds; any other User-Agent is accepted. Naming
# ourselves is also the honest thing to do to a provider we are billing
# against.
USER_AGENT = f"one-cli/{__version__}"


def effort_observation(body: dict, wire: str) -> dict:
    """Read only effort controls from the initial request, never messages/keys.

    Empty controls mean omitted/unobserved, not that the provider used none.
    Compatibility retries can trim parameters. Compare this initial request
    only when the retained retry count is zero; it is not server confirmation.
    """
    controls = {}
    if isinstance(body.get("reasoning_effort"), (str, int, float, bool)):
        controls["reasoning_effort"] = body["reasoning_effort"]
    for key, fields in (("reasoning", ("effort",)),
                        ("output_config", ("effort",)),
                        ("thinking", ("type", "budget_tokens", "effort")),
                        ("options", ("think",))):
        nested = body.get(key)
        if isinstance(nested, dict):
            values = {field: nested[field] for field in fields
                      if isinstance(nested.get(field), (str, int, float, bool))}
            if values:
                controls[key] = values
    return {"model": body.get("model"), "wire": wire, "scope": "initial_request", "controls": controls}


def response_shapes(fn):
    """Translate malformed upstream structures into recoverable wire errors."""
    from functools import wraps

    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (AttributeError, TypeError, KeyError, IndexError, ValueError) as exc:
            raise ProviderResponseError("malformed provider response") from exc
    return checked
