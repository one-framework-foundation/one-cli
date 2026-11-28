"""Waiting out a self-hosted model server that is restarting.

A local server (SGLang, vLLM, llama.cpp) that crashes is usually brought back
by its service manager within minutes. Failing the turn the moment the socket
refuses throws away work that a short wait would have kept. So: when a lane
that the presence probe can check stops answering, poll that probe for a
bounded time and report whether it came back.

Only presence-checkable lanes wait. A paid lane is never dialled by the probe,
so it has no way to say it is back; it fails over or fails at once as before.

The budget is `ONE_CLI_RESTART_WAIT_S` (seconds, default 600, 0 turns it off).
"""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

from onecli import presence

WAIT_ENV = "ONE_CLI_RESTART_WAIT_S"
# A crashed SGLang server with a large model was measured at about 8 minutes
# from kill to ready, so the default covers that with a little headroom.
DEFAULT_WAIT_S = 600.0
POLL_S = 5.0

# Words a transport failure uses when the server process is gone, as opposed
# to a server that answered with an error.
DROP_MARKERS = ("refused", "connection reset", "cannot reach", "stream truncated",
                "remote end closed", "broken pipe", "connection aborted")


def budget() -> float:
    try:
        return max(0.0, float(os.environ.get(WAIT_ENV, DEFAULT_WAIT_S)))
    except ValueError:
        return DEFAULT_WAIT_S


def is_drop(error: object) -> bool:
    low = str(error).lower()
    return any(marker in low for marker in DROP_MARKERS)


def lane_of(provider) -> SimpleNamespace | None:
    """The presence view of a provider, or None when it has no endpoint."""
    base = getattr(provider, "base_url", "")
    if not base:
        return None
    return SimpleNamespace(base_url=base, wire=getattr(provider, "wire", "openai"),
                           model=getattr(provider, "model", ""),
                           api_key=getattr(provider, "api_key", ""))


def waits_for(backend) -> bool:
    """Would await_return wait for this lane at all?

    Only a server that is not answering can come back, and one that is
    answering again already has (a probe to a refused port can take seconds,
    on Windows about three, and the service manager may finish meanwhile).
    One that answers but
    does not list the model (MODEL_MISSING) is a config problem, and a paid
    lane (UNCHECKED) cannot be probed: neither waits.
    """
    return (budget() > 0 and backend is not None
            and presence.status(backend, fresh=True) in (presence.OFFLINE, presence.ONLINE))


def await_return(backend, *, seconds: float | None = None, poll: float | None = None,
                 clock=time.monotonic, sleep=time.sleep, notice=None,
                 on_poll=None) -> float | None:
    """Poll until `backend` is ONLINE. Returns the seconds waited, or None.

    None means the lane cannot be checked, waiting is off, or the budget ran
    out. `notice` is called once with a one-line status before the first poll;
    `on_poll` with the seconds waited so far after each miss, so a parent's
    idle clock sees the run is alive.
    """
    seconds = budget() if seconds is None else seconds
    poll = POLL_S if poll is None else poll
    if seconds <= 0 or backend is None:
        return None
    start = clock()
    state = presence.status(backend, fresh=True)
    if state == presence.ONLINE:
        return clock() - start
    if state != presence.OFFLINE:
        return None
    if notice is not None:
        notice(f"{backend.base_url} is not answering; the model server may be "
               f"restarting. Waiting up to {int(seconds)}s for it to come back.")
    while True:
        # Beat after every miss, before the budget test: one probe of a refused
        # port can outlast a short budget, and the parent's idle clock must
        # still see that this run is alive.
        if on_poll is not None:
            on_poll(round(clock() - start, 1))
        if clock() - start + poll > seconds:
            return None
        sleep(poll)
        if presence.status(backend, fresh=True) == presence.ONLINE:
            return clock() - start


def stderr_notice(line: str) -> None:
    print(line, file=sys.stderr, flush=True)
