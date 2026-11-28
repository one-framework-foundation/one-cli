"""A self-hosted model server that drops mid-turn is waited out, not failed.

A local server that crashes is usually back within minutes; failing the turn
on the first "connection refused" throws that away, and a parent that shows
the last stderr line must see the reason, not "choose one with -m".
"""

from __future__ import annotations

import sys
import threading

import pytest

from onecli import cli, config, presence, restart_wait, unavailable
from onecli._vendor import dropins
from onecli.agent import Agent
from onecli.providers import ProviderError, Turn
from test_presence_gate import Rig


# Windows answers a connect to a closed loopback port only after its SYN
# retries, so each presence probe of a down rig costs about three seconds
# there (measured on win11-ci) against milliseconds on Linux. The wait budget
# and the "did not wait" ceiling scale with that cost; the contracts do not.
SLOW_REFUSAL = sys.platform == "win32"
WAIT_S = "30" if SLOW_REFUSAL else "5"
NO_WAIT_CEILING = 15.0 if SLOW_REFUSAL else 2.0


@pytest.fixture
def rig(monkeypatch, tmp_path):
    dropins._PRESENCE_CACHE.clear()
    monkeypatch.setattr(presence, "SELECT_MAX_AGE", 0.0)
    monkeypatch.setattr(restart_wait, "POLL_S", 0.05)
    monkeypatch.setenv(restart_wait.WAIT_ENV, WAIT_S)
    for var in (unavailable.MODE_ENV, config.PROVIDER_DIR_ENV):
        monkeypatch.delenv(var, raising=False)
    r = Rig()
    (tmp_path / "rig.env").write_text(f"ONE_PROVIDER_MODEL=m\nOPENAI_BASE_URL={r.base}\n")
    monkeypatch.setattr(config, "PROVIDER_DIR", tmp_path)
    monkeypatch.setattr(config, "llamacpp_backends", lambda *a, **k: [])
    yield r
    r.down()
    dropins.await_presence_priming(5)
    dropins._PRESENCE_CACHE.clear()


class Dropping:
    """Refuses the first call the way a crashed server does, then answers."""

    def __init__(self, base, rig):
        self.base_url, self.model, self.api_key, self.wire = base, "m", "", "openai"
        self.rig, self.calls = rig, 0

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=4096, **_):
        self.calls += 1
        if self.calls == 1:
            # The service manager brings it back while we wait, not before.
            threading.Timer(0.3, self.rig.up).start()
            raise ProviderError(f"cannot reach {self.base_url}/chat/completions: "
                                "[Errno 111] Connection refused")
        return Turn(text="back")


def test_a_drop_mid_turn_waits_for_the_server_and_repeats_the_request(rig, tmp_path):
    provider = Dropping(rig.base, rig)
    result = Agent(provider, str(tmp_path)).run("hi")
    assert result.stopped == "answered", result.error
    assert result.text == "back" and provider.calls == 2


def test_a_server_that_stays_down_fails_with_the_wait_named(rig, tmp_path, monkeypatch):
    monkeypatch.setenv(restart_wait.WAIT_ENV, "0.2")
    provider = Dropping(rig.base, rig)
    provider.rig = type("NoUp", (), {"up": lambda self: None})()
    result = Agent(provider, str(tmp_path)).run("hi")
    assert result.stopped == "error"
    assert "did not come back within" in result.error


def test_a_paid_lane_never_waits(monkeypatch):
    monkeypatch.setenv(restart_wait.WAIT_ENV, "5")
    paid = restart_wait.lane_of(type("P", (), {"base_url": "https://dashscope.example.com/v1",
                                               "model": "q", "api_key": "x"})())
    assert not restart_wait.waits_for(paid)


def test_a_bridge_never_sees_choose_with_m_as_the_last_line(rig, capsys, monkeypatch):
    monkeypatch.setenv(restart_wait.WAIT_ENV, "0")
    assert cli.main(["-m", "rig", "-p", "hi"]) == 2
    last = [line for line in capsys.readouterr().err.splitlines() if line.strip()][-1]
    assert "choose one with -m" not in last
    assert "rig is offline" in last


def test_startup_waits_for_a_restarting_server(rig, monkeypatch):
    seen = []

    def come_back(line):
        seen.append(line)
        rig.up()

    monkeypatch.setattr(restart_wait, "stderr_notice", come_back)
    assert restart_wait.await_return(config.resolve(name="rig"),
                                     notice=restart_wait.stderr_notice) is not None
    assert "may be restarting" in seen[0]


def _timed_main(argv):
    import time
    start = time.monotonic()
    code = cli.main(argv)
    return code, time.monotonic() - start


def test_a_server_that_answers_without_the_model_is_refused_at_once(rig, tmp_path, monkeypatch,
                                                                    capsys):
    rig.up()
    (tmp_path / "rig.env").write_text(f"ONE_PROVIDER_MODEL=not-listed\nOPENAI_BASE_URL={rig.base}\n")
    monkeypatch.setattr(restart_wait, "POLL_S", 0.05)
    code, took = _timed_main(["-m", "rig", "-p", "hi"])
    assert code == 2 and took < 2.0
    assert "may be restarting" not in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["error", "fallback"])
def test_an_explicit_unavailable_mode_never_waits(rig, monkeypatch, capsys, mode):
    monkeypatch.setenv(unavailable.MODE_ENV, mode)
    monkeypatch.setattr(restart_wait, "POLL_S", 0.05)
    _, took = _timed_main(["-m", "rig", "-p", "hi"])
    assert took < NO_WAIT_CEILING
    assert "may be restarting" not in capsys.readouterr().err


def test_the_wait_polls_until_the_server_returns(rig, monkeypatch):
    monkeypatch.setattr(restart_wait, "POLL_S", 0.05)
    polls = []

    def on_poll(waited):
        polls.append(waited)
        if len(polls) == 3:
            rig.up()

    assert restart_wait.await_return(config.resolve(name="rig"), on_poll=on_poll) is not None
    assert len(polls) >= 3


def test_a_json_run_waiting_at_startup_keeps_the_parent_idle_clock_fed(rig, capsys, monkeypatch):
    import json
    monkeypatch.setenv(restart_wait.WAIT_ENV, "0.3")
    cli.main(["-m", "rig", "--json", "-p", "hi"])
    beats = [json.loads(line) for line in capsys.readouterr().err.splitlines()
             if line.startswith("{")]
    assert any(b.get("e") == "progress" and b.get("kind") == "backend_wait" for b in beats)


def test_the_default_wait_covers_a_measured_server_restart(monkeypatch):
    monkeypatch.delenv(restart_wait.WAIT_ENV, raising=False)
    assert restart_wait.budget() >= 540


class SlowProbe:
    """presence.status on a fake clock: each probe costs `cost` seconds."""

    def __init__(self, states, cost=3.0):
        self.states, self.cost, self.now = list(states), cost, 0.0

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def status(self, backend, fresh=False):
        self.now += self.cost
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]


def test_a_server_back_before_the_slow_probe_ends_is_not_reported_gone(monkeypatch):
    probe = SlowProbe([presence.ONLINE])
    monkeypatch.setenv(restart_wait.WAIT_ENV, "5")
    monkeypatch.setattr(presence, "status", probe.status)
    lane = restart_wait.lane_of(type("L", (), {"base_url": "http://127.0.0.1:1/v1"})())
    assert restart_wait.waits_for(lane)
    assert restart_wait.await_return(lane, seconds=5, poll=0.05,
                                     clock=probe.clock, sleep=probe.sleep) is not None


def test_a_probe_longer_than_the_budget_still_feeds_the_idle_clock(monkeypatch):
    probe = SlowProbe([presence.OFFLINE])
    monkeypatch.setenv(restart_wait.WAIT_ENV, "5")
    monkeypatch.setattr(presence, "status", probe.status)
    lane = restart_wait.lane_of(type("L", (), {"base_url": "http://127.0.0.1:1/v1"})())
    beats = []
    assert restart_wait.await_return(lane, seconds=0.3, poll=0.05, clock=probe.clock,
                                     sleep=probe.sleep, on_poll=beats.append) is None
    assert beats
