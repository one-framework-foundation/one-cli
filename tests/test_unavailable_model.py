"""`-m <name>` that is offline or fails never lands somewhere else silently
Every mode of `on_unavailable_model`, and
`fallback_allow_paid`, against real endpoints that are up or down.
"""

from __future__ import annotations

import json

import pytest

from onecli import cli, config, fallback, presence, providers, unavailable
from onecli._vendor import dropins
from test_presence_gate import Rig, _Models


@pytest.fixture
def lanes(monkeypatch, tmp_path):
    """`down` is offline, `alt` is a free lane that is up, `dash` is paid."""
    dropins._PRESENCE_CACHE.clear()
    monkeypatch.setattr(presence, "SELECT_MAX_AGE", 0.0)
    for var in (unavailable.MODE_ENV, unavailable.ALLOW_PAID_ENV,
                fallback.FALLBACK_ENV, config.PROVIDER_DIR_ENV):
        monkeypatch.delenv(var, raising=False)
    down, alt = Rig(), Rig()
    alt.up()
    (tmp_path / "down.env").write_text(
        f"ONE_PROVIDER_MODEL=m\nOPENAI_BASE_URL={down.base}\n")
    (tmp_path / "alt.env").write_text(
        f"ONE_PROVIDER_MODEL=m\nOPENAI_BASE_URL={alt.base}\n")
    (tmp_path / "dash.env").write_text(
        "ONE_PROVIDER_MODEL=qwen\nOPENAI_BASE_URL=https://dashscope.example.com/v1\n"
        "OPENAI_API_KEY=placeholder\n")
    monkeypatch.setattr(config, "PROVIDER_DIR", tmp_path)
    monkeypatch.setattr(config, "llamacpp_backends", lambda *a, **k: [])
    yield {"down": down, "alt": alt}
    alt.down()
    dropins.await_presence_priming(5)
    dropins._PRESENCE_CACHE.clear()


class Args:
    model = "down"
    print_mode = False
    json = False
    on_unavailable_model = None
    fallback_allow_paid = False


def _resolve(args):
    primary = config.resolve(name="down")
    return unavailable.resolve(args, primary, presence.refusal(primary))


def test_error_mode_exits_with_the_reason_and_free_first_suggestions(lanes, capsys):
    assert cli.main(["-m", "down", "--on-unavailable-model", "error", "hi"]) == 2
    err = capsys.readouterr().err
    assert "down is offline" in err
    assert err.index("alt (m)") < err.index("dash (qwen)  [paid]")


def test_ask_without_a_terminal_behaves_as_error(lanes, capsys):
    # pytest's stdin is not a terminal, and ask is the default.
    assert cli.main(["-m", "down", "hi"]) == 2
    assert "online alternatives" in capsys.readouterr().err


def test_ask_on_a_terminal_lets_the_person_pick(lanes, monkeypatch):
    monkeypatch.setattr(unavailable, "_interactive", lambda args: True)
    monkeypatch.setattr("builtins.input", lambda: "1")
    assert _resolve(Args()).name == "alt"


def test_ask_on_a_terminal_can_abort(lanes, monkeypatch):
    monkeypatch.setattr(unavailable, "_interactive", lambda args: True)
    monkeypatch.setattr("builtins.input", lambda: "")
    assert _resolve(Args()) is None


def test_fallback_switches_to_the_first_free_lane_and_says_so(lanes, capsys):
    args = Args()
    args.on_unavailable_model = "fallback"
    assert _resolve(args).name == "alt"
    assert "running on alt" in capsys.readouterr().err


def test_fallback_never_reaches_a_paid_lane_unless_allowed(lanes, monkeypatch):
    lanes["alt"].down()                   # only the paid lane is left
    args = Args()
    args.on_unavailable_model = "fallback"
    assert _resolve(args) is None
    monkeypatch.setenv(unavailable.ALLOW_PAID_ENV, "1")
    assert _resolve(args).name == "dash"


def test_the_env_sets_the_host_default_and_the_flag_wins(monkeypatch):
    monkeypatch.setenv(unavailable.MODE_ENV, "fallback")
    args = Args()
    assert unavailable.mode(args) == "fallback"
    args.on_unavailable_model = "error"
    assert unavailable.mode(args) == "error"
    monkeypatch.setenv(unavailable.MODE_ENV, "typo")
    args.on_unavailable_model = None
    assert unavailable.mode(args) == "ask"


def test_a_named_model_gets_no_implicit_chain(monkeypatch):
    monkeypatch.delenv(unavailable.MODE_ENV, raising=False)
    args = Args()
    assert unavailable.chain_spec(args, None) == []          # discovery off
    assert unavailable.chain_spec(args, ["x"]) == ["x"]      # --fallback-model wins
    args.on_unavailable_model = "fallback"
    assert unavailable.chain_spec(args, None) is None
    args.model = None
    args.on_unavailable_model = None
    assert unavailable.chain_spec(args, None) is None        # unnamed: unchanged


@pytest.mark.parametrize("primary_online,role", [(False, False), (False, True), (True, True)])
def test_named_dropin_uses_declared_backup(lanes, tmp_path, monkeypatch, capsys,
                                          primary_online, role):
    down, alt = lanes["down"], lanes["alt"]
    model = "ONE_PROVIDER_ROLE=small\n" if role else "ONE_PROVIDER_MODEL=m\n"
    (tmp_path / "down.env").write_text(
        f"{model}OPENAI_BASE_URL={down.base}\nONE_PROVIDER_FALLBACK=dash,alt\n")
    requests = []
    headers = []

    build = providers.build

    def with_session_header(backend, *args, **kwargs):
        provider = build(backend, *args, **kwargs)
        if backend.name == "alt":
            provider.session_header = "X-Session"
        return provider

    def complete(handler):
        if handler.path != "/v1/chat/completions":
            handler.send_error(404)
            return
        port = handler.server.server_port
        requests.append(port)
        if port == down.port:
            handler.send_error(502)
            return
        headers.append(handler.headers.get("X-Session"))
        body = json.dumps({"choices": [{"message": {"content": "backup answered"},
                                       "finish_reason": "stop"}]}).encode()
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    monkeypatch.setattr(_Models, "do_POST", complete, raising=False)
    monkeypatch.setattr(providers, "build", with_session_header)
    argv = ["--json", "-m", "down", "--on-unavailable-model", "error",
            "--response-gate", "off", "-s", "1", "hi"]
    if primary_online:
        down.up()
    try:
        assert cli.main(argv) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["backend"] == "down"
        assert result["answered_on"] == "alt"
        assert result["text"] == "backup answered"
        assert result["fallbacks"][0]["to"] == "alt"
        assert result["fallback_chain"]["rungs"] == ["down", "alt"]
        assert headers and set(headers) == {result["session"]}
        assert requests[-1] == alt.port
        assert (down.port in requests) is primary_online
        requests.clear()
        assert cli.main(["--no-fallback", *argv]) != 0
        assert alt.port not in requests
        monkeypatch.setenv("ONE_DETACHED_OWNER", "caller")
        assert cli.main(argv) != 0
        assert alt.port not in requests
        monkeypatch.delenv("ONE_DETACHED_OWNER")
        monkeypatch.setenv(fallback.FALLBACK_ENV, "off")
        assert cli.main(argv) != 0
        assert alt.port not in requests
    finally:
        down.down()


def test_exact_cold_role_wins_over_model_id_alias(lanes, tmp_path):
    (tmp_path / "down.env").write_text(
        f"ONE_PROVIDER_ROLE=small\nOPENAI_BASE_URL={lanes['down'].base}\n"
        "ONE_PROVIDER_FALLBACK=alt\n")
    (tmp_path / "aaa-alias.env").write_text(
        "ONE_PROVIDER_MODEL=down\nOPENAI_BASE_URL=https://example.invalid/v1\n")
    resolved = config.resolve(name="down", include_local=False, keep_unavailable_role=True)
    assert resolved.name == "down"
    assert resolved.model == ""
    assert resolved.fallback == ["alt"]


@pytest.mark.parametrize("options", [
    "",
    "ONE_PROVIDER_DISABLED=maintenance\n",
    "ONE_PROVIDER_MODEL=m\nONE_PROVIDER_DISABLED=maintenance\n",
    "ONE_PROVIDER_ROLE=small\nONE_PROVIDER_DISABLED=maintenance\n",
])
def test_startup_discovery_requires_an_enabled_role_or_model(lanes, tmp_path, options):
    path = tmp_path / "unusable.env"
    path.write_text(f"OPENAI_BASE_URL={lanes['down'].base}\nONE_PROVIDER_FALLBACK=alt\n{options}")
    assert config._backend_from_env(path, keep_unavailable_role=True) is None


def test_offline_declared_backup_preserves_workspace_limit(lanes, tmp_path, capsys):
    with (tmp_path / "down.env").open("a") as env:
        env.write("ONE_PROVIDER_FALLBACK=alt\n")
    (tmp_path / ".one-run-limits.json").write_text(json.dumps({
        "max_steps": 1, "max_output_tokens": 10, "max_request_bytes": 100,
        "max_total_request_bytes": 100, "max_input_tokens": 100,
        "urls": ["https://example.com/"],
    }))
    assert cli.main(["--json", "-w", str(tmp_path), "-m", "down",
                     "--on-unavailable-model", "error", "hi"]) == 2
    out = capsys.readouterr()
    assert json.loads(out.out)["error_code"] == "provider_unavailable"
    assert "fell back" not in out.err


def test_startup_fallback_provider_error_is_structured(lanes, tmp_path, monkeypatch, capsys):
    with (tmp_path / "down.env").open("a") as env:
        env.write("ONE_PROVIDER_FALLBACK=alt\n")
    build = providers.build

    def broken_backup(backend, *args, **kwargs):
        if backend.name == "alt":
            raise providers.ProviderError("invalid backup configuration")
        return build(backend, *args, **kwargs)

    monkeypatch.setattr(providers, "build", broken_backup)
    assert cli.main(["--json", "-m", "down", "--on-unavailable-model", "error", "hi"]) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["error_code"] == "provider_error"
    assert "invalid backup configuration" in result["error"]


def test_an_implicit_chain_drops_paid_rungs_when_not_allowed(lanes):
    primary = config.resolve(name="down")
    chain = fallback.build(primary, None, build_provider=lambda b, t: object(),
                           allow_paid=False)
    assert "dash" not in chain.spares
    assert any("dash" in w and "paid" in w for w in chain.warnings)
    named = fallback.build(primary, ["dash"], build_provider=lambda b, t: object(),
                           allow_paid=False)
    assert named.spares == ["dash"]


@pytest.mark.parametrize("error,why", [
    ("HTTP 401 Invalid API Key", "auth"),
    ("HTTP 404 model not found", "not found"),
    ("connection refused", "offline"),
    ("HTTP 500", "failed"),
])
def test_a_failure_names_its_reason(error, why):
    assert unavailable.reason_of(error) == why
