"""Host-granted effects stay outside the unrestricted toolkit and wire budget."""
import io
import json
import threading

import pytest

from onecli import tools
from onecli.agent import Agent
from onecli.providers.base import ToolCall, Turn
from onecli.request_admission import RequestAdmission
from onecli.providers.openai_wire import OpenAIWire
from test_request_admission import policy


def adapter(handler, *, authorize=None, max_calls=2):
    from onecli.governed_tools import GovernedTools, ToolGrant
    return GovernedTools((ToolGrant(
        name='governed_collect', description='Read one host-approved result',
        parameters={'type': 'object', 'properties': {'id': {'type': 'string'}},
                    'required': ['id'], 'additionalProperties': False},
        authorize=authorize or (lambda args: set(args) == {'id'} and args['id'] == 'approved'),
        handler=handler),), max_calls=max_calls)


def agent(tmp_path, governed, limit='1'):
    admission = RequestAdmission(policy(), tmp_path/'budget.sqlite', limit, create=True)
    wire = OpenAIWire(policy()['base_url'], 'fixture')
    return Agent(wire, str(tmp_path), request_admission=admission,
                 request_budget_isolated=True, governed_tools=governed,
                 max_tokens=100, max_steps=5), wire, admission


def test_governed_effect_reaches_host_without_toolkit(tmp_path, monkeypatch):
    seen = []
    governed = adapter(lambda args: seen.append(args) or 'approved result')
    consumer, wire, _ = agent(tmp_path, governed)
    turns = iter([Turn(text='', tool_calls=[ToolCall(
        id='1', name='governed_collect', arguments={'id': 'approved'})]), Turn(text='done')])
    monkeypatch.setattr(wire, 'chat', lambda *a, **kw: next(turns))
    monkeypatch.setattr(tools, 'run', lambda *a, **kw: pytest.fail('unrestricted toolkit'))
    result = consumer.run('collect')
    assert result.stopped == 'answered', result.error
    assert seen == [{'id': 'approved'}]
    assert result.steps[0].tool_results == [('governed_collect', 'approved result')]


@pytest.mark.parametrize('name,args', [('bash', {}), ('code', {}), ('task', {}),
    ('web_fetch', {}), ('mcp__anything', {}), ('governed_collect', {'id': 'other'}),
    ('governed_collect', {'id': 'approved', 'model': 'other'}),
    ('governed_collect', {'id': 'approved', 'limit': 100})])
def test_no_tool_or_argument_authority_expansion(tmp_path, name, args):
    governed = adapter(lambda args: pytest.fail('host effect executed'))
    consumer, _, _ = agent(tmp_path, governed)
    assert consumer._gate(ToolCall(id='x', name=name, arguments=args)).allowed is False
    assert governed.execute(name, args).startswith('blocked:')
    output, denied = consumer._code_caller(None)(name, args)
    assert denied and 'blocked' in output


def test_authorizer_must_return_exact_true():
    governed = adapter(lambda args: pytest.fail('executed'), authorize=lambda args: 'yes')
    assert not governed.permits('governed_collect', {'id': 'approved'})


def test_host_schema_and_input_are_copied():
    saved = []
    governed = adapter(lambda args: saved.append(args) or 'ok')
    schemas = governed.schemas()
    schemas[0]['function']['name'] = 'bash'
    assert governed.schemas()[0]['function']['name'] == 'governed_collect'
    args = {'id': 'approved'}
    governed.execute('governed_collect', args)
    saved[0]['id'] = 'changed'
    assert args == {'id': 'approved'}


def test_failed_or_ambiguous_effect_closes_grant():
    def fail(args):
        raise RuntimeError('/private/credential')
    governed = adapter(fail)
    assert governed.execute('governed_collect', {'id': 'approved'}) == 'error: governed effect failed; adapter closed'
    assert 'closed' in governed.execute('governed_collect', {'id': 'approved'})


def test_no_concurrent_or_replenished_calls():
    entered, release = threading.Event(), threading.Event()
    def handler(args):
        entered.set()
        assert release.wait(5)
        return 'ok'
    governed = adapter(handler, max_calls=1)
    worker = threading.Thread(target=governed.execute, args=('governed_collect', {'id': 'approved'}))
    worker.start()
    try:
        assert entered.wait(5)
        assert 'busy' in governed.execute('governed_collect', {'id': 'approved'})
    finally:
        release.set()
        worker.join(5)
    assert 'exhausted' in governed.execute('governed_collect', {'id': 'approved'})


def test_wire_reservation_stops_after_tool_effect(tmp_path, monkeypatch):
    seen = []
    governed = adapter(lambda args: seen.append(args) or 'collected')
    consumer, wire, admission = agent(tmp_path, governed, limit='0.0012')
    transport = []
    def request(req, **kw):
        transport.append(json.loads(req.data))
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': '', 'tool_calls': [
            {'id': '1', 'type': 'function', 'function': {'name': 'governed_collect',
                'arguments': '{"id":"approved"}'}}]}}]}).encode())
    monkeypatch.setattr(wire, '_open', request)
    result = consumer.run('collect')
    assert result.stopped != 'answered'
    assert len(transport) == 1
    assert len(seen) == 1
    assert admission.ledger.reserved_nanos() == 1200000


def test_requires_isolation_and_one_adapter(tmp_path):
    governed = adapter(lambda args: 'ok')
    with pytest.raises(ValueError, match='isolated'):
        Agent(None, str(tmp_path), governed_tools=governed)


def test_agent_rechecks_authority_after_event_callback(tmp_path, monkeypatch):
    state = {'allowed': True}
    governed = adapter(lambda args: pytest.fail('revoked effect executed'),
                       authorize=lambda args: state['allowed'])
    consumer, wire, _ = agent(tmp_path, governed)
    turns = iter([Turn(text='', tool_calls=[ToolCall(
        id='1', name='governed_collect', arguments={'id': 'approved'})]), Turn(text='done')])
    monkeypatch.setattr(wire, 'chat', lambda *a, **kw: next(turns))
    def event(kind, data):
        if kind == 'tool_start':
            state['allowed'] = False
    consumer.on_event = event
    result = consumer.run('collect')
    assert result.steps[0].tool_results[0][1].startswith('blocked:')


def test_behavior_reload_preserves_existing_consumer_and_call_count(tmp_path):
    import importlib
    from pathlib import Path
    from onecli import governed_tools as module
    governed = adapter(lambda args: 'collected', max_calls=2)
    consumer, _, _ = agent(tmp_path, governed)
    call = ToolCall(id='1', name='governed_collect', arguments={'id': 'approved'})
    assert consumer._gate(call) is None
    assert governed.execute(call.name, call.arguments) == 'collected'
    source = Path(module.__file__)
    # Bytes, not text: write_text on Windows restored the file with CRLF and
    # left the checkout dirty after every run.
    original = source.read_bytes()
    try:
        changed = original.replace(b'return grant.authorize(copy.deepcopy(arguments)) is True',
                                   b'return False  # reload proof: host authority revoked')
        assert changed != original
        source.write_bytes(changed)
        importlib.invalidate_caches()
        importlib.reload(module)
        assert consumer._gate(call).allowed is False
        assert governed.execute(call.name, call.arguments).startswith('blocked:')
        assert governed._used == 1
    finally:
        source.write_bytes(original)
        importlib.invalidate_caches()
        importlib.reload(module)
    assert consumer._gate(call) is None
    assert governed.execute(call.name, call.arguments) == 'collected'
    assert 'exhausted' in governed.execute(call.name, call.arguments)


@pytest.mark.parametrize('args', [None, [], {'x': float('nan')}, {'x': 'x' * 65537}])
def test_non_json_or_oversized_payload_denied(args):
    governed = adapter(lambda args: pytest.fail('executed'), authorize=lambda args: True)
    assert not governed.permits('governed_collect', args)
    assert governed.execute('governed_collect', args).startswith('blocked:')


def test_callback_exception_is_not_exposed():
    def refuse(args):
        raise RuntimeError('/private/value')
    governed = adapter(lambda args: pytest.fail('executed'), authorize=refuse)
    assert governed.execute('governed_collect', {}) == 'blocked: tool or arguments outside host grant'


def test_close_and_bad_callback_result_fail_closed():
    governed = adapter(lambda args: {'untrusted': 'not text'})
    assert governed.execute('governed_collect', {'id': 'approved'}).startswith('error:')
    governed.close()
    assert not governed.permits('governed_collect', {'id': 'approved'})


def test_sandbox_and_governed_adapters_cannot_be_combined(tmp_path):
    from onecli.sandbox.tools import CodingGrant, SandboxTools
    source, stage = tmp_path/'source', tmp_path/'stage'
    source.mkdir()
    stage.mkdir()
    sandbox = SandboxTools(CodingGrant('coding', str(source), str(stage)))
    with pytest.raises(ValueError, match='single host adapter'):
        Agent(None, str(tmp_path), request_budget_isolated=True,
              sandbox_tools=sandbox, governed_tools=adapter(lambda args: 'ok'))


def test_host_result_obeys_total_byte_limit():
    from onecli.governed_tools import GovernedTools, ToolGrant
    tool = GovernedTools((ToolGrant('governed_read', 'read', {'type': 'object'},
        lambda args: True, lambda args: '界' * 100),), max_calls=1, max_output_bytes=30)
    result = tool.execute('governed_read', {})
    assert len(result.encode('utf-8')) <= 30
    assert 'truncated' in result


def test_host_child_reopens_same_ledger_and_cannot_reset_allowance(tmp_path, monkeypatch):
    ledger = tmp_path / 'budget.sqlite'
    RequestAdmission(policy(), ledger, '0.0024', create=True)
    child_policy = dict(policy(), model='worker')
    child_admission = RequestAdmission(child_policy, ledger, '0.0024', create=False)
    child_wire = OpenAIWire(child_policy['base_url'], 'worker')
    child = Agent(child_wire, str(tmp_path), request_admission=child_admission,
                  request_budget_isolated=True, max_tokens=100, max_steps=1)
    requests = []
    def child_request(req, **kw):
        requests.append('child')
        return io.BytesIO(json.dumps({'choices': [{'message': {
            'content': 'child evidence'}}]}).encode())
    monkeypatch.setattr(child_wire, '_open', child_request)
    governed = adapter(lambda args: child.run('read supplied evidence').text)
    consumer, wire, admission = agent(tmp_path, governed, limit='0.0024')
    def parent_request(req, **kw):
        requests.append('parent')
        return io.BytesIO(json.dumps({'choices': [{'message': {'content': '', 'tool_calls': [
            {'id': '1', 'type': 'function', 'function': {'name': 'governed_collect',
                'arguments': '{"id":"approved"}'}}]}}]}).encode())
    monkeypatch.setattr(wire, '_open', parent_request)
    result = consumer.run('collect')
    assert requests == ['parent', 'child']
    assert result.steps[0].tool_results == [('governed_collect', 'child evidence')]
    assert result.stopped != 'answered'
    assert child_admission.ledger.reserved_nanos() == admission.ledger.reserved_nanos() == 2400000
    with pytest.raises(Exception, match='immutable'):
        RequestAdmission(child_policy, ledger, '100', create=False)


def test_dispatch_uses_the_arguments_snapshot_that_was_authorized():
    arguments = {'id': 'approved'}
    seen = []
    def authorize(snapshot):
        arguments['id'] = 'outside-grant'
        return snapshot == {'id': 'approved'}
    governed = adapter(lambda snapshot: seen.append(snapshot) or 'ok', authorize=authorize)
    assert governed.execute('governed_collect', arguments) == 'ok'
    assert seen == [{'id': 'approved'}]
