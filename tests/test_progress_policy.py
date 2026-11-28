import io
import json
import time
import pytest
from onecli.agent import Agent
from onecli.providers.base import Turn, ToolCall
from onecli import progress_policy as progress, cli, subagent, events
from test_response_gate import Provider, assessment, write_call


def test_checkpoint_keeps_tools_and_continues_in_same_request(tmp_path):
    provider = Provider(assessment(), write_call(),
        Turn(text='The proof is written; checking it.',
             tool_calls=[ToolCall('r', 'read', {'path': 'proof.txt'})]),
        Turn(text='Verified'))
    seen = []
    result = Agent(provider, str(tmp_path), response_gate='enforce', stream=True,
        progress_policy={'enabled': True, 'tool_calls': 1, 'min_seconds': 0},
        max_steps=6, on_event=lambda k,d: seen.append((k,d))).run('write and verify')
    assert result.text == 'Verified' and result.tool_calls == 2
    assert len(provider.requests) == 4
    assert provider.requests[2][1]  # normal gated tools remain available
    assert 'on_delta' in provider.requests[2][2]
    assert any(str(m.get('content', '')).startswith(progress.UPDATE) for m in provider.requests[2][0])
    assert all(not str(m.get('content', '')).startswith(progress.UPDATE) for m in result.messages)
    assert [d['text'] for k,d in seen if k == 'assistant_text'] == [
        'The proof is written; checking it.', 'Verified']


def test_completed_task_at_checkpoint_has_exactly_one_final(tmp_path):
    provider = Provider(write_call(), Turn(text='Verified'), Turn(text='Redundant recap'))
    seen = []
    result = Agent(provider, str(tmp_path), max_steps=5,
        progress_policy={'enabled': True, 'tool_calls': 1, 'min_seconds': 0},
        on_event=lambda k,d: seen.append((k,d))).run('write proof')
    assert result.text == 'Verified' and result.stopped == 'answered'
    assert len(provider.requests) == 2
    assert [d['text'] for k,d in seen if k == 'assistant_text'] == ['Verified']
    assert not any(k == 'progress_update' for k,d in seen)


def test_error_can_finish_without_mandatory_progress_round(tmp_path):
    for enabled in (True, False):
        provider = Provider(Turn(tool_calls=[ToolCall('r', 'read', {'path': 'absent'})]),
                            Turn(text='File not found'))
        result = Agent(provider, str(tmp_path),
            progress_policy={'enabled': enabled}).run('read missing')
        assert result.text == 'File not found' and len(provider.requests) == 2
        assert any(str(m.get('content', '')).startswith(progress.UPDATE) for m in provider.requests[1][0]) == enabled


def test_elapsed_silence_counts_only_after_work_and_resets():
    c=progress.Cadence(progress.resolve(),0)
    assert not c.due(100)
    c.completed('ok')
    assert not c.due(29)
    assert c.due(30)
    c.sent(31)
    assert not c.due(60)
    for _ in range(5):
        c.completed("ok")
    assert not c.due(32)
    assert c.due(41)
    c.sent(33)
    c.completed("blocked: no", True)
    assert c.due(33)


def test_silent_checkpoint_continues_real_tools(tmp_path):
    provider = Provider(write_call(),
        Turn(tool_calls=[ToolCall('r', 'read', {'path': 'proof.txt'})]), Turn(text='Verified'))
    seen = []
    result = Agent(provider, str(tmp_path), max_steps=5,
        progress_policy={'enabled': True, 'tool_calls': 1, 'min_seconds': 0},
        on_event=lambda k,d: seen.append((k,d))).run('write and verify')
    assert result.text == 'Verified' and result.tool_calls == 2
    assert len(provider.requests) == 3
    assert [d['text'] for k,d in seen if k == 'assistant_text'] == ['Verified']


def test_considered_checkpoint_does_not_forge_delivery_or_repeat_on_every_tool():
    c = progress.Cadence(progress.resolve(), 0)
    c.completed('ok')
    assert c.due(30)
    c.defer(30)
    c.completed('ok')
    assert c.last_public == 0 and not c.due(31)
    assert c.due(60)


def test_skipped_checkpoint_preserves_last_public_time():
    c=progress.Cadence(progress.resolve(),0)
    c.completed('error: missing')
    assert c.due(30)
    c.defer()
    assert c.last_public==0 and not c.due(31)
    c.completed('ok')
    assert c.due(32)


def test_resume_does_not_carry_old_silence(tmp_path):
    provider=Provider(write_call(),Turn(text='done'),Turn(text='hi'))
    a=Agent(provider,str(tmp_path),max_steps=2,progress_policy={'enabled':True,'tool_calls':1,'min_seconds':0})
    result = a.run("write")
    second = a.run("hi", result.messages)
    assert second.text=='hi' and second.tool_calls==0


def test_config_inheritance_flags_and_resolved_graph(tmp_path):
    path = tmp_path / "orc.json"
    path.write_text(json.dumps({"progress_policy": {"seconds": 45}}))
    args=cli.build_parser().parse_args(['--orc',str(path),'--progress-tool-calls','3'])
    p=cli._progress_policy(args)
    assert p==dict(enabled=True,seconds=45,tool_calls=3,on_error=True,min_seconds=10.0)
    child=subagent._preset_from('quiet',{'progress_policy':{'enabled':False}})
    spawner=subagent.Spawner(parent=None)
    Agent(Provider(),str(tmp_path),spawner=spawner,progress_policy=p)
    assert spawner.build(subagent.GENERAL).progress_policy==p
    assert spawner.build(child).progress_policy=={**p,'enabled':False}
    graph=cli._resolved_orc(args,{'quiet':child}).as_dict()
    assert graph['orchestrator']['progress_policy']==p
    assert graph['workers'][0]['progress_policy']=={**p,'enabled':False}


@pytest.mark.parametrize('value',[{'seconds':float('nan')},{'seconds':-1},{'tool_calls':True},{'tool_calls':1.2},{'enabled':'true'},{'other':2}])
def test_invalid_policy_rejected(value):
    with pytest.raises(ValueError):
        progress.resolve(value)


def test_completed_progress_event_is_public_only_when_requested():
    out = io.StringIO()
    events.emitter(out, include_text=True)(
        "progress_update", {"text": "Found the config."}
    )
    assert json.loads(out.getvalue())['e']=='progress_update'
    out = io.StringIO()
    events.emitter(out)("progress_update", {"text": "Found the config."})
    assert not out.getvalue()


def test_bridge_policy_is_consumed_and_explicit_flags_win(monkeypatch):
    monkeypatch.setenv('ONE_PROGRESS_POLICY', json.dumps({'seconds': 120, 'tool_calls': 2}))
    args = cli.build_parser().parse_args(['--progress-seconds', '45'])
    assert cli._progress_policy(args)['seconds'] == 45
    assert cli._progress_policy(args)['tool_calls'] == 2
    monkeypatch.setenv('ONE_PROGRESS_POLICY', '{"enabled": "false"}')
    with pytest.raises(ValueError):
        cli._progress_policy(args)


def test_tool_bearing_public_text_reaches_progress_event(tmp_path):
    provider = Provider(
        Turn(text='Found the relevant file; checking it now.',
             tool_calls=[ToolCall('r', 'read', {'path': 'missing'})]),
        Turn(text='The file is absent.'))
    seen = []
    result = Agent(provider, str(tmp_path),
                   on_event=lambda kind, data: seen.append((kind, data))).run('check')
    assert result.text == 'The file is absent.'
    assert [data['text'] for kind, data in seen if kind == 'progress_update'] == [
        'Found the relevant file; checking it now.']


def test_soft_turn_limit_reserves_an_answer_and_marks_incomplete(tmp_path):
    class SlowProvider(Provider):
        def chat(self, messages, tools, **kwargs):
            if not self.requests:
                time.sleep(.02)
            return super().chat(messages, tools, **kwargs)

    provider = SlowProvider(write_call(), Turn(text='Proof written; further verification is pending.'))
    result = Agent(provider, str(tmp_path), soft_turn_seconds=.01,
                   max_steps=8).run('write and verify')
    assert (tmp_path / 'proof.txt').read_text() == 'verified'
    assert result.stopped == 'budget_time'
    assert 'incomplete' in result.error
    assert 'further verification is pending' in result.text
    assert any('soft wall-clock limit' in str(m.get('content', ''))
               for m in provider.requests[1][0])


def test_failed_done_check_does_not_retry_after_soft_turn_limit(tmp_path, monkeypatch):
    from onecli import agent

    class Clock:
        now = 0

        @classmethod
        def monotonic(cls):
            return cls.now

    class SlowProvider(Provider):
        def chat(self, messages, tools, **kwargs):
            Clock.now = 2
            return super().chat(messages, tools, **kwargs)

    monkeypatch.setattr(agent, 'time', Clock)
    provider = SlowProvider(write_call(), *[Turn(text='Proof written.')] * 4)
    seen = []
    result = Agent(provider, str(tmp_path), soft_turn_seconds=1, max_steps=8,
                   done_check='exit 7',
                   on_event=lambda kind, data: seen.append((kind, data))).run('write and verify')
    assert len(provider.requests) == 2
    assert [data['exit_code'] for kind, data in seen if kind == 'acceptance_check'] == [7]
    assert result.stopped == 'budget_time'
    assert 'done-check failed' in result.error


def test_checkpoint_tools_still_pass_permission_gate(tmp_path):
    from onecli.guard import build
    provider = Provider(
        Turn(tool_calls=[ToolCall('r', 'read', {'path': 'absent'})]), write_call(),
        Turn(text='Write denied'))
    result = Agent(provider, str(tmp_path), guard=build(read_only=True), max_steps=5,
        progress_policy={'enabled': True, 'tool_calls': 1, 'min_seconds': 0}).run('inspect and write')
    assert not (tmp_path / 'proof.txt').exists()
    assert result.text == 'Write denied'


def test_reminder_separates_failed_calls_from_successful_results():
    c = progress.Cadence(progress.resolve(), 0)
    c.completed('error: write failed')
    c.completed('ok')
    reminder = c.reminder(30)
    assert 'failed_calls_since_check=1' in reminder
    c.defer(30)
    assert 'failed_calls_since_check=0' in c.reminder(31)


def test_failed_tool_receipt_reaches_provider_before_recovery(tmp_path):
    provider = Provider(
        Turn(tool_calls=[ToolCall('r', 'read', {'path': 'absent'})]),
        write_call(), Turn(text='Recovery written'))
    result = Agent(provider, str(tmp_path), max_steps=5,
        progress_policy={'enabled': True, 'tool_calls': 1, 'min_seconds': 0}).run('recover')
    reminders = [str(m.get('content', '')) for m in provider.requests[1][0]
                 if str(m.get('content', '')).startswith(progress.UPDATE)]
    assert len(reminders) == 1
    assert 'failed_calls_since_check=1' in reminders[0]
    assert 'trigger=tool_failure' in reminders[0]
    assert (tmp_path / 'proof.txt').read_text() == 'verified'
    assert result.text == 'Recovery written'


def test_existing_cadence_uses_reloaded_decision_without_reset(tmp_path, monkeypatch):
    import importlib
    import onecli
    from pathlib import Path

    source = tmp_path / 'progress_policy.py'
    original = Path(progress.__file__).read_text()
    source.write_text(original.replace("return 'tool_failure'", "return 'reloaded_failure'"))
    cadence = progress.Cadence(progress.resolve({'enabled': True}), 0)
    cadence.completed('Error: missing file')
    monkeypatch.setattr(onecli, '__path__', [str(tmp_path), *onecli.__path__])
    try:
        importlib.invalidate_caches()
        importlib.reload(progress)
        assert cadence.reason(1) == 'reloaded_failure'
        assert cadence.calls == 1
        assert cadence.failed_calls == 1
    finally:
        monkeypatch.undo()
        importlib.reload(progress)


def test_refresh_rejects_invalid_source_without_replacing_policy(tmp_path, monkeypatch):
    source = tmp_path / 'policy.py'
    source.write_text('PROMPT = (')
    previous = progress.PROMPT
    monkeypatch.setattr(progress, '__file__', str(source))
    import pytest
    with pytest.raises(SyntaxError):
        progress.refresh()
    assert progress.PROMPT == previous
    source.write_text('PROMPT = "recovered"\n')
    try:
        progress.refresh()
        assert progress.PROMPT == 'recovered'
    finally:
        progress.PROMPT = previous


def test_refresh_runtime_failure_preserves_policy(tmp_path, monkeypatch):
    import pytest
    source = tmp_path / 'policy.py'
    source.write_text('PROMPT = "broken"\nraise RuntimeError("reload failed")\n')
    previous = progress.PROMPT
    monkeypatch.setattr(progress, '__file__', str(source))
    try:
        with pytest.raises(RuntimeError, match='reload failed'):
            progress.refresh()
        assert progress.PROMPT == previous
        source.write_text('PROMPT = "recovered after runtime failure"\n')
        progress.refresh()
        assert progress.PROMPT == 'recovered after runtime failure'
    finally:
        progress.PROMPT = previous
