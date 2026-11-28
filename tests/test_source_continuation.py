import json
import os
from pathlib import Path

import pytest

from onecli.agent import Agent
from onecli import context as ctx, loopguard as loops, session
from onecli.providers.base import ToolCall, Turn


class Reader:
    def __init__(self):
        self.seen = []

    def chat(self, messages, tools=None, **kwargs):
        self.seen.append(json.loads(json.dumps(messages)))
        if len(self.seen) == 1:
            return Turn(tool_calls=[ToolCall('read-source', 'read', {'path': 'source.txt'})])
        return Turn(text='The source establishes the finding.')


@pytest.mark.parametrize('change', ['unchanged', 'content', 'missing', 'denied'])
@pytest.mark.parametrize('compact', [False, True])
def test_resumed_findings_are_bound_to_source_content(tmp_path, monkeypatch, change, compact):
    source = tmp_path / 'source.txt'
    source.write_text('first')
    result = Agent(Reader(), str(tmp_path)).run('Investigate the source.')
    history = result.messages
    if compact:
        history, report = ctx.compact(history, lambda h: 'Finding: first.', keep_last=0)
        assert report.ok
    monkeypatch.setattr(session, 'SESSION_DIR', tmp_path / 'sessions')
    session.append('resume', {'kind': 'messages', 'messages': history})
    history = session.load_messages('resume')
    stamp = source.stat()
    if change == 'content':
        source.write_text('other')  # Same size AND restored mtime must still invalidate.
        os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    elif change == 'missing':
        source.unlink()
    seen, events = [], []

    class Resumed:
        def chat(self, messages, tools=None, **kwargs):
            seen.extend(messages)
            return Turn(text='Continued.')

    def observe(kind, data):
        events.append((kind, data))
        if change == 'denied' and kind == 'tool_start':
            return {'deny': 'read permission revoked'}

    Agent(Resumed(), str(tmp_path), on_event=observe).run('Continue.', messages=history)
    receipt = next(data for kind, data in events if kind == 'source_validation')
    assert receipt['sources'][0]['path'] == 'source.txt'
    assert receipt['sources'][0]['status'] == {
        'unchanged': 'unchanged', 'content': 'changed', 'missing': 'unavailable', 'denied': 'unavailable'
    }[change]
    assert 'source.txt' in str(seen)
    if change != 'unchanged':
        assert 'not current evidence' in str(seen)


def test_failed_mutations_do_not_reset_the_action_window():
    guard = loops.LoopGuard(discovery_limit=2)
    loops.committed(guard, 'COMMIT: make the change.')
    due = []
    for _ in range(loops.POST_COMMIT_LIMIT):
        due.append(loops.discovery_round(guard, [('edit', {'path': 'x'}, 'error: old_string not found')]))
    assert due[-1]
    assert guard.commitment


@pytest.mark.parametrize('operation', ['changed', 'failed', 'identical'])
def test_change_readback_and_acceptance_have_separate_receipts(tmp_path, operation):
    (tmp_path / 'source.txt').write_text('first')
    events = []

    class Builder:
        calls = 0

        def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls in (1, 3):
                return Turn(tool_calls=[ToolCall(str(self.calls), 'read', {'path': 'source.txt'})])
            if self.calls == 2:
                args = {'path': 'source.txt', 'old_string': 'absent' if operation == 'failed' else 'first',
                        'new_string': 'first' if operation == 'identical' else 'other'}
                return Turn(tool_calls=[ToolCall('edit-source', 'edit', args)])
            return Turn(text='Done.')

    Agent(Builder(), str(tmp_path), done_check='true',
          on_event=lambda k, d: events.append((k, d))).run('Make the change and check it.')
    changes = [d for k, d in events if k == 'artifact_change']
    verified = [d for k, d in events if k == 'artifact_verified']
    assert bool(changes) == (operation != 'failed')
    assert bool(verified) == (operation == 'changed')
    assert any(k == 'acceptance_check' and d['passed'] for k, d in events)
    raw = next((tmp_path / 'analysis').glob('*.jsonl')).read_text()
    metrics = [json.loads(line)['metrics'] for line in raw.splitlines()
               if json.loads(line)['kind'] == 'analysis'][0]
    assert metrics['verified_changes'] == int(operation == 'changed')
    assert (metrics['first_verified_change_seconds'] is not None) == (operation == 'changed')
    assert metrics['acceptance_checks_passed'] == 1
    assert metrics['task_success'] == 'not_verified'
    assert str(tmp_path / 'source.txt') not in raw
    if verified:
        assert verified[0]['call_id'] == 'edit-source'
        assert verified[0]['verification'] == 'content_changed_and_read_back'


def test_local_receipts_never_reach_the_provider_wire():
    from onecli.providers.openai_wire import OpenAIWire
    history = [{'role': role, 'content': 'text', '_source_versions': {'x': 'hash'},
                '_artifact_changes': {'x': {'status': 'applied'}}}
               for role in ('system', 'user', 'assistant', 'tool')]
    converted = OpenAIWire('http://unused', 'test').convert_messages(history)
    assert all(not any(key.startswith('_') for key in m) for m in converted)
    assert all('_source_versions' in m for m in history)


def test_source_policy_reloads_for_existing_consumer_and_preserves_state(tmp_path):
    import shutil
    import subprocess
    import sys
    import textwrap
    from onecli import context_contract
    shutil.copytree(Path(context_contract.__file__).parent, tmp_path / 'onecli',
                    ignore=shutil.ignore_patterns('__pycache__'))
    script = textwrap.dedent("""
        from pathlib import Path
        from onecli import context_contract as evidence
        from onecli.agent import Agent
        from onecli.providers.base import Turn, ToolCall
        class Wire:
            calls = 0
            def chat(self, messages, tools=None, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return Turn(tool_calls=[ToolCall('read', 'read', {'path': 'source.txt'})])
                return Turn(text='Finding retained.')
        Path('source.txt').write_text('evidence')
        events = []
        agent = Agent(Wire(), '.', on_event=lambda k,d: events.append((k,d)))
        agent.loop.counts['retained'] = 7
        result = agent.run('Inspect.')
        result = agent.run('Continue.', messages=result.messages)
        assert [d for k,d in events if k == 'source_validation'][-1]['sources'][0]['status'] == 'unchanged'
        source = Path(evidence.__file__)
        source.write_text(source.read_text().replace("version == current", "False"))
        agent.run('Continue.', messages=result.messages)
        assert [d for k,d in events if k == 'source_validation'][-1]['sources'][0]['status'] == 'changed'
        assert agent.loop.counts['retained'] == 7
    """)
    subprocess.run([sys.executable, '-c', script], cwd=tmp_path,
                   env={**os.environ, 'PYTHONPATH': str(tmp_path)}, check=True, timeout=20)


@pytest.mark.parametrize('compact', [False, True])
def test_pending_change_receipt_survives_session_resume(tmp_path, monkeypatch, compact):
    (tmp_path / 'source.txt').write_text('first')
    class Writer:
        calls = 0
        def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return Turn(tool_calls=[ToolCall('initial', 'read', {'path': 'source.txt'})])
            if self.calls == 2:
                return Turn(tool_calls=[ToolCall('change', 'edit', {
                    'path': 'source.txt', 'old_string': 'first', 'new_string': 'other'})])
            return Turn(text='Changed, readback pending.')
    history = Agent(Writer(), str(tmp_path)).run('Change the source.').messages
    if compact:
        history, report = ctx.compact(history, lambda h: 'Readback pending.', keep_last=0)
        assert report.ok
    monkeypatch.setattr(session, 'SESSION_DIR', tmp_path / 'sessions')
    session.append('resume', {'kind': 'messages', 'messages': history})
    events = []
    Agent(Reader(), str(tmp_path), on_event=lambda k,d: events.append((k,d))).run(
        'Read back the change.', messages=session.load_messages('resume'))
    verified = [d for k,d in events if k == 'artifact_verified']
    assert len(verified) == 1 and verified[0]['call_id'] == 'change'


def test_source_validation_never_follows_the_persons_message(tmp_path):
    """The newest request stays last; the note sits before it."""
    source = tmp_path / 'source.txt'
    source.write_text('first')
    history = Agent(Reader(), str(tmp_path)).run('Investigate the source.').messages
    seen = []

    class Resumed:
        def chat(self, messages, tools=None, **kwargs):
            seen.append(json.loads(json.dumps(messages)))
            return Turn(text='Hi.')

    Agent(Resumed(), str(tmp_path)).run('yo dude', messages=history)
    users = [m['content'] for m in seen[0] if m.get('role') == 'user']
    assert 'yo dude' in users[-1]
    assert any('Retained source validation' in u for u in users[:-1])
