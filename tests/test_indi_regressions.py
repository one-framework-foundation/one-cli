"""Corrections survive real compaction; read-only loops get a checkpoint."""
import json
import socket

import pytest

from onecli import context as ctx, loopguard as loops
from onecli.agent import Agent
from onecli.providers.base import ToolCall, Turn
from onecli.turn_feedback import TurnFeedback


@pytest.mark.parametrize('fallback', [False, True])
def test_feedback_survives_compaction_in_provider_request(tmp_path, fallback):
    parent, child = socket.socketpair()
    feedback = TurnFeedback(child.detach())
    corrections = ['Keep the Leader link unchanged.', 'Only change ross.html.']
    seen = []
    compacted = []

    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            if messages[0].get('content') == ctx.SUMMARY_INSTRUCTION:
                return Turn(text='' if fallback else 'Old plan: remove the Leader link.')
            seen.append([dict(m) for m in messages])
            if len(seen) == 1:
                for i, text in enumerate(corrections):
                    parent.sendall(json.dumps({'id': str(i), 'text': text}).encode() + b'\n')
            if any(str(m.get('content', '')).startswith((ctx.SUMMARY_PREFIX, ctx.FALLBACK_PREFIX)) for m in messages):
                contents = [m.get('content') for m in messages]
                for text in ['Build the page.', *corrections]:
                    assert contents.count(text) == 1
                assert contents.index(corrections[0]) < contents.index(corrections[1])
                return Turn(text='Ready to make the scoped change.')
            return Turn(tool_calls=[ToolCall(str(len(seen)), 'read', {'path': 'source.txt'})])

    (tmp_path / 'source.txt').write_text('unchanged')
    agent = Agent(Wire(), str(tmp_path), max_steps=16,
                  loop_guard=loops.LoopGuard(discovery_limit=0), turn_feedback=feedback)
    def due(history):
        if len(history) >= 23 and not compacted:
            compacted.append(True)
            return True
        return False
    agent.tracker.should_compact = due
    agent.tracker.keep_last = 2
    try:
        result = agent.run('Build the page.')
        assert result.stopped == 'answered'
        assert compacted and result.compactions
    finally:
        feedback.close()
        parent.close()


def test_reading_loop_reaches_existing_checkpoint(tmp_path):
    (tmp_path / 'source.txt').write_text('unchanged')
    requests = []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            requests.append((messages, tools))
            if '[loop-guard checkpoint]' in str(messages[-1].get('content', '')):
                return Turn(text='The evidence is insufficient; here is the concrete blocker.')
            return Turn(tool_calls=[ToolCall(str(len(requests)), 'read', {'path': 'source.txt'})])
    result = Agent(Wire(), str(tmp_path), max_steps=16).run('Investigate the source.')
    assert result.tool_calls == loops.DISCOVERY_LIMIT + 1
    assert '[loop-guard checkpoint]' in requests[-1][0][-1]['content']
    assert not (tmp_path / 'output.txt').exists()


def test_changed_read_can_restart_discovery_window():
    guard = loops.LoopGuard(discovery_limit=3)
    def call(text):
        return [('read', {'path': 'source.txt'}, text)]
    assert not loops.discovery_round(guard, call('old'))
    assert not loops.discovery_round(guard, call('old'))
    assert not loops.discovery_round(guard, call('new'))
    assert guard.discovery_rounds == 0
    assert not loops.discovery_round(guard, call('new'))
    assert not loops.discovery_round(guard, call('new'))
    assert loops.discovery_round(guard, call('new'))


def test_checkpoint_rejects_further_uncommitted_reads(tmp_path):
    (tmp_path / 'source.txt').write_text('unchanged')
    executed = []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            return Turn(tool_calls=[ToolCall('again', 'read', {'path': 'source.txt'})])
    result = Agent(Wire(), str(tmp_path), max_steps=16,
                   on_event=lambda kind, data: executed.append(data) if kind == 'tool_end' else None
                   ).run('Investigate the source.')
    assert len(executed) == loops.DISCOVERY_LIMIT + 1
    assert result.stopped == 'budget'
    assert 'no further tools executed' in result.error


def test_reload_changes_policy_for_existing_agent_and_preserves_state(tmp_path):
    import os
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import textwrap

    # Source mutation must not race imports in other pytest workers.
    shutil.copytree(Path(loops.__file__).parent, tmp_path / 'onecli',
                    ignore=shutil.ignore_patterns('__pycache__'))
    script = textwrap.dedent("""
        import importlib
        from pathlib import Path
        from onecli import loopguard as loops
        from onecli.agent import Agent
        from onecli.providers.base import Turn, ToolCall

        class Wire:
            ceilings = []
            def chat(self, messages, tools=None, **kwargs):
                self.ceilings.append(kwargs.get('max_tokens'))
                if '[loop-guard checkpoint]' in str(messages[-1].get('content', '')):
                    return Turn(text='Evidence reviewed.')
                return Turn(tool_calls=[ToolCall('read', 'read', {'path': 'source.txt'})])

        Path('source.txt').write_text('evidence')
        wire = Wire()
        agent = Agent(wire, '.', max_steps=10)
        agent.loop.counts['retained'] = 7
        agent.loop.discovery_rounds = 2
        schemas = [{'function': {'name': 'read'}}]
        agent._chat([{'role': 'user', 'content': 'Inspect.'}], schemas)
        assert wire.ceilings[-1] == 4096
        source = Path(loops.__file__)
        source.write_text(source.read_text().replace(
            'return limit <= guard.discovery_rounds', 'return True  # reload proof').replace(
            'TOOL_OUTPUT_TOKENS = 4096', 'TOOL_OUTPUT_TOKENS = 1024'))
        importlib.invalidate_caches()
        importlib.reload(loops)
        agent._chat([{'role': 'user', 'content': 'Inspect again.'}], schemas)
        assert wire.ceilings[-1] == 1024
        result = agent.run('Inspect the source.')
        assert result.tool_calls == 2
        assert result.stopped == 'answered'
        assert agent.loop.counts['retained'] == 7
    """)
    subprocess.run([sys.executable, '-c', script], cwd=tmp_path,
                   env={**os.environ, 'PYTHONPATH': str(tmp_path)}, check=True, timeout=20)


def test_distinct_reads_reach_checkpoint_without_requiring_a_write(tmp_path):
    for i in range(20):
        (tmp_path / f'source{i}.txt').write_text(f'evidence {i}')
    class Wire:
        calls = 0
        def chat(self, messages, tools=None, **kwargs):
            if '[loop-guard checkpoint]' in str(messages[-1].get('content', '')):
                return Turn(text='The remaining uncertainty blocks a safe edit.')
            path = f'source{self.calls}.txt'
            self.calls += 1
            return Turn(tool_calls=[ToolCall(str(self.calls), 'read', {'path': path})])
    result = Agent(Wire(), str(tmp_path), max_steps=18).run('Inspect before editing.')
    assert result.stopped == 'answered'
    assert result.tool_calls == loops.DISCOVERY_LIMIT + 1


@pytest.mark.parametrize('shell', [False, True])
def test_new_reads_after_commit_spend_action_window(shell):
    guard = loops.LoopGuard()
    loops.committed(guard, 'COMMIT: update the selected page.')
    due = []
    for i in range(loops.POST_COMMIT_LIMIT):
        name = 'bash' if shell else 'read'
        args = {'command': f'cat source{i}.txt'} if shell else {'path': f'source{i}.txt'}
        due.append(loops.discovery_round(guard, [(name, args, f'evidence {i}')]))
    assert due == [False] * (loops.POST_COMMIT_LIMIT - 1) + [True]
    assert loops.checkpoint_prompt(guard, can_act=True)[1]


@pytest.mark.parametrize('fallback', [False, True])
def test_resumed_human_correction_survives_compaction(tmp_path, fallback):
    correction = 'Keep the existing navigation link unchanged.'
    history = [
        {'role': 'system', 'content': 'Edit only the requested page.'},
        {'role': 'user', 'content': 'Rebuild the selected page.'},
        {'role': 'assistant', 'content': 'I will also remove the navigation link.'},
        {'role': 'user', 'content': correction},
        {'role': 'assistant', 'content': 'Ready.'},
    ]
    observed = []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            if messages[0].get('content') == ctx.SUMMARY_INSTRUCTION:
                return Turn(text='' if fallback else 'Old plan: remove the navigation link.')
            observed.extend(messages)
            assert any(m.get('content') == correction for m in messages)
            assert any(m.get('content') == 'Continue.' for m in messages)
            return Turn(text='The navigation link stays unchanged.')
    agent = Agent(Wire(), str(tmp_path))
    agent.tracker.should_compact = lambda history: True
    agent.tracker.keep_last = 1
    result = agent.run('Continue.', history)
    assert result.stopped == 'answered' and result.compactions
    assert sum(m.get('content') == correction for m in observed) == 1


def test_tool_generation_is_bounded_even_on_cutoff_retries(tmp_path):
    ceilings = []
    (tmp_path / 'source.txt').write_text('evidence')
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            ceilings.append(kwargs.get('max_tokens'))
            if len(ceilings) <= 3:
                return Turn(tool_calls=[ToolCall(str(len(ceilings)), 'read', {'path': 'source.txt'})])
            return Turn(finish_reason='length', cut_thinking=True)
    result = Agent(Wire(), str(tmp_path), max_steps=20).run('Edit the page.')
    assert ceilings == [None, None, None, 4096, 4096, 4096]
    assert result.stopped in ('empty', 'truncated')


def test_tool_generation_respects_smaller_explicit_limit(tmp_path):
    ceilings = []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            ceilings.append(kwargs.get('max_tokens'))
            return Turn(text='Concrete blocker.')
    Agent(Wire(), str(tmp_path), max_tokens=128).run('Inspect the page.')
    assert ceilings == [128]


@pytest.mark.parametrize('command', [
    'cd /work && stat -c "%y %n" tests/* ross.html 2>/dev/null && ls tests/',
    "grep -n api serve.py | head && sed -n \"$(grep -n 'def list' serve.py | cut -d: -f1),+40p\" serve.py 2>/dev/null | head -50",
])
def test_stderr_suppression_does_not_turn_reads_into_progress(command):
    assert loops.reads_only('bash', {'command': command})


def test_output_redirect_still_counts_as_action():
    assert not loops.reads_only('bash', {'command': 'cat source > output 2>/dev/null'})


def test_generation_policy_is_resolved_for_existing_consumer(monkeypatch, tmp_path):
    ceilings = []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            ceilings.append(kwargs.get('max_tokens'))
            return Turn(text='Concrete blocker.')
    agent = Agent(Wire(), str(tmp_path))
    agent.loop.discovery_rounds = 2
    agent._chat([{'role': 'user', 'content': 'Inspect.'}], [{'function': {'name': 'read'}}])
    monkeypatch.setattr(loops, 'TOOL_OUTPUT_TOKENS', 1024)
    agent._chat([{'role': 'user', 'content': 'Inspect again.'}], [{'function': {'name': 'read'}}])
    assert ceilings == [4096, 1024]


@pytest.mark.parametrize("visible", [False, True])
def test_bounded_recovery_reports_real_limit_and_does_not_promise_an_increase(tmp_path, visible):
    (tmp_path / 'source.txt').write_text('evidence')
    prompts, retries = [], []
    class Wire:
        def chat(self, messages, tools=None, **kwargs):
            prompts.append(str(messages[-1].get('content', '')))
            if len(prompts) <= 3:
                return Turn(tool_calls=[ToolCall(str(len(prompts)), 'read', {'path': 'source.txt'})])
            return Turn(text='Unfinished' if visible else '', finish_reason='length', cut_thinking=not visible)
    Agent(Wire(), str(tmp_path), max_steps=20,
          on_event=lambda k, d: retries.append(d) if k in ('empty_retry', 'cutoff_retry') else None
          ).run('Edit the selected file.')
    assert retries and all(r['max_tokens'] == 4096 for r in retries)
    assert all('limit has been raised' not in p for p in prompts[4:])
    assert any('smaller' in p for p in prompts[4:])
