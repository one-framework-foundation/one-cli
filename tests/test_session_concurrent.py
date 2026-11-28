"""Real child processes writing transcripts in a path containing spaces."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from onecli import session

pytestmark = pytest.mark.windows

_WORKER = '''
import sys
from pathlib import Path
from onecli import session
session.SESSION_DIR = Path(sys.argv[1])
worker = sys.argv[2]
for n in range(12):
    session.append('shared', {'kind': 'event', 'worker': worker, 'n': n, 'text': 'café ' * 1000})
session.append(worker, {'kind': 'metadata', 'title': worker, 'workspace': sys.argv[1]})
session.append(worker, {'kind': 'messages', 'messages': [{'role': 'user', 'content': 'resume ' + worker}]})
'''


def test_concurrent_transcripts_resume_and_search(tmp_path, monkeypatch):
    storage = tmp_path / 'sessions with spaces'
    storage.mkdir()
    env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[1])}
    processes = [subprocess.Popen([sys.executable, '-c', _WORKER, str(storage), worker],
                                 env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                 for worker in ('first', 'second')]
    try:
        for proc in processes:
            _, err = proc.communicate(timeout=60)
            assert proc.returncode == 0, err.decode(errors='replace')
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    records = [json.loads(line) for line in (storage / 'shared.jsonl').read_text(encoding='utf-8').splitlines()]
    assert {(row['worker'], row['n']) for row in records} == {
        (worker, n) for worker in ('first', 'second') for n in range(12)}
    assert len(records) == 24
    assert all(row['text'] == 'café ' * 1000 for row in records)
    monkeypatch.setattr(session, 'SESSION_DIR', storage)
    for worker in ('first', 'second'):
        assert session.load_messages(worker) == [{'role': 'user', 'content': 'resume ' + worker}]
        assert session.search(worker)[0]['session'] == worker
