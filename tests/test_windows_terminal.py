"""Windows admission and console capabilities, without requiring a desktop."""
import ctypes
import io
import sys
from types import SimpleNamespace

import pytest

from onecli import console, terminal


@pytest.mark.parametrize('platform,term,plain,tty,expected', [
    ('win32', '', '', True, True),
    ('linux', '', '', True, False),
    ('linux', 'xterm', '', True, True),
    ('win32', 'dumb', '', True, False),
    ('win32', '', '1', True, False),
    ('win32', '', '', False, False),
])
def test_console_admission(monkeypatch, platform, term, plain, tty, expected):
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setenv('TERM', term)
    monkeypatch.setenv('ONE_PLAIN', plain)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(isatty=lambda: tty))
    monkeypatch.setattr(sys, 'stdout', SimpleNamespace(isatty=lambda: tty))
    assert terminal.interactive_console() is expected


@pytest.mark.parametrize('get_ok,set_ok,expected', [
    (True, True, True), (False, True, False), (True, False, False),
])
def test_vt_preserves_modes_and_reports_failure(monkeypatch, get_ok, set_ok, expected):
    calls = []

    class Function:
        def __init__(self, body):
            self.body = body

        def __call__(self, *args):
            return self.body(*args)

    def get_mode(handle, mode):
        assert handle == 123
        mode._obj.value = 0x0082
        return get_ok

    kernel = SimpleNamespace(
        GetConsoleMode=Function(get_mode),
        SetConsoleMode=Function(lambda handle, mode: calls.append((handle, mode)) or set_ok),
    )
    monkeypatch.setattr(sys, 'platform', 'win32')
    monkeypatch.setitem(sys.modules, 'msvcrt', SimpleNamespace(get_osfhandle=lambda fd: 123))
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **kw: kernel, raising=False)
    stream = SimpleNamespace(isatty=lambda: True, fileno=lambda: 1)
    assert console.enable_vt(stream) is expected
    assert calls == ([(123, 0x0087)] if get_ok else [])


def test_redirected_output_never_enables_console_modes(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'win32')
    assert not console.enable_vt(io.StringIO())


@pytest.mark.parametrize('platform,expected', [('win32', 'out'), ('linux', 'in')])
def test_console_size_reads_the_handle_that_has_a_screen_buffer(monkeypatch, platform, expected):
    # On Windows fd 0 is the console input handle; asking it for a size fails
    # with WinError 6 and stopped the full-screen UI on its first frame.
    asked = []

    def size(fd):
        asked.append(fd)
        if platform == 'win32' and fd == 0:
            raise OSError(6, 'The handle is invalid')
        return SimpleNamespace(lines=24, columns=80)

    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(fileno=lambda: 0))
    monkeypatch.setattr(sys, '__stdout__', SimpleNamespace(fileno=lambda: 1))
    monkeypatch.setattr(terminal.os, 'get_terminal_size', size)
    assert terminal.console_size().columns == 80
    assert asked == [{'out': 1, 'in': 0}[expected]]


def _run_batches(monkeypatch, batches, platform='win32'):
    """Drive Surface.run() with input arriving in the given read batches."""
    import curses
    import os
    ui = terminal.Surface()
    end = object()
    keys = [k for batch in batches for k in list(batch) + ([curses.error] if len(batch) % 256 or not batch else [])] + [end]

    class Screen:
        def getmaxyx(self):
            return (40, 100)

        def timeout(self, _):
            pass

        def get_wch(self):
            k = keys.pop(0)
            if k is end:
                ui.stopped.set()
                raise curses.error()
            if k is curses.error:
                raise curses.error()
            return k

    ui.screen = Screen()
    ui.draw = lambda: None
    ui.persist_draft = lambda: None
    monkeypatch.setattr(sys, 'platform', platform)
    monkeypatch.setattr(os, 'get_terminal_size', lambda fd=0: os.terminal_size((100, 40)))
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(fileno=lambda: 0))
    ui.run()
    return ui


def test_a_windows_paste_stays_one_editable_draft(monkeypatch):
    # Windows Terminal pastes as plain keys with CR for each newline and no
    # bracketed-paste markers; each CR used to send the draft so far.
    ui = _run_batches(monkeypatch, ['first line\rsecond line\rthird'])
    assert ui.draft == 'first line\nsecond line\nthird'
    assert ui.turns.empty()


def test_a_windows_paste_spanning_full_batches_keeps_its_last_newline(monkeypatch):
    ui = _run_batches(monkeypatch, ['x' * 256, '\r'])
    assert ui.draft == 'x' * 256 + '\n'
    assert ui.turns.empty()


def test_typed_enter_on_windows_still_sends(monkeypatch):
    ui = _run_batches(monkeypatch, ['h', 'i', '\r'])
    assert ui.turns.get_nowait() == 'hi'


@pytest.mark.parametrize('keys,continuing,expected', [
    (list('a\rb'), False, 'a\rb'),
    (['a', 343, 'b'], False, 'a\nb'),
    (['\r'], False, None),
    (['\r'], True, '\r'),
    (list('abc'), False, None),
    (['a', '\r', '\x03'], False, None),
    (['a', 260, '\r'], False, None),
])
def test_console_paste_judges_a_batch(keys, continuing, expected):
    assert terminal.console_paste(keys, continuing) == expected


def test_a_pause_after_a_full_windows_batch_restores_typed_enter(monkeypatch):
    ui = _run_batches(monkeypatch, ['x' * 256, [], '\r'])
    assert ui.turns.get_nowait() == 'x' * 256


def test_linux_unmarked_enter_keeps_existing_behavior(monkeypatch):
    ui = _run_batches(monkeypatch, ['hi\r'], platform='linux')
    assert ui.turns.get_nowait() == 'hi'
