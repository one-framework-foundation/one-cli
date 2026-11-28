"""lineread: deadline-bounded line reads on both the select and the thread path."""
from __future__ import annotations

import os
import sys

import pytest

from onecli import lineread

pytestmark = pytest.mark.windows


@pytest.fixture(params=["native", "thread"])
def path(request, monkeypatch):
    # The thread path is what Windows runs; forcing it here tests it on Linux too.
    if request.param == "thread":
        monkeypatch.setattr(lineread.sys, "platform", "win32")
    elif sys.platform == "win32":
        pytest.skip("select path is POSIX-only")
    return request.param


def test_timeout_then_line_then_eof(path):
    r, w = os.pipe()
    with os.fdopen(r, "r") as reader, os.fdopen(w, "w") as writer:
        assert lineread.readline(reader, 0.05) is None
        writer.write("hello\n")
        writer.flush()
        assert lineread.readline(reader, 5) == "hello\n"
        writer.close()
        assert lineread.readline(reader, 5) == ""
        assert lineread.readline(reader, 5) == ""
