"""The suite must never turn a fake pid into a host-wide signal."""
import os

import pytest


# Process groups are POSIX; Windows has no os.killpg to guard.
_POSIX = pytest.mark.skipif(not hasattr(os, "killpg"), reason="no process groups on this platform")


@pytest.mark.parametrize("call", [pytest.param(lambda: os.killpg(1, 0), marks=_POSIX),
                                  pytest.param(lambda: os.killpg(0, 0), marks=_POSIX),
                                  lambda: os.kill(-1, 0), lambda: os.kill(1, 0)])
def test_broadcast_targets_are_refused(call):
    # Signal 0 only probes, so an unguarded run cannot hurt the host.
    with pytest.raises(RuntimeError, match="test refused"):
        call()


def test_real_targets_still_work():
    os.kill(os.getpid(), 0)
    if hasattr(os, "killpg"):
        os.killpg(os.getpgid(0), 0)
