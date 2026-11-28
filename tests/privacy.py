"""assert_private: the platform-aware form of "only this user can read it"."""

from onecli import secureio


def assert_private(path):
    """POSIX: owner-only mode bits. Windows: a lone, uninherited ACE for this user."""
    assert secureio.is_private(path), f"{path} is reachable by other users"
