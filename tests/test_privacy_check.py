"""secureio.is_private: the check every privacy test now asserts through."""

import os
import sys

import pytest

from onecli import secureio

SID = "S-1-5-21-1-2-3-1001"


def test_a_private_file_passes_and_a_shared_one_does_not(tmp_path):
    path = tmp_path / "secret"
    secureio.atomic_write_text(path, "x", private=True)
    assert secureio.is_private(path)
    if sys.platform != "win32":
        os.chmod(path, 0o644)
        assert not secureio.is_private(path)


def test_a_private_directory_passes(tmp_path):
    with secureio.directory(tmp_path / "cfg", create=True, private=True):
        pass
    assert secureio.is_private(tmp_path / "cfg")


@pytest.mark.parametrize("sddl, private", [
    (f"D:P(A;;FA;;;{SID})", True),
    (f"D:P(A;OICI;FA;;;{SID})", True),
    (f"D:(A;;FA;;;{SID})", False),
    (f"D:P(A;ID;FA;;;{SID})", False),
    (f"D:P(A;;FA;;;{SID})(A;;FR;;;S-1-1-0)", False),
    ("D:P(A;;FA;;;S-1-5-21-9-9-9-500)", False),
    (f"D:P(D;;FA;;;{SID})", False),
])
def test_the_dacl_reading(sddl, private):
    assert secureio._dacl_is_private(sddl, SID) is private


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="reads a live Windows ACL")
def test_an_ordinary_windows_file_is_not_private(tmp_path):
    path = tmp_path / "plain"
    path.write_text("x")
    assert not secureio.is_private(path)


def test_a_well_known_account_written_as_an_sddl_alias_still_matches(monkeypatch):
    # icacls /save writes NETWORK SERVICE as "NS"; whoami prints S-1-5-20.
    aliases = {"NS": "S-1-5-20", "SY": "S-1-5-18"}
    monkeypatch.setattr(secureio, "_sid_string", lambda who: aliases.get(who, who))
    assert secureio._dacl_is_private("D:P(A;OICI;FA;;;NS)", "S-1-5-20")
    assert not secureio._dacl_is_private("D:P(A;;FA;;;SY)", "S-1-5-20")


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="converts through the Windows SID API")
def test_sid_aliases_resolve_through_windows():
    assert secureio._sid_string("NS") == "S-1-5-20"
    assert secureio._sid_string("SY") == "S-1-5-18"
    assert secureio._sid_string("S-1-5-21-1-2-3-1001") == "S-1-5-21-1-2-3-1001"
