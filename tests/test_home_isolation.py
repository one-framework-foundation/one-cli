"""A child the harness launches must not resolve `~` to the real home."""
from onecli import config, harnesses


def test_child_home_is_isolated_on_every_platform(tmp_path):
    backend = config.Backend("fixture", "stub-ok", "http://127.0.0.1:1/v1", api_key="stub")
    cell = harnesses.Cell(backend, "", tmp_path / "ws", "Reply done.", cfg_dir=tmp_path / "cfg")
    env = harnesses._env(cell, {})
    # Path.home() reads HOME on POSIX and USERPROFILE on Windows; the wheel
    # smoke runs outside pytest, where USERPROFILE is the operator's own.
    assert env["HOME"] == env["USERPROFILE"] == str(cell.cfg_dir)


_SCAN = r"""
import importlib, json, os, pkgutil, sys
from pathlib import Path
import onecli
home = Path(sys.argv[1]).resolve()
found = []
for info in pkgutil.walk_packages(onecli.__path__, "onecli."):
    try:
        module = importlib.import_module(info.name)
    except BaseException:
        continue
    for attr, value in list(vars(module).items()):
        if attr.startswith("__") or not isinstance(value, (str, Path)) or not str(value):
            continue
        if not Path(value).is_absolute():
            continue  # "~/..." expands at use time, under the patched HOME
        try:
            path = Path(value).resolve()
        except (OSError, ValueError, RuntimeError):
            continue
        if path != home and home in path.parents:
            found.append([module.__name__, attr])
print(json.dumps(found))
"""


def test_every_home_bound_module_path_is_isolated(tmp_path):
    """A module constant under the home must be redirected by _isolated_home.

    LOG_PATH in onecli.senses.logbook was missing, so a local full run on
    Windows appended to the operator's real senses log.
    """
    import json
    import os
    import subprocess
    import sys

    import conftest

    home = tmp_path / "scan-home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("ONE_")}
    env.update(HOME=str(home), USERPROFILE=str(home))
    env.update(conftest._HOME_ENV(home))
    out = subprocess.run([sys.executable, "-c", _SCAN, str(home)], env=env,
                         capture_output=True, text=True, timeout=120, check=True).stdout
    covered = {(m, a) for m, attrs in conftest._HOME_PATHS.items() for a in attrs}
    covered.add(("onecli.checkpoints", "ROOT"))
    missing = sorted(tuple(row) for row in json.loads(out.splitlines()[-1]) if tuple(row) not in covered)
    assert missing == [], missing
