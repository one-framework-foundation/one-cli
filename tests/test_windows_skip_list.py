"""Every test that runs a .sh hook or guard is on the Windows skip list.

On Windows cmd.exe opens a .sh file with its file association, so such a test
runs nothing real there until the shell tool reaches PowerShell (T5).
"""
import ast
import importlib.util
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
# The root conftest, loaded by path: `import conftest` finds tests/conftest.py.
_spec = importlib.util.spec_from_file_location("root_conftest", TESTS.parent / "conftest.py")
conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conftest)


@pytest.mark.parametrize("module", ["test_hooks.py", "test_guard.py", "test_permission_bypasses.py"])
def test_shell_script_tests_are_skipped_on_windows(module):
    source = (TESTS / module).read_text()
    _, listed = conftest._POSIX_ONLY_TESTS.get(module, (None, ()))
    missing = []
    for node in ast.parse(source).body:
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        body = ast.get_source_segment(source, node) or ""
        # Writing a script AND handing it to a hook, guard or chat runs it.
        writes = "_script(" in body or "#!/bin/sh" in body
        runs = any(word in body for word in ("_set(", "--guard", "run_", "_run_chat(", "hooks"))
        if writes and runs and node.name not in listed:
            missing.append(node.name)
    assert not missing, f"{module}: add to _POSIX_ONLY_TESTS: {missing}"
