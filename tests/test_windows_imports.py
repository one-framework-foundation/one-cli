"""Windows startup guards: nothing on the `one` import path needs a POSIX module.

The closure is static (AST), so it runs on Linux CI too and catches a new
module-level `import fcntl` before a Windows machine ever sees it.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.windows

ROOT = Path(__file__).resolve().parents[1]
POSIX_ONLY = {"fcntl", "curses", "readline", "termios"}


def _module_file(name: str) -> Path | None:
    base = ROOT.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _guarded(node: ast.Try | ast.If) -> bool:
    if isinstance(node, ast.If):
        return "platform" in ast.unparse(node.test) or "os.name" in ast.unparse(node.test)
    return any(h.type is not None and "ImportError" in ast.unparse(h.type) for h in node.handlers)


def _module_level_imports(tree: ast.Module, package: str):
    """Yield (module, guarded) for imports executed when the module loads."""
    def walk(body, guarded):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(node, ast.Import):
                for alias in node.names:
                    yield alias.name, guarded
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split(".")[: len(package.split(".")) - node.level + 1]
                    mod = ".".join(parts + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                yield mod, guarded
                for alias in node.names:
                    yield f"{mod}.{alias.name}", guarded
            elif isinstance(node, ast.ClassDef):
                yield from walk(node.body, guarded)
            elif isinstance(node, (ast.Try, ast.If)):
                inner = guarded or _guarded(node)
                yield from walk(node.body, inner)
                for handler in getattr(node, "handlers", []):
                    yield from walk(handler.body, True)
                yield from walk(node.orelse, inner)
                yield from walk(getattr(node, "finalbody", []), guarded)
            elif isinstance(node, (ast.With, ast.For, ast.While)):
                yield from walk(node.body, guarded)
    yield from walk(tree.body, False)


def unguarded_posix_imports(entry: str = "onecli.cli") -> dict[str, list[str]]:
    seen: set[str] = set()
    found: dict[str, list[str]] = {}
    todo = [entry]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = _module_file(name)
        if path is None:
            continue
        # Importing a submodule runs every parent package's __init__ first.
        parent = name.rpartition(".")[0]
        if parent:
            todo.append(parent)
        package = name if path.name == "__init__.py" else parent
        for mod, guarded in _module_level_imports(ast.parse(path.read_text(encoding="utf-8")), package):
            top = mod.split(".")[0]
            if top in POSIX_ONLY and not guarded:
                found.setdefault(name, []).append(mod)
            elif top == "onecli":
                todo.append(mod)
    return found


def test_one_entry_point_has_no_unguarded_posix_import():
    assert unguarded_posix_imports("onecli.cli") == {}


def test_closure_detects_a_module_level_fcntl(tmp_path):
    tree = ast.parse("import os\nimport fcntl\ntry:\n    import termios\nexcept ImportError:\n    termios = None\n")
    assert [(m, g) for m, g in _module_level_imports(tree, "onecli") if m in POSIX_ONLY] == [
        ("fcntl", False), ("termios", True)]


_BLOCK = textwrap.dedent("""
    import sys
    class _Block:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {"fcntl", "curses", "readline", "termios"}:
                raise ModuleNotFoundError(f"No module named {name!r}")
    sys.meta_path.insert(0, _Block())
    # Windows has msvcrt where POSIX has fcntl; an single-process stand-in suffices here.
    # Stdlib modules that probe for msvcrt load first, so only onecli sees it.
    import types, subprocess, asyncio, multiprocessing, getpass  # noqa: F401,E401
    msvcrt = sys.modules["msvcrt"] = types.ModuleType("msvcrt")
    msvcrt.LK_UNLCK, msvcrt.LK_NBLCK = 0, 2
    msvcrt.locking = lambda fd, mode, nbytes: None  # one process: nothing to contend
    for mod in ("fcntl", "curses", "readline", "termios"):
        sys.modules.pop(mod, None)
    sys.argv = ["one", *sys.argv[1:]]
    from onecli.cli import main
    sys.exit(main())
""")


@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_help_and_version_without_posix_modules(flag, tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
           "PYTHONPATH": str(ROOT), "ONECLI_NO_UPDATE_CHECK": "1"}
    proc = subprocess.run([sys.executable, "-c", _BLOCK, flag], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip()


def test_piped_one_shot_prompt_without_posix_modules(tmp_path):
    """`"hello" | one -p` against a loopback model, with the POSIX modules gone."""
    import threading
    from http.server import ThreadingHTTPServer

    from onecli.evals.stresslane import Handler

    seen: list[str] = []

    class Fixture(Handler):
        def m_stub_ok(self, body):
            seen.append(json.dumps(body.get("messages", [])))
            self.reply("done.")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
               "PYTHONPATH": str(ROOT), "ONECLI_NO_UPDATE_CHECK": "1",
               "ONE_PROVIDERS_DIR": str(tmp_path / "providers"), "ONE_LLAMACPP_HOSTS": url}
        proc = subprocess.run(
            [sys.executable, "-c", _BLOCK, "--base-url", url, "--model-id", "stub-ok",
             "--no-fallback", "--response-gate", "off", "-p"],
            input="hello\n", cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()
        server.server_close()
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "done."
    assert any("hello" in body for body in seen)
