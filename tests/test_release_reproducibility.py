"""The release build must produce the same bytes on any host umask.

The v0.1.0 tag failed closed because a umask 002 builder and the umask 022 tag
workflow produced different mode bits in the sdist members and the wheel
external_attr. These tests pin that down.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

REPO = Path(__file__).parents[1]


def test_wheel_permissions_ignore_windows_filesystem_metadata(tmp_path):
    spec = importlib.util.spec_from_file_location('release_builder', REPO / 'scripts/build-release.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    wheel = tmp_path / 'fixture.whl'
    contents = {'fixture/x.py': b'X = 1\n', 'bin/tool': b'#!/bin/sh\n',
                'fixture.dist-info/RECORD': b'unchanged record\n'}
    with zipfile.ZipFile(wheel, 'w') as archive:
        for name, data in contents.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 0
            info.external_attr = 0o666 << 16
            archive.writestr(info, data)
    builder.normalize_wheel(wheel, {'fixture/x.py': 0o644, 'bin/tool': 0o755})
    with zipfile.ZipFile(wheel) as archive:
        assert {info.filename: (info.external_attr >> 16) & 0o7777
                for info in archive.infolist()} == {
                    'fixture/x.py': 0o644, 'bin/tool': 0o755, 'fixture.dist-info/RECORD': 0o644}
        assert all(info.create_system == 3 for info in archive.infolist())
        assert {name: archive.read(name) for name in contents} == contents


def _current_umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


def _fixture_repo(tmp_path: Path) -> Path:
    if shutil.which('git') is None:
        pytest.skip('git is required')
    pytest.importorskip('build')
    pytest.importorskip('setuptools')
    root = tmp_path / 'repo'
    (root / 'scripts').mkdir(parents=True)
    (root / 'fixturepkg').mkdir()
    (root / 'bin').mkdir()
    for name in ('build-release.py', 'check-release-rights.py', 'leak-scan.py'):
        shutil.copy2(REPO / 'scripts' / name, root / 'scripts' / name)
    shutil.copy2(REPO / 'LICENSE.md', root / 'LICENSE.md')
    shutil.copy2(REPO / '.gitattributes', root / '.gitattributes')
    (root / 'pyproject.toml').write_text(
        '[build-system]\n'
        'requires = ["setuptools>=61"]\n'
        'build-backend = "setuptools.build_meta"\n\n'
        '[project]\n'
        'name = "fixture-cli"\n'
        'version = "0.0.1"\n'
        'description = "fixture"\n'
        'readme = "README.md"\n'
        'requires-python = ">=3.10"\n\n'
        '[tool.setuptools.packages.find]\n'
        'include = ["fixturepkg", "fixturepkg.*"]\n')
    (root / 'MANIFEST.in').write_text('include LICENSE.md\ninclude bin/tool.sh\n')
    (root / 'README.md').write_text('# fixture\n')
    (root / '.gitignore').write_text('dist*/\nbuild/\n*.egg-info/\n__pycache__/\n')
    (root / 'fixturepkg' / '__init__.py').write_text('__version__ = "0.0.1"\n')
    (root / 'fixturepkg' / 'x.py').write_text('X = 1\n')
    tool = root / 'bin' / 'tool.sh'
    tool.write_text('#!/bin/sh\necho tool\n')
    tool.chmod(0o755)
    subprocess.check_call(['git', 'init', '-q', '-b', 'main'], cwd=root)
    subprocess.check_call(['git', '-C', str(root), 'add', '-A'])
    # Git records the reviewed executable bit even on Windows filesystems.
    subprocess.check_call(['git', '-C', str(root), 'update-index', '--chmod=+x', 'bin/tool.sh'])
    subprocess.check_call(['git', '-C', str(root), '-c', 'user.name=fixture',
                           '-c', 'user.email=fixture@example.invalid',
                           'commit', '-qm', 'fixture'])
    return root


def _build(umask: int, root: Path, outdir: Path) -> dict[str, str]:
    previous = _current_umask()
    os.umask(umask)
    try:
        subprocess.run([sys.executable, str(root / 'scripts/build-release.py'),
                        '--outdir', str(outdir)],
                       cwd=root, check=True, capture_output=True, text=True)
    finally:
        os.umask(previous)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in outdir.iterdir()}


def test_archive_bytes_do_not_depend_on_the_builder_umask(tmp_path):
    root = _fixture_repo(tmp_path)
    permissive = _build(0o002, root, tmp_path / 'dist-002')
    strict = _build(0o022, root, tmp_path / 'dist-022')
    assert permissive == strict, 'the build still depends on the builder umask'


def test_member_modes_are_canonical_and_keep_the_executable_bit(tmp_path):
    root = _fixture_repo(tmp_path)
    built = _build(0o002, root, tmp_path / 'dist')
    sdist = tmp_path / 'dist' / next(name for name in built if name.endswith('.tar.gz'))
    with tarfile.open(sdist) as archive:
        modes = {member.name.split('/', 1)[-1]: member.mode for member in archive.getmembers()}
    assert modes['bin/tool.sh'] == 0o755
    assert modes['fixturepkg/x.py'] == 0o644
    assert {mode for name, mode in modes.items() if name.endswith('.py')} == {0o644}

    wheel = tmp_path / 'dist' / next(name for name in built if name.endswith('.whl'))
    with zipfile.ZipFile(wheel) as archive:
        wheel_modes = {(info.filename, (info.external_attr >> 16) & 0o7777)
                        for info in archive.infolist()}
    assert wheel_modes, 'the wheel is empty'
    assert {mode & 0o002 for _, mode in wheel_modes} == {0}, 'the wheel kept a group-write bit'
    package_files = {mode for name, mode in wheel_modes if name.endswith('.py')}
    assert package_files == {0o644}
