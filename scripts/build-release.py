#!/usr/bin/env python3
"""Build reproducible release bytes from a clean, reviewed Git revision.

Install scripts/release-build-requirements.txt first. Output must be empty.
The admission checker still validates the resulting bytes against every stamp.
"""
import argparse
import gzip
import importlib.util
import json
import os
import re
import stat
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]

_FILE_MODE, _EXEC_MODE, _LINK_MODE = 0o644, 0o755, 0o777


def git_modes(revision: str) -> dict[str, int]:
    """The executable bit of every tracked path, straight from the review.

    Mode bits are part of the archive bytes, so they must come from git and not
    from the builder's umask. Without this a umask 002 host publishes 664/775
    where a umask 022 host publishes 644/755 (the v0.1.0 tag failed closed on
    exactly that difference).
    """
    listing = subprocess.check_output(
        ['git', 'ls-tree', '-r', '-z', revision], text=True)
    modes: dict[str, int] = {}
    for entry in listing.split('\0'):
        if not entry:
            continue
        info, _, path = entry.partition('\t')
        kind = info.split()[0]
        modes[path] = {'100755': _EXEC_MODE, '120000': _LINK_MODE}.get(kind, _FILE_MODE)
    return modes


def _member_mode(member, prefix: str, modes: dict[str, int]) -> int:
    if member.isdir():
        return _EXEC_MODE
    if member.issym():
        return _LINK_MODE
    relative = member.name.split('/', 1)[1] if member.name.startswith(prefix) else member.name
    return modes.get(relative, _EXEC_MODE if member.mode & 0o111 else _FILE_MODE)


def normalize_wheel(wheel: Path, modes: dict[str, int]) -> None:
    """Record reviewed permissions independently of the builder filesystem."""
    normalized = wheel.with_suffix('.normalized')
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(normalized, 'w') as target:
        for member in source.infolist():
            directory = member.is_dir()
            mode = _EXEC_MODE if directory else modes.get(member.filename, _FILE_MODE)
            member.create_system = 3  # ZIP's Unix permission representation on every host.
            member.external_attr = ((stat.S_IFDIR if directory else stat.S_IFREG) | mode) << 16
            if directory:
                member.external_attr |= 0x10
            target.writestr(member, source.read(member.filename))
    normalized.replace(wheel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', default='dist', type=Path)
    args = parser.parse_args()
    output = args.outdir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error('output directory must be empty')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    record = ROOT / 'docs/release-stamps/build.json'
    revision = json.loads(record.read_text())['commit'] if record.exists() else head
    if not isinstance(revision, str) or not re.fullmatch(r'[0-9a-f]{40}', revision):
        parser.error('build record commit must be a full lowercase Git SHA')
    spec = importlib.util.spec_from_file_location('rights', ROOT / 'scripts/check-release-rights.py')
    rights = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rights)
    if not rights.git_commit_covers(ROOT)(revision, head):
        parser.error('build record does not cover HEAD')
    epoch = int(subprocess.check_output(['git', 'show', '-s', '--format=%ct', revision], text=True))
    env = {**os.environ, 'SOURCE_DATE_EPOCH': str(epoch)}
    print(f'Rebuilding reviewed source {revision}; SOURCE_DATE_EPOCH={epoch}', flush=True)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        source = work / 'source'
        source.mkdir()
        archive = work / 'source.tar'
        subprocess.run(['git', 'archive', '--output', str(archive), revision], check=True)
        with tarfile.open(archive) as tree:
            tree.extractall(source, filter='data')
        subprocess.run([sys.executable, '-m', 'build', '--no-isolation', '--sdist',
                        '--outdir', str(output), str(source)], env=env, check=True)
        sdist, = output.glob('*.tar.gz')
        normalized = work / 'normalized.tar.gz'
        modes = git_modes(revision)
        # setuptools' sdist uses wall-clock gzip and generated-file timestamps.
        # Canonicalize archive metadata with stdlib tar/gzip, including modes:
        # they are bytes in the archive, so the builder's umask must not show.
        with tarfile.open(sdist) as original, normalized.open('wb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=epoch) as compressed:
                with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as target:
                    members = sorted(original.getmembers(), key=lambda item: item.name)
                    prefix = members[0].name.split('/', 1)[0] + '/' if members else ''
                    for member in members:
                        member.mode = _member_mode(member, prefix, modes)
                        member.mtime = epoch
                        member.uid = member.gid = 0
                        member.uname = member.gname = ''
                        member.pax_headers = {}
                        target.addfile(member, original.extractfile(member) if member.isfile() else None)
        sdist.write_bytes(normalized.read_bytes())
        unpacked = work / 'unpacked'
        unpacked.mkdir()
        with tarfile.open(sdist) as tree:
            tree.extractall(unpacked, filter='data')
        package, = unpacked.iterdir()
        # The wheel stores file modes as zip external_attr, and setuptools takes
        # them from the files it stages. Pin the umask so those bytes do not
        # depend on the host that ran the build.
        previous = os.umask(0o022)
        try:
            subprocess.run([sys.executable, '-m', 'build', '--no-isolation', '--wheel',
                            '--outdir', str(output), str(package)], env=env, check=True)
        finally:
            os.umask(previous)
        wheel, = output.glob('*.whl')
        normalize_wheel(wheel, modes)


if __name__ == '__main__':
    main()
