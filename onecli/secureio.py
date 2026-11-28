"""Descriptor-relative local storage. Never follow symlinks during traversal.

This protects built-in file operations from symlink substitution, not arbitrary
host programs or a hostile process running as the same user. Paths containing
symlinks are intentionally refused, except the operator-selected ~/.one-cli
state root; callers can explicitly name the real path.
"""
from contextlib import contextmanager
import errno
import functools
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import uuid

# Windows has no O_NOFOLLOW, O_DIRECTORY or dir_fd. There the same functions
# walk by path and refuse a symlink or reparse point with lstat before each
# open. That check and the open are two steps, so it is weaker than the
# descriptor walk against a racing same-user process; it still refuses every
# link already in place.
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

# Bound at import: code (a test fake, a plugin) that later replaces
# subprocess.run or subprocess.Popen must not answer for the whoami/icacls
# calls that decide who may read private storage.
_Popen = subprocess.Popen


def _run(argv, *, text=False):
    """subprocess.run(argv, capture_output=True, check=True) on _Popen."""
    with _Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=text) as proc:
        out, err = proc.communicate()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, argv, out, err)
    return subprocess.CompletedProcess(argv, 0, out, err)


def _descriptor_walk():
    """True where the descriptor-relative no-follow walk is available (POSIX)."""
    return (hasattr(os, "O_NOFOLLOW") and hasattr(os, "O_DIRECTORY")
            and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd)


def _refuse_link(path):
    """Path walk only: refuse a symlink or reparse point (junction) at path.
    Returns its lstat, or None when nothing is there yet."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & _REPARSE_POINT:
        raise OSError(errno.ELOOP, "refusing to follow a symlink or reparse point", str(path))
    return info


def _owned_by_me(info):
    # Without getuid (Windows) st_uid is always 0; _make_private's ACL is what
    # keeps other users out there.
    return not hasattr(os, "getuid") or info.st_uid == os.getuid()


@functools.cache
def _current_sid():
    out = _run(["whoami", "/user", "/fo", "csv", "/nh"], text=True).stdout
    sid = out.strip().rsplit(",", 1)[-1].strip('"')
    if not sid.startswith("S-1-"):
        raise PermissionError(f"could not resolve the current user's SID from whoami: {out!r}")
    return sid


def _make_private(fd, path, mode):
    """Restrict path to the current user: mode bits where POSIX ownership
    exists, otherwise (Windows) an ACL granting only this user's SID.

    Fail closed on Windows: a private file (history, session, job log) must
    not be written while other users may still read it.
    """
    if hasattr(os, "getuid"):
        _chmod(fd, path, mode)
        return
    info = os.fstat(fd) if fd is not None else os.lstat(path)
    key = _identity(info)
    if key in _made_private:
        return
    grant = f"*{_current_sid()}:" + ("(OI)(CI)F" if stat.S_ISDIR(info.st_mode) else "F")
    try:
        _run(["icacls", str(path), "/inheritance:r", "/grant:r", grant], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise PermissionError(f"could not restrict {path} to the current user: {exc}") from exc
    _made_private.add(key)


# Files and directories this process already restricted with icacls, by
# identity. Once only this user's SID holds an ACE, nobody else can rewrite the
# ACL, so a later open (every session append) skips the ~70 ms icacls run. A
# path not in here (an existing file another tool made) is still restricted.
_made_private: set[tuple[int, int, int | None]] = set()


def _identity(info):
    # Creation time guards against a deleted file's id being reused. Before
    # 3.12 Windows reports it as st_ctime; elsewhere st_ctime moves on write.
    born = getattr(info, "st_birthtime_ns", None)
    if born is None and os.name == "nt":
        born = info.st_ctime_ns
    return info.st_dev, info.st_ino, born


def is_private(path):
    """True when only the current user can reach path: the inverse of
    _make_private. POSIX: owned by this user, mode 0o700 (directory) or 0o600.
    Windows: a protected DACL with exactly one ACE, for this user's SID."""
    info = os.lstat(path)
    if hasattr(os, "getuid"):
        want = 0o700 if stat.S_ISDIR(info.st_mode) else 0o600
        return info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == want
    return _dacl_is_private(_sddl(path), _current_sid())


def _sddl(path):
    """The DACL of path in SDDL form, which names every ACE by SID."""
    with tempfile.TemporaryDirectory(prefix="one-acl-") as tmp:
        saved = os.path.join(tmp, "acl")
        _run(["icacls", str(path), "/save", saved])
        with open(saved, "rb") as fh:
            text = fh.read().decode("utf-16")
    return text.splitlines()[-1].strip()


def _dacl_is_private(sddl, sid):
    """One allow ACE for sid, none inherited, and inheritance cut off ("P")."""
    match = re.search(r"D:([A-Z]*)((?:\([^)]*\))*)", sddl)
    if not match or "P" not in match.group(1):
        return False
    aces = re.findall(r"\(([^)]*)\)", match.group(2))
    if len(aces) != 1:
        return False
    kind, flags, _rights, _obj, _inherit, who = (aces[0].split(";") + [""] * 6)[:6]
    return kind == "A" and "ID" not in flags and _sid_string(who) == sid


def _sid_string(who):
    """The S-1-... form of an SDDL trustee. SDDL writes well-known accounts as
    two-letter aliases (NETWORK SERVICE is "NS", SYSTEM "SY"), while whoami
    prints the full SID, so a service account's own ACE never matched."""
    if who.startswith("S-1-") or os.name != "nt":
        return who
    import ctypes
    from ctypes import wintypes
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psid = ctypes.c_void_p()
    if not advapi32.ConvertStringSidToSidW(wintypes.LPCWSTR(who), ctypes.byref(psid)):
        return who
    try:
        text = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(psid, ctypes.byref(text)):
            return who
        try:
            return text.value
        finally:
            kernel32.LocalFree(text)
    finally:
        kernel32.LocalFree(psid)


def _chmod(fd, path, mode):
    if fd is not None and hasattr(os, "fchmod"):
        os.fchmod(fd, mode)
    else:
        os.chmod(path, mode)


def open_in(parent, name, flags, mode=0o777, *, private=False):
    """Open name inside a directory() handle without following a symlink.

    private=True restricts the file itself, as text_file(private=True) does.
    On Windows `mode` is ignored by os.open, so without it a new file only
    inherits the directory's ACL instead of holding its own.
    """
    if _descriptor_walk():
        fd = os.open(name, flags | os.O_NOFOLLOW, mode, dir_fd=parent)
        path = name  # POSIX restricts through the descriptor (fchmod)
    else:
        path = os.path.join(parent, name)
        _refuse_link(path)
        fd = os.open(path, flags | getattr(os, "O_BINARY", 0), mode)
    if private:
        try:
            _make_private(fd, path, mode)
        except BaseException:
            os.close(fd)
            raise
    return fd


def lstat_in(parent, name):
    """lstat name inside a directory() handle without following a symlink."""
    if isinstance(parent, int):
        return os.stat(name, dir_fd=parent, follow_symlinks=False)
    return os.lstat(os.path.join(parent, name))


def replace_in(parent, src, dst):
    """Rename src over dst, both inside one directory() handle."""
    if isinstance(parent, int):
        os.replace(src, dst, src_dir_fd=parent, dst_dir_fd=parent)
    else:
        os.replace(os.path.join(parent, src), os.path.join(parent, dst))


def unlink_in(parent, name):
    if isinstance(parent, int):
        os.unlink(name, dir_fd=parent)
    else:
        os.unlink(os.path.join(parent, name))


def _open_component(part, flags, dir_fd):
    """Open a path component relative to dir_fd, refusing to follow symlinks
    except a root-owned symlink inside a root-owned, non-writable directory
    (e.g. macOS /var -> private/var, Linux /bin -> usr/bin). An unprivileged
    attacker cannot substitute a link there, so following it is safe; any
    other symlink is refused exactly as before.
    """
    try:
        return os.open(part, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOTDIR, errno.ELOOP):
            raise
        try:
            link_info = os.stat(part, dir_fd=dir_fd, follow_symlinks=False)
            parent_info = os.fstat(dir_fd)
        except OSError:
            raise exc
        if not (
            stat.S_ISLNK(link_info.st_mode)
            and link_info.st_uid == 0
            and parent_info.st_uid == 0
            and parent_info.st_mode & 0o022 == 0
        ):
            raise exc
        return os.open(part, flags & ~os.O_NOFOLLOW, dir_fd=dir_fd)


@contextmanager
def directory(path, *, create=False, private=False):
    """Yield a handle to the directory at path: a descriptor where the
    descriptor walk exists, otherwise the checked path. Pass it to open_in."""
    # Do not normalize '..' before opening preceding components: abspath
    # would erase a symlink that must be refused before visiting its parent.
    path = Path(path)
    if not path.is_absolute():
        path = Path.cwd() / path
    # Only the operator-selected state root may be a dotfiles symlink. Resolve
    # that root once, then retain descriptor-relative no-follow traversal for
    # everything below it (including sessions and their final files).
    state_root = Path.home() / ".one-cli"
    resolved_root = None
    if path.is_relative_to(state_root) and ".." not in path.parts:
        resolved_root = state_root.resolve()
        path = resolved_root / path.relative_to(state_root)
    parts = path.parts
    if create and ".." in parts:
        # Authorization covers the final destination, not mkdir side effects
        # in ancestors subsequently canceled by '..'. Refuse before mutation.
        raise PermissionError("creation paths cannot contain '..'; name the destination directly")
    if not _descriptor_walk():
        yield _walk_paths(parts, create, private, resolved_root)
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(parts[0], flags)
    try:
        for index, part in enumerate(parts[1:], 1):
            if create:
                try:
                    os.mkdir(part, mode=0o700 if private else 0o777, dir_fd=fd)
                except FileExistsError:
                    pass
            child = _open_component(part, flags, fd)
            os.close(fd)
            fd = child
            if private and resolved_root is not None and Path(*parts[:index + 1]) == resolved_root:
                if os.fstat(fd).st_uid != os.getuid():
                    raise PermissionError("private state directory is not owned by this user")
                os.fchmod(fd, 0o700)
        if private:
            if os.fstat(fd).st_uid != os.getuid():
                raise PermissionError("private storage directory is not owned by this user")
            os.fchmod(fd, 0o700)
        yield fd
    finally:
        os.close(fd)


def _walk_paths(parts, create, private, resolved_root=None):
    # Windows (no getuid): since 3.12.4 mkdir(path, 0o700) sets its own explicit
    # SYSTEM/Administrators/OWNER RIGHTS ACL, which icacls /inheritance:r keeps.
    # Create with 0o777 there and let _make_private do the restricting.
    mkdir_mode = 0o700 if private and hasattr(os, "getuid") else 0o777
    created = []
    current = parts[0]
    leaf = os.path.join(*parts)
    for part in parts[1:]:
        current = os.path.join(current, part)
        if create:
            try:
                os.mkdir(current, mkdir_mode)
                created.append(current)
            except FileExistsError:
                pass
        info = _refuse_link(current)
        if info is None:
            raise FileNotFoundError(errno.ENOENT, "no such directory", current)
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, "not a directory", current)
        # As in the descriptor walk: an existing state root (a dotfiles
        # symlink target, a folder another tool made) is made private too.
        # Created directories and the leaf are restricted below.
        if (private and resolved_root is not None and Path(current) == resolved_root
                and current not in created and current != leaf):
            if not _owned_by_me(info):
                raise PermissionError("private state directory is not owned by this user")
            _make_private(None, current, 0o700)
    if private:
        if not _owned_by_me(os.lstat(current)):
            raise PermissionError("private storage directory is not owned by this user")
        # Intermediate directories this walk created are private too.
        for made in created:
            if made != current:
                _make_private(None, made, 0o700)
        _make_private(None, current, 0o700)
    return current


@contextmanager
def text_file(path, mode="r", *, private=False, errors="strict", newline=None):
    path = Path(path)
    if mode not in {"r", "w", "a", "x", "r+"}:
        raise ValueError("unsupported secure file mode")
    creating = mode in {"w", "a", "x"}
    if creating and ".." in path.parts:
        # Check the entire path, including a final '..', before creating parents.
        raise PermissionError("creation paths cannot contain '..'; name the destination directly")
    writing = mode != "r"
    flags = os.O_RDWR if writing else os.O_RDONLY
    flags |= getattr(os, "O_NONBLOCK", 0)
    if creating:
        flags |= os.O_CREAT
    if mode == "x":
        flags |= os.O_EXCL
    if mode == "a":
        flags |= os.O_APPEND
    with directory(path.parent, create=creating, private=private) as parent:
        fd = open_in(parent, path.name, flags, 0o600 if private else 0o666)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise PermissionError("file operation requires a regular file")
            if writing and info.st_nlink != 1:
                raise PermissionError("refusing to modify a multiply-linked file")
            if private:
                if not _owned_by_me(info):
                    raise PermissionError("private storage file is not owned by this user")
                _make_private(fd, path, 0o600)
            if mode == "w":
                os.ftruncate(fd, 0)
            fh = os.fdopen(fd, mode, encoding="utf-8", errors=errors, newline=newline)
            fd = None
            with fh:
                yield fh
        finally:
            if fd is not None:
                os.close(fd)


def replace_text(path, text, *, errors="strict", newline=None):
    """Replace a workspace file with text, the old file or the new one surviving.

    The descriptor-relative twin of atomic_write_text for the file tools: the
    parents are walked without following a symlink, an existing target must be
    a regular, singly-linked file, and the temp file beside it is fsynced and
    renamed over it. A write that fails part way (a file-size limit, ENOSPC, a
    kill) leaves the original intact. A replaced file keeps its mode.
    """
    path = Path(path)
    if ".." in path.parts:
        raise PermissionError("creation paths cannot contain '..'; name the destination directly")
    with directory(path.parent, create=True) as parent:
        if _descriptor_walk():
            try:
                info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                info = None
        else:
            info = _refuse_link(os.path.join(parent, path.name))
        if info is not None:
            if not stat.S_ISREG(info.st_mode):
                raise PermissionError("file operation requires a regular file")
            if info.st_nlink != 1:
                raise PermissionError("refusing to modify a multiply-linked file")
        tmp = f".{path.name}.{uuid.uuid4().hex}.tmp"
        fd = open_in(parent, tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                     0o666 if info is None else stat.S_IMODE(info.st_mode))
        try:
            if info is not None:
                _chmod(fd, None if isinstance(parent, int) else os.path.join(parent, tmp),
                       stat.S_IMODE(info.st_mode))
            with os.fdopen(fd, "w", encoding="utf-8", errors=errors, newline=newline) as fh:
                fd = None
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            replace_in(parent, tmp, path.name)
            tmp = None
        finally:
            if fd is not None:
                os.close(fd)
            if tmp is not None:
                try:
                    unlink_in(parent, tmp)
                except FileNotFoundError:
                    pass
    return path


def atomic_write_text(path, text, *, private=False, exclusive=False):
    """Replace path with text so a crash leaves the old file or the new one.

    The temp file sits beside the target (same filesystem), is fsynced, then
    renamed over it with os.replace. The temp is removed on any failure.
    exclusive=True refuses to replace an existing file (hard-link publish, so
    the check and the create are one atomic step).
    """
    # State lives in operator-owned directories (~/.one-cli may be a dotfiles
    # symlink), so the parent is followed as Path.write_text did; only the temp
    # file itself is created exclusively and never through a symlink.
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        # A replaced file keeps the mode the operator gave it.
        keep = 0o600 if private else stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        keep = None
    mode = 0o666 if keep is None else keep
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_NOFOLLOW", 0), mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            if private:
                _make_private(fh.fileno(), tmp, keep)
            elif keep is not None:
                _chmod(fh.fileno(), tmp, keep)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_history(readline, path, *, limit=5000):
    """Persist the newest readline entries with private, no-follow storage.

    Writing through our descriptor avoids readline creating a world-readable
    file before chmod, or following an existing history symlink.
    """
    count = readline.get_current_history_length()
    with text_file(path, "w", private=True) as fh:
        for index in range(max(1, count - limit + 1), count + 1):
            entry = readline.get_history_item(index)
            if entry is not None:
                fh.write(entry + "\n")
