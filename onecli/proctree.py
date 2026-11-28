"""Start and stop a command together with everything it spawned.

POSIX gives each command its own session and signals the process group.
Windows has no process groups to signal, so the command gets a new process
group (CREATE_NEW_PROCESS_GROUP, which also keeps our Ctrl+C away from it) and
`taskkill /T /F` ends its process tree.

taskkill walks parent links, so a tree whose leader has exited is invisible to
it: a child that outlived its shell would survive. `adopt` therefore puts each
long-lived command in a Windows Job Object of its own (ctypes, the same route
as `windows_process_exists`, so no extra dependency), and `kill_group` and
`group_alive` use the job when there is one. A process the leader starts before
`adopt` runs is outside the job; the shells we start take far longer than that
to spawn anything.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys

# taskkill exit code when the PID no longer exists.
_TASKKILL_NOT_FOUND = 128

# Windows Job Object handles by leader pid, kept across a hot reload.
_JOBS: dict[int, int] = globals().get("_JOBS", {})


def group_kwargs() -> dict:
    """Popen keyword arguments that put the child in a group of its own."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)}
    return {"start_new_session": True}


def kill_group(pgid: int, force: bool = True) -> None:
    """KILL (or TERM) the group led by pgid; ProcessLookupError if it is gone.

    Windows always ends the tree forcibly: console programs ignore the polite
    taskkill request, so there is no TERM to send.
    """
    if sys.platform == "win32":
        job = _JOBS.get(pgid)
        if job is not None:
            if not _job_active(job):
                raise ProcessLookupError(pgid)
            _job_terminate(job)
            return
        done = subprocess.run(["taskkill", "/T", "/F", "/PID", str(pgid)],
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        if done.returncode == _TASKKILL_NOT_FOUND:
            raise ProcessLookupError(pgid)
        # Members exiting during the walk fail the kill partially; the tree is
        # gone all the same once its leader is.
        if done.returncode and windows_process_exists(pgid):
            why = (done.stderr or done.stdout or b"").decode(errors="replace").strip()
            raise OSError(f"taskkill {pgid} failed: rc {done.returncode}: {why or 'no output'}")
        return
    os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)


def group_alive(pgid: int) -> bool:
    """Whether anything in the group still runs (on Windows: its leader)."""
    if sys.platform == "win32":
        job = _JOBS.get(pgid)
        if job is not None:
            return _job_active(job)
        return windows_process_exists(pgid)
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def adopt(pid: int) -> None:
    """Track pid's tree so it stays killable after pid exits (Windows only)."""
    if sys.platform == "win32" and pid not in _JOBS:
        job = _job_create(pid)
        if job:
            _JOBS[pid] = job


def job_member(pid: int) -> str:
    """Windows: "pid:job" while pid's Job Object still runs a process, else "".

    The job handle, not the pid, names the tree, so a pid Windows reuses later
    is never mistaken for what the command left behind.

    Only a member that really still runs counts. The job's own accounting
    can name a process that already exited (it is counted until the job
    notices), and an unanswerable query reads as "maybe" for the kill path;
    neither is a process left running, so each listed pid is checked.
    """
    job = _JOBS.get(pid)
    if job is None or not _job_active(job):
        return ""
    try:
        pids = _job_pids(job)
    except OSError:
        return ""
    return f"{pid}:{job}" if any(windows_process_exists(p) for p in pids) else ""


def job_same(member: str) -> bool:
    """Whether a `job_member` record still names a live, tracked job."""
    pid, _, job = member.partition(":")
    return pid.isdigit() and str(_JOBS.get(int(pid))) == job and group_alive(int(pid))


def release(pid: int) -> None:
    """Forget pid's tree; its processes keep running (Windows only)."""
    job = _JOBS.pop(pid, None)
    if job is not None:
        _job_close(job)


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _kernel32.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)
    _kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, wintypes.LPDWORD)
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

    class _Accounting(ctypes.Structure):
        # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [("TotalUserTime", ctypes.c_int64),
                    ("TotalKernelTime", ctypes.c_int64),
                    ("ThisPeriodTotalUserTime", ctypes.c_int64),
                    ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                    ("TotalPageFaultCount", wintypes.DWORD),
                    ("TotalProcesses", wintypes.DWORD),
                    ("ActiveProcesses", wintypes.DWORD),
                    ("TotalTerminatedProcesses", wintypes.DWORD)]

    def _job_create(pid: int) -> int:
        """A new Job Object holding pid, 0 when Windows refuses one."""
        job = _kernel32.CreateJobObjectW(None, None)
        if not job:
            return 0
        process = _kernel32.OpenProcess(0x0101, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        try:
            if process and _kernel32.AssignProcessToJobObject(job, process):
                return job
        finally:
            if process:
                _kernel32.CloseHandle(process)
        _kernel32.CloseHandle(job)
        return 0

    def _job_active(job: int) -> bool:
        info = _Accounting()
        if not _kernel32.QueryInformationJobObject(job, 1, ctypes.byref(info),
                                                   ctypes.sizeof(info), None):
            return True  # Unknown: let the kill decide.
        return info.ActiveProcesses > 0

    def _job_pids(job: int) -> list[int]:
        """The pids the job lists (JOBOBJECT_BASIC_PROCESS_ID_LIST)."""
        size = 256

        class _Pids(ctypes.Structure):
            _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD),
                        ("NumberOfProcessIdsInList", wintypes.DWORD),
                        ("ProcessIdList", ctypes.c_size_t * size)]

        info = _Pids()
        if not _kernel32.QueryInformationJobObject(job, 3, ctypes.byref(info),
                                                   ctypes.sizeof(info), None) \
                and ctypes.get_last_error() != 234:  # ERROR_MORE_DATA: list is partial
            raise OSError(f"QueryInformationJobObject failed: {ctypes.get_last_error()}")
        return [int(p) for p in info.ProcessIdList[:info.NumberOfProcessIdsInList]]

    def _job_terminate(job: int) -> None:
        if not _kernel32.TerminateJobObject(job, 1):
            raise OSError(f"TerminateJobObject failed: {ctypes.get_last_error()}")

    def _job_close(job: int) -> None:
        _kernel32.CloseHandle(job)

    def windows_process_exists(pid: int) -> bool:
        kernel32 = _kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED: it exists
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
else:
    def _job_create(pid: int) -> int:
        raise OSError("Job Objects exist only on Windows")

    def _job_active(job: int) -> bool:
        raise OSError("Job Objects exist only on Windows")

    def _job_pids(job: int) -> list[int]:
        raise OSError("Job Objects exist only on Windows")

    def _job_terminate(job: int) -> None:
        raise OSError("Job Objects exist only on Windows")

    def _job_close(job: int) -> None:
        raise OSError("Job Objects exist only on Windows")

    def windows_process_exists(pid: int) -> bool:
        raise OSError("OpenProcess exists only on Windows")
