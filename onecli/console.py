"""Native console capabilities shared by plain output and the terminal UI."""
from __future__ import annotations

import sys
from typing import TextIO


def enable_vt(stream: TextIO) -> bool:
    """Enable ANSI output on this Windows console, preserving other flags.

    Pipes and wrappers without a native console handle cannot enable VT.
    Unix terminals already interpret these sequences.
    """
    if sys.platform != 'win32':
        return True
    if not stream.isatty():
        return False
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetConsoleMode.restype = wintypes.BOOL
    kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetConsoleMode.restype = wintypes.BOOL
    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (OSError, ValueError):
        return False
    mode = wintypes.DWORD()
    if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
        return False
    # ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING.
    return bool(kernel.SetConsoleMode(handle, mode.value | 0x0001 | 0x0004))
