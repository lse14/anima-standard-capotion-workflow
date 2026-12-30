"""Serialize read/modify/publish for small, per-user desktop settings files."""
from __future__ import annotations

import hashlib
import os
import threading
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Iterator

from .path_safety import atomic_write_bytes, windows_key

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    _kernel.CreateMutexW.restype = wintypes.HANDLE
    _kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    _kernel.WaitForSingleObject.restype = wintypes.DWORD
    _kernel.ReleaseMutex.argtypes = (wintypes.HANDLE,)
    _kernel.ReleaseMutex.restype = wintypes.BOOL
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel.CloseHandle.restype = wintypes.BOOL
else:
    _local_lock = threading.RLock()


@contextmanager
def edit_document(path: Path) -> Iterator[None]:
    """Reentrant per file in a Windows session, including separate control processes."""
    if os.name != "nt":
        with _local_lock:
            yield
        return
    identity = hashlib.sha256(windows_key(path).encode("utf-8")).hexdigest()
    handle = _kernel.CreateMutexW(None, False, "Local\\AnimaSettings-" + identity)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = _kernel.WaitForSingleObject(handle, 10_000)
        if result == 0x102:  # WAIT_TIMEOUT
            raise TimeoutError("settings file is busy")
        if result not in (0, 0x80):  # WAIT_OBJECT_0, WAIT_ABANDONED
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            _kernel.ReleaseMutex(handle)
    finally:
        _kernel.CloseHandle(handle)


def serialized(method):
    """Hold the same document lock across validation and replacement, including migration."""
    @wraps(method)
    def locked(store, *args, **kwargs):
        with edit_document(store.path):
            return method(store, *args, **kwargs)
    return locked


def publish_settings(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path.absolute().parent, path.name, data)
