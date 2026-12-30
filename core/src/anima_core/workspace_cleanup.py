"""Bounded cleanup for verified task-owned directories, after journal checks."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from .path_safety import PathSafetyError, canonicalize, long_path


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _check_directory(path: Path, expected: os.stat_result) -> None:
    current = path.lstat()
    if _is_link(current) or not stat.S_ISDIR(current.st_mode):
        raise OSError(f"task cleanup refuses a file or reparse point: {path}")
    if not os.path.samestat(current, expected):
        raise OSError(f"task directory changed before cleanup: {path}")


def _remove_directory(path: Path, expected: os.stat_result) -> None:
    _check_directory(path, expected)
    # CPython 3.11's Windows rmtree materializes every DirEntry first. Keep
    # only open iterators along the current branch, never a flat file list.
    with os.scandir(long_path(path)) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                child = path / entry.name
                _remove_directory(child, child.lstat())
            elif entry.is_file(follow_symlinks=False) and not _is_link(entry.stat(follow_symlinks=False)):
                # Unlink this name only. Hard-linked business files must never
                # be opened for writing, truncated or have attributes changed.
                os.unlink(entry.path)
            else:
                raise OSError(f"unexpected entry in task directory: {entry.path}")
    _check_directory(path, expected)
    os.rmdir(long_path(path))


def remove_owned_tree(root: Path, *, expected: os.stat_result, ignore_errors: bool = False) -> None:
    """The caller verifies task ownership and passes the original directory identity."""
    try:
        if not root.is_absolute() or root.parent == root or ".." in root.parts:
            raise OSError("task cleanup requires an absolute, non-root directory")
        # Refuse changed ancestors before descending, including Windows junctions.
        checked = canonicalize(root, must_exist=True, directory=True).value
        _remove_directory(checked, expected)
    except (OSError, PathSafetyError) as exc:
        if not ignore_errors:
            if isinstance(exc, PathSafetyError):
                raise OSError(str(exc)) from exc
            raise
