from __future__ import annotations

import os
import shutil
import stat
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .file_io import map_file_work
from .file_progress import Report, ignore_progress
from .path_safety import assert_no_reparse_tree, ensure_within, same_file_identity, validate_source_output
from .workspace_cleanup import remove_owned_tree


@dataclass(frozen=True)
class CopyProgress:
    files: int
    bytes: int
    currentRelativePath: str


@dataclass(frozen=True)
class CopyResult:
    datasetRoot: Path
    files: int
    bytes: int
    copied: bool


@dataclass(frozen=True)
class _CopyEntry:
    source: Path
    destination: Path
    directory: bool


def _copy_entries(source: Path, staging: Path) -> Iterator[_CopyEntry]:
    """Create directories in preorder and emit metadata work in postorder."""
    stack = [(source, staging, os.scandir(source))]
    try:
        while stack:
            folder, destination, entries = stack[-1]
            try:
                entry = next(entries)
            except StopIteration:
                entries.close()
                stack.pop()
                yield _CopyEntry(folder, destination, True)
                continue
            path = Path(entry.path)
            target = destination / entry.name
            if getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0) & 0x400:
                raise OSError(f"reparse point in source {path}")
            if entry.is_dir(follow_symlinks=False):
                target.mkdir()
                stack.append((path, target, os.scandir(path)))
            elif entry.is_file(follow_symlinks=False):
                yield _CopyEntry(path, target, False)
            else:
                raise OSError(f"unsupported filesystem entry {path}")
    finally:
        for _, _, entries in reversed(stack):
            entries.close()


def _copy_file(item: _CopyEntry) -> tuple[_CopyEntry, int]:
    if item.directory:
        return item, 0
    source, target = item.source, item.destination
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or getattr(before, "st_file_attributes", 0) & 0x400:
        raise OSError(f"source image or file changed {source}")
    if os.path.lexists(target):
        raise FileExistsError(f"copy destination already exists {target}")
    shutil.copy2(source, target)
    copied = target.lstat()
    if (not stat.S_ISREG(copied.st_mode) or getattr(copied, "st_file_attributes", 0) & 0x400
            or copied.st_size != before.st_size or os.path.samestat(before, copied)):
        raise OSError(f"incomplete or unsafe dataset copy of {source}")
    return item, copied.st_size


def _copy_tree(
    source: Path, staging: Path, report: Callable[[CopyProgress], None] | None, progress: Report,
) -> tuple[int, int]:
    files = total_bytes = 0
    progress("workspace_copy", 0, None)
    # No more than four simultaneous file copies and sixteen queued entries.
    # Closing the iterator joins writers before the caller can remove the stage.
    with closing(_copy_entries(source, staging)) as entries, closing(map_file_work(_copy_file, entries, mixed_sizes=True)) as copied:
        for item, size in copied:
            if item.directory:
                shutil.copystat(item.source, item.destination, follow_symlinks=False)
                continue
            files += 1
            total_bytes += size
            if report:
                report(CopyProgress(files, total_bytes, os.path.relpath(item.source, source)))
            if files % 256 == 0:
                progress("workspace_copy", files, None)
    if files % 256:
        progress("workspace_copy", files, None)
    return files, total_bytes


def _publish_copy(staging: Path, identity: os.stat_result, output: Path) -> None:
    # Windows can briefly deny a directory rename after the last file closes.
    for attempt in range(10):
        if not same_file_identity(staging, identity) or output.exists() or output.is_symlink():
            raise FileExistsError("copy staging or destination changed before publication")
        try:
            os.replace(staging, output)
            return
        except PermissionError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32} or attempt == 9:
                raise
            time.sleep(0.2)


def prepare_dataset(
    source_root: str | Path,
    output_root: str | Path | None,
    work_mode: str,
    job_id: str,
    report: Callable[[CopyProgress], None] | None = None,
    *,
    verify_source: Callable[[], None] | None = None,
    verify_copy: Callable[[Path], None] | None = None,
    progress: Report = ignore_progress,
) -> CopyResult:
    source, output = validate_source_output(source_root, output_root, work_mode)
    visited = 0

    def visit() -> None:
        nonlocal visited
        visited += 1
        if visited % 256 == 0:
            progress("workspace_scan", visited, None)

    progress("workspace_scan", 0, None)
    assert_no_reparse_tree(source.value, on_entry=visit)
    if verify_source:
        verify_source()
    if work_mode == "in_place":
        return CopyResult(source.value, 0, 0, False)
    assert output is not None
    safe_job = "".join(character for character in job_id if character.isalnum() or character in "-_")
    if not safe_job or safe_job != job_id:
        raise ValueError("unsafe jobId")
    staging = output.value.parent / f".{output.value.name}.anima-copy-{safe_job}"
    ensure_within(output.value.parent, staging)
    discarded_path = output.value.with_name(output.value.name + ".anima-empty")
    # A matching name does not establish ownership; it may even be the source.
    if staging.exists() or staging.is_symlink():
        raise FileExistsError(f"copy staging already exists: {staging}")
    if discarded_path.exists() or discarded_path.is_symlink():
        raise FileExistsError(f"copy placeholder already exists: {discarded_path}")
    staging.mkdir()
    staging_identity = staging.lstat()
    moved_output: os.stat_result | None = None
    try:
        files, total_bytes = _copy_tree(source.value, staging, report, progress)
        if verify_copy:
            verify_copy(staging)
        if discarded_path.exists() or discarded_path.is_symlink():
            raise FileExistsError(f"copy placeholder already exists: {discarded_path}")
        if output.value.exists():
            output_identity = output.value.lstat()
            if any(output.value.iterdir()):
                raise OSError("output changed and is no longer empty")
            # Move the emptied placeholder aside instead of deleting it, so the
            # publish step below is a single atomic rename. A crash between an
            # rmdir and the replace would otherwise leave no output directory and
            # a stranded staging tree that blocks every later attempt.
            # rename refuses an existing destination on Windows, including a
            # conflict created after the check above.
            os.rename(output.value, discarded_path)
            moved_output = output_identity
        _publish_copy(staging, staging_identity, output.value)
        if same_file_identity(discarded_path, moved_output):
            discarded_path.rmdir()
    except Exception:
        if not output.value.exists() and same_file_identity(discarded_path, moved_output):
            os.rename(discarded_path, output.value)
        if same_file_identity(staging, staging_identity):
            remove_owned_tree(staging, expected=staging_identity, ignore_errors=True)
        raise
    return CopyResult(output.value, files, total_bytes, True)
