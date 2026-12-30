"""ZIP64 backup writer and streaming restore staging for business annotations."""
from __future__ import annotations
import hashlib
import json
import os
import sqlite3
import tempfile
import zipfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from .path_safety import (
    AnnotationTextCheck, atomic_write_stream, safe_relative_path, same_file_identity, sha256_file, windows_compare,
)
from .export_staging import replace_business_annotation
from .file_io import map_file_work
from .file_progress import Report, counted, ignore_progress
from .staging_targets import StagingTargets

class AnnotationBackupError(RuntimeError):
    pass


class BackupScopeError(AnnotationBackupError):
    """A different task's backup must never be cleared as a damaged ZIP."""


_JOB_PREFIX = b"anima-annotation-backup-v1:"


@dataclass(frozen=True)
class BackupScope:
    """Stream the same unique, ordered database keys used by the ZIP writer."""

    job_id: str
    page: Callable[[int | None], Sequence[sqlite3.Row]]
    check_baseline: bool = False

    def entries(self) -> Iterator[tuple[str, str | None]]:
        cursor = None
        while rows := self.page(cursor):
            cursor = int(rows[-1]["sample_id"])
            for row in rows:
                if row["in_processing_scope"]:
                    key = safe_relative_path(str(row["annotation_key"]))
                    for kind in ("txt", "json"):
                        # A later repair may update the parent's baseline. Only
                        # enforce the hashes during the original commit/recommit.
                        digest = row[f"original_{kind}_sha256"] if self.check_baseline else None
                        yield key + "." + kind, digest

    def keys(self) -> Iterator[str]:
        for path, _ in self.entries():
            if path.endswith(".json"):
                yield path[:-5]

    @property
    def marker(self) -> bytes:
        return _JOB_PREFIX + self.job_id.encode("utf-8")


def _manifest_entries(archive: zipfile.ZipFile, scope: BackupScope | None = None):
    """Apply the same path, metadata and uniqueness checks on verify and restore."""
    if len(archive.filelist) != len(archive.NameToInfo) or "manifest.jsonl" not in archive.NameToInfo:
        raise AnnotationBackupError("backup inventory is invalid")
    if scope and archive.comment.startswith(_JOB_PREFIX) and archive.comment != scope.marker:
        raise BackupScopeError("annotation backup belongs to a different task")
    files = 0
    expected = scope.entries() if scope else None
    # Database-backed scopes already enforce UNIQUE(job_id, annotation_key).
    # For a standalone archive, spill the full Windows name set to SQLite.
    names = nullcontext(None) if expected is not None else closing(sqlite3.connect(""))
    with archive.open("manifest.jsonl") as manifest, names as seen:
        if seen is not None:
            seen.create_collation("WIN_ORDINAL_NOCASE", windows_compare)
            seen.execute("CREATE TABLE paths(path TEXT COLLATE WIN_ORDINAL_NOCASE PRIMARY KEY) WITHOUT ROWID")
        while raw := manifest.readline(262_145):
            if len(raw) > 262_144:
                raise AnnotationBackupError("backup manifest line exceeds the path metadata limit")
            require_blank = False
            try:
                entry = json.loads(raw.decode("utf-8"))
                if not isinstance(entry, dict) or type(entry.get("exists")) is not bool:
                    raise AnnotationBackupError("backup manifest existence flag is invalid")
                if not isinstance(entry.get("path"), str):
                    raise AnnotationBackupError("backup manifest path is invalid")
                relative = safe_relative_path(entry["path"])
                if expected is not None:
                    match = next(expected, None)
                    if match is None or match[0] != relative:
                        raise BackupScopeError("annotation backup path does not match the task manifest")
                    # A null digest during commit means missing or blank, never
                    # arbitrary bytes. Restores use the archived pre-repair baseline.
                    require_blank = scope.check_baseline and match[1] is None
                    if match[1] is not None and entry.get("sha256") != match[1]:
                        raise BackupScopeError("annotation backup bytes do not match the task baseline")
                else:
                    seen.execute("INSERT INTO paths VALUES (?)", (relative,))
            except sqlite3.IntegrityError as exc:
                raise AnnotationBackupError("backup manifest repeats an annotation") from exc
            except (UnicodeError, ValueError, KeyError, TypeError, RecursionError) as exc:
                raise AnnotationBackupError("backup manifest is invalid") from exc
            if not relative.endswith((".txt", ".json")):
                raise AnnotationBackupError("backup manifest path is invalid")
            info = archive.NameToInfo.get(relative.replace("\\", "/"))
            if not entry["exists"]:
                if set(entry) != {"path", "exists"} or info is not None:
                    raise AnnotationBackupError("backup manifest absence conflicts with archive")
            else:
                if (set(entry) != {"path", "exists", "size", "mtimeNs", "sha256"}
                        or type(entry["size"]) is not int or entry["size"] < 0
                        or type(entry["mtimeNs"]) is not int or entry["mtimeNs"] < 0
                        or not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64):
                    raise AnnotationBackupError("backup manifest metadata is invalid")
                if info is None or info.file_size != entry["size"]:
                    raise AnnotationBackupError("backup archive size mismatch")
                files += 1
            yield relative, entry, info, require_blank
    if expected is not None and next(expected, None) is not None:
        raise BackupScopeError("annotation backup is incomplete for this task")
    if files + 1 != len(archive.filelist):
        raise AnnotationBackupError("backup contains unlisted files")


def _verify_entry(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, expected: str, output: BinaryIO | None = None,
    *, require_blank: bool = False,
) -> None:
    digest = hashlib.sha256()
    text = AnnotationTextCheck() if require_blank else None
    with archive.open(info) as source:
        while True:
            chunk = source.read(256 * 1024)
            if text is not None:
                try:
                    if text.nonblank(chunk):
                        raise BackupScopeError("annotation backup contains new content absent at preflight")
                except UnicodeDecodeError as exc:
                    raise BackupScopeError("annotation backup contains invalid text absent at preflight") from exc
            if not chunk:
                break
            digest.update(chunk)
            if output is not None:
                output.write(chunk)
    if digest.hexdigest() != expected:
        raise AnnotationBackupError("backup archive digest mismatch")


def verify_backup(
    backup_zip: str | Path, *, scope: BackupScope | None = None,
    report: Report = ignore_progress, samples: int | None = None,
) -> Path:
    """Run the same archive and manifest verification used before publication."""
    backup = Path(backup_zip)
    if not backup.is_file():
        raise AnnotationBackupError("backup is unavailable")
    try:
        # Close the suspended manifest before the ZIP, including on a bad
        # entry. On Windows a live exception traceback can otherwise lock it.
        with zipfile.ZipFile(backup) as archive, closing(_manifest_entries(archive, scope)) as manifest:
            # Reading every listed entry through EOF checks its ZIP CRC as well.
            total = samples * 2 if samples is not None else None
            entries = counted(manifest, report, "verifying_backup", total)
            for _, entry, info, require_blank in entries:
                if info is not None:
                    _verify_entry(archive, info, entry["sha256"], require_blank=require_blank)
    except (OSError, zipfile.BadZipFile) as exc:
        raise AnnotationBackupError("backup verification failed") from exc
    return backup


def write_backup(
    dataset_root: str | Path, backup_zip: str | Path, page: Callable[[int | None], Sequence[object]],
    *, scope: BackupScope | None = None, report: Report = ignore_progress, samples: int | None = None,
) -> Path:
    root, target = Path(dataset_root), Path(backup_zip)
    partial = target.with_suffix(target.suffix + ".partial")
    if target.exists() or partial.exists():
        raise AnnotationBackupError("backup destination already exists")
    cursor: int | None = None
    manifest_path: Path | None = None
    owned_partial: os.stat_result | None = None
    try:
        fd, temporary = tempfile.mkstemp(prefix=target.name + ".manifest.", suffix=".jsonl", dir=target.parent)
        manifest_path = Path(temporary)
        written = 0
        report("writing_backup", written, samples)
        with os.fdopen(fd, "wb") as manifest, zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            owned_partial = os.fstat(archive.fp.fileno())
            if scope:
                archive.comment = scope.marker
            while True:
                rows = page(cursor)
                if not rows:
                    break
                cursor = int(rows[-1]["sample_id"])
                for row in rows:
                    if not row["in_processing_scope"]:
                        continue
                    key = safe_relative_path(str(row["annotation_key"]))
                    for suffix in (".txt", ".json"):
                        # ZipInfo always stores "/" separators, so manifest paths use them too.
                        relative = (key + suffix).replace("\\", "/")
                        source = root / Path(relative.replace("/", os.sep))
                        entry: dict[str, object] = {"path": relative, "exists": source.is_file()}
                        if entry["exists"]:
                            metadata = source.stat()
                            entry.update({"size": metadata.st_size, "mtimeNs": metadata.st_mtime_ns, "sha256": sha256_file(source)})
                            archive.write(source, relative)
                        manifest.write((json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                    written += 1
                report("writing_backup", written, samples)
            manifest.flush()
            os.fsync(manifest.fileno())
            archive.write(manifest_path, "manifest.jsonl")
        del archive  # Release the writer’s ZIP directory before opening the verifier.
        verify_backup(partial, scope=scope, report=report, samples=written)
        if not same_file_identity(partial, owned_partial) or target.exists():
            raise AnnotationBackupError("backup destination changed during creation")
        # On Windows rename also refuses a destination created after the check.
        os.rename(partial, target)
        return target
    except Exception:
        if same_file_identity(partial, owned_partial):
            partial.unlink()
        raise
    finally:
        if manifest_path and manifest_path.exists():
            manifest_path.unlink()


def restore_to_staging(
    backup_zip: str | Path, staging_root: str | Path, *, scope: BackupScope | None = None,
    replacing: StagingTargets | None = None, report: Report = ignore_progress,
) -> int:
    """Restore exactly the ZIP manifest's business files into an existing staging tree."""
    backup, staging = Path(backup_zip), Path(staging_root)
    if not backup.is_file() or not staging.is_dir():
        raise AnnotationBackupError("restore source or staging directory is unavailable")
    if replacing is not None and scope is None:
        raise AnnotationBackupError("restoring planned replacements requires a task manifest")
    try:
        # Close the suspended manifest before the ZIP, including on a bad
        # entry. On Windows a live exception traceback can otherwise lock it.
        with zipfile.ZipFile(backup) as archive, closing(_manifest_entries(archive, scope)) as manifest:
            def restore_entry(item: tuple[str, dict, zipfile.ZipInfo | None, bool]) -> None:
                relative, entry, info, require_blank = item
                if info is None:
                    suffix = Path(relative).suffix
                    replace_business_annotation(staging, relative[:-len(suffix)], suffix, None)
                else:
                    target = atomic_write_stream(
                        staging, relative,
                        lambda handle: _verify_entry(
                            archive, info, entry["sha256"], handle, require_blank=require_blank,
                        ),
                    )
                    os.utime(target, ns=(entry["mtimeNs"], entry["mtimeNs"]))

            def entries():
                for item in manifest:
                    # A scoped manifest always pairs TXT then JSON, even for
                    # absent files. Both must validate before consuming the key.
                    if replacing is not None and item[0].endswith(".json"):
                        replacing.consume(item[0][:-5])
                    yield item

            # The main thread validates the manifest and owns its uniqueness
            # database. Each writer opens a separate, CRC-checked ZipExtFile.
            total = 2 * replacing.total if replacing is not None else None
            with closing(map_file_work(restore_entry, entries())) as work:
                return sum(1 for _ in counted(work, report, "restore_annotations", total))
    except (OSError, zipfile.BadZipFile) as exc:
        raise AnnotationBackupError("backup cannot be restored") from exc
