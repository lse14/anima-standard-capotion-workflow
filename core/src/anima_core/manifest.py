from __future__ import annotations

import os
import sqlite3
import stat
import threading
import warnings
from dataclasses import dataclass
from functools import cmp_to_key, partial
from itertools import islice
from pathlib import Path
from typing import Callable, Iterator, Any, Literal

from .contracts import SampleIssue, SampleManifest, SampleRecord, utc_now
from .manifest_pool import ordered_scan, reserve_pixels, scan_limits
from .path_safety import (
    IMAGE_EXTENSIONS,
    PathSafetyError,
    annotation_key,
    assert_no_reparse_tree,
    ImageIdentityError,
    image_format,
    read_annotation_snapshot,
    stat_fingerprint,
    windows_compare,
)


# Pillow's warnings filter is process-wide on the embedded Python 3.11.
_DECODE_LOCK = threading.Lock()


class ManifestError(ValueError):
    def __init__(self, message: str, *, code: str = "manifest_invalid") -> None:
        super().__init__(message)
        self.code = code


class ManifestCancelled(ManifestError):
    """Raised when a caller cancels a manifest walk between filesystem entries."""

    def __init__(self, message: str = "manifest scan cancelled") -> None:
        super().__init__(message, code="manifest_cancelled")


@dataclass(frozen=True)
class ManifestScan:
    manifest: SampleManifest
    records: Iterator[SampleRecord]


def annotation_paths(image_path: Path) -> tuple[Path, Path]:
    """Sibling annotation paths using exactly ``annotation_key`` semantics.

    ``with_suffix("")`` followed by ``with_suffix(".txt")`` strips a second
    time for names such as ``d.va_overwatch.png``; only the final extension
    may be replaced.
    """
    return image_path.with_name(image_path.stem + ".txt"), image_path.with_name(image_path.stem + ".json")


def _image_info(path: Path, expected_format: str, identity: dict[str, int | str]) -> tuple[int, str]:
    try:
        from PIL import Image, ImageFile
        from PIL import UnidentifiedImageError
    except ImportError as exc:
        raise ManifestError("Pillow is required for image preflight") from exc
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with _DECODE_LOCK, warnings.catch_warnings(), path.open("rb") as source:
            warnings.simplefilter("error", getattr(Image, "DecompressionBombWarning", Warning))
            with Image.open(source) as image:
                actual = str(image.format or "").lower()
                expected = "jpeg" if expected_format == "jpeg" else expected_format
                if actual not in ({"jpg", "jpeg"} if expected == "jpeg" else {expected}):
                    raise ManifestError(f"image extension/format mismatch: {path}", code="image_format_mismatch")
                # Multi-frame inputs are unsupported. Never walk a long
                # animation just to reject it after decoding every frame.
                with reserve_pixels(image.width * image.height):
                    try:
                        image.seek(1)
                    except EOFError:
                        image.seek(0)
                        image.load()
                    else:
                        raise ManifestError(f"multi-frame image is not supported: {path}", code="image_multi_frame")
                    finally:
                        del image
            # Pillow requires a fresh decoder for verify(), but both checks
            # must refer to the same open file, even if its name changes.
            source.seek(0)
            with Image.open(source) as verification:
                verification.verify()
            if stat_fingerprint(os.fstat(source.fileno())) != identity:
                raise ImageIdentityError(f"image changed during scan: {path}")
    except (ManifestError, ImageIdentityError):
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError, Warning) as exc:
        raise ManifestError(f"image cannot be decoded: {path}", code="image_decode_failed") from exc
    return 1, expected


@dataclass(frozen=True)
class _ScannedSample:
    record: SampleRecord
    defect: ManifestError | None
    in_scope: bool
    identity: dict[str, int | str]
    txt_sha256: str | None
    json_sha256: str | None

    def storage_values(self) -> dict[str, object]:
        # Never reopen a pathname to complete a record that has already been validated.
        record, fingerprint = self.record, self.identity
        return {
            "sample_id": record.sampleId,
            "relative_image_path": record.relativeImagePath,
            "annotation_key": record.annotationKey,
            "source": record.source,
            "in_processing_scope": record.inProcessingScope,
            "image_format": record.imageFormat,
            "image_frame_count": record.imageFrameCount,
            "original_txt_state": record.originalTxtState,
            "original_json_state": record.originalJsonState,
            "image_file_id": fingerprint["file_id"],
            "image_size": fingerprint["size"],
            "image_mtime_ns": fingerprint["mtime_ns"],
            "original_txt_sha256": self.txt_sha256,
            "original_json_sha256": self.json_sha256,
        }


def _scan_group(
    root: Path, recursive: bool, profile: str, action: Literal["block", "skip"],
    group: list[tuple[int, tuple[Path, bool]]],
) -> tuple[list[_ScannedSample], int, int]:
    builder = ManifestBuilder(root, recursive=recursive, profile=profile, invalid_image_action=action)
    records = [builder._record(index, path, scope) for index, (path, scope) in group]
    return records, builder.annotation_files, builder.annotation_bytes


class ManifestBuilder:
    """Iterative discovery; it never builds a Python list of all paths."""

    def __init__(
        self, source_root: str | Path, *, recursive: bool, profile: str = "e621",
        invalid_image_action: Literal["block", "skip"] = "block",
    ) -> None:
        if invalid_image_action not in {"block", "skip"}:
            raise ValueError("invalid image action must be block or skip")
        self.source_root = Path(source_root)
        self.recursive = recursive
        self.profile = profile
        self.invalid_image_action = invalid_image_action
        # Bounded counters for the preflight backup/space estimate.
        self.annotation_bytes = 0
        self.annotation_files = 0
        self.image_issue_count = 0

    def _check_tree(self, cancel_check: Callable[[], bool] | None) -> None:
        def check() -> None:
            if cancel_check is not None and cancel_check():
                raise ManifestCancelled()

        check()
        assert_no_reparse_tree(self.source_root, on_entry=check if cancel_check is not None else None)

    def _iter_paths(
        self, *, cancel_check: Callable[[], bool] | None = None, ordered: bool = True,
    ) -> Iterator[tuple[Path, bool]]:
        root = self.source_root
        stack: list[tuple[Path, bool]] = [(root, True)]
        while stack:
            if cancel_check is not None and cancel_check():
                raise ManifestCancelled()
            current, is_scope = stack.pop()
            directories: list[str] = []
            images: list[str] = []
            with os.scandir(current) as entries:
                for entry in entries:
                    if cancel_check is not None and cancel_check():
                        raise ManifestCancelled()
                    if entry.is_dir(follow_symlinks=False):
                        # `_unlabeled` is where an earlier Export put images it could
                        # not label. Scanning into it would re-import those images as
                        # new samples, so it is skipped at every depth.
                        if entry.name.lower() in {".mikazuki-cache", ".anima-idg", "_unlabeled"}:
                            continue
                        directories.append(entry.name)
                        continue
                    if os.path.splitext(entry.name)[1].lower() not in IMAGE_EXTENSIONS:
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if ordered:
                        images.append(entry.name)
                    else:
                        yield Path(entry.path), is_scope
            # Keep just image names, not DirEntry metadata for every sibling.
            if ordered:
                images.sort(key=cmp_to_key(windows_compare))
                directories.sort(key=cmp_to_key(windows_compare))
                for name in images:
                    if cancel_check is not None and cancel_check():
                        raise ManifestCancelled()
                    yield current / name, is_scope
            stack.extend((current / name, is_scope and self.recursive) for name in reversed(directories))

    def _record(self, sample_id: int, path: Path, in_scope: bool) -> _ScannedSample:
        relative = os.path.relpath(path, self.source_root).replace("/", "\\")
        fmt = image_format(path)
        defect: ManifestError | None = None
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ManifestError(f"image is not a regular file: {path}")
        identity = stat_fingerprint(info)
        try:
            frames, actual_format = _image_info(path, fmt, identity)
        except ImageIdentityError as exc:
            raise ManifestError(str(exc)) from exc
        except ManifestError as exc:
            # ROADMAP.md:50/173: one unusable image is a per-sample blocking
            # issue; the scan keeps going instead of failing the whole task.
            frames, actual_format, defect = 0, fmt, exc
        processing_scope = in_scope and not (defect is not None and self.invalid_image_action == "skip")
        try:
            txt, meta = map(read_annotation_snapshot, annotation_paths(path))
        except PathSafetyError as exc:
            raise ManifestError(str(exc)) from exc
        if processing_scope:
            for annotation in (txt, meta):
                if annotation.size is not None:
                    self.annotation_bytes += annotation.size
                    self.annotation_files += 1
        record = SampleRecord(
            sampleId=sample_id,
            relativeImagePath=relative,
            annotationKey=annotation_key(relative),
            source=self.profile,  # type: ignore[arg-type]
            inProcessingScope=processing_scope,
            imageFormat=actual_format,  # type: ignore[arg-type]
            imageFrameCount=frames,
            originalTxtState=txt.state,
            originalJsonState=meta.state,
        )
        return _ScannedSample(record, defect, in_scope, identity, txt.sha256, meta.sha256)

    def iter_records(self) -> Iterator[SampleRecord]:
        for record, _ in self.iter_scan_records():
            yield record

    def iter_scan_records(self) -> Iterator[tuple[SampleRecord, ManifestError | None]]:
        """Yield every discovered sample with its per-sample image defect, if any."""
        for scanned in self._iter_scan_records_with_scope():
            yield scanned.record, scanned.defect

    def _iter_scan_records_with_scope(
        self,
        *,
        cancel_check: Callable[[], bool] | None = None,
        persisted: bool = False,
        total_files: int = 0,
    ) -> Iterator[_ScannedSample]:
        """Yield scan records together with the original scope classification."""
        if self.profile not in {"e621", "danbooru"}:
            raise ManifestError(f"unsupported profile:{self.profile}")
        self._check_tree(cancel_check)
        self.annotation_bytes = 0
        self.annotation_files = 0
        workers, pixels = scan_limits(total_files) if persisted else (1, 0)
        if workers > 1:
            def check_cancel() -> None:
                if cancel_check is not None and cancel_check():
                    raise ManifestCancelled()

            paths = enumerate(self._iter_paths(cancel_check=cancel_check), 1)
            groups = iter(lambda: list(islice(paths, 4)), [])
            read = partial(_scan_group, self.source_root, self.recursive, self.profile, self.invalid_image_action)
            results = ordered_scan(read, groups, workers, pixels, check_cancel)
            try:
                for records, files, size in results:
                    self.annotation_files += files
                    self.annotation_bytes += size
                    for scanned in records:
                        check_cancel()
                        yield scanned
            finally:
                results.close()
            return
        # scan_into has the same Windows ordinal UNIQUE constraint in samples.
        # Only stand-alone iteration needs a separate collision detector.
        collision_db = None if persisted else sqlite3.connect("")
        try:
            if collision_db is not None:
                collision_db.create_collation("WIN_ORDINAL_NOCASE", windows_compare)
                collision_db.execute("CREATE TABLE keys(value TEXT COLLATE WIN_ORDINAL_NOCASE PRIMARY KEY)")
            sample_id = 0
            for path, in_scope in self._iter_paths(cancel_check=cancel_check):
                sample_id += 1
                scanned = self._record(sample_id, path, in_scope)
                record = scanned.record
                if collision_db is not None:
                    try:
                        collision_db.execute("INSERT INTO keys(value) VALUES (?)", (record.annotationKey,))
                    except sqlite3.IntegrityError as exc:
                        raise ManifestError(f"annotationKey collision: {record.annotationKey}") from exc
                yield scanned
        finally:
            if collision_db is not None:
                collision_db.close()

    def count(self) -> int:
        return sum(1 for _ in self.iter_records())

    def count_candidate_images(self, *, cancel_check: Callable[[], bool] | None = None) -> int:
        """Count in-scope supported image files without decoding image data."""
        self._check_tree(cancel_check)
        return sum(1 for _, in_scope in self._iter_paths(cancel_check=cancel_check, ordered=False) if in_scope)

    def create_manifest(self, job_id: str) -> SampleManifest:
        return SampleManifest(jobId=job_id, recursive=self.recursive, sampleCount=self.count(), generatedAt=utc_now())

    def scan_into(
        self,
        database: Any,
        job_id: str,
        *,
        batch_size: int = 500,
        total_files: int | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> SampleManifest:
        """Decode and persist a manifest in one bounded pass.

        Callers that need both the immutable header and rows should use this
        method instead of calling ``count()`` followed by ``iter_records()``;
        that avoids decoding every image twice.
        """
        if not 1 <= batch_size <= 1_000:
            raise ValueError("manifest batch_size must be between 1 and 1000")
        if total_files is None:
            total_files = self.count_candidate_images(cancel_check=cancel_check)
        if type(total_files) is not int or total_files < 0:
            raise ValueError("manifest total_files must be a non-negative integer")
        count = 0
        checked = 0
        self.image_issue_count = 0
        batch: list[dict[str, object]] = []
        completed = False
        records = self._iter_scan_records_with_scope(
            cancel_check=cancel_check, persisted=True, total_files=total_files,
        )
        try:
            for scanned in records:
                count += 1
                record, defect = scanned.record, scanned.defect
                batch.append(scanned.storage_values())
                if defect is not None:
                    self.image_issue_count += 1
                    skipped = self.invalid_image_action == "skip"
                    database.upsert_issue(SampleIssue(
                        issueId=f"{job_id}-image-{record.sampleId}", jobId=job_id, sampleId=record.sampleId,
                        relativeImagePath=record.relativeImagePath, moduleId="workspace",  # type: ignore[arg-type]
                        code=defect.code, severity="warning" if skipped else "error", blocking=not skipped, retriable=False,
                        message=str(defect), attempt=1,
                    ))
                if len(batch) >= batch_size:
                    database.insert_samples(job_id, batch, batch_size=batch_size)
                    batch.clear()
                if scanned.in_scope:
                    checked += 1
                    if checked > total_files:
                        raise ManifestError(
                            f"supported image set changed during scan: checked {checked} of {total_files}"
                        )
                    if on_progress is not None:
                        on_progress(checked, total_files)
            if batch:
                database.insert_samples(job_id, batch, batch_size=batch_size)
            if checked != total_files:
                raise ManifestError(
                    f"supported image set changed during scan: checked {checked} of {total_files}"
                )
            generated = utc_now()
            database.connection.execute(
                "UPDATE jobs SET sample_count=?,manifest_generated_at=? WHERE job_id=?",
                (count, generated, job_id),
            )
            completed = True
            return SampleManifest(jobId=job_id, recursive=self.recursive, sampleCount=count, generatedAt=generated)
        except sqlite3.IntegrityError as exc:
            if "samples.job_id, samples.annotation_key" in str(exc):
                raise ManifestError(f"annotationKey collision in samples {count - len(batch) + 1}–{count}") from exc
            raise
        finally:
            try:
                records.close()
            finally:
                if not completed:
                    database.clear_manifest_rows(job_id)
