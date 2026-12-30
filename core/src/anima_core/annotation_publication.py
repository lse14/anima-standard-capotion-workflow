"""Bounded JSON publication for local modules, preserving per-sample crash recovery."""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .contracts import WorkLease
from .file_io import file_pool
from .overlay import OverlayError, OverlayLayout
from .path_safety import safe_relative_path, sha256_file
from .scheduler import BoundedScheduler

_WINDOW = 16
Artifact = tuple[str, str]  # Overlay-relative path, intended SHA-256.


@dataclass(frozen=True, slots=True)
class JsonWrite:
    lease: WorkLease
    key: str
    prepare: Callable[[], Artifact]
    register: Callable[[str, str], None] | None = None
    after_publish: Callable[[], None] | None = None
    on_complete: Callable[[], None] | None = None


def recover_annotation(
    layout: OverlayLayout, row: sqlite3.Row, module: str, relative: str, digest: str,
    *, validate: Callable[[Path], bool] | None = None,
) -> bool:
    """Validate ownership and optional metadata before moving or removing any file."""
    lease = row["lease_id"]
    if (
        row["job_id"] != layout.job_id or row["current_module_id"] != module or row["status"] != "prepared"
        or not isinstance(lease, str) or not isinstance(relative, str)
        or safe_relative_path(relative) != layout.prepared_relative(module, lease, ".json")
        or row["prepared_artifact_relative_path"] != relative
        or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or row["prepared_artifact_sha256"] != digest
    ):
        raise OverlayError(f"{module} recovery metadata does not match the prepared lease")
    key = str(row["annotation_key"])
    target = layout.annotation_path(key, ".json")
    prepared = layout.resolve_prepared(relative)
    promoted = target.is_file() and sha256_file(target) == digest
    staged = prepared.is_file() and sha256_file(prepared) == digest
    if not promoted and not staged:
        return False
    if validate is not None and not validate(target if promoted else prepared):
        return False
    if promoted:
        if staged:
            prepared.unlink()
    else:
        committed = layout.commit_prepared(relative, digest, key, ".json")
        if sha256_file(committed) != digest:
            raise OverlayError(f"{module} annotation changed during recovery")
    return True


def publish_annotations(
    scheduler: BoundedScheduler, layout: OverlayLayout, writes: Sequence[JsonWrite],
    *, settled: Callable[[WorkLease], None] | None = None,
) -> None:
    """Write files outside transactions. Report only fully settled windows.

    Failure before registration leaves private files only. From registration
    through settlement the normal prepared-artifact recovery path owns both
    files that have already moved and files that are still in staging.
    """
    if not writes:
        return
    database = scheduler.database
    if database.connection.in_transaction:
        raise RuntimeError("annotation file work cannot run under a database transaction")
    owner = writes[0].lease.moduleId
    if any(w.lease.moduleId != owner or w.lease.jobId != layout.job_id or not w.lease.leaseId for w in writes):
        raise OverlayError("annotation writes do not belong to a single module and job")
    if len({w.lease.leaseId for w in writes}) != len(writes):
        raise OverlayError("duplicate annotation lease")

    try:
        _publish(scheduler, layout, writes, settled)
    except (OSError, sqlite3.OperationalError):
        # An incomplete rename or disk outage must not return a prepared
        # annotation to the work queue. Recovery checks both file locations.
        if database.get_job(layout.job_id)["current_module_id"] == owner:
            database.mark_interrupted(layout.job_id)
        raise


def _publish(
    scheduler: BoundedScheduler, layout: OverlayLayout, writes: Sequence[JsonWrite],
    settled: Callable[[WorkLease], None] | None,
) -> None:
    database = scheduler.database
    owner = writes[0].lease.moduleId

    def publish(entry: tuple[JsonWrite, Artifact]) -> None:
        write, (path, digest) = entry
        layout.commit_prepared(path, digest, write.key, ".json")
        if write.after_publish:
            write.after_publish()

    with file_pool() as pool:
        for offset in range(0, len(writes), _WINDOW):
            window = writes[offset:offset + _WINDOW]
            artifacts = list(pool.map(lambda write: write.prepare(), window))
            pairs = list(zip(window, artifacts, strict=True))
            with database.transaction(immediate=True):
                for write, (path, digest) in pairs:
                    lease = write.lease
                    row = database.get_leased_sample(
                        lease.jobId, owner, lease.sampleId, lease_id=str(lease.leaseId),
                        worker_instance_id=str(lease.workerInstanceId),
                    )
                    if (row["annotation_key"] != write.key
                            or path != layout.prepared_relative(owner, str(lease.leaseId), ".json")):
                        raise OverlayError("annotation write does not match the leased sample")
                    if write.register:
                        write.register(path, digest)
                    else:
                        scheduler.stage_prepared(lease, relative_path=path, sha256=digest)
            # Wait for the entire window before settling even one sample.
            list(pool.map(publish, pairs))
            with database.transaction(immediate=True):
                for write in window:
                    scheduler.complete(write.lease)
                    if write.on_complete:
                        write.on_complete()
            if settled is not None:
                for write in window:
                    settled(write.lease)
