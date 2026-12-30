"""Own a completed job's dataset for one explicit, recoverable backup restore."""
from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from .annotation_backup import BackupScope
from .annotation_restore import AnnotationRestoreCoordinator, AnnotationRestoreError, AnnotationRestoreResult
from .commit_journal import CommitJournalError, load, write
from .dataset_workspace import DatasetWorkspace
from .db import StateDatabase
from .directory_commit import DirectoryCommitError, SwitchIdentity, directory_id, restore_rollback
from .file_progress import Report, ignore_progress
from .locks import DatasetLock, DatasetLockError
from .overlay import OverlayError, OverlayLayout
from .path_safety import canonicalize, windows_paths_equal
from .workspace_cleanup import remove_owned_tree


_LOG = logging.getLogger(__name__)
_RECOVERY_ERRORS = (AnnotationRestoreError, CommitJournalError, DatasetLockError, DirectoryCommitError,
                    OverlayError, ValueError, OSError)


def annotation_backup_path(job_id: str, dataset: Path) -> Path | None:
    """Locate the ZIP an Export commit recorded, for both workspace layouts.

    Export writes into the dataset's workspace beside the dataset
    (``DatasetWorkspace.backup_zip``) for new overlays and into the legacy
    ``.<dataset>.anima-backups`` sibling for older ones, so both are probed.
    """
    candidates: list[Path] = []
    try:
        candidates.append(DatasetWorkspace.for_dataset(dataset, must_exist=False).backup_zip(job_id))
    except (OSError, ValueError):
        pass
    candidates.append(dataset.parent / f".{dataset.name}.anima-backups" / f"{job_id}.zip")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def annotation_restore_state(job: sqlite3.Row) -> str | None:
    """A cheap availability check only. Restore verifies the ZIP before publishing."""
    if job["status"] not in {"succeeded", "succeeded_with_issues"}:
        return None
    if job["commit_journal_path"] or job["overlay_root"]:
        return "pending"
    backup = annotation_backup_path(str(job["job_id"]), Path(job["dataset_root"]))
    return "available" if backup is not None else "missing"


def _resolve(layout: OverlayLayout, job_id: str) -> None:
    """Keep the formal dataset if promoted. Otherwise restore its exact predecessor."""
    dataset = layout.dataset_root
    workspace = DatasetWorkspace.for_dataset(dataset, must_exist=False)
    job_root = workspace.job_root(layout.job_id)
    staging, rollback = job_root / "restore-stage", job_root / "restore-rollback"
    journal = load(layout)
    if journal is not None:
        legacy_backup = dataset.parent / f".{dataset.name}.anima-backups" / f"{job_id}.zip"
        if (journal.schema_version != 1 or journal.staging_root != staging or journal.rollback_root != rollback
                or journal.backup_zip not in {workspace.backup_zip(job_id), legacy_backup}):
            raise AnnotationRestoreError("annotation restore journal does not belong to this task")
    identities = SwitchIdentity.read(layout.root)
    if identities is None:
        if journal or not dataset.is_dir() or staging.exists() or rollback.exists():
            raise AnnotationRestoreError("annotation restore is missing directory identities")
        layout.discard()
        return

    if not dataset.exists():
        if journal is None or journal.state not in {"backup_verified", "rollback_created", "rollback_required"}:
            raise AnnotationRestoreError("cannot locate the last verified dataset")
        identities.verify(rollback, identities.original)
        restore_rollback(dataset, rollback)
    current = directory_id(dataset.lstat())
    if current == identities.original and not rollback.exists():
        if journal is not None and journal.state == "committed":
            raise AnnotationRestoreError("the committed dataset changed during recovery")
        if staging.exists():
            remove_owned_tree(staging, expected=identities.verify(staging, identities.staging))
        state = "rolled_back"
    elif (current == identities.staging and not staging.exists() and journal is not None
          and journal.state in {"rollback_created", "committed"}):
        if rollback.exists():
            remove_owned_tree(rollback, expected=identities.verify(rollback, identities.original))
        state = "committed"
    else:
        raise AnnotationRestoreError("cannot verify the dataset after annotation restore")
    if journal is not None and journal.state != state:
        write(layout, replace(journal, state=state))
    layout.discard()


def restore_job(
    database: StateDatabase, job_id: str, dataset: Path, backup: Path,
    *, release_completed: Callable[[str], None], report: Report = ignore_progress,
) -> AnnotationRestoreResult:
    workspace = DatasetWorkspace.for_dataset(dataset)
    restore_id = f"restore-{job_id}"
    journal = workspace.overlay_root(restore_id) / "commit" / "journal.json"
    canonicalize(backup, must_exist=True, directory=False)
    owner = database.connection.execute(
        """SELECT c.job_id FROM dataset_claims c JOIN jobs j ON j.job_id=c.job_id
           WHERE c.dataset_root=? AND j.status IN ('succeeded','succeeded_with_issues')
             AND j.commit_journal_path IS NULL AND j.overlay_root IS NULL""", (str(dataset),),
    ).fetchone()
    if owner is not None:
        release_completed(str(owner["job_id"]))

    with DatasetLock.acquire(database, dataset, job_id, restore_journal=journal) as lock:
        try:
            layout = OverlayLayout.create(dataset, restore_id)
        except Exception:
            # No staging operation was started by this call. Never adopt an existing tree.
            lock.release(recovery_complete=True)
            raise
        try:
            scope = BackupScope(job_id, lambda cursor: database.page_samples(job_id, after_sample_id=cursor, limit=500))
            result = AnnotationRestoreCoordinator(layout, scope=scope, report=report).restore(backup)
        except Exception:
            try:
                _resolve(layout, job_id)
            except _RECOVERY_ERRORS:
                _LOG.exception("Retaining the interrupted annotation restore for %s", job_id)
            else:
                lock.release(recovery_complete=True)
            raise
        try:
            _resolve(layout, job_id)
        except _RECOVERY_ERRORS:
            # A promoted dataset is final. Retain its journal and reservation so
            # that a transient cleanup failure can be revisited at startup.
            _LOG.exception("Annotation restore cleanup is pending for %s", job_id)
            lock.close_for_recovery()
        return result


def _recover(database: StateDatabase, job_id: str, dataset: Path, pointer: str) -> None:
    workspace = DatasetWorkspace.for_dataset(dataset, must_exist=False)
    restore_id = f"restore-{job_id}"
    root = workspace.overlay_root(restore_id)
    journal = root / "commit" / "journal.json"
    if not windows_paths_equal(pointer, journal):
        raise AnnotationRestoreError("annotation restore pointer is outside the task")
    with DatasetLock.reopen_restore(database, dataset, job_id, journal):
        if not root.exists() and dataset.is_dir() and not root.parent.exists():
            return  # Reservation before creation or after successful cleanup.
        layout = OverlayLayout.open_existing(root, restore_id, allow_missing_dataset=True)
        if not windows_paths_equal(dataset, layout.dataset_root):
            raise AnnotationRestoreError("annotation restore overlay belongs to another dataset")
        _resolve(layout, job_id)


def recover_pending_restores(database: StateDatabase) -> None:
    """Run before stale successful claims are released, once at backend startup."""
    cursor = ""
    while True:
        rows = database.connection.execute(
            """SELECT job_id,dataset_root,commit_journal_path FROM jobs WHERE job_id>?
               AND status IN ('succeeded','succeeded_with_issues')
               AND overlay_root IS NULL AND commit_journal_path IS NOT NULL
               ORDER BY job_id LIMIT 100""", (cursor,),
        ).fetchall()
        if not rows:
            return
        for row in rows:
            cursor = str(row["job_id"])
            try:
                _recover(database, cursor, Path(row["dataset_root"]), str(row["commit_journal_path"]))
            except _RECOVERY_ERRORS:
                _LOG.exception("Keeping annotation restore %s locked for inspection", cursor)
