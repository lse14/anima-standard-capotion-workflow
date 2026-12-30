"""Directory-level restoration of a module-6 ZIP64 original-annotation backup."""
from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from .annotation_backup import AnnotationBackupError, BackupScope, restore_to_staging
from .dataset_workspace import DatasetWorkspace
from .commit_journal import CommitJournal, write as write_journal
from .directory_commit import DirectoryCommitError, SwitchIdentity, directory_id, restore_rollback
from .export_staging import create_hardlink_staging, reveal_staging
from .file_progress import Report, ignore_progress
from .overlay import OverlayLayout
from .path_safety import replace_with_sharing_retry, same_file_identity
from .staging_targets import StagingTargets
from .workspace_cleanup import remove_owned_tree


class AnnotationRestoreError(RuntimeError):
    pass


@dataclass(frozen=True)
class AnnotationRestoreResult:
    restored: int
    backupZip: Path


class AnnotationRestoreCoordinator:
    """Explicit user restoration; it never modifies a formal dataset in place."""

    def __init__(
        self, layout: OverlayLayout, *, scope: BackupScope | None = None, report: Report = ignore_progress,
    ) -> None:
        self.layout = layout
        self.report = report
        self.scope = scope

    def restore(self, backup_zip: str | Path) -> AnnotationRestoreResult:
        dataset = self.layout.dataset_root
        backup = Path(backup_zip)
        if not dataset.is_dir() or not backup.is_file():
            raise AnnotationRestoreError("dataset or annotation backup is unavailable")
        token = self.layout.job_id.replace("-", "")[:24]
        if DatasetWorkspace.is_new_overlay(self.layout.root, dataset, self.layout.job_id):
            workspace = DatasetWorkspace.for_dataset(dataset)
            staging = workspace.job_root(self.layout.job_id) / "restore-stage"
            rollback = workspace.job_root(self.layout.job_id) / "restore-rollback"
        else:
            parent = dataset.parent
            staging = parent / f".{dataset.name}.anima-restore-stage-{token}"
            rollback = parent / f".{dataset.name}.anima-restore-rollback-{token}"
        if staging.exists() or rollback.exists():
            raise AnnotationRestoreError("annotation restore workspace already exists")
        dataset_identity = dataset.lstat()
        staging_identity = None
        promoted = False

        def record_staging(info: os.stat_result) -> None:
            nonlocal staging_identity
            staging_identity = info
            SwitchIdentity(directory_id(dataset_identity), directory_id(info)).write(self.layout.root)

        try:
            self.report("restore_copy", 0, None)
            targets = StagingTargets(self.scope.keys()) if self.scope else nullcontext(None)
            with targets as replacing:
                staging = create_hardlink_staging(
                    dataset, staging, on_created=record_staging, replacing=replacing,
                    report=lambda _phase, done, total: self.report("restore_copy", done, total),
                )
                self.report("restore_annotations", 0, 2 * replacing.total if replacing else None)
                restored = restore_to_staging(
                    backup, staging, scope=self.scope, replacing=replacing, report=self.report,
                )
            self.report("restore_switch", 0, None)
            journal = CommitJournal(self.layout.job_id, "prepared", dataset, staging, rollback, backup)
            write_journal(self.layout, journal)
            write_journal(self.layout, CommitJournal(self.layout.job_id, "backup_verified", dataset, staging, rollback, backup))
            if not same_file_identity(dataset, dataset_identity) or not same_file_identity(staging, staging_identity):
                raise AnnotationRestoreError("dataset or staging directory changed before restore")
            replace_with_sharing_retry(dataset, rollback)
            write_journal(self.layout, CommitJournal(self.layout.job_id, "rollback_created", dataset, staging, rollback, backup))
            if not same_file_identity(rollback, dataset_identity) or not same_file_identity(staging, staging_identity):
                raise AnnotationRestoreError("rollback or staging directory changed during restore")
            reveal_staging(staging)
            replace_with_sharing_retry(staging, dataset)
            promoted = True
            write_journal(self.layout, CommitJournal(self.layout.job_id, "committed", dataset, staging, rollback, backup))
            if not same_file_identity(dataset, staging_identity):
                raise AnnotationRestoreError("restored dataset is unavailable")
            self.report("restore_cleanup", 0, None)
            if same_file_identity(rollback, dataset_identity):
                remove_owned_tree(rollback, expected=dataset_identity, ignore_errors=True)
            return AnnotationRestoreResult(restored, backup)
        except Exception as exc:
            if promoted and same_file_identity(dataset, staging_identity) and same_file_identity(rollback, dataset_identity):
                # The switch succeeded. The owning service verifies both IDs and
                # completes the pending journal before releasing the reservation.
                return AnnotationRestoreResult(restored, backup)
            try:
                if not dataset.exists() and same_file_identity(rollback, dataset_identity):
                    restore_rollback(dataset, rollback)
            except (DirectoryCommitError, OSError):
                pass
            # A stale staging tree would block retries. Keep it only while
            # the dataset itself still needs rebuilding from the rollback.
            if dataset.is_dir() and same_file_identity(staging, staging_identity):
                remove_owned_tree(staging, expected=staging_identity, ignore_errors=True)
            if isinstance(exc, AnnotationBackupError):
                raise AnnotationRestoreError(str(exc)) from exc
            raise AnnotationRestoreError("annotation restore failed") from exc
