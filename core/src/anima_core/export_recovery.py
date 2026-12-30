"""Reconcile the verified Export directory switch with its control record."""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from .commit_journal import CommitJournalError, classify_export_recovery, load
from .db import StateDatabase
from .export_commit import ExportCommitCoordinator, ExportCommitError
from .export_settlement import record_published_export
from .export_summary import UNLABELED_IMAGES_CODE
from .overlay import OverlayError, OverlayLayout
from .path_safety import windows_paths_equal


_LOG = logging.getLogger(__name__)


def recover_export_commit(database: StateDatabase, row: sqlite3.Row, *, cleanup: bool) -> None:
    job_id = str(row["job_id"])
    root = Path(str(row["overlay_root"]))
    if not root.exists():
        database.clear_workspace_metadata(job_id)
        return
    layout = OverlayLayout.open_existing(root, job_id, allow_missing_dataset=True)
    if not windows_paths_equal(layout.dataset_root, row["dataset_root"]):
        raise ExportCommitError("overlay does not belong to the recorded dataset")
    journal = load(layout)
    if journal is None:
        return
    if classify_export_recovery(journal) == "manual_recommit":
        database.mark_interrupted(job_id, allow_failed=row["status"] == "failed")
        return

    result = ExportCommitCoordinator.recover(layout)
    status = row["resume_status"] if row["status"] == "interrupted" else row["status"]
    if result == "rolled_back" and status in {"exporting", "committing", "cancelling"}:
        database.set_job_status(job_id, "failed", current_module_id="export")
        return
    if result != "committed":
        return
    # A late journal write may have failed even though promotion succeeded.
    failed_after_switch = (status == "failed" and row["current_module_id"] == "export"
                           and database.module_summary(job_id, "export")["status"] == "completed")
    if status == "committing" or failed_after_switch:
        unlabeled = database.module_diagnostic_count(job_id, "export", UNLABELED_IMAGES_CODE)
        status = record_published_export(
            database, job_id, unlabeled=unlabeled, recover_failed_switch=failed_after_switch,
        )
    if cleanup and status in {"succeeded", "succeeded_with_issues"}:
        layout.discard()
        database.clear_workspace_metadata(job_id)


def recover_export_commits(database: StateDatabase, *, cleanup: bool) -> None:
    cursor = None
    while True:
        page = database.page_overlay_jobs(after_job_id=cursor, limit=200)
        if not page:
            return
        for row in page:
            cursor = str(row["job_id"])
            try:
                recover_export_commit(database, row, cleanup=cleanup)
            except (CommitJournalError, ExportCommitError, OverlayError, OSError, ValueError, KeyError):
                # Never infer successful recovery, release an active claim or
                # remove an unverified tree because a different job can start.
                _LOG.exception("Export recovery for %s requires inspection", cursor)
