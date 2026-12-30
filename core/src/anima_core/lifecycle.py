from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event

from .db import StateDatabase
from .locks import DatasetLockError, RetainedDatasetLocks, remove_stale_claim_file, serialized_handoff
from .overlay import OverlayError, OverlayLayout
from .state_machine import can_discard, require_discard_confirmation


class JobOperationBusy(RuntimeError):
    """The selected task already has a lifecycle operation in progress."""


class JobOperations:
    """Serialize long lifecycle changes per job without blocking unrelated requests."""

    def __init__(self) -> None:
        self._idle = Condition()
        # Values distinguish the start gate from other lifecycle work. A
        # pending start is visible to the UI even before a worker thread exists.
        self._active: dict[str, bool] = {}
        self.closing = Event()

    @contextmanager
    def claim(
        self, job_id: str, *, starting: bool = False, cleanup_for: str | None = None,
    ) -> Iterator[None]:
        with self._idle:
            # Shutdown waits for the parent operation. It must still be able to
            # unwind its own unstarted child, without reopening the start gate.
            if cleanup_for is not None and (starting or cleanup_for not in self._active):
                raise JobOperationBusy("cleanup requires an active parent operation")
            if self.closing.is_set() and cleanup_for is None:
                raise JobOperationBusy("the application is closing")
            if job_id in self._active:
                raise JobOperationBusy("another operation is already running for this task")
            self._active[job_id] = starting
        try:
            yield
        finally:
            with self._idle:
                del self._active[job_id]
                self._idle.notify_all()

    def is_starting(self, job_id: str) -> bool:
        with self._idle:
            return self._active.get(job_id, False)

    def shutdown(self) -> None:
        with self._idle:
            self.closing.set()
            self._idle.wait_for(lambda: not self._active)


def finish_stopped_cancellation(database: StateDatabase, job_id: str) -> None:
    """Settle a cancellation only after its pipeline has stopped or exited."""
    with database.transaction(immediate=True):
        job = database.get_job(job_id)
        if job["status"] != "cancelling":
            return
        database.abandon_cancellation_work(job_id)
        if database.count_in_flight(job_id):
            # Prepared files, review applies and potentially charged requests
            # must pass through confirmed recovery with their leases intact.
            database.set_job_status(job_id, "interrupted", resume_status=job["resume_status"])
        else:
            database.settle_cancellation(job_id)


class JobLifecycleError(RuntimeError):
    pass


@dataclass(frozen=True)
class DiscardResult:
    jobId: str
    overlayDeleted: bool


@dataclass(frozen=True)
class HistoryDeletionResult:
    jobId: str
    deletedControlRecord: bool


@serialized_handoff
def _record_discard(database: StateDatabase, job_id: str, journal_state: str | None) -> None:
    with database.transaction(immediate=True):
        if database.has_repair_children(job_id):
            raise JobLifecycleError("请先删除修复子任务")
        job = database.get_job(job_id)
        if not can_discard(str(job["status"]), journal_state=journal_state):
            raise JobLifecycleError("job cannot be discarded before recovery and journal resolution")
        if RetainedDatasetLocks.owner_for(database.path, job_id) is None:
            claim = database.connection.execute(
                "SELECT lock_path FROM dataset_claims WHERE job_id=?", (job_id,),
            ).fetchone()
            if claim is not None:
                try:
                    remove_stale_claim_file(job["dataset_root"], job_id, claim["lock_path"])
                except DatasetLockError as exc:
                    raise JobLifecycleError("cannot verify or remove the task's dataset lock") from exc
        database.set_job_status(job_id, "discarded")
        database.release_dataset_claim(job_id)


class JobLifecycle:
    """Explicit user-facing lifecycle operations outside worker business logic."""

    def __init__(self, database: StateDatabase) -> None:
        self.database = database

    def ensure_delete_allowed(self, job_id: str) -> None:
        if self.database.has_repair_children(job_id):
            raise JobLifecycleError("请先删除修复子任务")

    def ensure_history_delete_allowed(self, job_id: str, *, confirmed: bool) -> None:
        if not confirmed:
            raise JobLifecycleError("completed history deletion requires explicit confirmation")
        job = self.database.get_job(job_id)
        if job["status"] not in {"succeeded", "succeeded_with_issues"}:
            raise JobLifecycleError("only a completed task history can be deleted")
        self.ensure_delete_allowed(job_id)
        overlay_value = job["overlay_root"]
        if overlay_value:
            root = Path(str(overlay_value))
            if root.exists():
                try:
                    journal_state = OverlayLayout.open_existing(root, job_id).journal_state()
                except Exception as exc:
                    raise JobLifecycleError("overlay cannot be safely inspected for history deletion") from exc
                if journal_state not in (None, "resolved", "committed", "rolled_back"):
                    raise JobLifecycleError("completed history cannot be deleted before journal resolution")
            elif job["commit_journal_path"]:
                raise JobLifecycleError("completed history has a journal pointer without a recoverable overlay")
        elif job["commit_journal_path"]:
            raise JobLifecycleError("completed history has a journal pointer without a recoverable overlay")

    def delete_history(self, job_id: str, *, confirmed: bool) -> HistoryDeletionResult:
        """Remove only a completed task's control-plane record; business files stay untouched."""
        self.ensure_history_delete_allowed(job_id, confirmed=confirmed)
        with self.database.transaction(immediate=True):
            self.ensure_history_delete_allowed(job_id, confirmed=confirmed)
            if self.database.connection.execute(
                "SELECT 1 FROM dataset_claims WHERE job_id=?", (job_id,)
            ).fetchone() is not None:
                raise JobLifecycleError("completed history cannot be deleted before dataset lock release")
            self.database.delete_job_control_record(job_id)
        return HistoryDeletionResult(job_id, True)

    def discard(self, job_id: str, *, confirmed: bool) -> DiscardResult:
        require_discard_confirmation(confirmed)
        job = self.database.get_job(job_id)
        overlay_deleted = False
        overlay_value = job["overlay_root"]
        journal_state: str | None = None
        layout: OverlayLayout | None = None
        if overlay_value:
            root = Path(str(overlay_value))
            if root.exists():
                try:
                    layout = OverlayLayout.open_existing(root, job_id)
                    journal_state = layout.journal_state()
                except Exception as exc:
                    raise JobLifecycleError("overlay cannot be safely inspected for discard") from exc
        elif job["commit_journal_path"]:
            raise JobLifecycleError("job has a journal pointer without a recoverable overlay")
        _record_discard(self.database, job_id, journal_state)
        # The overlay is unrecoverable once deleted, so it is removed only after the
        # control record is durable. A leftover directory is orphaned scratch data;
        # deleting it first would leave the job inconsistent when the commit failed.
        if layout is not None:
            # Best effort: the job is already discarded, so a leftover overlay
            # directory is harmless scratch data rather than a failed discard.
            try:
                layout.discard()
                overlay_deleted = True
            except (OSError, OverlayError):
                overlay_deleted = False
        return DiscardResult(job_id, overlay_deleted)
