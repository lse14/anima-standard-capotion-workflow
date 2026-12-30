"""Recovery ownership for the pipeline service."""

from __future__ import annotations

import threading
from pathlib import Path

from . import PROTOCOL_VERSION
from .annotation_publication import recover_annotation
from .commit_journal import classify_export_recovery, load as load_commit_journal
from .caption_overlay import CaptionOverlayWriter
from .classify_overlay import ClassifyOverlayWriter
from .count_review_overlay import CountReviewOverlayWriter
from .db import StateDatabase
from .export_recovery import recover_export_commit, recover_export_commits
from .file_progress import Report, ignore_progress
from .job_config import frozen_config
from .lifecycle import finish_stopped_cancellation
from .locks import DatasetLockError, release_export_lock, sweep_completed_claims
from .nl_overlay import NlOverlayWriter
from .ocr_results import recover_ocr_prepared
from .overlay import BaselineView, OverlayError, OverlayLayout, WorkingAnnotationView
from .path_safety import PathSafetyError, assert_no_reparse_tree, manifest_image_matches, safe_relative_path
from .pipeline_dispatch import PipelineError, _RUNTIMES
from .policy_runner import complete_recovered_policy
from .replace_overlay import ReplaceOverlayWriter
from .token_budget_overlay import TokenBudgetOverlayWriter
from .token_budget_review import TokenBudgetReviewService
from .retention import RetentionManager
from .restore_service import recover_pending_restores
from .scheduler import BoundedScheduler


def _is_unstarted_paused_summary(summary: object) -> bool:
    try:
        return (
            summary["status"] == "paused"  # type: ignore[index]
            and int(summary["completed"]) == 0  # type: ignore[index]
            and int(summary["failed"]) == 0  # type: ignore[index]
            and int(summary["skipped"]) == 0  # type: ignore[index]
            and int(summary["issue_count"]) == 0  # type: ignore[index]
            and int(summary["worker_restart_count"]) == 0  # type: ignore[index]
            and summary["started_at"] is None  # type: ignore[index]
            and summary["finished_at"] is None  # type: ignore[index]
        )
    except (KeyError, TypeError, ValueError):
        return False


class PipelineRecoveryMixin:
    """Startup, commit, fingerprint, prepared artifact, and explicit recovery."""

    @staticmethod
    def _recovery_target_status(current_module_id: object) -> str:
        if current_module_id in {None, "workspace"}:
            return "preparing_workspace"
        if current_module_id in {"count_review", "token_budget"}:
            return "reviewing"
        if current_module_id == "export":
            return "exporting"
        if current_module_id in _RUNTIMES:
            return "running"
        raise PipelineError("interrupted job has no recoverable current module")

    def startup_recovery(self) -> dict[str, int]:
        """The single backend startup entry point before any job may be resumed.

        Freezes every job an earlier process left mid-flight, sweeps dataset
        claims those jobs can no longer own, resolves persisted commit journals
        and finally prunes retained successes.
        """
        database = StateDatabase.open(self.database_path)
        try:
            interrupted = 0
            cursor: str | None = None
            while True:
                page = database.page_active_jobs(after_job_id=cursor, limit=200, include_cancelling=True)
                if not page:
                    break
                for row in page:
                    job_id_value = str(row["job_id"])
                    if str(row["status"]) == "cancelling":
                        finish_stopped_cancellation(database, job_id_value)
                        continue
                    database.mark_interrupted(job_id_value)
                    interrupted += 1
                cursor = str(page[-1]["job_id"])
            recover_pending_restores(database)
            recover_export_commits(database, cleanup=True)
            claims = sweep_completed_claims(database)
            retention = RetentionManager(database).cleanup()
        finally:
            database.close()
        return {
            "interruptedJobs": interrupted,
            "clearedDatasetClaims": claims,
            "deletedJobs": len(retention.deletedJobIds),
            "deletedOverlays": retention.deletedOverlays,
        }

    def recover_pending_commits(self) -> None:
        """Resolve journaled directory switches before workers may be started."""
        database = StateDatabase.open(self.database_path)
        try:
            recover_export_commits(database, cleanup=False)
        finally:
            database.close()

    @staticmethod
    def _verify_source_fingerprints(database: StateDatabase, job_id: str, progress: Report = ignore_progress) -> bool:
        """Compare immutable manifest image fingerprints without materializing the manifest."""
        job = database.get_job(job_id)
        source = Path(str(job["dataset_root"]))
        visited = 0

        def visit() -> None:
            nonlocal visited
            visited += 1
            if visited % 256 == 0:
                progress("recovery_scan", visited, None)

        progress("recovery_scan", 0, None)
        try:
            assert_no_reparse_tree(source, on_entry=visit)
        except (OSError, PathSafetyError):
            return False
        expected = int(job["sample_count"])
        progress("recovery_images", 0, expected)
        checked = 0
        cursor: int | None = None
        while True:
            page = database.page_samples(job_id, after_sample_id=cursor, limit=500)
            if not page:
                return checked == expected
            if checked + len(page) > expected:
                return False
            for row in page:
                try:
                    if not manifest_image_matches(source, row):
                        return False
                except (OSError, PathSafetyError):
                    return False
            cursor = int(page[-1]["sample_id"])
            checked += len(page)
            progress("recovery_images", checked, expected)

    @staticmethod
    def _recover_policy_prepared(
        database: StateDatabase, layout: OverlayLayout, job_id: str, sample_id: int,
        prepared_relative_path: str, expected_sha256: str,
    ) -> bool | str:
        row = database.get_sample_with_state(job_id, sample_id)
        if not recover_annotation(layout, row, "dropout", prepared_relative_path, expected_sha256):
            return False
        target = layout.annotation_path(str(row["annotation_key"]), ".json")
        complete_recovered_policy(database, job_id, sample_id, row["lease_id"], target, expected_sha256)
        return "settled"

    def recover_job(self, job_id: str, *, confirmed: bool) -> dict[str, object]:
        """Run the explicit recovery protocol and restart only a safe current module."""
        with self.job_operations.claim(job_id), self.file_progress.track(job_id) as progress:
            with self._lock:
                if job_id in self._threads:
                    raise PipelineError("job pipeline is already running")
            database = StateDatabase.open(self.database_path)
            reopened = False
            try:
                job = database.get_job(job_id)
                try:
                    config = frozen_config(job)
                except (ValueError, TypeError) as exc:
                    raise PipelineError(f"frozen JobConfig cannot be recovered. {exc}") from exc
                module_id = job["current_module_id"]
                resume_status = job["resume_status"]
                if not isinstance(job["overlay_root"], str) or not job["overlay_root"]:
                    raise PipelineError("interrupted job has no annotation overlay")
                layout = OverlayLayout.open_existing(str(job["overlay_root"]), job_id)
                if module_id == "export" and job["status"] == "interrupted":
                    summary = database.module_summary(job_id, "export")
                    journal = load_commit_journal(layout)
                    if summary["status"] == "completed" and journal is not None:
                        inactive = {
                            "jobId": job_id, "returnedLeases": 0, "committedPrepared": 0,
                            "repeatedPrepared": 0, "pendingApiDecisions": 0, "started": False,
                        }
                        if classify_export_recovery(journal) == "manual_recommit":
                            return {**inactive, "status": "interrupted", "recoveryKind": "export_recommit"}
                        if journal.state == "committed" and resume_status == "committing":
                            if not confirmed:
                                raise PipelineError("recovery requires explicit confirmation")
                            progress("recovery_settle", 0, None)
                            try:
                                reopened = self._recovery_locks.reopen(database, job_id, job["dataset_root"])
                                recover_export_commit(database, job, cleanup=True)
                                release_export_lock(database, job_id)
                            except (OSError, ValueError, RuntimeError) as exc:
                                raise PipelineError(f"could not finish published export. {exc}") from exc
                            return {**inactive, "status": str(database.get_job(job_id)["status"])}
                target_status = self._recovery_target_status(module_id)
                summary = next((row for row in database.module_summaries(job_id)
                                if row["module_id"] == module_id), None)
                # Count and Token Budget own both a worker queue and a human
                # review screen. Only return to review after it was entered.
                # Older review-only records may have no active queue at all.
                if target_status == "reviewing" and resume_status == "running" and summary is not None:
                    target_status = "running"
                if not isinstance(resume_status, str):
                    raise PipelineError("interrupted job has no recoverable worker state")
                # A module that finished with issues moves the job to `reviewing`
                # before the crash, so that persisted status is a legal resume target
                # for every module and not only the review-owned ones.
                allowed_resume_statuses = (
                    {"running", "reviewing"}
                    if module_id in {"count_review", "token_budget"}
                    else {target_status, "reviewing"}
                )
                if resume_status not in allowed_resume_statuses:
                    raise PipelineError("persisted recovery target is incompatible with current module")
                view = WorkingAnnotationView(BaselineView(Path(str(job["dataset_root"]))), layout)

                def report_check(phase: str, checked: int, total: int | None) -> None:
                    if self.job_operations.closing.is_set():
                        raise PipelineError("recovery stopped before settlement because the application is closing")
                    progress(phase, checked, total)

                def verify_sources() -> bool:
                    nonlocal reopened
                    try:
                        reopened = self._recovery_locks.reopen(database, job_id, job["dataset_root"])
                    except (DatasetLockError, PathSafetyError, OSError) as exc:
                        raise PipelineError(f"cannot lock workspace for recovery. {exc}") from exc
                    return self._verify_source_fingerprints(database, job_id, report_check)

                def before_settlement() -> None:
                    report_check("recovery_settle", 0, None)
                    # Only a confirmed, verified recovery may reset a review lease.
                    if module_id == "token_budget":
                        TokenBudgetReviewService(database, job_id).recover_applies(job, layout, before_scheduler=True)

                def commit_prepared(_: str, sample_id: int, relative: str, digest: str) -> bool | str:
                    state = database.get_sample_state(job_id, sample_id)
                    lease = state["lease_id"]
                    suffix = ".txt" if module_id == "caption" else ".json"
                    if (
                        state["current_module_id"] != module_id or not isinstance(lease, str)
                        or safe_relative_path(relative) != f"prepared\\{module_id}\\{lease}{suffix}"
                    ):
                        raise PipelineError("prepared output does not belong to the current module and lease")
                    if module_id == "caption":
                        return CaptionOverlayWriter.open_for_job(database, job_id).recover_prepared(job_id, sample_id, relative, digest)
                    if module_id == "classify":
                        return ClassifyOverlayWriter.open_for_job(database, job_id).recover_prepared(job_id, sample_id, relative, digest)
                    if module_id == "replace":
                        return ReplaceOverlayWriter(database, layout, job_id).recover_prepared(job_id, sample_id, relative, digest)
                    if module_id == "ocr":
                        try:
                            return recover_ocr_prepared(database, layout, job_id, sample_id, relative, digest, config.ocr)
                        except (OSError, ValueError, OverlayError) as exc:
                            raise PipelineError("OCR sidecar recovery failed validation") from exc
                    if nl_writer is not None:
                        return nl_writer.recover_for_scheduler(job_id, sample_id, relative, digest)
                    if module_id == "count_review":
                        return CountReviewOverlayWriter(database, layout, view, job_id).recover_prepared(job_id, sample_id, relative, digest)
                    if module_id == "dropout":
                        return self._recover_policy_prepared(database, layout, job_id, sample_id, relative, digest)
                    if module_id == "token_budget":
                        if state["worker_instance_id"] == "token-budget-review":
                            return TokenBudgetReviewService(database, job_id).recover_prepared_apply(
                                job,
                                layout,
                                sample_id=sample_id,
                                lease_id=str(state["lease_id"]),
                                prepared_relative_path=relative,
                                expected_sha256=digest,
                            )
                        return TokenBudgetOverlayWriter(database, layout, view, job_id).recover_prepared(job_id, sample_id, relative, digest)
                    return False

                nl_writer = NlOverlayWriter(database, layout, view, job_id) if module_id == "nl" else None
                report = BoundedScheduler(database).recover(
                    job_id, confirmed=confirmed, expected_config_hash=config.config_hash,
                    manifest_schema_version=1, protocol_version=PROTOCOL_VERSION,
                    verify_source_fingerprints=verify_sources,
                    before_settlement=before_settlement,
                    commit_prepared=commit_prepared,
                    commit_response_staged=(nl_writer.commit_staged if nl_writer is not None else None),
                )
                response: dict[str, object] = {
                    "jobId": job_id, "returnedLeases": report.returnedLeases,
                    "committedPrepared": report.committedPrepared, "repeatedPrepared": report.repeatedPrepared,
                    "pendingApiDecisions": report.pendingApiDecisions, "started": False,
                }
                if report.pendingApiDecisions:
                    if job["status"] == "cancelled_recoverable":
                        database.set_job_status(
                            job_id,
                            "interrupted",
                            current_module_id=module_id if isinstance(module_id, str) else None,
                            resume_status=resume_status,
                        )
                    response["status"] = "interrupted"
                    return response
                with self._lock:
                    module = module_id if isinstance(module_id, str) else None
                    paused = summary is not None and summary["status"] == "paused"
                    with database.transaction(immediate=True):
                        current = database.get_job(job_id)
                        if any(current[key] != job[key] for key in (
                            "status", "resume_status", "current_module_id", "config_hash",
                        )):
                            raise PipelineError("task changed during recovery")
                        if paused and module is not None:
                            # A future pause has no queue yet. All other pauses
                            # must retain the partially processed queue as-is.
                            active = "pending" if _is_unstarted_paused_summary(summary) else "running"
                            database.set_module_summary(job_id, module, status=active)
                        if job["cancel_requested_at"] is not None or job["status"] == "cancelled_recoverable":
                            database.clear_cancellation_metadata(job_id)
                        database.set_job_status(job_id, target_status, current_module_id=module, resume_status=None)
                    response["status"] = target_status
                    if target_status == "reviewing":
                        return response
                    try:
                        thread = threading.Thread(
                            target=self._thread_main, args=(job_id, target_status != "preparing_workspace"),
                            daemon=True, name=f"anima-{job_id[:12]}",
                        )
                        self._threads[job_id] = thread
                        thread.start()
                    except Exception:
                        self._threads.pop(job_id, None)
                        with database.transaction(immediate=True):
                            current = database.get_job(job_id)
                            if current["status"] == target_status and current["current_module_id"] == module:
                                if paused and module is not None:
                                    database.set_module_summary(job_id, module, status="paused")
                                database.set_job_status(
                                    job_id, "interrupted", current_module_id=module, resume_status=target_status,
                                )
                        raise
                    response["started"] = True
                    return response
            except Exception:
                if reopened:
                    self._recovery_locks.park(job_id)
                raise
            finally:
                database.close()
