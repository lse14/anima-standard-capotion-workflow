"""Creation of isolated, bounded issue-repair tasks."""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from .contracts import JobConfig, utc_now
from .custom_classification_resource import (
    CustomClassificationResourceError,
    freeze_custom_classification_resource,
    inspect_custom_classification_resource,
)
from .db import MAX_PAGE_SIZE, StateDatabase
from .db_jobs import MANIFEST_COLUMNS
from .db_repair_counts import MATCHING_SAMPLE, repairable_issue
from .file_progress import Report, counted, ignore_progress
from .job_config import frozen_config
from .locks import (
    DatasetLock, DatasetLockError, RetainedDatasetLocks, release_completed_dataset_lock, serialized_handoff,
)
from .nl_manual_review import ManualNlSelection
from .overlay import BaselineView, OverlayError, OverlayLayout, WorkingAnnotationView
from .path_safety import windows_key


class RepairPreparationError(ValueError):
    pass


def _parent_config(parent: object) -> JobConfig:
    try:
        return frozen_config(parent)
    except (TypeError, ValueError) as exc:
        raise RepairPreparationError("parent frozen JobConfig is invalid") from exc


@dataclass(frozen=True)
class RepairPreparationResult:
    repairJobId: str
    parentJobId: str
    targetCount: int
    datasetRoot: str
    overlayRoot: str


class RepairPreparationService:
    """Creates a new task state without copying the complete dataset again."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self._locks = RetainedDatasetLocks()

    @staticmethod
    def _job_row(repair_job_id: str, parent: object, dataset: Path) -> dict[str, object]:
        return {
            "job_id": repair_job_id,
            "config_schema_version": parent["config_schema_version"], "config_json": parent["config_json"],
            "config_hash": parent["config_hash"],
            "work_mode": parent["work_mode"], "overwrite_mode": parent["overwrite_mode"],
            "source_root": str(dataset), "output_root": parent["output_root"], "dataset_root": str(dataset),
            "dataset_root_key": windows_key(dataset), "manifest_schema_version": 1, "recursive": parent["recursive"],
            "sample_count": 0, "manifest_generated_at": None, "status": "preflighting", "current_module_id": None,
            "last_event_id": 0, "pinned": 0, "api_budget_extra": 0, "api_budget_revision": 0,
            "overlay_root": None, "commit_journal_path": None, "resume_status": None,
            "created_at": utc_now(), "started_at": None, "cancel_requested_at": None,
            "finished_at": None,
        }

    @staticmethod
    def _copy_parent_manifest(
        database: StateDatabase, parent_job_id: str, repair_job_id: str, *, report: Report = ignore_progress,
    ) -> int:
        """Copy the frozen fields in short transactions without materializing images or Python rows."""
        expected = int(database.get_job(parent_job_id)["sample_count"])
        actual = database.connection.execute(
            "SELECT COUNT(*) FROM samples WHERE job_id=?", (parent_job_id,),
        ).fetchone()[0]
        if not expected or expected != actual:
            raise RepairPreparationError("parent manifest sample count is inconsistent")
        cursor = count = 0
        report("repair_manifest", 0, expected)
        while count < expected:
            with database.transaction(immediate=True) as connection:
                added = connection.execute(
                    f"""INSERT INTO samples(job_id,{MANIFEST_COLUMNS})
                        SELECT ?,{MANIFEST_COLUMNS} FROM samples WHERE job_id=? AND sample_id>?
                        ORDER BY sample_id LIMIT 500""",
                    (repair_job_id, parent_job_id, cursor),
                ).rowcount
                if not added or count + added > expected:
                    raise RepairPreparationError("parent manifest changed while copying")
                states = connection.execute(
                    """INSERT INTO sample_state(job_id,sample_id,txt_provenance,status,updated_at)
                       SELECT job_id,sample_id,'missing',CASE in_processing_scope WHEN 1 THEN 'pending' ELSE 'skipped' END,?
                         FROM samples WHERE job_id=? AND sample_id>?""",
                    (utc_now(), repair_job_id, cursor),
                ).rowcount
                if states != added:
                    raise RepairPreparationError("repair sample state count is inconsistent")
                cursor = int(connection.execute(
                    "SELECT MAX(sample_id) FROM samples WHERE job_id=?", (repair_job_id,),
                ).fetchone()[0])
                count += added
                if count == expected:
                    connection.execute(
                        "UPDATE jobs SET sample_count=?,manifest_generated_at=? WHERE job_id=?",
                        (count, utc_now(), repair_job_id),
                    )
            report("repair_manifest", count, expected)
        return count

    @staticmethod
    def _inherit_custom_classification_resource(
        parent: object,
        config: JobConfig,
        child_layout: OverlayLayout,
    ) -> None:
        if config.classify.get("indexMode") != "custom":
            return
        parent_overlay = parent["overlay_root"]
        manifest_relative = config.classify.get("resourceManifestRelativePath")
        fingerprint = config.classify.get("resourceFingerprint")
        if not all(isinstance(value, str) and value for value in (
            parent_overlay, manifest_relative, fingerprint,
        )):
            raise RepairPreparationError("parent frozen custom classification reference is invalid")
        try:
            parent_layout = OverlayLayout.open_existing(str(parent_overlay), str(parent["job_id"]))
            inspected = inspect_custom_classification_resource(
                parent_layout.resource_path(str(manifest_relative)),
            )
            if inspected.package.fingerprint != fingerprint:
                raise CustomClassificationResourceError(
                    "parent frozen classification resource fingerprint changed"
                )
            inherited_relative, inherited = freeze_custom_classification_resource(
                child_layout, inspected,
            )
            if inherited_relative != manifest_relative or inherited.fingerprint != fingerprint:
                raise CustomClassificationResourceError(
                    "repair classification resource identity changed"
                )
        except (CustomClassificationResourceError, OSError, ValueError) as exc:
            raise RepairPreparationError(
                "parent frozen custom classification resource is invalid"
            ) from exc

    @staticmethod
    def _inherit_target_annotations(
        database: StateDatabase,
        parent: object,
        parent_job_id: str,
        repair_job_id: str,
        dataset: Path,
        child_layout: OverlayLayout,
        target_count: int,
        report: Report,
    ) -> None:
        parent_overlay = parent["overlay_root"]
        if not isinstance(parent_overlay, str) or not parent_overlay:
            raise RepairPreparationError("parent annotation overlay is unavailable")
        try:
            parent_layout = OverlayLayout.open_existing(parent_overlay, parent_job_id)
            parent_view = WorkingAnnotationView(BaselineView(dataset), parent_layout)
            rows = database.connection.execute(
                """SELECT s.sample_id,s.annotation_key
                   FROM repair_targets AS target
                   JOIN samples AS s ON s.job_id=target.repair_job_id AND s.sample_id=target.sample_id
                  WHERE target.repair_job_id=? ORDER BY s.sample_id""",
                (repair_job_id,),
            )
            for row in counted(rows, report, "repair_annotations", target_count):
                raw = parent_view.read(str(row["annotation_key"]), ".json")
                if raw is not None:
                    child_layout.write_annotation(str(row["annotation_key"]), ".json", raw)
        except (OSError, OverlayError, ValueError) as exc:
            raise RepairPreparationError("parent target annotations are unavailable") from exc

    def prepare(self, parent_job_id: str, *, report: Report = ignore_progress) -> RepairPreparationResult:
        return self._prepare(parent_job_id, report=report)

    def prepare_manual_nl(
        self,
        parent_job_id: str,
        *,
        sample_id: int | None = None,
        issue_id: str | None = None,
        confirmed: bool,
        for_manual_write: bool = False,
        manual_text: str | None = None,
        report: Report = ignore_progress,
    ) -> RepairPreparationResult:
        if not confirmed:
            raise RepairPreparationError("manual NL retry requires explicit confirmation")
        if (sample_id is None) == (issue_id is None):
            raise RepairPreparationError("manual NL retry requires exactly one sampleId or issueId")
        return self._prepare(parent_job_id, ManualNlSelection(
            issue_ids=() if issue_id is None else (issue_id,),
            sample_id=sample_id, for_manual_write=for_manual_write, manual_text=manual_text,
        ), report=report)

    def prepare_manual_nl_batch(
        self,
        parent_job_id: str,
        *,
        issue_ids: tuple[str, ...] | list[str],
        confirmed: bool,
        report: Report = ignore_progress,
    ) -> RepairPreparationResult:
        if not confirmed:
            raise RepairPreparationError("manual NL retry requires explicit confirmation")
        if (
            not 1 <= len(issue_ids) <= MAX_PAGE_SIZE
            or any(not isinstance(key, str) or not 1 <= len(key) <= 128 for key in issue_ids)
            or len(set(issue_ids)) != len(issue_ids)
        ):
            raise RepairPreparationError("manual NL retry requires a unique current-page issue selection")
        return self._prepare(parent_job_id, ManualNlSelection(issue_ids=tuple(issue_ids)), report=report)

    @staticmethod
    def _stage_targets(
        database: StateDatabase, parent_job_id: str, repair_job_id: str,
        targets: list[tuple[int, str]] | None, report: Report,
    ) -> int:
        # The child's frozen manifest preserves sample IDs, including gaps.
        database.create_repair_link(repair_job_id, parent_job_id)
        expected = len(targets) if targets is not None else database.repair_candidate_summary(parent_job_id)[0]
        report("repair_targets", 0, expected)
        if targets is None:
            staged = 0
            cursor: int | None = None
            while page := database.stage_repair_target_page(
                repair_job_id, parent_job_id, after_sample_id=cursor, limit=500,
            ):
                cursor = page[-1]
                staged += len(page)
                report("repair_targets", staged, expected)
        else:
            with database.transaction(immediate=True) as connection:
                connection.executemany(
                    "INSERT INTO repair_targets(repair_job_id,sample_id,repair_start_module) VALUES (?,?,'nl')",
                    ((repair_job_id, sample_id) for sample_id, _ in targets),
                )
                connection.executemany(
                    "INSERT INTO repair_target_issues(repair_job_id,sample_id,parent_issue_id) VALUES (?,?,?)",
                    ((repair_job_id, sample_id, issue_id) for sample_id, issue_id in targets),
                )
        count = database.count_repair_targets(repair_job_id)
        if not count or count != expected:
            raise RepairPreparationError("repair target selection changed while preparing")
        if targets is not None:
            report("repair_targets", count, expected)
        return count

    def _prepare(
        self, parent_job_id: str, manual: ManualNlSelection | None = None, *, report: Report,
    ) -> RepairPreparationResult:
        database = StateDatabase.open(self.database_path)
        layout: OverlayLayout | None = None
        acquired: DatasetLock | None = None
        inserted = retain_database = False
        repair_job_id = uuid.uuid4().hex
        try:
            parent = database.get_job(parent_job_id)
            if manual is None and parent["status"] not in {"reviewing", "failed"}:
                raise RepairPreparationError("only a reviewed or failed task can create a repair task")
            config = _parent_config(parent)
            dataset = Path(str(parent["dataset_root"]))
            database.insert_job(self._job_row(repair_job_id, parent, dataset))
            inserted = True
            acquired = DatasetLock.acquire(database, dataset, repair_job_id)
            current = database.get_job(parent_job_id)
            if any(current[key] != parent[key] for key in (
                "status", "current_module_id", "dataset_root", "overlay_root", "config_hash", "config_json",
            )):
                raise RepairPreparationError("parent task changed while acquiring the dataset")
            try:
                targets = manual.targets(database, current, config, dataset) if manual is not None else None
            except ValueError as exc:
                raise RepairPreparationError(str(exc)) from exc
            if manual is None:
                if not database.repair_candidate_summary(parent_job_id)[0]:
                    raise RepairPreparationError("task has no eligible retriable sample issues")
                invalid = database.connection.execute(
                    f"""SELECT 1 FROM issues AS i WHERE i.job_id=? AND i.sample_id IS NOT NULL
                        AND {repairable_issue("i")} AND NOT {MATCHING_SAMPLE} LIMIT 1""",
                    (parent_job_id,),
                ).fetchone()
                if invalid is not None:
                    raise RepairPreparationError("repair issue does not match the parent manifest")
            try:
                self._copy_parent_manifest(database, parent_job_id, repair_job_id, report=report)
            except RepairPreparationError:
                raise
            except (OSError, ValueError) as exc:
                raise RepairPreparationError("current formal dataset cannot produce a repair manifest") from exc
            target_count = self._stage_targets(database, parent_job_id, repair_job_id, targets, report)
            if isinstance(config.countReview, dict) and config.countReview.get("enabled") is True:
                try:
                    report("repair_evidence", 0, None)
                    database.inherit_repair_count_evidence(repair_job_id, parent_job_id, report=report)
                except ValueError as exc:
                    raise RepairPreparationError(str(exc)) from exc
            report("repair_resources", 0, None)
            layout = OverlayLayout.create(dataset, repair_job_id)
            self._inherit_custom_classification_resource(parent, config, layout)
            if manual is None or parent["overlay_root"]:
                self._inherit_target_annotations(
                    database, parent, parent_job_id, repair_job_id, dataset, layout, target_count, report,
                )
            report("repair_finalize", 0, None)
            database.set_workspace_metadata(
                repair_job_id, dataset_root=str(dataset), dataset_root_key=windows_key(dataset), overlay_root=str(layout.root),
            )
            if manual is not None and targets is not None:
                # A partial manual write must never look like a startable API retry,
                # including to a fresh process after an interrupted preparation.
                manual.seed_if_requested(database, repair_job_id, targets)
            database.set_job_status(repair_job_id, "preparing_workspace", current_module_id="workspace")
            self._locks[repair_job_id] = acquired
            retain_database = True
            return RepairPreparationResult(repair_job_id, parent_job_id, target_count, str(dataset), str(layout.root))
        except Exception:
            try:
                if layout is not None and layout.root.exists():
                    layout.discard()
                if inserted:
                    database.delete_job_control_record(repair_job_id)
            finally:
                if acquired is not None:
                    acquired.release(recovery_complete=True)
            raise
        finally:
            if not retain_database:
                database.close()

    def rollback_unstarted(self, result: RepairPreparationResult) -> None:
        """Caller holds the child's lifecycle claim and has ruled out a live pipeline."""
        child = result.repairJobId
        lock = self._locks.get(child)
        if lock is None or lock.released or lock.handle_closed or lock.dataset_root != Path(result.datasetRoot):
            raise DatasetLockError("repair task no longer owns the prepared workspace")
        database = lock.database
        job = database.get_job(child)
        claim = database.connection.execute(
            "SELECT dataset_root,lock_path FROM dataset_claims WHERE job_id=?", (child,),
        ).fetchone()
        if (
            claim is None or claim["dataset_root"] != str(lock.dataset_root) or claim["lock_path"] != str(lock.lock_path)
            or database.repair_parent_job_id(child) != result.parentJobId
            or job["status"] != "preparing_workspace" or job["current_module_id"] != "workspace"
            or job["dataset_root"] != result.datasetRoot or job["overlay_root"] != result.overlayRoot
            or job["commit_journal_path"] is not None or job["finished_at"] is not None
        ):
            raise DatasetLockError("repair task changed during startup")
        layout = OverlayLayout.open_existing(result.overlayRoot, child)
        if layout.dataset_root != lock.dataset_root or layout.journal_state() is not None:
            raise DatasetLockError("repair workspace changed during startup")
        layout.discard()
        database.delete_job_control_record(child)
        self._locks.release(child)

    def close(self) -> None:
        self._locks.close()

    def release_lock_for_history_deletion(self, job_id: str) -> bool:
        return release_completed_dataset_lock(self._locks, self.database_path, job_id)

    @serialized_handoff
    def release_lock_for_repair(self, job_id: str) -> bool:
        """Release a repair task lock while its parent is being repaired."""
        lock = self._locks.get(job_id)
        if lock is None:
            return False
        job = lock.database.get_job(job_id)
        if job["status"] not in {"reviewing", "failed", "succeeded"}:
            raise RepairPreparationError(
                "only a reviewed, failed, or succeeded task can release its lock for repair"
            )
        overlay_root = job["overlay_root"]
        if isinstance(overlay_root, str) and overlay_root:
            try:
                state = OverlayLayout.open_existing(overlay_root, job_id).journal_state()
            except Exception as exc:
                raise RepairPreparationError("task commit journal cannot be safely inspected") from exc
            if state not in {None, "committed", "rolled_back"}:
                raise RepairPreparationError("task lock cannot be released before commit journal recovery")
        self._locks.release(job_id)
        return True

    @serialized_handoff
    def restore_lock_after_repair_failure(self, job_id: str) -> None:
        """Restore a repair-owned lock after a child repair could not be prepared."""
        if job_id in self._locks:
            return
        database = StateDatabase.open(self.database_path)
        try:
            job = database.get_job(job_id)
            dataset = Path(str(job["dataset_root"]))
            self._locks[job_id] = DatasetLock.acquire(database, dataset, job_id)
        except Exception:
            database.close()
            raise
