from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))

from anima_core.classify_overlay import serialize_annotation_json
from anima_core.api_models import _NlManualRetryBatchBody, _NlManualRetryBody, _NlManualWriteBody
from anima_core.contracts import JobConfig, SampleIssue
from anima_core.db import StateDatabase
from anima_core.job_preflight import JobPreparationService
from anima_core.repair import RepairPreparationError, RepairPreparationService
from anima_core.scheduler import BoundedScheduler
from anima_core.pipeline import PipelineService
from anima_core.pipeline_dispatch import NlApiCredentials


class NlManualReviewTests(unittest.TestCase):
    def test_manual_api_bodies_require_confirmation_and_exact_selector(self) -> None:
        with self.assertRaises(Exception):
            _NlManualRetryBody.model_validate({"confirmed": True})
        with self.assertRaises(Exception):
            _NlManualRetryBody.model_validate({"sampleId": 1, "issueId": "x", "confirmed": True})
        with self.assertRaises(Exception):
            _NlManualWriteBody.model_validate({"sampleId": 1, "issueId": "x", "nl": "caption", "confirmed": True})
        retry = _NlManualRetryBody(issueId="x", confirmed=True)
        write = _NlManualWriteBody(issueId="x", nl="caption", confirmed=True)
        batch = _NlManualRetryBatchBody(issueIds=["x", "y"], confirmed=True)
        self.assertEqual((None, "x", True), (retry.sampleId, retry.issueId, write.confirmed))
        self.assertEqual((['x', 'y'], True), (batch.issueIds, batch.confirmed))
        with self.assertRaises(Exception):
            _NlManualRetryBatchBody(issueIds=["x", "x"], confirmed=True)

    def _fixture(
        self,
        root: Path,
        *,
        sample_count: int = 1,
        release_parent_lock: bool = True,
        ocr_enabled: bool = False,
    ) -> tuple[JobPreparationService, RepairPreparationService, StateDatabase, str]:
        dataset = root / "dataset"
        dataset.mkdir()
        for sample_id in range(1, sample_count + 1):
            name = "image" if sample_id == 1 else f"image-{sample_id}"
            Image.new("RGB", (2, 2), "white").save(dataset / f"{name}.png")
            (dataset / f"{name}.json").write_bytes(serialize_annotation_json({"nl": "", "tags": []}))
        config = JobConfig(workMode="in_place", overwriteMode="incremental", sourceRoot=str(dataset), schemaVersion=10)
        config.caption["enabled"] = config.classify["enabled"] = config.replace["enabled"] = False
        config.ocr["enabled"] = ocr_enabled
        config.countReview["enabled"] = False  # type: ignore[index]
        assert config.tokenBudget is not None
        config.tokenBudget["enabled"] = False
        config.nl.update({"apiEnabled": True, "useImage": True, "reuseOriginalNl": False, "systemPrompt": "describe"})
        preparation = JobPreparationService(root / "state.db")
        job_id = preparation.preflight(config.to_dict()).jobId
        preparation.confirm_workspace(job_id, confirmed=True, confirmed_rebuild=False)
        database = StateDatabase.open(root / "state.db")
        samples = database.page_samples(job_id, limit=sample_count)
        scheduler = BoundedScheduler(database)
        for module in ("caption", "classify", "replace", "ocr"):
            scheduler.start_module(job_id, module, enabled=False, profile="e621")
        scheduler.start_module(job_id, "nl", enabled=True, profile="e621")
        database.set_job_status(job_id, "reviewing", current_module_id="nl")
        for sample in samples:
            sample_id = int(sample["sample_id"])
            database.connection.execute(
                "UPDATE sample_state SET current_module_id='nl',status='failed',attempt=1 WHERE job_id=? AND sample_id=?",
                (job_id, sample_id),
            )
            database.upsert_issue(SampleIssue(
                issueId=f"nl-manual-{sample_id}", jobId=job_id, sampleId=sample_id,
                relativeImagePath=str(sample["relative_image_path"]), moduleId="nl", code="nl_auth_failed", severity="error",
                blocking=True, retriable=False, repairStartModule=None, message="manual review", attempt=1,
            ))
        if release_parent_lock:
            preparation.release_lock_for_repair(job_id)
        return preparation, RepairPreparationService(root / "state.db"), database, job_id

    def test_nl_batch_rejects_retriable_resolved_and_duplicate_sample_issues_without_a_child(self):
        for problem in ("retriable", "resolved", "duplicate"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                preparation, repair, db, job = self._fixture(Path(tmp), sample_count=2)
                with closing(preparation), closing(repair), closing(db):
                    if problem == "retriable":
                        db.connection.execute("UPDATE issues SET retriable=1 WHERE issue_id='nl-manual-2'")
                    elif problem == "resolved":
                        db.resolve_issue("nl-manual-2")
                    else:
                        db.connection.execute("UPDATE issues SET sample_id=1,code='second' WHERE issue_id='nl-manual-2'")
                    with self.assertRaises(RepairPreparationError):
                        repair.prepare_manual_nl_batch(job, issue_ids=["nl-manual-1", "nl-manual-2"], confirmed=True)
                    self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
                    self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM dataset_claims").fetchone()[0])

    def test_repair_rejects_damaged_manifest_or_mismatched_issue_without_leaving_a_child(self):
        for problem in ("short", "missing-target", "wrong-path", "excluded", "generic-short", "generic-path", "generic-missing"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as tmp:
                preparation, repair, db, job = self._fixture(Path(tmp), sample_count=2)
                with closing(preparation), closing(repair), closing(db):
                    if problem.startswith("generic"):
                        db.connection.execute("UPDATE issues SET retriable=1,repair_start_module='nl'")
                    if problem.endswith("short"):
                        db.connection.execute("DELETE FROM samples WHERE sample_id=2")
                    elif problem in {"missing-target", "generic-missing"}:
                        db.connection.execute("UPDATE issues SET sample_id=42 WHERE issue_id='nl-manual-1'")
                    elif problem == "excluded":
                        db.connection.execute("UPDATE samples SET in_processing_scope=0 WHERE sample_id=1")
                    else:
                        db.connection.execute("UPDATE issues SET relative_image_path='other.png' WHERE issue_id='nl-manual-1'")
                    with self.assertRaises(RepairPreparationError):
                        if problem.startswith("generic"):
                            repair.prepare(job)
                        else:
                            repair.prepare_manual_nl(job, issue_id="nl-manual-1", confirmed=True, for_manual_write=True)
                    self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
                    self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM dataset_claims").fetchone()[0])

    def test_retry_rejects_changed_image_before_copying_the_manifest(self):
        for batch in (False, True):
            with self.subTest(batch=batch), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                preparation, repair, db, job = self._fixture(root)
                with closing(preparation), closing(repair), closing(db):
                    source = root / "dataset" / "image.png"
                    changed = source.with_suffix(".other")
                    changed.write_bytes(source.read_bytes())
                    changed.replace(source)
                    with patch.object(repair, "_copy_parent_manifest", side_effect=AssertionError("manifest copied")):
                        with self.assertRaisesRegex(RepairPreparationError, "changed"):
                            if batch:
                                repair.prepare_manual_nl_batch(job, issue_ids=["nl-manual-1"], confirmed=True)
                            else:
                                repair.prepare_manual_nl(job, sample_id=1, confirmed=True)
                    self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])

    def test_batch_with_exhausted_budget_never_creates_a_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            preparation, repair, db, job = self._fixture(Path(tmp), sample_count=2)
            with closing(preparation), closing(repair), closing(db):
                policy = json.loads(db.get_job(job)["config_json"])["nl"]["apiPolicy"]
                db.set_module_diagnostic_count(job, "nl", "nl_http_attempts", severity="info", count=policy["maxHttpAttempts"])
                with self.assertRaisesRegex(RepairPreparationError, "budget"):
                    repair.prepare_manual_nl_batch(job, issue_ids=["nl-manual-1", "nl-manual-2"], confirmed=True)
                self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])

    def test_manual_seed_is_bound_to_the_exact_issue_linked_to_the_child(self):
        from anima_core.nl_manual_review import NlManualWriteService
        with tempfile.TemporaryDirectory() as tmp:
            preparation, repair, db, job = self._fixture(Path(tmp))
            with closing(preparation), closing(repair), closing(db):
                db.upsert_issue(SampleIssue(
                    issueId="another", jobId=job, sampleId=1,
                    relativeImagePath="image.png", moduleId="nl", code="nl_response_invalid", severity="error",
                    blocking=True, retriable=False, repairStartModule=None, message="different issue", attempt=1,
                ))
                child = repair.prepare_manual_nl(job, issue_id="nl-manual-1", confirmed=True, for_manual_write=True)
                write = NlManualWriteService(db, child.repairJobId)
                with self.assertRaisesRegex(ValueError, "issue"):
                    write.seed(sample_id=1, issue_id="another", nl="wrong", confirmed=True)
                result = write.seed(sample_id=1, issue_id=None, nl="checked", confirmed=True)
                self.assertEqual("nl-manual-1", result["issueId"])

    @staticmethod
    def _repair_endpoint(root, pipeline, preparation, repair, name):
        from anima_core.api_context import ControlPlaneContext
        from anima_core.api_jobs import build_jobs_router
        from anima_core.api_nl import build_nl_router

        context = ControlPlaneContext(
            database_path=root / "state.db", profile_store=None, credential_store=None, prompt_preset_store=None,
            nl_diagnostic_client=None, preparation_service=preparation, pipeline_service=pipeline, repair_service=repair,
            resource_catalog=None, device_recommendation_service=None, shutdown_token=None,
            shutdown_callback=None, native_path_picker=None,
        )
        router = build_jobs_router(context) if name == "repair" else build_nl_router(context)
        return next(route.endpoint for route in router.routes if route.path.endswith("/" + name))

    def test_repair_progress_is_visible_on_the_parent_until_start_and_clears_on_shutdown(self):
        from contextlib import contextmanager
        from fastapi import HTTPException
        for mode in ("repair", "manual-write", "shutdown"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                preparation, repair, db, job = self._fixture(root, sample_count=2, release_parent_lock=False)
                with closing(preparation), closing(repair), closing(db), closing(PipelineService(db.path)) as pipeline:
                    if mode == "repair":
                        db.connection.execute("UPDATE issues SET retriable=1,repair_start_module='nl'")
                        args = ()
                    else:
                        args = (_NlManualWriteBody(confirmed=True, sampleId=1, nl="test"),)
                    endpoint = self._repair_endpoint(root, pipeline, preparation, repair,
                                                     "repair" if mode == "repair" else "manual-write")
                    progress = pipeline.file_progress
                    track = progress.track
                    seen = []

                    @contextmanager
                    def monitor(parent_id):
                        self.assertEqual(job, parent_id)
                        with track(parent_id) as report:
                            def capture(phase, done, total):
                                report(phase, done, total)
                                seen.append((phase, done, total))
                                self.assertEqual(dict(phase=phase, checked=done, total=total), progress.snapshot(job))
                                if mode == "shutdown" and phase == "repair_manifest" and done == 2:
                                    pipeline.job_operations.closing.set()
                            yield capture

                    def check_ready(child):
                        self.assertEqual({"phase": "repair_start", "checked": 0, "total": None}, progress.snapshot(job))
                        self.assertIsNone(progress.snapshot(child))
                        self.assertEqual("preparing_workspace", db.get_job(child)["status"])

                    with patch.object(progress, "track", side_effect=monitor), patch.object(pipeline, "start", side_effect=check_ready) as start:
                        if mode == "shutdown":
                            with self.assertRaises(HTTPException) as error:
                                endpoint(job, *args)
                            self.assertEqual(409, error.exception.status_code)
                            start.assert_not_called()
                            self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
                            self.assertTrue(preparation.release_lock_for_repair(job))
                        else:
                            result = endpoint(job, *args)
                            start.assert_called_once_with(result["jobId"])
                            targets = 2 if mode == "repair" else 1
                            self.assertIn(("repair_targets", targets, targets), seen)
                            self.assertIn(("repair_annotations", targets, targets), seen)
                    self.assertIn(("repair_manifest", 2, 2), seen)
                    self.assertIsNone(progress.snapshot(job))

    def test_shutdown_cleanup_claim_requires_an_active_parent_and_an_idle_child(self):
        from anima_core.lifecycle import JobOperationBusy, JobOperations

        operations = JobOperations()
        with operations.claim("parent"):
            with operations.claim("other", starting=True):
                operations.closing.set()
                with self.assertRaises(JobOperationBusy), operations.claim("other", cleanup_for="parent"):
                    pass
                self.assertTrue(operations.is_starting("other"))
            with self.assertRaises(JobOperationBusy), operations.claim("new", starting=True, cleanup_for="parent"):
                pass
            with operations.claim("child", cleanup_for="parent"):
                self.assertFalse(operations.is_starting("child"))
        with self.assertRaises(JobOperationBusy), operations.claim("child", cleanup_for="parent"):
            pass

    def test_shutdown_during_child_start_still_releases_the_unstarted_repair(self):
        import threading
        from fastapi import HTTPException
        from anima_core.lifecycle import JobOperationBusy

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation, repair, db, job = self._fixture(root, release_parent_lock=False)
            with closing(preparation), closing(repair), closing(db), closing(PipelineService(db.path)) as pipeline:
                endpoint = self._repair_endpoint(root, pipeline, preparation, repair, "manual-write")
                operations = pipeline.job_operations
                shutdown = threading.Thread(target=pipeline.shutdown, daemon=True)
                created = []

                def close_at_start(_pipeline, child, *_):
                    created.append(Path(db.get_job(child)["overlay_root"]))
                    shutdown.start()
                    self.assertTrue(operations.closing.wait(5))
                    self.assertTrue(shutdown.is_alive())
                    with self.assertRaises(JobOperationBusy), operations.claim("unrelated"):
                        pass

                with patch("anima_core.pipeline._forced_cuda_start_gate", side_effect=close_at_start), \
                        self.assertRaises(HTTPException) as error:
                    endpoint(job, _NlManualWriteBody(confirmed=True, issueId="nl-manual-1", nl="test"))
                shutdown.join(5)
                self.assertFalse(shutdown.is_alive())
                self.assertEqual(409, error.exception.status_code)
                self.assertIsNone(pipeline.file_progress.snapshot(job))
                self.assertEqual(1, len(created))
                self.assertFalse(created[0].exists())
                self.assertEqual([job], [row[0] for row in db.connection.execute("SELECT job_id FROM jobs")])
                self.assertEqual([job], [row[0] for row in db.connection.execute("SELECT job_id FROM dataset_claims")])
                self.assertTrue(preparation.release_lock_for_repair(job))

    def test_rejected_repair_start_rolls_back_only_that_child_and_returns_the_parent_lock(self):
        from fastapi import HTTPException
        from anima_core.pipeline_dispatch import PipelineError
        for name in ("manual-retry", "manual-retry-batch", "manual-write", "repair"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                preparation, repair, db, job = self._fixture(root, release_parent_lock=False)
                with closing(preparation), closing(repair), closing(db), closing(PipelineService(root / "state.db")) as pipeline:
                    before = (root / "dataset" / "image.json").read_bytes()
                    parent_overlay = Path(db.get_job(job)["overlay_root"])
                    if name == "repair":
                        db.connection.execute("UPDATE issues SET retriable=1, repair_start_module='nl'")
                        args = ()
                    elif name == "manual-write":
                        args = (_NlManualWriteBody(confirmed=True, issueId="nl-manual-1", nl="pending"),)
                    elif name == "manual-retry-batch":
                        args = (_NlManualRetryBatchBody(confirmed=True, issueIds=["nl-manual-1"]),)
                    else:
                        args = (_NlManualRetryBody(confirmed=True, issueId="nl-manual-1"),)
                    endpoint = self._repair_endpoint(root, pipeline, preparation, repair, name)
                    created = []
                    def refused(child):
                        created.append(Path(db.get_job(child)["overlay_root"]))
                        raise PipelineError("parent handoff test")
                    with patch.object(pipeline, "start", side_effect=refused), self.assertRaises(HTTPException) as error:
                        endpoint(job, *args)
                    self.assertEqual(400, error.exception.status_code)
                    self.assertIn("parent handoff test", error.exception.detail)
                    self.assertEqual(1, len(created))
                    self.assertFalse(created[0].exists())
                    self.assertTrue(parent_overlay.is_dir())
                    self.assertEqual(before, (root / "dataset" / "image.json").read_bytes())
                    self.assertEqual([job], [row[0] for row in db.connection.execute("SELECT job_id FROM jobs")])
                    self.assertEqual([job], [row[0] for row in db.connection.execute("SELECT job_id FROM dataset_claims")])
                    self.assertTrue(preparation.release_lock_for_repair(job))

    def test_manual_retry_rejects_overlap_before_releasing_the_lock(self):
        from fastapi import HTTPException
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation, repair, db, job = self._fixture(root, release_parent_lock=False)
            with closing(preparation), closing(repair), closing(db), closing(PipelineService(root / "state.db")) as pipeline:
                endpoint = self._repair_endpoint(root, pipeline, preparation, repair, "manual-retry")
                with pipeline.job_operations.claim(job), patch.object(pipeline, "start") as start:
                    with self.assertRaises(HTTPException) as error:
                        endpoint(job, _NlManualRetryBody(confirmed=True, sampleId=1))
                self.assertEqual(409, error.exception.status_code)
                start.assert_not_called()
                self.assertEqual(1, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
                self.assertTrue(preparation.release_lock_for_repair(job))

    def test_manual_write_is_not_startable_or_recoverable_as_an_api_retry_before_seeding(self):
        from anima_core.nl_manual_review import NlManualWriteService
        from anima_core.pipeline_dispatch import PipelineError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preparation, repair, db, job = self._fixture(root, release_parent_lock=False)
            with closing(preparation), closing(repair), closing(db), closing(PipelineService(db.path)) as pipeline:
                endpoint = self._repair_endpoint(root, pipeline, preparation, repair, "manual-write")
                seen = []
                original = NlManualWriteService.seed

                def inspect_during_seed(service, **kwargs):
                    child = service.job_id
                    seen.append((db.get_job(child)["status"], db.get_sample_state(child, 1)["status"]))
                    # Simulate a crash by saving just this point in time in a separate database.
                    with closing(StateDatabase.open(root / "at-seed.db")) as at_seed:
                        db.connection.backup(at_seed.connection)
                        at_seed.mark_interrupted(child)
                        seen.append(at_seed.get_job(child)["resume_status"])
                    with closing(PipelineService(db.path)) as other, \
                            patch("threading.Thread.start", side_effect=AssertionError("worker started before the edit")):
                        with self.assertRaisesRegex(PipelineError, "only a prepared workspace"):
                            other.start(child)
                    return original(service, **kwargs)

                def start(child):
                    ready = db.get_job(child)
                    self.assertEqual(("preparing_workspace", "workspace", 1),
                                     (ready["status"], ready["current_module_id"], ready["last_event_id"]))
                    self.assertEqual("completed", db.get_sample_state(child, 1)["status"])
                    value = Path(ready["overlay_root"]) / "annotations" / "image.json"
                    self.assertEqual("verified", json.loads(value.read_text(encoding="utf8"))["nl"])

                with patch.object(NlManualWriteService, "seed", new=inspect_during_seed), \
                        patch.object(pipeline, "start", side_effect=start) as started:
                    response = endpoint(job, _NlManualWriteBody(confirmed=True, sampleId=1, nl="verified"))
                self.assertEqual([("preflighting", "pending"), "preflighting"], seen)
                started.assert_called_once_with(response["jobId"])
                self.assertIsNone(db.page_issues(job, limit=1)[0]["resolved_at"])

    def test_manual_write_seed_failure_closes_only_the_unstarted_child(self):
        from fastapi import HTTPException
        from anima_core.nl_manual_review import NlManualWriteService
        for owned in (False, True):
            with self.subTest(owned=owned), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                preparation, repair, db, job = self._fixture(root, release_parent_lock=not owned)
                with closing(preparation), closing(repair), closing(db), closing(PipelineService(root / "state.db")) as pipeline:
                    endpoint = self._repair_endpoint(root, pipeline, preparation, repair, "manual-write")
                    with patch.object(NlManualWriteService, "seed", side_effect=ValueError("seed refused")), \
                            patch.object(pipeline, "start") as start, self.assertRaises(HTTPException) as error:
                        endpoint(job, _NlManualWriteBody(confirmed=True, sampleId=1, nl="test"))
                    self.assertEqual(400, error.exception.status_code)
                    self.assertEqual("seed refused", error.exception.detail)
                    start.assert_not_called()
                    self.assertEqual([job], [row[0] for row in db.connection.execute("SELECT job_id FROM jobs")])
                    self.assertEqual([job] if owned else [], [row[0] for row in db.connection.execute("SELECT job_id FROM dataset_claims")])
                    self.assertEqual(owned, preparation.release_lock_for_repair(job))

    def test_repair_handoff_preserves_child_if_another_start_won(self):
        from fastapi import HTTPException
        from anima_core.pipeline_dispatch import PipelineError
        for changed in ("running", "advanced"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                preparation, repair, db, job = self._fixture(root, release_parent_lock=False)
                with closing(preparation), closing(repair), closing(db), closing(PipelineService(root / "state.db")) as pipeline:
                    endpoint = self._repair_endpoint(root, pipeline, preparation, repair, "manual-retry")
                    children = []
                    def raced(child):
                        children.append(child)
                        if changed == "advanced":
                            db.set_job_status(child, "running", current_module_id="nl")
                        raise PipelineError("job pipeline is already running")
                    with patch.object(pipeline, "start", side_effect=raced), \
                            patch.object(pipeline, "is_running", side_effect=lambda key: key in children and changed == "running"), \
                            self.assertRaises(HTTPException) as error:
                        endpoint(job, _NlManualRetryBody(confirmed=True, sampleId=1))
                    self.assertEqual(409, error.exception.status_code)
                    self.assertEqual(1, len(children))
                    self.assertTrue(Path(db.get_job(children[0])["overlay_root"]).is_dir())
                    self.assertEqual(children, [row[0] for row in db.connection.execute("SELECT job_id FROM dataset_claims")])
                    self.assertFalse(preparation.release_lock_for_repair(job))

    def test_manual_retry_requires_confirmation_and_exact_selector(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            preparation, repair, database, job_id = self._fixture(Path(temporary))
            try:
                with self.assertRaisesRegex(Exception, "confirmation"):
                    repair.prepare_manual_nl(job_id, sample_id=1, confirmed=False)
                with self.assertRaisesRegex(Exception, "exactly one"):
                    repair.prepare_manual_nl(job_id, sample_id=1, issue_id="nl-manual-1", confirmed=True)
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_retry_targets_nonretriable_issue_without_changing_generic_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            preparation, repair, database, job_id = self._fixture(Path(temporary))
            try:
                database.connection.execute(
                    "UPDATE jobs SET status='succeeded',current_module_id='export' WHERE job_id=?", (job_id,),
                )
                result = repair.prepare_manual_nl(job_id, issue_id="nl-manual-1", confirmed=True)
                target = database.connection.execute(
                    "SELECT sample_id,repair_start_module FROM repair_targets WHERE repair_job_id=?",
                    (result.repairJobId,),
                ).fetchone()
                self.assertEqual((1, "nl"), (target["sample_id"], target["repair_start_module"]))
                self.assertEqual(0, database.repair_candidate_summary(job_id)[0])
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_retry_batch_creates_one_child_for_multiple_issues_after_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            preparation, repair, database, job_id = self._fixture(
                Path(temporary), sample_count=2, release_parent_lock=False,
            )
            try:
                database.connection.execute(
                    "UPDATE jobs SET status='succeeded',current_module_id='export' WHERE job_id=?", (job_id,),
                )
                self.assertTrue(preparation.release_lock_for_repair(job_id))

                result = repair.prepare_manual_nl_batch(
                    job_id,
                    issue_ids=("nl-manual-1", "nl-manual-2"),
                    confirmed=True,
                )

                targets = list(database.connection.execute(
                    "SELECT sample_id,repair_start_module FROM repair_targets WHERE repair_job_id=? ORDER BY sample_id",
                    (result.repairJobId,),
                ))
                linked_issues = [row["parent_issue_id"] for row in database.connection.execute(
                    "SELECT parent_issue_id FROM repair_target_issues WHERE repair_job_id=? ORDER BY parent_issue_id",
                    (result.repairJobId,),
                )]
                self.assertEqual(2, result.targetCount)
                self.assertEqual([(1, "nl"), (2, "nl")], [(row["sample_id"], row["repair_start_module"]) for row in targets])
                self.assertEqual(["nl-manual-1", "nl-manual-2"], linked_issues)
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_retry_validates_image_config_and_api_budget_before_creating_child(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            preparation, repair, database, job_id = self._fixture(Path(temporary))
            try:
                database.set_module_diagnostic_count(job_id, "nl", "nl_http_attempts", severity="info", count=10_000)
                with self.assertRaisesRegex(Exception, "budget"):
                    repair.prepare_manual_nl(job_id, issue_id="nl-manual-1", confirmed=True)
                self.assertEqual(1, database.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_write_can_prepare_a_child_when_the_image_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preparation, repair, database, job_id = self._fixture(root)
            try:
                (root / "dataset" / "image.png").unlink()
                result = repair.prepare_manual_nl(
                    job_id, issue_id="nl-manual-1", confirmed=True, for_manual_write=True,
                )
                self.assertEqual(1, result.targetCount)
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_write_rejects_oversize_text_and_records_audit_after_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            preparation, repair, database, job_id = self._fixture(Path(temporary))
            try:
                result = repair.prepare_manual_nl(job_id, issue_id="nl-manual-1", confirmed=True)
                from anima_core.nl_manual_review import NlManualWriteService

                service = NlManualWriteService(database, result.repairJobId)
                with self.assertRaisesRegex(Exception, "16 KiB"):
                    service.seed(sample_id=1, issue_id="nl-manual-1", nl="x" * 16_385, confirmed=True)
                with self.assertRaisesRegex(Exception, "blank"):
                    service.seed(sample_id=1, issue_id="nl-manual-1", nl=" \t", confirmed=True)
                result = service.seed(sample_id=1, issue_id="nl-manual-1", nl="manual caption", confirmed=True)
                self.assertEqual(1, result["sampleId"])
                job = database.get_job(result["jobId"])
                overlay_json = Path(str(job["overlay_root"])) / "annotations" / "image.json"
                self.assertEqual("manual caption", json.loads(overlay_json.read_text(encoding="utf-8"))["nl"])
                issue = database.connection.execute("SELECT resolved_at FROM issues WHERE issue_id=?", ("nl-manual-1",)).fetchone()
                self.assertIsNone(issue["resolved_at"])
                state = database.get_sample_state(result["jobId"], 1)
                self.assertEqual(("nl", "completed"), (state["current_module_id"], state["status"]))
                event = database.connection.execute("SELECT message,sample_id,issue_code FROM event_ring WHERE job_id=? ORDER BY event_id DESC LIMIT 1", (result["jobId"],)).fetchone()
                self.assertEqual((1, "nl_auth_failed"), (event["sample_id"], event["issue_code"]))
                self.assertIn("sha256", str(event["message"]))
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_write_child_runs_downstream_and_only_then_resolves_parent_issue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preparation, repair, database, job_id = self._fixture(root)
            try:
                result = repair.prepare_manual_nl(job_id, issue_id="nl-manual-1", confirmed=True)
                from anima_core.nl_manual_review import NlManualWriteService

                NlManualWriteService(database, result.repairJobId).seed(
                    sample_id=1, issue_id="nl-manual-1", nl="manual caption", confirmed=True,
                )
                pipeline = PipelineService(root / "state.db")
                with patch.object(pipeline, "_nl_credentials", return_value=NlApiCredentials("https://example.test", "model", "secret", None)):
                    pipeline.start(result.repairJobId)
                    for _ in range(100):
                        if not pipeline.is_running(result.repairJobId):
                            break
                        time.sleep(0.02)
                    pipeline.close()
                child = database.get_job(result.repairJobId)
                self.assertEqual("succeeded", child["status"])
                parent_issue = database.connection.execute(
                    "SELECT resolved_at FROM issues WHERE issue_id='nl-manual-1'",
                ).fetchone()
                self.assertIsNotNone(parent_issue["resolved_at"])
            finally:
                database.close()
                repair.close()
                preparation.close()

    def test_manual_nl_child_with_no_ocr_targets_does_not_initialize_ocr_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            preparation, repair, database, parent_id = self._fixture(root, ocr_enabled=True)
            pipeline = PipelineService(root / "state.db", install_root=ROOT / ".runtime-build")
            try:
                result = repair.prepare_manual_nl(parent_id, issue_id="nl-manual-1", confirmed=True)
                calls: list[str] = []

                def run_module(_database, scheduler, job_id, module_id, _config):
                    calls.append(module_id)
                    if module_id == "nl":
                        return "paused"
                    return scheduler.finish_module(job_id, module_id)

                pipeline._run_active_module = run_module  # type: ignore[method-assign]
                pipeline._run(result.repairJobId)

                self.assertNotIn("ocr", calls)
                self.assertIn("nl", calls)
                self.assertEqual(0, database.module_summary(result.repairJobId, "ocr")["total"])
            finally:
                pipeline.close()
                database.close()
                repair.close()
                preparation.close()


if __name__ == "__main__":
    unittest.main()
