"""Exercise restart lock handoffs with independent state databases."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))

from anima_core.db import StateDatabase
from anima_core.export_recommit import ExportRecommitError, ExportRecommitService
from anima_core.lifecycle import JobLifecycle
from anima_core.locks import DatasetLock, DatasetLockError, _lock_path
from anima_core.pipeline import PipelineService
from anima_core.pipeline_dispatch import PipelineError
from tests.unit import test_export_recommit, test_pipeline
from tests.unit.test_lifecycle_retention import _job


def simulate_exit(preparation, job_id):
    lock = preparation._locks.pop(job_id)
    lock.close_for_recovery()
    lock.database.close()
    preparation.close()
    return lock.lock_path


@unittest.skipUnless(os.name == "nt", "Win32 exclusive handles")
class RecoveryLocksTests(unittest.TestCase):
    def test_other_database_blocks_recovery_before_prepared_output_then_recovery_owns_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep, job, dataset = test_pipeline.PipelineTests()._interrupted_caption_job(root)
            path = simulate_exit(prep, job)
            with (closing(StateDatabase.open(root / "second.db")) as other,
                  closing(StateDatabase.open(root / "state.db")) as db,
                  closing(PipelineService(root / "state.db", install_root=ROOT / ".runtime-build")) as pipeline):
                other.insert_job(_job(job, dataset))
                with patch.object(pipeline, "_run", return_value=None):
                    with DatasetLock.acquire(other, dataset, job):
                        with self.assertRaisesRegex(PipelineError, "lock"):
                            pipeline.recover_job(job, confirmed=True)
                        self.assertEqual("prepared", db.get_sample_state(job, 1)["status"])
                        self.assertEqual("interrupted", db.get_job(job)["status"])
                    result = pipeline.recover_job(job, confirmed=True)
                    test_pipeline.PipelineTests()._wait_for_real_workers(pipeline, job)
                self.assertTrue(result["started"])
                self.assertEqual(1, result["committedPrepared"])
                self.assertTrue(path.is_file())
                with self.assertRaises(DatasetLockError):
                    with DatasetLock.acquire(other, dataset, job):
                        self.fail("second database acquired a recovered task's dataset")
                db.set_job_status(job, "failed")
                JobLifecycle(db).discard(job, confirmed=True)
                self.assertTrue(prep.release_lock_for_discard(job))
                self.assertFalse(path.exists())
                with DatasetLock.acquire(other, dataset, job):
                    pass

    def test_discard_and_completed_startup_do_not_leave_permanent_lock_files(self):
        for discard in (False, True):
            with self.subTest(discard=discard), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                prep, job, dataset = test_pipeline.PipelineTests()._interrupted_caption_job(root)
                path = simulate_exit(prep, job)
                with closing(StateDatabase.open(root / "state.db")) as db:
                    if discard:
                        JobLifecycle(db).discard(job, confirmed=True)
                    else:
                        db.connection.execute("UPDATE jobs SET status='succeeded' WHERE job_id=?", (job,))
                        with closing(PipelineService(root / "state.db", install_root=ROOT / ".runtime-build")) as pipe:
                            self.assertEqual(1, pipe.startup_recovery()["clearedDatasetClaims"])
                    self.assertFalse(path.exists())
                    db.insert_job(_job("next", dataset))
                    with DatasetLock.acquire(db, dataset, "next"):
                        pass

    def test_discard_refuses_to_clear_a_changed_lock_or_remove_the_overlay(self):
        from anima_core.lifecycle import JobLifecycleError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep, job, _ = test_pipeline.PipelineTests()._interrupted_caption_job(root)
            path = simulate_exit(prep, job)
            path.unlink()
            path.write_bytes(b"user file")
            with closing(StateDatabase.open(root / "state.db")) as db:
                with self.assertRaisesRegex(JobLifecycleError, "lock"):
                    JobLifecycle(db).discard(job, confirmed=True)
                self.assertTrue(Path(db.get_job(job)["overlay_root"]).exists())
                self.assertEqual("interrupted", db.get_job(job)["status"])
                self.assertEqual(1, db.connection.execute("SELECT count(*) FROM dataset_claims").fetchone()[0])
                self.assertEqual(b"user file", path.read_bytes())

    def test_lock_collision_or_hard_link_cannot_overwrite_unrelated_data(self):
        for linked in (False, True):
            with self.subTest(linked=linked), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset = root / "dataset"
                dataset.mkdir()
                path = _lock_path(dataset)
                original = root / "user.txt" if linked else path
                payload = (json.dumps({"schemaVersion": 1, "jobId": "task", "datasetRoot": str(dataset)}).encode()
                           if linked else b"unrelated content")
                original.write_bytes(payload)
                if linked:
                    path.hardlink_to(original)
                with closing(StateDatabase.open(root / "state.db")) as db:
                    db.insert_job(_job("task", dataset))
                    with self.assertRaises(DatasetLockError):
                        with DatasetLock.acquire(db, dataset, "task"):
                            pass
                    self.assertEqual(payload, original.read_bytes())
                    self.assertEqual(payload, path.read_bytes())
                    self.assertEqual(0, db.connection.execute("SELECT count(*) FROM dataset_claims").fetchone()[0])

    def test_recommit_must_hold_the_restarted_dataset_before_any_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fix = test_export_recommit.ExportRecommitTests()._interrupted_job(root)
            path = simulate_exit(fix.preparation, fix.job_id)
            service = ExportRecommitService(fix.database_path)
            fingerprint = service.preview(fix.job_id)["inventoryFingerprint"]
            evidence = fix.staging / "inventory" / "evidence.bin"
            with closing(StateDatabase.open(root / "second.db")) as other:
                other.insert_job(_job(fix.job_id, fix.dataset))
                with DatasetLock.acquire(other, fix.dataset, fix.job_id):
                    with self.assertRaisesRegex(ExportRecommitError, "lock"):
                        service.recommit(fix.job_id, confirmed=True, inventory_fingerprint=fingerprint)
                    self.assertEqual(b"inventory-evidence", evidence.read_bytes())
            result = service.recommit(fix.job_id, confirmed=True, inventory_fingerprint=fingerprint)
            self.assertEqual("succeeded", result["status"])
            self.assertFalse(path.exists())
            with closing(StateDatabase.open(fix.database_path)) as db:
                self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM dataset_claims").fetchone()[0])
