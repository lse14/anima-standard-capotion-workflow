"""A page of queue initialization must always be safe to resume."""
from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core" / "src"))

from anima_core.db import StateDatabase
from anima_core.scheduler import BoundedScheduler
from tests.unit import test_scheduler as fixtures


class Interrupted(Exception):
    pass


class ModuleTransitionTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = fixtures.SchedulerTests()._database(Path(root.name), count=5)
        self.addCleanup(self.db.close)
        self.job = "job-1"
        self.scheduler = BoundedScheduler(self.db)
        self.digest = self.db.get_job(self.job)["config_hash"]

    def test_cancel_during_reset_stops_on_that_page_and_can_resume_all_ids(self):
        fixtures.SchedulerTests._prime_predecessors(self.db, "classify")
        page = self.db.reset_next_module_page

        def cancel_after_first(*args, **kwargs):
            result = page(*args, **{**kwargs, "limit": 2})
            if result:
                with closing(StateDatabase.open(self.db.path)) as control:
                    control.begin_cancellation(self.job)
            return result

        with patch.object(self.db, "reset_next_module_page", side_effect=cancel_after_first) as observed:
            state = self.scheduler.start_module(self.job, "classify", enabled=True)
            self.assertEqual("cancelling", state)
            self.assertEqual(1, observed.call_count)
        self.assertEqual("classify", self.db.get_job(self.job)["current_module_id"])
        self.assertEqual("pending", self.db.module_summary(self.job, "classify")["status"])
        self.db.settle_cancellation(self.job)
        self.db.set_job_status(self.job, "running", current_module_id="classify")
        self.assertEqual("running", self.scheduler.start_module(self.job, "classify", enabled=True))
        leases = self.scheduler.claim_batch(self.job, "classify", "test", self.digest)
        self.assertEqual([1, 2, 3, 4, 5], [lease.sampleId for lease in leases])

    def test_pause_during_preservation_does_not_lease_undecided_rows(self):
        self.db.connection.execute("UPDATE samples SET incremental_preserve=1 WHERE sample_id < 4")
        page = self.db.skip_incremental_preserved_page

        def pause_after_first(*args, **kwargs):
            result = page(*args, **{**kwargs, "limit": 1})
            with closing(StateDatabase.open(self.db.path)) as control:
                self.assertEqual("caption", control.get_job(self.job)["current_module_id"])
                self.assertEqual([], BoundedScheduler(control).claim_batch(self.job, "caption", "early", self.digest))
                control.pause_active_module(self.job, "caption", active_status="running")
            return result

        with patch.object(self.db, "skip_incremental_preserved_page", side_effect=pause_after_first):
            self.assertEqual("paused", self.scheduler.start_module(self.job, "caption", enabled=True))
        self.assertEqual(1, self.db.module_summary(self.job, "caption")["skipped"])
        self.db.resume_paused_module(self.job, "caption", target_status="running")
        self.assertEqual("pending", self.db.module_summary(self.job, "caption")["status"])
        self.assertEqual("running", self.scheduler.start_module(self.job, "caption", enabled=True))
        self.assertEqual(3, self.db.module_summary(self.job, "caption")["skipped"])
        leases = self.scheduler.claim_batch(self.job, "caption", "test", self.digest)
        self.assertEqual([4, 5], [lease.sampleId for lease in leases])

    def test_export_failure_skip_count_is_atomic_per_page(self):
        fixtures.SchedulerTests._prime_predecessors(self.db, "export")
        self.db.connection.execute("UPDATE sample_state SET status='failed' WHERE sample_id < 4")
        page = self.db.skip_failed_samples_for_export_page

        def crash_after_first(*args, **kwargs):
            self.assertEqual([1, 2], page(*args, **{**kwargs, "limit": 2}))
            raise Interrupted()

        with patch.object(self.db, "skip_failed_samples_for_export_page", side_effect=crash_after_first):
            with self.assertRaises(Interrupted):
                self.scheduler.start_module(self.job, "export", enabled=True)
        summary = self.db.module_summary(self.job, "export")
        self.assertEqual(("pending", 2), (summary["status"], summary["skipped"]))
        self.assertEqual("export", self.db.get_job(self.job)["current_module_id"])
        self.db.mark_interrupted(self.job)
        self.assertEqual("exporting", self.db.get_job(self.job)["resume_status"])
        self.db.set_job_status(self.job, "exporting", current_module_id="export")
        self.assertEqual("running", self.scheduler.start_module(self.job, "export", enabled=True))
        self.assertEqual(3, self.db.module_summary(self.job, "export")["skipped"])
        leases = self.scheduler.claim_batch(self.job, "export", "test", self.digest)
        self.assertEqual([4, 5], [lease.sampleId for lease in leases])

    def test_failed_input_counts_as_skipped_in_the_next_module_without_changing_its_origin(self):
        fixtures.SchedulerTests._prime_predecessors(self.db, "classify")
        self.db.connection.execute("UPDATE sample_state SET status='failed' WHERE sample_id=1")
        self.db.connection.execute("UPDATE samples SET incremental_preserve=1 WHERE sample_id=2")
        self.scheduler.start_module(self.job, "classify", enabled=True)
        leases = self.scheduler.claim_batch(self.job, "classify", "test", self.digest)
        self.assertEqual([3, 4, 5], [lease.sampleId for lease in leases])
        for lease in leases:
            self.scheduler.complete(lease)
        self.scheduler.finish_module(self.job, "classify")
        summary = self.db.module_summary(self.job, "classify")
        self.assertEqual((5, 3, 2, 0), tuple(summary[k] for k in ("total", "completed", "skipped", "failed")))
        failed = self.db.get_sample_state(self.job, 1)
        self.assertEqual(("caption", "failed"), (failed["current_module_id"], failed["status"]))

    def test_skipping_a_disabled_module_durably_advances_the_recovery_cursor(self):
        for module in ("caption", "classify", "replace", "ocr", "nl"):
            self.assertEqual("skipped", self.scheduler.start_module(self.job, module, enabled=False))
        self.assertEqual("nl", self.db.get_job(self.job)["current_module_id"])
        self.db.mark_interrupted(self.job)
        self.assertEqual("running", self.db.get_job(self.job)["resume_status"])
        self.db.set_job_status(self.job, "running", current_module_id="nl")
        self.assertEqual("skipped", self.scheduler.start_module(self.job, "nl", enabled=False))
        self.assertEqual("running", self.scheduler.start_module(self.job, "count_review", enabled=True))
