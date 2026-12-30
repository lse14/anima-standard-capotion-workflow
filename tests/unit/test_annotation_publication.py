"""File visibility, lease ownership and recovery at the boundaries of a local batch."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core/src"), str(ROOT / "tests/unit")]

from anima_core.count_review_service import CountReviewService
from anima_core.overlay import OverlayLayout
from test_count_review import CountReviewFixture, MATRIX


class AnnotationPublicationTests(unittest.TestCase):
    def _fixture(self, count=8):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        fixture = CountReviewFixture(Path(directory.name), MATRIX[:1] * count)
        self.addCleanup(fixture.close)
        self.assertEqual(0, CountReviewService(fixture.database, "job-review").initialize().pending)
        return fixture

    def test_count_review_file_work_is_bounded_and_sql_is_grouped(self):
        fixture = self._fixture(33)
        db = fixture.database
        statements = []
        io_lock = threading.Lock()
        active = peak = 0
        threads = set()
        original = OverlayLayout.write_prepared

        def observe(layout, *args, **kwargs):
            nonlocal active, peak
            with io_lock:
                active += 1
                peak = max(peak, active)
                threads.add(threading.get_ident())
            try:
                self.assertFalse(db.connection.in_transaction)
                time.sleep(.005)
                return original(layout, *args, **kwargs)
            finally:
                with io_lock:
                    active -= 1

        db.connection.set_trace_callback(statements.append)
        with patch.object(OverlayLayout, "write_prepared", observe):
            self.assertEqual("completed", fixture.runner().run())
        db.connection.set_trace_callback(None)
        self.assertLessEqual(peak, 4)
        self.assertGreater(peak, 1)
        self.assertNotIn(threading.get_ident(), threads)
        self.assertLess(sum(x == "COMMIT" for x in statements), 20)
        self.assertEqual(33, db.module_summary("job-review", "count_review")["completed"])
        for i in range(1, 34):
            self.assertEqual("solo", json.loads(fixture.view.read(f"sample-{i}", ".json"))["count"])

    def test_lost_last_lease_does_not_publish_the_first_item(self):
        fixture = self._fixture()
        db = fixture.database
        original = db.stage_prepared_artifact

        def inject(*args, **kwargs):
            if args[1] == 8:
                kwargs["lease_id"] = "stale"
            return original(*args, **kwargs)

        with patch.object(db, "stage_prepared_artifact", inject), self.assertRaises(ValueError):
            fixture.runner().run()
        self.assertEqual(0, db.module_summary("job-review", "count_review")["completed"])
        for i in range(1, 9):
            self.assertEqual("leased", db.get_sample_state("job-review", i)["status"])
            self.assertFalse(fixture.layout.annotation_path(f"sample-{i}", ".json").exists())

    def test_mid_publication_and_completion_failures_recover_without_double_count(self):
        for phase in ("rename", "settle"):
            with self.subTest(phase=phase):
                fixture = self._fixture()
                db = fixture.database
                original = OverlayLayout.commit_prepared
                complete = fixture.scheduler.complete

                def publish(layout, relative, digest, key, suffix):
                    self.assertFalse(db.connection.in_transaction)
                    if phase == "rename" and key == "sample-5":
                        raise OSError("injected rename error")
                    return original(layout, relative, digest, key, suffix)

                def settle(lease):
                    if phase == "settle" and lease.sampleId == 5:
                        raise OSError("injected settlement error")
                    return complete(lease)

                with patch.object(OverlayLayout, "commit_prepared", publish), \
                        patch.object(fixture.scheduler, "complete", settle), self.assertRaisesRegex(OSError, "injected"):
                    fixture.runner().run()
                self.assertEqual(0, db.module_summary("job-review", "count_review")["completed"])
                self.assertEqual(["prepared"] * 8, [db.get_sample_state("job-review", i)["status"] for i in range(1, 9)])
                self.assertEqual("interrupted", db.get_job("job-review")["status"])
                report = fixture.scheduler.recover(
                    "job-review", confirmed=True, expected_config_hash=fixture.config.config_hash,
                    manifest_schema_version=1, protocol_version="1.0", verify_source_fingerprints=lambda: True,
                    commit_prepared=fixture.writer.recover_prepared,
                )
                self.assertEqual((8, 0), (report.committedPrepared, report.repeatedPrepared))
                self.assertEqual(8, db.module_summary("job-review", "count_review")["completed"])
                for i in range(1, 9):
                    self.assertIsNotNone(db.get_count_review_decision("job-review", i)["applied_at"])
                    self.assertEqual("solo", json.loads(fixture.view.read(f"sample-{i}", ".json"))["count"])
