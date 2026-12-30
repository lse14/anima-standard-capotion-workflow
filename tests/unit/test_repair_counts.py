"""A repair preview counts distinct affected samples, including after a retry."""
from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core" / "src"))

from anima_core.db import StateDatabase
from tests.unit.test_scheduler import _job


class RepairCountTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root / "state.db"
        self.db = StateDatabase.open(self.path)
        self.addCleanup(self.db.close)
        self.conn = self.db.connection
        for name in ("a", "b"):
            self.db.insert_job(_job(name, root / name))

    def _add(self, key, sample, module, *, code="audit", retriable=True, severity="error", start=None):
        self.conn.execute(
            """INSERT INTO issues(issue_id,job_id,sample_id,module_id,code,severity,blocking,retriable,
                                  repair_start_module,message,updated_at)
               VALUES(?,'a',?,?,?,?,0,?,?,'audit','now')
               ON CONFLICT(job_id,sample_id,module_id,code) DO UPDATE SET
                 issue_id=excluded.issue_id,resolved_at=NULL,retriable=excluded.retriable,
                 severity=excluded.severity,repair_start_module=excluded.repair_start_module""",
            (key, sample, module, code, severity, int(retriable), start or module),
        )

    def test_moving_reopening_and_resolving_one_of_two_issues_does_not_duplicate_the_sample(self):
        self._add("global", None, "nl")
        self._add("note", 1, "nl", severity="info")
        self._add("count", 1, "count_review")
        self._add("permanent", 1, "ocr", retriable=False)
        self.assertEqual((0, 0), self.db.repair_candidate_summary("a"))
        self._add("first", 1, "export", severity="warning")
        self._add("other", 1, "dropout")
        self._add("old", 1, "ocr", code="ocr_image_too_large", retriable=False)
        self._add("second", 2, "token_budget")
        self.assertEqual((2, 1), self.db.repair_candidate_summary("a"))
        self._add("new-id", 1, "ocr", code="ocr_image_too_large", retriable=False, start="dropout")
        self.assertEqual((2, 0), self.db.repair_candidate_summary("a"))
        self._add("new-id", 1, "ocr", code="ocr_image_too_large", retriable=False)
        self._add("second-nl", 1, "nl", code="other")
        self.db.resolve_issue("new-id")
        self.assertEqual((2, 1), self.db.repair_candidate_summary("a"))
        self.conn.execute("UPDATE issues SET sample_id=2,job_id='b' WHERE issue_id='second-nl'")
        self.assertEqual((2, 0), self.db.repair_candidate_summary("a"))
        self.assertEqual((1, 1), self.db.repair_candidate_summary("b"))
        self._add("reopened", 1, "ocr", code="ocr_image_too_large")
        self.assertEqual((2, 1), self.db.repair_candidate_summary("a"))
        self.conn.execute("DELETE FROM issues WHERE sample_id=1")
        self.assertEqual((1, 0), self.db.repair_candidate_summary("a"))
        self.conn.execute("DELETE FROM jobs WHERE job_id='b'")
        self.assertEqual((0, 0), self.db.repair_candidate_summary("b"))

    def test_rollback_and_rebuilding_statistics_on_an_existing_database(self):
        self._add("ocr", 1, "ocr")
        self._add("late", 1, "export")
        self._add("other", 2, "dropout")
        with self.assertRaisesRegex(RuntimeError, "retry"):
            with self.db.transaction(immediate=True):
                self.db.resolve_issue("ocr")
                self.assertEqual((2, 0), self.db.repair_candidate_summary("a"))
                raise RuntimeError("retry")
        self.assertEqual((2, 1), self.db.repair_candidate_summary("a"))
        self.conn.execute("UPDATE schema_migrations SET checksum='before-repair-totals'")
        with closing(StateDatabase.open(self.path)) as reopened:
            self.assertEqual((2, 1), reopened.repair_candidate_summary("a"))
            reopened.resolve_issue("late")
            reopened.resolve_issue("ocr")
            self.assertEqual((1, 0), self.db.repair_candidate_summary("a"))
            self.assertIsNone(reopened.connection.execute("PRAGMA foreign_key_check").fetchone())

    def test_cost_of_a_poll_is_independent_of_issue_history(self):
        with self.db.transaction(immediate=True):
            for i in range(3000):
                self._add(f"item-{i}", i + 1, "ocr")
        for resolved in (False, True):
            if resolved:
                self.conn.execute("UPDATE issues SET resolved_at='now'")
            steps = 0

            def count_steps():
                nonlocal steps
                steps += 100
                return 0

            self.conn.set_progress_handler(count_steps, 100)
            try:
                expected = (0, 0) if resolved else (3000, 3000)
                self.assertEqual(expected, self.db.repair_candidate_summary("a"))
            finally:
                self.conn.set_progress_handler(None, 0)
            self.assertLess(steps, 1000)
