"""Exercise the real lease transaction after the runner's previous status read."""
from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))
from anima_core import ocr_runner
from anima_core.contracts import pipeline_module_ids
from tests.unit import (
    test_caption_runner as caption, test_classify_runner as classify, test_replace_runner as replace,
    test_ocr_runner as ocr, test_nl_runner as nl, test_count_review as count,
    test_policy_runner as policy, test_token_budget_runner as budget, test_export_runner as export,
)


def runner_for(stack: ExitStack, module: str):
    root = Path(stack.enter_context(tempfile.TemporaryDirectory()))

    def keep(fixture):
        return stack.enter_context(closing(fixture))

    if module == "caption":
        case = caption.CaptionRunnerTests()
        db, scheduler = case._database(root, 1)
        keep(db)
        return case._runner(db, scheduler, caption.FakeCaptionTransport(), result_consumer=lambda *_: None)
    if module == "classify":
        fixture = keep(classify.ClassifyRecoveryFixture(root))
        fixture.database.return_module_leases("job-classify-recovery", "classify")
        return classify.ClassifyRunnerTests._runner(fixture, classify.FakeClassifyTransport())
    if module == "replace":
        return keep(replace.ReplaceRunnerFixture(root, 1)).runner(replace.ReplaceTransport())
    if module == "ocr":
        return keep(ocr.OcrFixture(root)).runner(ocr_runner, ocr.FakeOcrTransport())
    if module == "nl":
        return keep(nl.NlFixture(root)).runner(nl.FakeNlTransport(), nl.NlApiCredentials("https://example.test", "test", "fake"))
    if module == "count_review":
        evidence = ((count._evidence("solo"), count._observation("observed", "solo")),)
        return keep(count.CountReviewFixture(root, evidence)).runner()
    if module == "dropout":
        db, prep, _, _, runner = policy.PolicyRunnerTests()._prepared_runner(root)
    elif module == "token_budget":
        db, prep, _, runner = budget.TokenBudgetRunnerContractTests()._runner(root, "ok")
    elif module == "export":
        db, prep, _, runner = export.ExportRunnerTests()._runner(root, False)
    else:
        raise AssertionError(module)
    keep(prep)
    keep(db)
    return runner


def interrupt(database, job, module, status):
    if status == "paused":
        database.pause_active_module(job, module, active_status="exporting" if module == "export" else "running")
    else:
        database.begin_cancellation(job)
        if status == "cancelled_recoverable":
            database.settle_cancellation(job)


class QueueInterruptionTests(unittest.TestCase):
    def check_before_claim(self, status):
        for module in pipeline_module_ids(10):
            with self.subTest(module=module, status=status), ExitStack() as stack:
                runner = runner_for(stack, module)
                db, job = runner.database, runner.job_id
                claim = db.claim_leases

                def stop_before_transaction(*args, **kwargs):
                    interrupt(db, job, module, status)
                    return claim(*args, **kwargs)

                with patch.object(db, "claim_leases", side_effect=stop_before_transaction) as hook:
                    result = runner.run()
                self.assertEqual(1, hook.call_count)
                self.assertEqual(status, getattr(result, "status", result))
                self.assertEqual(status, db.get_job(job)["status"])
                self.assertEqual(0, db.count_in_flight(job))
                self.assertEqual(1, db.count_module_unsettled(job, module))
                self.assertEqual(0, db.module_summary(job, module)["failed"])

    def test_pause_between_the_status_read_and_the_lease(self):
        self.check_before_claim("paused")

    def test_cancel_between_the_status_read_and_the_lease(self):
        self.check_before_claim("cancelling")

    def test_shutdown_between_the_status_read_and_the_lease(self):
        self.check_before_claim("cancelled_recoverable")

    def test_a_late_pause_wins_over_entering_manual_review(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            conflict = (count._evidence("solo"), count._observation("observed", "duo"))
            fixture = stack.enter_context(closing(count.CountReviewFixture(root, (conflict,))))
            runner = fixture.runner()
            db, job = runner.database, runner.job_id
            read = db.get_job
            injected = False

            def pause_after_read(*args):
                nonlocal injected
                row = read(*args)
                if not injected and not db.connection.in_transaction and db.count_current_review_decisions(job):
                    injected = True
                    interrupt(db, job, "count_review", "paused")
                return row

            with patch.object(db, "get_job", side_effect=pause_after_read):
                self.assertEqual("paused", runner.run())
            self.assertTrue(injected)
            self.assertEqual("paused", read(job)["status"])

    def test_review_initialization_stops_after_one_page_and_resumes_without_losing_decisions(self):
        for status in ("paused", "cancelling", "cancelled_recoverable"):
            with self.subTest(status=status), ExitStack() as stack:
                root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                conflict = (count._evidence("solo"), count._observation("observed", "duo"))
                fixture = stack.enter_context(closing(count.CountReviewFixture(root, (conflict,) * 4)))
                runner = fixture.runner()
                db, job = runner.database, runner.job_id
                insert = db.insert_initial_count_review_decisions

                def stop_after_first_page(*args):
                    rows = insert(*args)
                    if db.get_job(job)["status"] == "running":
                        interrupt(db, job, "count_review", status)
                    return rows

                with patch("anima_core.count_review_service.MAX_COUNT_PAGE_SIZE", 1), patch.object(
                    db, "insert_initial_count_review_decisions", side_effect=stop_after_first_page
                ):
                    self.assertEqual(status, runner.run())
                self.assertEqual(1, db.count_current_review_decisions(job))
                if status == "paused":
                    paused = dict(db.get_count_review_decision(job, 1))
                    db.resume_paused_module(job, "count_review", target_status="running")
                    self.assertEqual("reviewing", runner.run())
                    self.assertEqual(4, db.count_current_review_decisions(job))
                    self.assertEqual(paused, dict(db.get_count_review_decision(job, 1)))
