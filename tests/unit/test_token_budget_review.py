from __future__ import annotations

import json
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))

from anima_core.contracts import SampleIssue, sha256_json
from anima_core.classify_overlay import serialize_annotation_json
from anima_core.db import StateDatabase
from anima_core.nl_protocol import NlOutcomeV1
from anima_core.ocr_sidecar import parse_ocr_sidecar, serialize_ocr_sidecar
from anima_core.overlay import OverlayLayout
from anima_core.path_safety import file_fingerprint, windows_key
from anima_core.token_budget_review import (
    TokenBudgetReviewConflictError,
    TokenBudgetReviewError,
    TokenBudgetReviewService,
    parse_overflow_review,
)
from anima_core.token_budget_overlay import TokenBudgetRecord
from anima_caption_format import flat_txt_sha256
from anima_caption_format.normalizer import CaptionDisplayPolicy


def _ocr_context_sidecar(relative_image_path: str) -> bytes:
    image_bytes = b"review-ocr-image"
    value = {
        "schemaVersion": 1,
        "relativeImagePath": relative_image_path,
        "image": {"width": 10, "height": 8, "sizeBytes": len(image_bytes), "sha256": hashlib.sha256(image_bytes).hexdigest()},
        "status": "success",
        "engine": {"backend": "paddle", "resourceId": "ocr-ppocrv5-server-paddle-v1", "resourceFingerprint": "b" * 64},
        "settings": {
            "llmMinConfidence": 0.5,
            "inference": {
                "useDocOrientationClassify": False,
                "useDocUnwarping": False,
                "useTextlineOrientation": True,
                "textRecScoreThresh": 0,
                "textDetLimitSideLen": 1920,
                "textDetLimitType": "max",
            },
        },
        "items": [
            {
                "index": 0, "text": "Visible sign", "confidence": 0.9,
                "polygonPixels": [[0, 0], [4, 0], [4, 4], [0, 4]],
                "polygon": [[0, 0], [0.4, 0], [0.4, 0.5], [0, 0.5]],
                "bboxPixels": [0, 0, 4, 4], "bbox": [0, 0, 0.4, 0.5],
                "position": "top-left", "textlineOrientationDegrees": 0, "includedForLlm": True,
            },
            {
                "index": 1, "text": "Low confidence", "confidence": 0.7,
                "polygonPixels": [[0, 0], [4, 0], [4, 4], [0, 4]],
                "polygon": [[0, 0], [0.4, 0], [0.4, 0.5], [0, 0.5]],
                "bboxPixels": [0, 0, 4, 4], "bbox": [0, 0, 0.4, 0.5],
                "position": "top-left", "textlineOrientationDegrees": 0, "includedForLlm": True,
            },
        ],
        "error": None,
    }
    return serialize_ocr_sidecar(parse_ocr_sidecar(json.dumps(value).encode("utf-8")))


class TokenBudgetReviewServiceContractTests(unittest.TestCase):
    @staticmethod
    def _within_budget_counter(policy: CaptionDisplayPolicy):
        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }
        return counter

    def _review_service(
        self, root: Path, *, schema_version: int = 6,
    ) -> tuple[StateDatabase, TokenBudgetReviewService]:
        dataset = root / "dataset"
        dataset.mkdir()
        baseline = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["baseline"], "environment": [], "nl": "baseline caption",
        }
        (dataset / "safe").mkdir()
        image = dataset / "safe" / "image.png"
        image.write_bytes(b"test-image")
        fingerprint = file_fingerprint(image)
        (dataset / "safe" / "image.json").write_text(json.dumps(baseline), encoding="utf-8")
        layout = OverlayLayout.create(dataset, "job-review")
        database = StateDatabase.open(root / "state.db")
        frozen_config = {
            "schemaVersion": schema_version,
            "captionFormat": {
                "replaceUnderscoresWithSpaces": False, "preserveEscapes": True,
                "triggersEnabled": False, "triggerTerms": [],
            },
            "tokenBudget": {
                "enabled": True, "maxTokens": 512, "resourceId": "tokenizer-qwen3-0.6b-anima-v1",
                "resourceManifestRelativePath": "resources\\tokenizer.json", "resourceFingerprint": "a" * 64,
                "contextLimit": 40960,
            },
            "nl": {
                "captionPreset": "general", "systemPrompt": "", "lengthDistribution": {"short": 100, "medium": 0, "long": 0},
            },
        }
        database.insert_job({
            "job_id": "job-review", "config_schema_version": schema_version, "config_json": json.dumps(frozen_config), "config_hash": sha256_json(frozen_config),
            "profile": "e621", "work_mode": "in_place", "overwrite_mode": "incremental", "source_root": str(dataset),
            "output_root": None, "dataset_root": str(dataset), "dataset_root_key": windows_key(dataset),
            "manifest_schema_version": 1, "recursive": 0, "sample_count": 1, "manifest_generated_at": "now",
            "status": "reviewing", "current_module_id": "token_budget", "last_event_id": 0, "pinned": 0,
            "api_budget_extra": 0, "api_budget_revision": 0, "overlay_root": str(layout.root), "commit_journal_path": None,
            "resume_status": None, "created_at": "now", "started_at": "now", "cancel_requested_at": None, "finished_at": None,
        })
        database.insert_samples("job-review", [{
            "image_file_id": fingerprint["file_id"], "image_size": fingerprint["size"],
            "image_mtime_ns": fingerprint["mtime_ns"],
            "sample_id": 1, "relative_image_path": "safe\\image.png", "annotation_key": "safe\\image", "source": "e621",
            "in_processing_scope": True, "image_format": "png", "image_frame_count": 1,
            "original_txt_state": "missing_or_blank", "original_json_state": "missing_or_blank",
        }])
        database.upsert_issue(SampleIssue(
            issueId="issue-overflow", jobId="job-review", sampleId=1, relativeImagePath="safe\\image.png",
            moduleId="token_budget", code="token_budget_overflow", severity="error", blocking=True, retriable=True,
            message="Token Budget exceeded the frozen maximum", attempt=1, repairStartModule="token_budget",
        ))
        layout.write_resource("token-budget\\reviews\\1.json", json.dumps({
            "schemaVersion": 1, "sampleId": 1, "leaseId": "lease-1", "status": "overflow",
            "originalTokens": 600, "finalTokens": 550,
            "removed": {"quality": ["high quality"], "environment": [], "tags": [], "appearance": []},
            "maxTokens": 512, "resourceId": "tokenizer-qwen3-0.6b-anima-v1", "resourceFingerprint": "a" * 64,
        }).encode("utf-8"))
        try:
            return database, TokenBudgetReviewService(database, "job-review")
        except Exception:
            database.close()
            raise

    def _more_samples(self, database, last: int) -> None:
        database.insert_samples("job-review", ({
            "sample_id": i, "relative_image_path": f"safe\\image{i}.png",
            "annotation_key": f"safe\\image{i}", "source": "e621", "in_processing_scope": True,
            "image_format": "png", "image_frame_count": 1, "original_txt_state": "missing_or_blank",
            "original_json_state": "nonblank",
        } for i in range(2, last + 1)))

    def test_review_count_tracks_scope_resolution_upserts_and_transaction_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database, service = self._review_service(root)
            try:
                conn = database.connection
                def total() -> int:
                    # An empty tail must still return the full job count.
                    return service.page(after_sample_id=1000)["targetCount"]

                def upsert(blocking: bool) -> None:
                    database.upsert_issue(SampleIssue(
                        issueId="overflow-2", jobId="job-review", sampleId=2, relativeImagePath="safe\\image2.png",
                        moduleId="token_budget", code="token_budget_overflow", severity="error", blocking=blocking,
                        retriable=True, message="overflow", attempt=1, repairStartModule="token_budget",
                    ))

                upsert(True)  # Issues can be recorded before a sample exists.
                self.assertEqual(1, total())
                self._more_samples(database, 2)
                upsert(True)
                self.assertEqual(2, total())
                upsert(False)
                self.assertEqual(1, total())
                upsert(True)
                conn.execute("UPDATE samples SET in_processing_scope=0 WHERE sample_id=1")
                self.assertEqual(1, total())
                conn.execute("UPDATE issues SET resolved_at='now' WHERE sample_id=2")
                self.assertEqual(0, total())
                conn.execute("UPDATE samples SET in_processing_scope=1 WHERE sample_id=1")
                with self.assertRaises(RuntimeError), database.transaction(immediate=True):
                    conn.execute("DELETE FROM issues")
                    raise RuntimeError("rollback")
                self.assertEqual(1, total())
                upsert(True)
                conn.execute("DELETE FROM samples WHERE sample_id=1")
                self.assertEqual(1, total())
                conn.execute("DELETE FROM issues WHERE sample_id=2")
                self.assertEqual(0, total())
            finally:
                database.close()

    def test_review_count_upgrades_populated_state_and_is_rebuilt_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database, _ = self._review_service(root)
            try:
                database.connection.execute("DROP TABLE IF EXISTS token_review_counts")
                database.connection.execute("DELETE FROM schema_migrations")
            finally:
                database.close()
            for _ in range(2):
                database = StateDatabase.open(root / "state.db")
                try:
                    service = TokenBudgetReviewService(database, "job-review")
                    self.assertEqual(1, service.page()["targetCount"])
                    self.assertEqual(1, database.connection.execute(
                        "SELECT remaining FROM token_review_counts WHERE job_id='job-review'"
                    ).fetchone()[0])
                finally:
                    database.close()

    def test_review_tail_query_work_is_bounded_with_resolved_or_unresolved_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database, service = self._review_service(Path(directory))
            try:
                self._more_samples(database, 2001)
                conn = database.connection
                conn.execute("UPDATE sample_state SET current_module_id='token_budget',status='failed'")
                conn.execute("""INSERT INTO issues SELECT 'overflow-'||sample_id,job_id,sample_id,relative_image_path,
                    'token_budget','token_budget_overflow','error',1,1,'token_budget','overflow','[]',1,NULL,'now'
                    FROM samples WHERE sample_id>1""")
                for expected in (2001, 1):
                    hits = []
                    conn.set_progress_handler(lambda: hits.append(1), 100)
                    try:
                        self.assertEqual(expected, service.page(after_sample_id=2001, limit=1)["targetCount"])
                    finally:
                        conn.set_progress_handler(None, 0)
                    self.assertLess(len(hits), 50)
                    conn.execute("UPDATE issues SET resolved_at='now' WHERE sample_id>1")
            finally:
                database.close()

    def test_oversized_or_ambiguous_review_files_do_not_reach_the_page(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, service = self._review_service(Path(temporary))
            try:
                layout = OverlayLayout.open_existing(db.get_job("job-review")["overlay_root"], "job-review")
                path = layout.resource_path("token-budget\\reviews\\1.json")
                raw = path.read_bytes()
                for data in (raw + b" " * 2_097_152, b'{"sampleId":2,' + raw[1:], b'[' * 2000 + b']' * 2000):
                    with self.subTest(length=len(data)):
                        path.write_bytes(data)
                        with self.assertRaises(TokenBudgetReviewError):
                            service.page()
                path.write_bytes(raw)
                layout.write_resource("token-budget\\rewrite-proposals\\1.json", json.dumps({
                    "schemaVersion": 1, "operationId": "a" * 64, "proposal": {"sampleId": 2},
                }).encode())
                with self.assertRaises(TokenBudgetReviewError):
                    service.page()
            finally:
                db.close()

    def test_byte_limited_review_pages_use_the_last_returned_sample_as_cursor(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, service = self._review_service(Path(temporary))
            try:
                layout = OverlayLayout.open_existing(db.get_job("job-review")["overlay_root"], "job-review")
                self._more_samples(db, 3)
                template = json.loads(layout.resource_path("token-budget\\reviews\\1.json").read_bytes())
                for i in (2, 3):
                    db.upsert_issue(SampleIssue(
                        issueId=f"issue-{i}", jobId="job-review", sampleId=i, relativeImagePath=f"safe\\image{i}.png",
                        moduleId="token_budget", code="token_budget_overflow", severity="error", blocking=True,
                        retriable=True, message="test", attempt=1, repairStartModule="token_budget",
                    ))
                    (layout.dataset_root / "safe" / f"image{i}.json").write_bytes(
                        (layout.dataset_root / "safe/image.json").read_bytes())
                    layout.write_resource(f"token-budget\\reviews\\{i}.json", json.dumps({**template, "sampleId": i}).encode())
                with patch("anima_core.token_budget_review.MAX_REVIEW_PAGE_BYTES", 1, create=True):
                    cursor = None
                    for i in (1, 2, 3):
                        page = service.page(after_sample_id=cursor, limit=50)
                        self.assertEqual(3, page["targetCount"])
                        self.assertEqual([i], [row["sampleId"] for row in page["items"]])
                        cursor = page["nextAfterSampleId"]
                        self.assertEqual(i if i < 3 else None, cursor)
            finally:
                db.close()

    def test_review_recovers_all_leased_applies_across_the_first_500(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, service = self._review_service(Path(temporary))
            try:
                self._more_samples(db, 503)
                db.connection.execute(
                    """UPDATE sample_state SET current_module_id='token_budget',status='leased',
                       lease_id='apply-' || sample_id,worker_instance_id='token-budget-review' WHERE job_id='job-review'"""
                )
                service.page(limit=1)
                self.assertEqual(503, db.connection.execute(
                    "SELECT COUNT(*) FROM sample_state WHERE status='failed' AND lease_id IS NULL"
                ).fetchone()[0])
            finally:
                db.close()

    def test_pipeline_only_releases_unprepared_review_leases_before_scheduler_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, service = self._review_service(Path(temporary))
            try:
                self._more_samples(db, 505)
                job, layout = service._job_and_layout()
                db.connection.execute(
                    """UPDATE sample_state SET current_module_id='token_budget',status='leased',
                       lease_id='apply-' || sample_id,worker_instance_id='token-budget-review'"""
                )
                db.connection.execute("UPDATE sample_state SET status='prepared' WHERE sample_id=1")
                db.connection.execute("UPDATE sample_state SET worker_instance_id='token-worker' WHERE sample_id=505")
                service.recover_applies(job, layout, before_scheduler=True)
                self.assertEqual("prepared", db.get_sample_state("job-review", 1)["status"])
                self.assertEqual("leased", db.get_sample_state("job-review", 505)["status"])
                self.assertEqual(503, db.connection.execute(
                    "SELECT COUNT(*) FROM sample_state WHERE status='failed' AND lease_id IS NULL"
                ).fetchone()[0])
            finally:
                db.close()

    def test_page_read_during_apply_does_not_reset_the_live_lease(self) -> None:
        from anima_core.token_budget_overlay import TokenBudgetOverlayWriter

        with tempfile.TemporaryDirectory() as temporary:
            db, reader = self._review_service(Path(temporary))
            try:
                db.connection.execute("UPDATE sample_state SET current_module_id='token_budget',status='failed'")
                service = TokenBudgetReviewService(
                    db, "job-review", counter=self._within_budget_counter(CaptionDisplayPolicy(False, True, False, ())),
                )
                proposal = service.recount(1, expected_version=1, annotation=reader.page()["items"][0]["annotation"])
                prepare = TokenBudgetOverlayWriter.prepare_and_commit

                def observe(writer, **kwargs):
                    reader.page(limit=1)
                    job, layout = reader._job_and_layout()
                    with self.assertRaises(TokenBudgetReviewConflictError):
                        reader.recover_applies(job, layout, before_scheduler=True)
                    self.assertEqual("leased", db.get_sample_state("job-review", 1)["status"])
                    return prepare(writer, **kwargs)

                with patch.object(TokenBudgetOverlayWriter, "prepare_and_commit", observe):
                    service.apply(1, expected_version=proposal["version"])
                self.assertEqual("export", db.get_sample_state("job-review", 1)["current_module_id"])
            finally:
                db.close()

    def test_zero_budget_does_not_create_an_unknown_request_and_blocks_no_later_top_up(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, _ = self._review_service(Path(temporary))
            try:
                layout = OverlayLayout.open_existing(db.get_job("job-review")["overlay_root"], "job-review")
                db.increment_module_diagnostic("job-review", "nl", "nl_http_attempts", severity="info", amount=2)
                calls = []
                service = TokenBudgetReviewService(
                    db, "job-review", counter=self._within_budget_counter(CaptionDisplayPolicy(False, True, False, ())),
                    rewriter=lambda item: calls.append(item) or "A short caption.",
                )
                with self.assertRaisesRegex(TokenBudgetReviewError, "budget"):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                self.assertFalse(list(layout.resource_path("token-budget\\rewrites").glob("*.json")))
                db.add_api_budget_extra("job-review", 1)
                service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                self.assertEqual(1, len(calls))
            finally:
                db.close()

    def test_rewrite_rechecks_claim_before_charging_a_concurrent_identical_operation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            db, _ = self._review_service(Path(temporary))
            try:
                calls = []
                def service():
                    return TokenBudgetReviewService(
                        db, "job-review", counter=self._within_budget_counter(CaptionDisplayPolicy(False, True, False, ())),
                        rewriter=lambda item: calls.append(item) or "A short caption.",
                    )
                def submit(instance):
                    return instance.rewrite_short(sample_ids=[1], expected_versions={"1": 1})

                def competing_request(**kwargs):
                    try:
                        submit(service())
                    except TokenBudgetReviewConflictError:
                        pass
                    return None

                first = service()
                with patch.object(first, "_rewrite_ocr_context", competing_request):
                    try:
                        submit(first)
                    except TokenBudgetReviewConflictError:
                        pass
                self.assertEqual(1, len(calls))
                self.assertEqual([1], submit(service())["sampleIds"])
                self.assertEqual(1, len(calls))
                self.assertEqual(1, db.module_diagnostic_count("job-review", "nl", "nl_http_attempts"))
            finally:
                db.close()

    def test_service_exposes_durable_review_cas_boundary(self) -> None:
        """Task 2.7 needs a Core-owned review service, not an API-only mutation."""
        self.assertTrue(callable(TokenBudgetReviewService))

    def test_review_rejects_boolean_version_and_non_string_resource_and_proposal_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database, service = self._review_service(Path(directory))
            try:
                _, layout = service._job_and_layout()
                review = layout.resource_path("token-budget\\reviews\\1.json")
                original = json.loads(review.read_bytes())
                for bad in ({"schemaVersion": True}, {"resourceId": []}):
                    with self.subTest(bad=bad), self.assertRaises(TokenBudgetReviewError):
                        parse_overflow_review(original | bad)
                proposal = {
                    "sampleId": 1, "schemaVersion": 1, "version": 2, "status": "overflow",
                    "baseAnnotationSha256": "b" * 64, "originalTokens": 600, "finalTokens": 550,
                    "removed": original["removed"], "annotation": None, "flatTextSha256": None,
                    "maxTokens": 512, "resourceId": original["resourceId"], "resourceFingerprint": "a" * 64,
                }
                for bad in ({"schemaVersion": True}, {"resourceId": []}, {"status": {}}):
                    with self.subTest(bad=bad), self.assertRaises(TokenBudgetReviewError):
                        layout.write_resource(service._proposal_relative(1), json.dumps(proposal | bad).encode())
                        service.page()
            finally:
                database.close()

    def test_v1_overflow_review_keeps_frozen_resource_identity(self) -> None:
        review = parse_overflow_review({
            "schemaVersion": 1,
            "sampleId": 7,
            "leaseId": "lease-7",
            "status": "overflow",
            "originalTokens": 600,
            "finalTokens": 550,
            "removed": {"quality": ["high quality"], "environment": [], "tags": [], "appearance": []},
            "maxTokens": 512,
            "resourceId": "tokenizer-qwen3-0.6b-anima-v1",
            "resourceFingerprint": "a" * 64,
        })
        self.assertEqual(
            (7, "overflow", 600, 550, 512, "tokenizer-qwen3-0.6b-anima-v1", "a" * 64),
            (review.sampleId, review.status, review.originalTokens, review.finalTokens, review.maxTokens, review.resourceId, review.resourceFingerprint),
        )

    def test_page_uses_bounded_sample_keyset_and_does_not_expose_overlay_paths(self) -> None:
        for schema_version in (6, 7):
            with self.subTest(schema_version=schema_version), tempfile.TemporaryDirectory() as temporary:
                database, service = self._review_service(Path(temporary), schema_version=schema_version)
                try:
                    page = service.page(after_sample_id=None, limit=500)
                    self.assertIsNone(service.page(limit=1)["nextAfterSampleId"])
                finally:
                    database.close()
                self.assertEqual(1, page["targetCount"])
                self.assertEqual("safe\\image.png", page["items"][0]["relativeImagePath"])
                annotation = page["items"][0]["annotation"]
                self.assertEqual(
                    {"quality", "count", "character", "series", "artist", "appearance", "tags", "environment", "nl"},
                    set(annotation),
                )
                self.assertEqual("baseline caption", annotation["nl"])
                serialized = json.dumps(page)
                self.assertNotIn("overlay", serialized)
                self.assertNotIn("dataset_root", serialized)
                self.assertNotIn("systemPrompt", serialized)

    def test_recount_preserves_missing_sample_identity_for_the_api_404_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                service = TokenBudgetReviewService(database, "job-review", counter=lambda *_: {})
                with self.assertRaises(KeyError):
                    service.recount(2, expected_version=1, annotation={})
            finally:
                database.close()

    def test_recount_creates_a_versioned_proposal_without_changing_working_annotation(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "A person wears a red dress.",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }

        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                service = TokenBudgetReviewService(database, "job-review", counter=counter)
                proposal = service.recount(1, expected_version=1, annotation=annotation)
                with self.assertRaises(Exception):
                    service.recount(1, expected_version=1, annotation=annotation)
                job = database.get_job("job-review")
                layout = OverlayLayout.open_existing(str(job["overlay_root"]), "job-review")
                self.assertFalse(layout.annotation_path("safe\\image", ".json").exists())
            finally:
                database.close()
        self.assertEqual(2, proposal["version"])
        self.assertEqual("within_budget", proposal["status"])
        self.assertEqual(
            hashlib.sha256(json.dumps({
                "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
                "appearance": [], "tags": ["baseline"], "environment": [], "nl": "baseline caption",
            }).encode("utf-8")).hexdigest(),
            proposal["baseAnnotationSha256"],
        )

    def test_page_exposes_the_saved_proposal_and_its_current_version(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "A person wears a red dress.",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }

        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                service = TokenBudgetReviewService(database, "job-review", counter=counter)
                proposal = service.recount(1, expected_version=1, annotation=annotation)
                page = service.page(limit=1)
            finally:
                database.close()
        self.assertEqual(int(proposal["version"]), page["items"][0]["review"]["version"])
        self.assertEqual(proposal, page["items"][0]["proposal"])

    def test_apply_recounts_then_resolves_only_the_matching_overflow_issue(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "A person wears a red dress.",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }

        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                database.connection.execute(
                    "UPDATE sample_state SET current_module_id='token_budget',status='failed' WHERE job_id='job-review' AND sample_id=1"
                )
                service = TokenBudgetReviewService(database, "job-review", counter=counter)
                service.recount(1, expected_version=1, annotation=annotation)
                record = service.apply(1, expected_version=2)
                state = database.get_sample_state("job-review", 1)
                issue = database.connection.execute(
                    "SELECT resolved_at FROM issues WHERE job_id='job-review' AND sample_id=1 AND code='token_budget_overflow'"
                ).fetchone()
            finally:
                database.close()
        self.assertEqual(("within_budget", 7), (record["status"], record["finalTokens"]))
        self.assertEqual(("pending", "export"), (state["status"], state["current_module_id"]))
        self.assertIsNotNone(issue["resolved_at"])

    def test_apply_accepts_within_budget_confirmation_of_a_trimmed_proposal(self) -> None:
        original = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress", "blue shoes"], "environment": [],
            "nl": "A person wears a red dress and blue shoes.",
        }
        trimmed = {**original, "tags": ["red dress"]}
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            if lease_id.startswith("review-apply-"):
                return {
                    "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                    "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                    "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                    "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
                }
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "trimmed", "originalTokens": 600, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": ["blue shoes"], "appearance": []},
                "annotation": trimmed, "flatTextSha256": flat_txt_sha256(trimmed, policy),
            }

        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                database.connection.execute(
                    "UPDATE sample_state SET current_module_id='token_budget',status='failed' WHERE job_id='job-review' AND sample_id=1"
                )
                service = TokenBudgetReviewService(database, "job-review", counter=counter)
                proposal = service.recount(1, expected_version=1, annotation=original)
                record = service.apply(1, expected_version=int(proposal["version"]))
            finally:
                database.close()
        self.assertEqual(("trimmed", 600, 7), (record["status"], record["originalTokens"], record["finalTokens"]))

    def test_apply_rejects_a_proposal_when_the_working_annotation_changed(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "A person wears a red dress.",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                database.connection.execute(
                    "UPDATE sample_state SET current_module_id='token_budget',status='failed' WHERE job_id='job-review' AND sample_id=1"
                )
                service = TokenBudgetReviewService(database, "job-review", counter=counter)
                proposal = service.recount(1, expected_version=1, annotation=annotation)
                (root / "dataset" / "safe" / "image.json").write_text(json.dumps({**annotation, "nl": "manual edit"}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "changed before apply"):
                    service.apply(1, expected_version=int(proposal["version"]))
            finally:
                database.close()

    def test_review_recovers_a_prepared_apply_before_exposing_the_review_page(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "A person wears a red dress.",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())
        lease_id = "review-apply-1-2"
        with tempfile.TemporaryDirectory() as temporary:
            database, service = self._review_service(Path(temporary))
            try:
                job = database.get_job("job-review")
                layout = OverlayLayout.open_existing(str(job["overlay_root"]), "job-review")
                prepared, digest = layout.write_prepared("token_budget", lease_id, ".json", serialize_annotation_json(annotation))
                relative = str(prepared.relative_to(layout.root)).replace("/", "\\")
                database.connection.execute(
                    """UPDATE sample_state SET current_module_id='token_budget',status='leased',lease_id=?,
                       worker_instance_id='token-budget-review' WHERE job_id='job-review' AND sample_id=1""",
                    (lease_id,),
                )
                database.stage_prepared_artifact("job-review", 1, lease_id=lease_id, relative_path=relative, sha256=digest)
                record = TokenBudgetRecord(
                    sample_id=1, lease_id=lease_id, status="within_budget", original_tokens=7, final_tokens=7,
                    removed={"quality": [], "environment": [], "tags": [], "appearance": []},
                    flat_text_sha256=flat_txt_sha256(annotation, policy),
                    annotation_relative_path="annotations\\safe\\image.json", max_tokens=512,
                ).to_dict()
                layout.write_resource("token-budget\\records\\1.json", (json.dumps(record) + "\n").encode("utf-8"))
                layout.write_resource(f"token-budget\\prepared\\{lease_id}.json", (json.dumps(record) + "\n").encode("utf-8"))
                service.page(limit=1)
                state = database.get_sample_state("job-review", 1)
                issue = database.connection.execute(
                    "SELECT resolved_at FROM issues WHERE job_id='job-review' AND sample_id=1 AND code='token_budget_overflow'"
                ).fetchone()
            finally:
                database.close()
        self.assertEqual(("pending", "export"), (state["status"], state["current_module_id"]))
        self.assertIsNotNone(issue["resolved_at"])

    def test_rewrite_short_uses_exact_selection_and_stages_only_a_proposal(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "long original caption",
        }
        policy = CaptionDisplayPolicy(False, True, False, ())

        def counter(sample_id: int, lease_id: str, value: dict[str, object], _: object) -> dict[str, object]:
            return {
                "schemaVersion": 1, "payloadType": "token_budget_outcome", "sampleId": sample_id,
                "leaseId": lease_id, "status": "within_budget", "originalTokens": 7, "finalTokens": 7,
                "removed": {"quality": [], "environment": [], "tags": [], "appearance": []},
                "annotation": value, "flatTextSha256": flat_txt_sha256(value, policy),
            }

        sent: list[dict[str, object]] = []

        def rewriter(item: dict[str, object]) -> str:
            sent.append(item)
            return "short replacement caption"

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                (root / "dataset" / "safe").mkdir(exist_ok=True)
                (root / "dataset" / "safe" / "image.json").write_text(json.dumps(annotation), encoding="utf-8")
                service = TokenBudgetReviewService(database, "job-review", counter=counter, rewriter=rewriter)
                result = service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                replay = service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                job = database.get_job("job-review")
                layout = OverlayLayout.open_existing(str(job["overlay_root"]), "job-review")
                self.assertFalse(layout.annotation_path("safe\\image", ".json").exists())
                page = service.page(limit=1)
            finally:
                database.close()
        self.assertEqual("short", sent[0]["lengthTier"])
        self.assertEqual("review-rewrite-1-1", sent[0]["leaseId"])
        self.assertEqual(1, len(sent))
        self.assertEqual([1], result["sampleIds"])
        self.assertEqual(result, replay)
        self.assertEqual("within_budget", result["proposals"][0]["status"])
        self.assertEqual(result["proposals"][0], page["items"][0]["rewriteProposal"]["proposal"])

    def test_rewrite_short_does_not_send_when_the_frozen_nl_budget_is_exhausted(self) -> None:
        """A user-triggered rewrite shares the job's bounded NL request budget."""
        policy = CaptionDisplayPolicy(False, True, False, ())
        calls: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                job = database.get_job("job-review")
                config = json.loads(str(job["config_json"]))
                config["nl"]["apiPolicy"] = {"maxHttpAttempts": 1, "mainAttempts": 1}
                database.connection.execute(
                    "UPDATE jobs SET config_json=? WHERE job_id='job-review'", (json.dumps(config),)
                )
                database.increment_module_diagnostic(
                    "job-review", "nl", "nl_http_attempts", severity="info", amount=1,
                )
                service = TokenBudgetReviewService(
                    database,
                    "job-review",
                    counter=self._within_budget_counter(policy),
                    rewriter=lambda item: calls.append(item) or "must not be sent",
                )
                with self.assertRaisesRegex(TokenBudgetReviewError, "budget"):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
            finally:
                database.close()
        self.assertEqual([], calls)

    def test_rewrite_short_settles_only_the_worker_reported_http_attempts(self) -> None:
        policy = CaptionDisplayPolicy(False, True, False, ())
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                job = database.get_job("job-review")
                config = json.loads(str(job["config_json"]))
                config["nl"]["apiPolicy"] = {"maxHttpAttempts": 2, "mainAttempts": 1}
                database.connection.execute(
                    "UPDATE jobs SET config_json=? WHERE job_id='job-review'", (json.dumps(config),)
                )
                database.increment_module_diagnostic(
                    "job-review", "nl", "nl_http_attempts", severity="info", amount=1,
                )

                def rewriter(item: dict[str, object]) -> NlOutcomeV1:
                    return NlOutcomeV1(
                        sampleId=int(item["sampleId"]), leaseId=str(item["leaseId"]),
                        relativeImagePath=str(item["relativeImagePath"]), nl="short replacement caption",
                        code=None, retriable=False, httpAttempts=1,
                    )

                service = TokenBudgetReviewService(
                    database, "job-review", counter=self._within_budget_counter(policy), rewriter=rewriter,
                )
                service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                used = database.module_diagnostic_count("job-review", "nl", "nl_http_attempts")
                reserved = database.module_diagnostic_count("job-review", "nl", "nl_review_http_reserved")
            finally:
                database.close()
        self.assertEqual((2, 0), (used, reserved))

    def test_moss_sidecars_are_not_charged_for_an_incompatible_nl_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                config = json.loads(database.get_job("job-review")["config_json"])
                config["nl"].update(promptVersion="nl-default-prompt-moss-v1", captionPreset="moss-general")
                database.connection.execute("UPDATE jobs SET config_json=? WHERE job_id='job-review'", (json.dumps(config),))
                service = TokenBudgetReviewService(database, "job-review", rewriter=lambda _: self.fail("must not send"))
                with self.assertRaisesRegex(TokenBudgetReviewError, "MOSS"):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                self.assertEqual(0, database.module_diagnostic_count("job-review", "nl", "nl_http_attempts"))
            finally:
                database.close()

    def test_rewrite_rejects_an_unknown_sample_before_creating_a_started_operation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                service = TokenBudgetReviewService(database, "job-review", rewriter=lambda _: "unused")
                with self.assertRaises(KeyError):
                    service.rewrite_short(sample_ids=[2], expected_versions={"2": 1})
                layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                self.assertFalse((layout.resource_path("token-budget\\rewrites")).exists())
            finally:
                database.close()

    def test_rewrite_marks_an_outbound_failure_as_outcome_unknown_without_retry(self) -> None:
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["red dress"], "environment": [], "nl": "long original caption",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                (root / "dataset" / "safe" / "image.json").write_text(json.dumps(annotation), encoding="utf-8")
                service = TokenBudgetReviewService(database, "job-review", rewriter=lambda _: (_ for _ in ()).throw(RuntimeError("lost response")))
                with self.assertRaisesRegex(RuntimeError, "unknown outcome"):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                operation = next(layout.resource_path("token-budget\\rewrites").glob("*.json"))
                state = json.loads(operation.read_text(encoding="utf-8"))
                self.assertEqual(("outcome_unknown", 2), (state["status"], state["httpAttempts"]))
                with self.assertRaisesRegex(RuntimeError, "will not be retried"):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
            finally:
                database.close()

    def test_rewrite_validates_image_identity_before_charging_and_before_accepting_response(self) -> None:
        for when in ("missing", "before", "after"):
            with self.subTest(when=when), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                database, _ = self._review_service(root, schema_version=10)
                try:
                    image = root / "dataset" / "safe" / "image.png"
                    if when == "missing":
                        image.unlink()
                    if when == "before":
                        image.write_bytes(b"changed")
                    calls = []

                    def rewriter(item):
                        calls.append(item["sampleId"])
                        image.write_bytes(b"changed")
                        return "a short caption"

                    service = TokenBudgetReviewService(
                        database, "job-review", counter=self._within_budget_counter(CaptionDisplayPolicy(False, True, False, ())),
                        rewriter=rewriter,
                    )
                    with self.assertRaisesRegex(TokenBudgetReviewConflictError, "image"):
                        service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                    self.assertEqual([1] if when == "after" else [], calls)
                    layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                    self.assertFalse(layout.resource_path("token-budget\\proposals\\1.json").exists())
                    operations = list(layout.resource_path("token-budget\\rewrites").glob("*.json"))
                    if when == "after":
                        operation = json.loads(operations[0].read_text(encoding="utf-8"))
                        self.assertEqual(("conflict", 1), (operation["status"], operation["httpAttempts"]))
                    else:
                        self.assertEqual([], operations)
                finally:
                    database.close()

    def test_rewrite_rejects_a_response_after_the_working_annotation_changes(self) -> None:
        policy = CaptionDisplayPolicy(False, True, False, ())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                def rewriter(_: dict[str, object]) -> str:
                    (root / "dataset" / "safe" / "image.json").write_text(json.dumps({
                        "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
                        "appearance": [], "tags": ["concurrent"], "environment": [], "nl": "manual edit",
                    }), encoding="utf-8")
                    return "short replacement caption"

                service = TokenBudgetReviewService(
                    database, "job-review", counter=self._within_budget_counter(policy), rewriter=rewriter,
                )
                with self.assertRaises(TokenBudgetReviewConflictError):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                operation = json.loads(next(layout.resource_path("token-budget\\rewrites").glob("*.json")).read_text(encoding="utf-8"))
                self.assertEqual("conflict", operation["status"])
                self.assertIn("baseAnnotationSha256", operation)
                self.assertFalse(layout.resource_path("token-budget\\proposals\\1.json").exists())
            finally:
                database.close()

    def test_rewrite_rejects_an_edit_between_response_check_and_recount(self) -> None:
        """The candidate must retain the digest captured before the outbound request."""
        policy = CaptionDisplayPolicy(False, True, False, ())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                service = TokenBudgetReviewService(
                    database, "job-review", counter=self._within_budget_counter(policy),
                    rewriter=lambda _: "short replacement caption",
                )
                original_current_annotation = service._current_annotation
                calls = 0

                def mutate_before_recount(*args: object) -> tuple[dict[str, object], str]:
                    nonlocal calls
                    calls += 1
                    if calls == 3:
                        (root / "dataset" / "safe" / "image.json").write_text(json.dumps({
                            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
                            "appearance": [], "tags": ["manual edit"], "environment": [], "nl": "manual caption",
                        }), encoding="utf-8")
                    return original_current_annotation(*args)

                service._current_annotation = mutate_before_recount  # type: ignore[method-assign]
                with self.assertRaises(TokenBudgetReviewConflictError):
                    service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                operation = json.loads(next(layout.resource_path("token-budget\\rewrites").glob("*.json")).read_text(encoding="utf-8"))
                self.assertEqual("conflict", operation["status"])
                self.assertFalse(layout.resource_path("token-budget\\proposals\\1.json").exists())
            finally:
                database.close()

    def test_rewrite_reuses_bounded_working_ocr_sidecar_context(self) -> None:
        policy = CaptionDisplayPolicy(False, True, False, ())
        sent: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, _ = self._review_service(root)
            try:
                job = database.get_job("job-review")
                config = json.loads(str(job["config_json"]))
                config["ocr"] = {"enabled": True, "llmMinConfidence": 0.8}
                database.connection.execute("UPDATE jobs SET config_json=? WHERE job_id='job-review'", (json.dumps(config),))
                layout = OverlayLayout.open_existing(str(job["overlay_root"]), "job-review")
                layout.write_ocr_sidecar("safe\\image.png", _ocr_context_sidecar("safe\\image.png"))

                def rewriter(item: dict[str, object]) -> str:
                    sent.append(item)
                    return "short replacement caption"

                service = TokenBudgetReviewService(
                    database, "job-review", counter=self._within_budget_counter(policy), rewriter=rewriter,
                )
                service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
            finally:
                database.close()
        self.assertEqual({"items": [["top-left", "Visible sign"]]}, sent[0]["ocrContext"])

    def test_rewrite_records_the_worker_outcome_http_attempts_and_keeps_string_callbacks_compatible(self) -> None:
        policy = CaptionDisplayPolicy(False, True, False, ())
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                job = database.get_job("job-review")
                config = json.loads(str(job["config_json"]))
                config["nl"]["apiPolicy"] = {"maxHttpAttempts": 3, "mainAttempts": 3}
                database.connection.execute(
                    "UPDATE jobs SET config_json=? WHERE job_id='job-review'", (json.dumps(config),)
                )
                def rewriter(item: dict[str, object]) -> NlOutcomeV1:
                    return NlOutcomeV1(
                        sampleId=int(item["sampleId"]), leaseId=str(item["leaseId"]),
                        relativeImagePath=str(item["relativeImagePath"]), nl="short replacement caption",
                        code=None, retriable=False, httpAttempts=3,
                    )

                service = TokenBudgetReviewService(
                    database, "job-review", counter=self._within_budget_counter(policy), rewriter=rewriter,
                )
                service.rewrite_short(sample_ids=[1], expected_versions={"1": 1})
                layout = OverlayLayout.open_existing(str(database.get_job("job-review")["overlay_root"]), "job-review")
                operation = json.loads(next(layout.resource_path("token-budget\\rewrites").glob("*.json")).read_text(encoding="utf-8"))
            finally:
                database.close()
        self.assertEqual(("completed", 3), (operation["status"], operation["httpAttempts"]))

    def test_recount_without_an_initial_overflow_is_a_bad_request_but_a_race_is_a_conflict(self) -> None:
        policy = CaptionDisplayPolicy(False, True, False, ())
        annotation = {
            "quality": [], "count": "solo", "character": "", "series": "", "artist": "",
            "appearance": [], "tags": ["candidate"], "environment": [], "nl": "candidate caption",
        }
        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                database.connection.execute("DELETE FROM issues WHERE job_id='job-review' AND sample_id=1")
                calls: list[int] = []
                service = TokenBudgetReviewService(
                    database,
                    "job-review",
                    counter=lambda *_: calls.append(1) or self._within_budget_counter(policy)(*_),
                )
                with self.assertRaises(TokenBudgetReviewError):
                    service.recount(1, expected_version=1, annotation=annotation)
                self.assertEqual([], calls)
            finally:
                database.close()

        with tempfile.TemporaryDirectory() as temporary:
            database, _ = self._review_service(Path(temporary))
            try:
                def resolves_during_count(*args: object) -> dict[str, object]:
                    database.connection.execute("UPDATE issues SET resolved_at=datetime('now') WHERE job_id='job-review' AND sample_id=1")
                    return self._within_budget_counter(policy)(*args)

                service = TokenBudgetReviewService(database, "job-review", counter=resolves_during_count)
                with self.assertRaises(TokenBudgetReviewConflictError):
                    service.recount(1, expected_version=1, annotation=annotation)
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
