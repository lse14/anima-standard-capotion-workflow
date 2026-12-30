"""Check the state of both the durable record and the annotation after an interrupted publication."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core/src"), str(ROOT / "tests/unit")]

import test_token_budget_overlay as token_fixtures
from test_replace_overlay import ReplaceOverlayFixture
from anima_caption_format import flat_txt_sha256
from anima_caption_format.normalizer import CaptionDisplayPolicy
from anima_core.overlay import OverlayError
from anima_core.scheduler import BoundedScheduler
from anima_core.token_budget_overlay import TokenBudgetOverlayError, TokenBudgetOverlayWriter
from anima_core.token_budget_protocol import TokenBudgetOutcomeV1, TokenBudgetProtocolError, validate_token_budget_outcome


class PublicationRecoveryTests(unittest.TestCase):
    def token_fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db, service, job, layout, view, lease = token_fixtures.TokenBudgetOverlayContractTests._prepared(Path(temp.name))
        self.addCleanup(service.close)
        self.addCleanup(db.close)
        config = json.loads(db.get_job(job)["config_json"])
        raw = json.loads(view.read("image", ".json"))
        policy = CaptionDisplayPolicy.from_mapping(config["captionFormat"])
        outcome = TokenBudgetOutcomeV1(
            "within_budget", 3, 3, {field: [] for field in ("quality", "environment", "tags", "appearance")},
            raw, flat_txt_sha256(raw, policy),
        )
        writer = TokenBudgetOverlayWriter(db, layout, view, job)
        planned = writer.plan_write(lease, "image", outcome, config["captionFormat"], config["tokenBudget"]["maxTokens"])
        path, digest = planned.prepare()
        BoundedScheduler(db).stage_prepared(lease, relative_path=path, sha256=digest)
        db.mark_interrupted(job)
        return writer, layout.resource_path(f"token-budget\\prepared\\{lease.leaseId}.json"), path, digest

    def test_wrong_record_cannot_publish_a_prepared_annotation(self):
        writer, record, path, digest = self.token_fixture()
        valid = json.loads(record.read_bytes())
        for patch_record in ({"maxTokens": valid["maxTokens"] + 1}, {"flatTextSha256": "a"*64},
                             {"schemaVersion": True}, {"status": []}, {"originalTokens": 4}, {"status": "trimmed"}):
            with self.subTest(patch_record=patch_record):
                record.write_text(json.dumps({**valid, **patch_record}), encoding="utf-8")
                self.assertFalse(writer.recover_prepared(writer.job_id, 1, path, digest))
                self.assertFalse(writer.layout.annotation_path("image", ".json").exists())
                self.assertFalse(writer.layout.resource_path(r"token-budget\records\1.json").exists())
                self.assertTrue(writer.layout.resolve_prepared(path).is_file())

    def test_io_failure_after_promotion_retains_a_retryable_lease(self):
        writer, record, path, digest = self.token_fixture()
        db, job = writer.database, writer.job_id
        def recover():
            return BoundedScheduler(db).recover(
                job, confirmed=True, expected_config_hash=db.get_job(job)["config_hash"],
                manifest_schema_version=1, protocol_version="1.0", verify_source_fingerprints=lambda: True,
                commit_prepared=writer.recover_prepared,
            )
        with patch.object(TokenBudgetOverlayWriter, "_publish_record", side_effect=OSError("disk full")):
            with self.assertRaises(TokenBudgetOverlayError):
                recover()
        self.assertEqual("prepared", db.get_sample_state(job, 1)["status"])
        self.assertTrue(writer.layout.annotation_path("image", ".json").is_file())
        self.assertEqual(1, recover().committedPrepared)
        self.assertEqual("completed", db.get_sample_state(job, 1)["status"])
        self.assertEqual(record.read_bytes(), writer.layout.resource_path(r"token-budget\records\1.json").read_bytes())

    def test_replace_must_not_adopt_another_module_or_lease_even_when_its_digest_matches(self):
        for owner, lease in (("classify", "lease-replace-overlay"), ("replace", "old-lease")):
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as temporary:
                fixture = ReplaceOverlayFixture(Path(temporary))
                try:
                    prepared, digest = fixture.layout.write_prepared(owner, lease, ".json", b"{}")
                    relative = fixture.layout.prepared_relative(owner, lease, ".json")
                    fixture.scheduler.stage_prepared(fixture.lease, relative_path=relative, sha256=digest)
                    with self.assertRaises(OverlayError):
                        fixture.recover()
                    self.assertTrue(prepared.is_file())
                    self.assertFalse(fixture.layout.annotation_path("sample", ".json").exists())
                finally:
                    fixture.close()

    def test_replace_checks_its_index_before_moving_any_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = ReplaceOverlayFixture(Path(temporary))
            try:
                fixture.config.replace["resourceFingerprint"] = "invalid"
                fixture.database.connection.execute(
                    "UPDATE jobs SET config_json=?,config_hash=?",
                    (json.dumps(fixture.config.to_dict()), fixture.config.config_hash),
                )
                path, digest = fixture.write_prepared()
                fixture.scheduler.stage_prepared(fixture.lease, relative_path=path, sha256=digest)
                with self.assertRaises(OverlayError):
                    fixture.recover()
                self.assertFalse(fixture.layout.annotation_path("sample", ".json").exists())
                self.assertTrue(fixture.layout.resolve_prepared(path).exists())
            finally:
                fixture.close()

    def test_invalid_worker_status_and_boolean_version_surface_as_protocol_errors(self):
        for invalid in ({"status": []}, {"schemaVersion": True}):
            payload = {"schemaVersion": 1, "payloadType": "token_budget_outcome", "status": "failed",
                       "code": "bad_json", "sampleId": 1, "leaseId": "lease", **invalid}
            with self.subTest(invalid=invalid), self.assertRaises(TokenBudgetProtocolError):
                validate_token_budget_outcome(payload, expected_sample_id=1, expected_lease_id="lease",
                                              original_annotation={}, caption_format={}, max_tokens=490)
