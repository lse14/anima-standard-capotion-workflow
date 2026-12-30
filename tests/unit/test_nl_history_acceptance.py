from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core/src"))
sys.path.insert(0, str(ROOT / "tests/unit"))
from test_nl_runner import NlFixture, FakeNlTransport, _projection, _observation
from anima_core.overlay import OverlayError, OverlayLayout
from anima_core.nl_runner import NlApiCredentials
from anima_core.worker_protocol import encode_frame
from anima_core.path_safety import sha256_file
from anima_core.moss_sidecar import MossSidecarError, parse_moss_json


def _moss_output():
    return {
        "caption": {
            "long": "A cat sits beside a sunlit window.",
            "medium": "A cat sits beside a window.",
            "short": "A cat by a window.",
        },
        "watermark": [],
        "borders": ["none"],
    }


class NlHistoryAcceptanceTests(unittest.TestCase):
    def test_deep_or_unrepresentable_moss_json_is_a_validation_error(self):
        for raw in (b"[" * 2000 + b"]" * 2000, b"8" * 6000):
            with self.subTest(length=len(raw)), self.assertRaises(MossSidecarError):
                parse_moss_json(raw)

    def test_nl_splits_large_contexts_before_charging_and_only_rejects_the_oversized_sample(self):
        class FramedTransport(FakeNlTransport):
            def exchange(self, request):
                encode_frame(request)
                result = super().exchange(request)
                if request.method == "hello":
                    result.payload["concurrency"] = 7
                return result

        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp), sample_count=7, baseline_nl="")
            try:
                f.config.moduleBatchSize["nl"] = 7
                f.config.nl.update({"apiEnabled": True, "reuseOriginalNl": False, "useImage": True, "useFullJson": True})
                f.refresh_config()
                for i in range(1, 8):
                    key = "sample" if i == 1 else f"sample-{i}"
                    value = _projection("")
                    value["tags"] = ["a" * (300_000 if i == 1 else 200_000)]
                    (f.dataset / f"{key}.json").write_text(json.dumps(value), encoding="utf-8")
                transport = FramedTransport()
                runner = f.runner(transport, NlApiCredentials("https://example.test/v1", "model", "fake"))
                self.assertEqual("completed_with_issues", runner.run())
                self.assertEqual(2, transport.process)
                self.assertEqual([2, 3, 4, 5, 6, 7], [
                    item["sampleId"] for request in transport.requests if request.method == "process_batch"
                    for item in request.payload["items"]
                ])
                self.assertEqual(6, f.database.module_diagnostic_count("job-nl", "nl", "nl_http_attempts"))
                self.assertEqual(0, f.database.count_in_flight("job-nl"))
                self.assertEqual("failed", f.database.get_sample_state("job-nl", 1)["status"])
            finally:
                f.close()

    def test_missing_history_does_not_hash_image_or_fail_on_missing_optional_nl_field(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp), baseline_nl="")
            try:
                f.config.nl.update({"apiEnabled": False, "reuseOriginalNl": True})
                f.refresh_config()
                (f.dataset / "sample.json").write_text('{"tags":["cat"]}', encoding="utf-8")
                with patch("anima_core.db_nl_export.sha256_file", wraps=sha256_file) as hashed:
                    self.assertEqual("completed", f.runner(FakeNlTransport()).run())
                    hashed.assert_not_called()
                self.assertEqual(["cat"], json.loads(f.writer.view.read("sample", ".json"))["tags"])
            finally:
                f.close()

    def test_bad_nl_does_not_abort_the_rest_of_a_batch(self):
        for invalid in ("x" * 16385, "bad\x00text", "\ud800"):
            with self.subTest(length=len(invalid)), tempfile.TemporaryDirectory() as temp:
                f = NlFixture(Path(temp), sample_count=2)
                try:
                    f.config.nl.update({"apiEnabled": False, "reuseOriginalNl": True})
                    f.refresh_config()
                    (f.dataset / "sample.json").write_text(json.dumps(_projection(invalid)), encoding="utf-8")
                    self.assertEqual("completed_with_issues", f.runner(FakeNlTransport()).run())
                    self.assertEqual("failed", f.database.get_sample_state("job-nl", 1)["status"])
                    self.assertEqual("completed", f.database.get_sample_state("job-nl", 2)["status"])
                    self.assertEqual([2], [row[0] for row in f.database.connection.execute("SELECT sample_id FROM nl_history")])
                finally:
                    f.close()

    def test_reused_original_survives_job_deletion_and_checks_image_and_text(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp))
            try:
                f.config.nl.update({"apiEnabled": False, "reuseOriginalNl": True})
                f.refresh_config()
                self.assertEqual("completed", f.runner(FakeNlTransport()).run())
                history = f.database.verified_nl_history_for_sample("job-nl", 1)
                self.assertEqual("old caption", history["text"])
                self.assertEqual(hashlib.sha256(b"immutable-image").hexdigest(), history["image_sha256"])
                (f.dataset / "sample.png").write_bytes(b"different-image")
                self.assertIsNone(f.database.verified_nl_history_for_sample("job-nl", 1))
                (f.dataset / "sample.png").write_bytes(b"immutable-image")
                f.database.connection.execute("UPDATE nl_history SET text='tampered'")
                self.assertIsNone(f.database.verified_nl_history_for_sample("job-nl", 1))
                f.database.connection.execute("DELETE FROM jobs WHERE job_id='job-nl'")
                self.assertEqual(1, f.database.connection.execute("SELECT COUNT(*) FROM nl_history").fetchone()[0])
            finally:
                f.close()

    def test_history_restores_blank_nl_without_api_and_protects_current_manual_text(self):
        for current in ("", "New manual text"):
            with self.subTest(current=current), tempfile.TemporaryDirectory() as temp:
                f = NlFixture(Path(temp), baseline_nl=current)
                try:
                    f.database.archive_nl_for_sample("job-nl", 1, source="dropout", text="Archived caption")
                    f.config.nl.update({"apiEnabled": False, "reuseOriginalNl": True})
                    f.refresh_config()
                    transport = FakeNlTransport()
                    self.assertEqual("completed", f.runner(transport).run())
                    value = json.loads(f.writer.view.read("sample", ".json"))
                    self.assertEqual(current or "Archived caption", value["nl"])
                    self.assertEqual(0, transport.process)
                finally:
                    f.close()

    def test_missing_prepared_api_output_uses_the_exact_staged_response_until_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp), baseline_nl="")
            try:
                lease = f.scheduler.claim_batch("job-nl", "nl", "test", f.config.config_hash)[0]
                text = "A cat sits beside a sunlit window."
                f.database.mark_nl_request_started("job-nl", 1, lease_id=lease.leaseId)
                f.database.stage_nl_response("job-nl", 1, lease_id=lease.leaseId, nl=text,
                                             sha256=hashlib.sha256(text.encode()).hexdigest(), observation=_observation())
                with patch.object(OverlayLayout, "commit_prepared", side_effect=OSError("crash")):
                    with self.assertRaises(OSError):
                        f.writer.commit_staged("job-nl", 1, lease.leaseId)
                row = f.database.get_sample_state("job-nl", 1)
                f.layout.resolve_prepared(row["prepared_artifact_relative_path"]).unlink()
                f.database.mark_interrupted("job-nl")
                report = f.scheduler.recover("job-nl", confirmed=True, expected_config_hash=f.config.config_hash,
                    manifest_schema_version=1, protocol_version="1.0", verify_source_fingerprints=lambda: True,
                    commit_prepared=f.writer.recover_for_scheduler, commit_response_staged=f.writer.commit_staged)
                self.assertEqual((1, 0, 0), (report.committedPrepared, report.repeatedPrepared, report.pendingApiDecisions))
                self.assertEqual(text, json.loads(f.writer.view.read("sample", ".json"))["nl"])
                self.assertEqual(0, f.database.connection.execute("SELECT COUNT(*) FROM staged_nl").fetchone()[0])
            finally:
                f.close()

    def test_missing_moss_response_requires_explicit_confirmation_before_another_api_call(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp))
            try:
                f.config.nl.update({"promptVersion": "nl-default-prompt-moss-v1", "captionPreset": "moss-general",
                                    "apiEnabled": True, "reuseOriginalNl": False, "useImage": True, "useFullJson": False})
                f.refresh_config()
                lease = f.scheduler.claim_batch("job-nl", "nl", "test", f.config.config_hash)[0]
                f.database.record_count_observation_not_requested("job-nl", 1, lease_id=lease.leaseId, reason="moss_output")
                f.database.mark_nl_request_started("job-nl", 1, lease_id=lease.leaseId)
                with patch.object(OverlayLayout, "commit_moss_prepared", side_effect=OSError("crash")):
                    with self.assertRaises(OSError):
                        f.writer.write_moss_value(sample_id=1, lease_id=lease.leaseId, relative_image_path="sample.png",
                                                  moss=_moss_output())
                row = f.database.get_sample_state("job-nl", 1)
                f.layout.resolve_prepared(row["prepared_artifact_relative_path"]).unlink()
                f.database.mark_interrupted("job-nl")
                for _ in range(2):
                    report = f.scheduler.recover("job-nl", confirmed=True, expected_config_hash=f.config.config_hash,
                        manifest_schema_version=1, protocol_version="1.0", verify_source_fingerprints=lambda: True,
                        commit_prepared=f.writer.recover_for_scheduler, commit_response_staged=f.writer.commit_staged)
                    self.assertEqual((0, 0, 1), (report.committedPrepared, report.repeatedPrepared, report.pendingApiDecisions))
                    self.assertEqual("request_started", f.database.get_sample_state("job-nl", 1)["status"])
                self.assertEqual(1, f.scheduler.confirm_nl_api_outcome_unknown("job-nl", confirmed=True))
                self.assertEqual("pending", f.database.get_sample_state("job-nl", 1)["status"])
            finally:
                f.close()

    def test_invalid_prepared_nl_is_not_published_even_if_it_matches_the_stored_digest(self):
        for data in (b'{"nl":1}', b" " * 1_048_577, b"{}"):
            with self.subTest(size=len(data)), tempfile.TemporaryDirectory() as temp:
                f = NlFixture(Path(temp))
                try:
                    lease = f.scheduler.claim_batch("job-nl", "nl", "test", f.config.config_hash)[0]
                    path, digest = f.layout.write_prepared("nl", lease.leaseId, ".json", data)
                    relative = str(path.relative_to(f.layout.root)).replace("/", "\\")
                    f.database.stage_prepared_artifact("job-nl", 1, lease_id=lease.leaseId, relative_path=relative, sha256=digest)
                    with self.assertRaises(OverlayError):
                        f.writer.recover_prepared("job-nl", 1, relative, digest)
                    self.assertTrue(path.is_file())
                    self.assertFalse(f.layout.annotation_path("sample", ".json").exists())
                finally:
                    f.close()

    def test_prepared_recovery_is_idempotent_and_never_archives_unverified_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp))
            try:
                lease = f.scheduler.claim_batch("job-nl", "nl", "test", f.config.config_hash)[0]
                with patch.object(OverlayLayout, "commit_prepared", side_effect=OSError("crash")):
                    with self.assertRaises(OSError):
                        f.writer.write_value(sample_id=1, lease_id=lease.leaseId, annotation_key="sample", projection=_projection(), nl="Recovered caption")
                row = f.database.get_sample_state("job-nl", 1)
                path = f.layout.resolve_prepared(row["prepared_artifact_relative_path"])
                valid = path.read_bytes()
                path.write_text(json.dumps(_projection("UNVERIFIED")), encoding="utf-8")
                self.assertFalse(f.writer.recover_prepared("job-nl", 1, row["prepared_artifact_relative_path"], row["prepared_artifact_sha256"]))
                self.assertEqual(0, f.database.connection.execute("SELECT COUNT(*) FROM nl_history WHERE text='UNVERIFIED'").fetchone()[0])
                path.write_bytes(valid)
                before = f.database.connection.execute("SELECT COUNT(*) FROM nl_history").fetchone()[0]
                self.assertTrue(f.writer.recover_prepared("job-nl", 1, row["prepared_artifact_relative_path"], row["prepared_artifact_sha256"]))
                self.assertTrue(f.writer.recover_prepared("job-nl", 1, row["prepared_artifact_relative_path"], row["prepared_artifact_sha256"]))
                self.assertEqual(before, f.database.connection.execute("SELECT COUNT(*) FROM nl_history").fetchone()[0])
            finally:
                f.close()

    def test_prepared_moss_recovery_only_commits_the_moss_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            f = NlFixture(Path(temp))
            try:
                baseline_path = f.dataset / "sample.json"
                baseline_bytes = baseline_path.read_bytes()
                f.config.nl.update({
                    "promptVersion": "nl-default-prompt-moss-v1",
                    "captionPreset": "moss-general",
                    "apiEnabled": True,
                    "reuseOriginalNl": False,
                    "useImage": True,
                    "useFullJson": False,
                })
                f.refresh_config()
                lease = f.scheduler.claim_batch("job-nl", "nl", "test", f.config.config_hash)[0]
                f.database.mark_nl_request_started("job-nl", 1, lease_id=str(lease.leaseId))
                with patch.object(OverlayLayout, "commit_moss_prepared", side_effect=OSError("crash")):
                    with self.assertRaises(OSError):
                        f.writer.write_moss_value(
                            sample_id=1,
                            lease_id=lease.leaseId,
                            relative_image_path="sample.png",
                            moss=_moss_output(),
                        )

                row = f.database.get_sample_state("job-nl", 1)
                self.assertEqual("prepared", row["status"])
                self.assertEqual(0, f.database.connection.execute(
                    "SELECT COUNT(*) FROM nl_history WHERE job_id='job-nl'"
                ).fetchone()[0])
                with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded MOSS read")):
                    for _ in range(2):
                        self.assertTrue(f.writer.recover_prepared(
                            "job-nl", 1, row["prepared_artifact_relative_path"], row["prepared_artifact_sha256"]
                        ))

                self.assertEqual(baseline_bytes, baseline_path.read_bytes())
                self.assertEqual(_moss_output(), parse_moss_json(
                    f.layout.moss_sidecar_path("sample.png").read_bytes()
                ))
                self.assertFalse(f.layout.annotation_path("sample", ".json").exists())
                self.assertEqual(0, f.database.connection.execute(
                    "SELECT COUNT(*) FROM nl_history WHERE job_id='job-nl'"
                ).fetchone()[0])
            finally:
                f.close()


if __name__ == "__main__":
    unittest.main()
