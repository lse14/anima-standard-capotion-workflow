"""Regression checks for large manifests and baseline annotations."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core/src"), str(ROOT / "tests/unit")]

from anima_core.annotation_backup import AnnotationBackupError, restore_to_staging, verify_backup, write_backup
from anima_core.annotation_json import ClassifyJsonError, parse_annotation_json
from anima_core.annotation_restore import AnnotationRestoreCoordinator, AnnotationRestoreError
from anima_core.contracts import JobConfig
from anima_core.db import StateDatabase
from anima_core.export_staging import create_hardlink_staging
from anima_core.job_preflight import JobPreparationService
from anima_core.manifest import ManifestBuilder, ManifestCancelled, ManifestError
from anima_core.overlay import BaselineView, OverlayLayout, WorkingAnnotationView
from anima_core.path_safety import (
    ImageIdentityError, PathSafetyError, canonicalize, ensure_within, file_fingerprint, read_annotation_state,
)
from anima_core.raw_e621 import RAW_E621_GROUPS
from anima_core.workspace import prepare_dataset
from test_scheduler import _job, _samples


class TaskCleanupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.layout = OverlayLayout.create(self.dataset, "cleanup")

    def test_discard_flat_overlay_uses_bounded_space_and_preserves_hardlinks(self):
        import tracemalloc
        prepared = self.layout.root / "prepared"
        for n in range(3000):
            if n % 500 == 0:
                source = self.dataset / f"original-{n}.txt"
                source.write_bytes(b"original")
            os.link(source, prepared / f"{n:064x}.txt")
        tracemalloc.start()
        try:
            self.layout.discard()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertFalse(prepared.exists())
        self.assertLess(peak, 1_048_576)
        self.assertEqual(6, sum(1 for p in self.dataset.iterdir() if p.read_bytes() == b"original"))

    def test_discard_refuses_misplaced_marker_even_with_the_expected_job_id(self):
        from anima_core.overlay import OverlayError, OVERLAY_MARKER
        other = self.root / "unrelated"
        other.mkdir()
        (other / OVERLAY_MARKER).write_bytes((self.layout.root / OVERLAY_MARKER).read_bytes())
        (other / "keep").write_text("keep", encoding="utf-8")
        with self.assertRaises(OverlayError):
            OverlayLayout("cleanup", self.dataset, other).discard()
        self.assertTrue((other / "keep").exists())

    def test_workspace_cleanup_rejects_changed_root_and_nested_links(self):
        from anima_core.workspace_cleanup import remove_owned_tree
        stage = self.root / "stage"
        stage.mkdir()
        original = stage.lstat()
        stage.rename(self.root / "previous")
        stage.mkdir()
        (stage / "keep").touch()
        with self.assertRaises(OSError):
            remove_owned_tree(stage, expected=original)
        self.assertTrue((stage / "keep").exists())
        target = self.dataset / "untouched"
        target.write_text("keep", encoding="utf-8")
        nested = stage / "nested"
        nested.mkdir()
        from types import SimpleNamespace
        lstat = Path.lstat
        def changed_path(path):
            if path == nested:
                return SimpleNamespace(st_mode=lstat(path).st_mode, st_file_attributes=0x400)
            return lstat(path)
        (nested / "keep").touch()
        with patch.object(Path, "lstat", changed_path):
            with self.assertRaisesRegex(OSError, "reparse point"):
                remove_owned_tree(stage, expected=stage.lstat())
        self.assertTrue((nested / "keep").exists())
        self.assertEqual("keep", target.read_text(encoding="utf-8"))


class AtomicStartupTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = self.root / "state.db"

    def test_large_commits_keep_the_configured_thirty_second_busy_timeout(self):
        database = StateDatabase.open(self.path)
        self.addCleanup(database.close)
        self.assertEqual(30_000, database.connection.execute("PRAGMA busy_timeout").fetchone()[0])

    def test_failure_to_enable_durable_writes_closes_the_partially_open_connection(self):
        StateDatabase.open(self.path).close()
        connection = sqlite3.connect(self.path, isolation_level=None)
        self.addCleanup(connection.close)

        def authorize(action, field, *_):
            if action == sqlite3.SQLITE_PRAGMA and field == "synchronous":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)
        with patch("anima_core.db.sqlite3.connect", return_value=connection):
            with self.assertRaises(sqlite3.DatabaseError):
                StateDatabase.open(self.path)
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_fresh_database_rolls_back_schema_and_version_if_verification_fails(self):
        with patch("anima_core.db_schema._missing_columns", return_value=["simulated_missing_column"]):
            with self.assertRaisesRegex(RuntimeError, "simulated_missing_column"):
                StateDatabase.open(self.path)
        raw = sqlite3.connect(self.path)
        try:
            self.assertEqual(0, raw.execute("PRAGMA user_version").fetchone()[0])
            self.assertEqual([], raw.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
        finally:
            raw.close()
        db = StateDatabase.open(self.path)
        self.addCleanup(db.close)
        self.assertEqual("ok", db.connection.execute("PRAGMA integrity_check").fetchone()[0])

    def test_missing_columns_are_restored_before_their_indexes_without_losing_jobs(self):
        db = StateDatabase.open(self.path)
        try:
            db.insert_job(_job("keep", self.root))
            db.connection.executescript("""
                DROP INDEX idx_state_activity;
                DROP INDEX idx_state_lease;
                ALTER TABLE sample_state DROP COLUMN lease_expires_at;
                PRAGMA user_version=4;
            """)
        finally:
            db.close()
        db = StateDatabase.open(self.path)
        self.addCleanup(db.close)
        self.assertIsNotNone(db.get_job("keep"))
        self.assertIn("lease_expires_at", [r[2] for r in db.connection.execute("PRAGMA index_info(idx_state_activity)")])

    def test_colliding_job_identity_cannot_remove_the_preexisting_job_or_its_progress(self):
        db = StateDatabase.open(self.path)
        self.addCleanup(db.close)
        db.insert_job(_job("keep", self.root))
        db.create_preflight_progress("keep", total_files=37)
        service = JobPreparationService(self.path)
        self.addCleanup(service.close)
        config = JobConfig(sourceRoot=str(self.root), workMode="in_place", overwriteMode="incremental")
        with patch("anima_core.job_preflight.uuid.uuid4") as identifier:
            identifier.return_value.hex = "keep"
            with self.assertRaises(sqlite3.IntegrityError):
                service._create_preflight_job(config, canonicalize(self.root), ocr_execution=None, total_files=0)
        self.assertIsNotNone(db.get_job("keep"))
        self.assertEqual(37, db.get_preflight_progress("keep")["total_files"])

    def test_another_reader_never_sees_a_preflight_header_without_its_progress(self):
        db = StateDatabase.open(self.path)
        self.addCleanup(db.close)
        service = JobPreparationService(self.path)
        self.addCleanup(service.close)
        config = JobConfig(sourceRoot=str(self.root), workMode="in_place", overwriteMode="incremental")

        def interrupted(job_id, **_):
            self.assertIsNone(db.connection.execute("SELECT job_id FROM jobs WHERE job_id=?", (job_id,)).fetchone())
            raise OSError("progress write failed")

        with patch.object(StateDatabase, "create_preflight_progress", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "progress write failed"):
                service._create_preflight_job(config, canonicalize(self.root), ocr_execution=None, total_files=0)
        self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])


class BulkProcessingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = StateDatabase.open(self.root / "state.db")
        self.addCleanup(self.db.close)
        self.db.insert_job(_job("bulk", self.root))

    def test_transaction_releases_the_writer_on_interrupt(self):
        class Interrupted(BaseException):
            pass

        with self.assertRaises(Interrupted):
            with self.db.transaction(immediate=True):
                self.db.connection.execute("UPDATE jobs SET pinned=1")
                raise Interrupted()
        self.assertFalse(self.db.connection.in_transaction)
        self.assertFalse(self.db.get_job("bulk")["pinned"])

    def test_deferred_constraint_failure_at_commit_rolls_back_the_page(self):
        con = self.db.connection
        con.execute("CREATE TABLE audit_probe(job TEXT REFERENCES jobs(job_id) DEFERRABLE INITIALLY DEFERRED)")
        with self.assertRaises(sqlite3.IntegrityError):
            with self.db.transaction(immediate=True):
                con.execute("UPDATE jobs SET pinned=1")
                con.execute("INSERT INTO audit_probe VALUES ('missing')")
        self.assertFalse(con.in_transaction)
        with self.db.transaction(immediate=True):
            self.assertFalse(self.db.get_job("bulk")["pinned"])
            self.assertEqual(0, con.execute("SELECT COUNT(*) FROM audit_probe").fetchone()[0])

    def _gate_fixture(self, count):
        dataset = self.root / "gate"
        dataset.mkdir()
        layout = OverlayLayout.create(dataset, "gate")
        self.db.insert_job(dict(_job("gate", dataset), status="running", current_module_id="token_budget",
                                overlay_root=str(layout.root)))
        self.db.insert_samples("gate", _samples(count))
        frozen = json.loads(self.db.get_job("gate")["config_json"])
        self.assertTrue(frozen["tokenBudget"]["enabled"])
        return frozen

    def test_gate_must_not_silently_skip_an_invalid_first_sample_id(self):
        from anima_core.pipeline import PipelineService
        frozen = self._gate_fixture(0)
        self.db.insert_samples("gate", [dict(_samples(1)[0], sample_id=0)])
        self.assertFalse(PipelineService._token_budget_export_gate(self.db, "gate", frozen))
        self.assertEqual(1, self.db.count("issues", "gate"))

    def test_gate_reuses_one_io_pool_for_the_entire_job(self):
        from anima_core.file_io import file_pool
        from anima_core.pipeline import PipelineService
        frozen = self._gate_fixture(1025)
        with patch("anima_core.file_io.file_pool", wraps=file_pool) as pools, patch(
            "anima_core.token_budget_overlay.TokenBudgetOverlayWriter.record_for_export"
        ):
            self.assertTrue(PipelineService._token_budget_export_gate(self.db, "gate", frozen))
            self.assertLessEqual(pools.call_count, 1)

    def test_gate_queries_pages_without_n_plus_one_and_batches_issue_updates(self):
        from anima_core.pipeline import PipelineService
        frozen = self._gate_fixture(1025)
        statements = []
        self.db.connection.set_trace_callback(statements.append)
        try:
            self.assertFalse(PipelineService._token_budget_export_gate(self.db, "gate", frozen))
        finally:
            self.db.connection.set_trace_callback(None)
        self.assertEqual(1025, self.db.count("issues", "gate"))
        self.assertEqual("reviewing", self.db.get_job("gate")["status"])
        self.assertLess(sum(s.strip().upper().startswith("SELECT") for s in statements), 120)
        self.assertLess(sum(s == "COMMIT" for s in statements), 20)

    def test_gate_cancellation_stops_before_the_next_page_and_keeps_no_stale_issues(self):
        from anima_core.pipeline import PipelineService
        frozen = self._gate_fixture(1025)
        counts = []
        def progress(checked, total):
            counts.append((checked, total))
            if checked and self.db.get_job("gate")["status"] == "running":
                self.db.begin_cancellation("gate")
                self.db.settle_cancellation("gate")

        with patch("anima_core.token_budget_overlay.TokenBudgetOverlayWriter.record_for_export") as verify:
            self.assertFalse(PipelineService._token_budget_export_gate(self.db, "gate", frozen, progress))
            self.assertLessEqual(verify.call_count, 512)
        self.assertEqual((0, 1025), counts[0])
        self.assertGreater(counts[-1][0], 0)
        self.assertEqual(0, self.db.count("issues", "gate"))
        self.assertEqual("cancelled_recoverable", self.db.get_job("gate")["status"])

    def test_candidate_count_avoids_sort_and_respects_windows_reserved_directory_names(self):
        for name in ("B.png", "a.png", "a.txt", "x.json"):
            (self.root / name).touch()
        hidden = self.root / "_UNLABELED"
        hidden.mkdir()
        (hidden / "excluded.png").touch()
        builder = ManifestBuilder(self.root, recursive=True)
        with patch("anima_core.manifest.windows_compare", side_effect=AssertionError("sorted candidate walk")):
            self.assertEqual(2, builder.count_candidate_images())
        self.assertEqual(["a.png", "B.png"], [p.name for p, _ in builder._iter_paths()])

    def test_cancelled_preflight_does_not_inspect_the_whole_directory_first(self):
        for i in range(100):
            (self.root / f"{i}.png").touch()
        builder = ManifestBuilder(self.root, recursive=True)
        with patch("anima_core.path_safety._is_reparse", return_value=False) as check:
            with self.assertRaises(ManifestCancelled):
                builder.count_candidate_images(cancel_check=lambda: True)
        self.assertLess(check.call_count, 100)

    def test_manifest_snapshot_reports_bad_png_crc_as_one_skippable_defect(self):
        from PIL import Image
        bad = self.root / "bad.png"
        Image.new("RGB", (16, 16)).save(bad)
        raw = bytearray(bad.read_bytes())
        # The final IDAT CRC precedes the 12-byte IEND chunk. Pixel decode still succeeds.
        raw[-13] ^= 1
        bad.write_bytes(raw)
        Image.new("RGB", (16, 16)).save(self.root / "good.png")
        builder = ManifestBuilder(self.root, recursive=False, invalid_image_action="skip")
        builder.scan_into(self.db, "bulk", batch_size=1)
        self.assertEqual(1, builder.image_issue_count)
        self.assertEqual([0, 1], [row["in_processing_scope"] for row in self.db.page_samples("bulk")])
        issue, = self.db.page_issues("bulk", limit=5)
        self.assertEqual(("image_decode_failed", 0), (issue["code"], issue["blocking"]))
        self.db.insert_job(_job("blocked", self.root))
        ManifestBuilder(self.root, recursive=False).scan_into(self.db, "blocked")
        blocking, = self.db.page_issues("blocked", limit=5)
        self.assertEqual(("image_decode_failed", 1), (blocking["code"], blocking["blocking"]))
        self.assertEqual(2, self.db.count("samples", "blocked"))

    def test_manifest_snapshot_checks_every_supported_format_without_leaking_handles(self):
        from PIL import Image
        for extension in ("bmp", "jpg", "jpeg", "webp", "png"):
            Image.new("RGB", (16, 20)).save(self.root / f"test-{extension}.{extension}")
        builder = ManifestBuilder(self.root, recursive=False)
        builder.scan_into(self.db, "bulk", batch_size=2)
        self.assertEqual((0, 5), (builder.image_issue_count, self.db.count("samples", "bulk")))
        for name in self.root.glob("test-*"):
            name.rename(name.with_suffix(".verified"))

    def test_manifest_snapshot_rejects_replaced_image_after_decode(self):
        from PIL import Image
        from anima_core.annotation_baseline import BaselineMismatch
        image = self.root / "sample.png"
        Image.new("RGB", (2, 2)).save(image)
        builder = ManifestBuilder(self.root, recursive=False)
        original = builder._record

        def change_image(*args, **kwargs):
            record = original(*args, **kwargs)
            image.write_bytes(b"this was never decoded")
            return record

        with patch.object(builder, "_record", side_effect=change_image):
            builder.scan_into(self.db, "bulk")
        with self.assertRaises(BaselineMismatch):
            self.db.freeze_incremental_preservation("bulk", overwrite_mode="rebuild", verify_manifest=True)

    def test_manifest_snapshot_rejects_replaced_annotation_after_text_validation(self):
        from PIL import Image
        from anima_core.annotation_baseline import BaselineMismatch
        Image.new("RGB", (2, 2)).save(self.root / "sample.png")
        annotation = self.root / "sample.txt"
        annotation.write_bytes(b"original")
        builder = ManifestBuilder(self.root, recursive=False)
        original = builder._record

        def change_text(*args, **kwargs):
            record = original(*args, **kwargs)
            annotation.write_bytes(b"\xff")
            return record

        with patch.object(builder, "_record", side_effect=change_text):
            builder.scan_into(self.db, "bulk")
        with self.assertRaises(BaselineMismatch):
            self.db.freeze_incremental_preservation("bulk", overwrite_mode="rebuild", verify_manifest=True)

    def test_manifest_snapshot_validates_and_hashes_each_sibling_in_one_open(self):
        import hashlib
        from PIL import Image
        Image.new("RGB", (2, 2)).save(self.root / "sample.png")
        txt = self.root / "sample.txt"
        meta = self.root / "sample.json"
        spaces = b"\xef\xbb\xbf" + b" " * (65536 - 4) + "\u3000".encode()
        raw = spaces + "猫\r\n".encode()
        txt.write_bytes(spaces)
        meta.write_bytes(raw)
        calls = {txt: 0, meta: 0}
        original = Path.open

        def observed(path, *args, **kwargs):
            if path in calls:
                calls[path] += 1
            return original(path, *args, **kwargs)

        builder = ManifestBuilder(self.root, recursive=False)
        with patch.object(Path, "open", observed):
            builder.scan_into(self.db, "bulk")
        row, = self.db.page_samples("bulk", limit=5)
        self.assertEqual("missing_or_blank", row["original_txt_state"])
        self.assertIsNone(row["original_txt_sha256"])
        self.assertEqual("nonblank", row["original_json_state"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), row["original_json_sha256"])
        self.assertEqual((2, len(spaces) + len(raw)), (builder.annotation_files, builder.annotation_bytes))
        self.assertEqual({txt: 1, meta: 1}, calls)

    def test_manifest_snapshot_rejects_incomplete_bom_even_in_blank_files_and_backups(self):
        import hashlib
        from anima_core.annotation_backup import _verify_entry, BackupScopeError
        for raw in (b"\xef", b"\xef\xbb"):
            txt = self.root / "sample.txt"
            txt.write_bytes(raw)
            with self.subTest(raw=raw, source="file"), self.assertRaises(PathSafetyError):
                read_annotation_state(txt)
            with zipfile.ZipFile(self.root / "backup.zip", "w") as archive:
                archive.writestr("sample.txt", raw)
                with self.subTest(raw=raw, source="backup"), self.assertRaises(BackupScopeError):
                    _verify_entry(archive, archive.getinfo("sample.txt"), hashlib.sha256(raw).hexdigest(), require_blank=True)

    def test_scan_reuses_manifest_unique_key_and_rejects_cross_batch_collision(self):
        from PIL import Image
        for name in ("A.png", "a.jpg"):
            Image.new("RGB", (2, 2)).save(self.root / name)
        builder = ManifestBuilder(self.root, recursive=False)
        with patch("anima_core.manifest.sqlite3.connect", side_effect=AssertionError("extra collision database")):
            with self.assertRaisesRegex(ManifestError, "annotationKey collision"):
                builder.scan_into(self.db, "bulk", batch_size=1)
        self.assertEqual(0, self.db.count("samples", "bulk"))
        with self.assertRaisesRegex(ManifestError, "annotationKey collision"):
            list(builder.iter_records())

    def test_pixel_limit_is_an_individual_defect_and_the_next_image_is_checked(self):
        from PIL import Image
        Image.new("RGB", (5, 5)).save(self.root / "a.png")
        Image.new("RGB", (2, 2)).save(self.root / "b.png")
        builder = ManifestBuilder(self.root, recursive=False, invalid_image_action="skip")
        with patch.object(Image, "MAX_IMAGE_PIXELS", 8):
            manifest = builder.scan_into(self.db, "bulk", batch_size=1)
        self.assertEqual(2, manifest.sampleCount)
        self.assertEqual([(1, 0, 0), (2, 1, 1)], [
            (row["sample_id"], row["in_processing_scope"], row["image_frame_count"])
            for row in self.db.page_samples("bulk")
        ])
        self.assertEqual([(1, "image_decode_failed", 0)], [
            (row["sample_id"], row["code"], row["blocking"]) for row in self.db.page_issues("bulk")
        ])

    def test_unsupported_animation_stops_at_the_second_frame(self):
        from PIL import Image, PngImagePlugin
        frames = [Image.new("RGB", (3, 2), (i, 0, 0)) for i in range(8)]
        frames[0].save(self.root / "animation.png", save_all=True, append_images=frames[1:])
        seek = PngImagePlugin.PngImageFile.seek
        visited = []

        def observe(image, frame):
            visited.append(frame)
            return seek(image, frame)

        with patch.object(PngImagePlugin.PngImageFile, "seek", observe):
            (record, defect), = ManifestBuilder(self.root, recursive=False).iter_scan_records()
        self.assertEqual((0, "image_multi_frame"), (record.imageFrameCount, defect.code))
        self.assertLessEqual(max(visited, default=0), 1)

    def _record_test_image(self, row):
        path = self.root / row["relative_image_path"]
        path.write_bytes(str(row["sample_id"]).encode())
        info = file_fingerprint(path)
        row.update(image_file_id=info["file_id"], image_size=info["size"], image_mtime_ns=info["mtime_ns"])

    def test_incremental_history_rejects_an_unbound_placeholder_row(self):
        self.db.insert_samples("bulk", _samples(1))
        (self.root / "1.png").write_bytes(b"unbound")
        (self.root / "1.json").write_text('{"nl":"Unverified caption."}', encoding="utf-8")
        with self.assertRaises(ImageIdentityError):
            self.db.freeze_incremental_preservation("bulk", overwrite_mode="incremental")
        self.assertIsNone(self.db.connection.execute("SELECT 1 FROM nl_history").fetchone())

    def test_incremental_checks_use_pages_and_read_json_once_outside_write_lock(self):
        rows = _samples(1003)
        for i in (1, 500, 501, 1003):
            self._record_test_image(rows[i - 1])
            (self.root / f"{i}.json").write_text('{"nl":"Same caption."}', encoding="utf-8")
        self.db.insert_samples("bulk", rows)
        reads = []
        original = Path.open

        def observe(path, *args, **kwargs):
            if path.suffix in {".json", ".png"}:
                self.assertFalse(self.db.connection.in_transaction)
                reads.append(path.name)
            return original(path, *args, **kwargs)

        statements = []
        self.db.connection.set_trace_callback(statements.append)
        with patch.object(Path, "open", observe):
            counts = self.db.freeze_incremental_preservation("bulk", overwrite_mode="incremental")
        self.db.connection.set_trace_callback(None)
        self.assertEqual({"preserved": 4, "processable": 999, "invalid": 0}, counts)
        for i in (1, 500, 501, 1003):
            self.assertEqual(1, reads.count(f"{i}.json"))
        self.assertGreaterEqual(sum("FROM samples WHERE job_id=" in q and "LIMIT" in q for q in statements), 2)
        self.db.freeze_incremental_preservation("bulk", overwrite_mode="rebuild")
        self.assertEqual(4, self.db.connection.execute("SELECT COUNT(*) FROM nl_history").fetchone()[0])
        self.assertEqual(0, self.db.connection.execute("SELECT SUM(incremental_preserve) FROM samples").fetchone()[0])

    def test_invalid_annotation_is_preserved_and_reported_without_losing_raw_e621(self):
        grouped = {key: [] for key in RAW_E621_GROUPS}
        grouped["general"] = ["cat"]
        payloads = [
            b'{"nl":"first","nl":"duplicate"}', b'{"tags":1}', b'{"count":NaN}',
            br'{"nl":"bad\u0000text"}', b'{"nl":"' + b"a" * 16385 + b'"}',
            b'{"extra":' + b"[" * 2000 + b"]" * 2000 + b"}",
            json.dumps(grouped).encode(), b'{"nl":"Valid caption."}',
        ]
        rows = _samples(len(payloads))
        for i, raw in enumerate(payloads, 1):
            self._record_test_image(rows[i - 1])
            (self.root / f"{i}.json").write_bytes(raw)
        self.db.insert_samples("bulk", rows)
        counts = self.db.freeze_incremental_preservation("bulk", overwrite_mode="incremental")
        self.assertEqual({"preserved": 8, "processable": 0, "invalid": 6}, counts)
        self.assertEqual(list(range(1, 7)), [r["sample_id"] for r in self.db.page_issues("bulk")])
        self.assertEqual([(8, "Valid caption.")], [
            tuple(r) for r in self.db.connection.execute("SELECT sample_id,text FROM nl_history")
        ])
        for i, raw in enumerate(payloads, 1):
            self.assertEqual(raw, (self.root / f"{i}.json").read_bytes())

    def test_large_siblings_have_bounded_reads_and_validate_trailing_utf8(self):
        self.db.insert_samples("bulk", _samples(2))
        txt = self.root / "1.txt"
        txt.write_bytes(b"a" * 2_000_000)
        (self.root / "2.json").write_bytes(b'{"x":"' + b"b" * 2_000_000 + b'"}')
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
            self.assertEqual("nonblank", read_annotation_state(txt))
            counts = self.db.freeze_incremental_preservation("bulk", overwrite_mode="incremental")
        self.assertEqual({"preserved": 2, "processable": 0, "invalid": 2}, counts)
        with txt.open("ab") as handle:
            handle.write(b"\xff")
        with self.assertRaises(PathSafetyError):
            read_annotation_state(txt)

    def test_small_annotations_do_not_preallocate_the_entire_protocol_limit(self):
        import tracemalloc
        from anima_core.annotation_json import read_annotation_bytes
        from anima_core.ocr_sidecar import read_ocr_sidecar_bytes
        from anima_core.path_safety import sha256_file

        path = self.root / "tiny.json"
        path.write_bytes(b"{}")
        for reader in (lambda p: read_annotation_bytes(p, 1_048_576), read_ocr_sidecar_bytes, sha256_file):
            with self.subTest(reader=reader):
                tracemalloc.start()
                try:
                    reader(path)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 131_072)

    def test_worker_annotation_read_limits_apply_to_baseline_and_overlay(self):
        dataset = self.root / "data"
        dataset.mkdir()
        layout = OverlayLayout.create(dataset, "bulk")
        view = WorkingAnnotationView(BaselineView(dataset), layout)
        for suffix, limit in ((".json", 1_048_576), (".txt", 262_144)):
            for destination in (dataset / ("a" + suffix), layout.annotation_path("a", suffix)):
                destination.write_bytes(b"x" * limit)
                self.assertEqual(limit, len(view.read("a", suffix)))
                destination.write_bytes(b"x" * (limit + 1))
                with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
                    with self.assertRaises(ClassifyJsonError):
                        view.read("a", suffix)
                destination.unlink()

    def test_invalid_unicode_and_infinite_numbers_cannot_reach_worker_frames(self):
        for data in (br'{"tags":["\ud800"]}', br'{"extra":{"\udc00":"x"}}', b'{"extra":1e999}'):
            with self.assertRaises(ClassifyJsonError):
                parse_annotation_json(data)
        self.assertEqual({"tags": ["🐈"]}, parse_annotation_json(br'{"tags":["\ud83d\udc08"]}'))

    def test_full_copy_fingerprint_is_computed_outside_the_database_transaction(self):
        self.db.insert_samples("bulk", _samples(1))
        image = self.root / "1.png"
        image.write_bytes(b"copy")

        def inspect(path):
            self.assertFalse(self.db.connection.in_transaction)
            return file_fingerprint(path)

        with patch("anima_core.job_preflight.file_fingerprint", inspect):
            JobPreparationService._rebind_full_copy_manifest(self.db, "bulk", self.root)
        self.assertEqual(file_fingerprint(image)["file_id"], self.db.page_samples("bulk")[0]["image_file_id"])

    def test_journal_write_retries_transient_file_denial_and_preserves_original_on_failure(self):
        from anima_core.path_safety import atomic_write_bytes
        target = self.root / "journal.json"
        target.write_bytes(b"before")
        denied = PermissionError("temporarily locked")
        denied.winerror = 5
        publish = os.replace
        attempts = []
        def once(source, destination):
            attempts.append(destination)
            if len(attempts) == 1:
                raise denied
            return publish(source, destination)
        with patch("anima_core.path_safety.os.replace", once), patch("time.sleep"):
            atomic_write_bytes(self.root, "journal.json", b"complete")
        self.assertEqual(2, len(attempts))
        with patch("anima_core.path_safety.os.replace", side_effect=denied) as retry, patch("time.sleep"):
            with self.assertRaises(PermissionError):
                atomic_write_bytes(self.root, "journal.json", b"never")
        self.assertEqual(5, retry.call_count)
        self.assertEqual(b"complete", target.read_bytes())
        self.assertFalse(list(self.root.glob("journal.json.*.tmp")))

    def test_copy_recovers_from_transient_directory_denial_and_preserves_an_empty_output_on_failure(self):
        source, output = self.root / "source", self.root / "output"
        source.mkdir()
        (source / "a.png").write_bytes(b"photo")
        output.mkdir()
        placeholder_id = output.stat().st_ino
        denied = PermissionError("locked directory")
        denied.winerror = 5
        with patch("anima_core.workspace.os.replace", side_effect=denied) as publish, patch("time.sleep"):
            with self.assertRaises(PermissionError):
                prepare_dataset(source, output, "full_copy", "bulk")
        self.assertGreater(publish.call_count, 1)
        self.assertLessEqual(publish.call_count, 20)
        self.assertEqual(placeholder_id, output.stat().st_ino)
        self.assertFalse((self.root / "output.anima-empty").exists())
        original = os.replace

        def first_denied(old, new):
            if publish.call_count == 1:
                raise denied
            return original(old, new)

        with patch("anima_core.workspace.os.replace", side_effect=first_denied) as publish:
            prepare_dataset(source, output, "full_copy", "bulk")
        self.assertEqual(b"photo", (output / "a.png").read_bytes())

    def test_copy_does_not_delete_a_directory_swapped_into_the_staging_path(self):
        source, output = self.root / "source", self.root / "output"
        source.mkdir()
        (source / "a.png").write_bytes(b"photo")
        staging = self.root / ".output.anima-copy-bulk"

        def switch_directory(progress):
            staging.rename(self.root / "moved-stage")
            staging.mkdir()
            (staging / "keep.txt").write_bytes(b"unrelated")
            raise InterruptedError()

        with self.assertRaises(InterruptedError):
            prepare_dataset(source, output, "full_copy", "bulk", switch_directory)
        self.assertEqual(b"unrelated", (staging / "keep.txt").read_bytes())
        self.assertFalse(output.exists())

    def test_path_components_are_not_statted_twice_or_cached_across_checks(self):
        target = self.root / "state.db"
        with patch("anima_core.path_safety.os.lstat", wraps=os.lstat) as inspect:
            canonicalize(target)
            canonicalize(target)
        self.assertEqual(2, sum(call.args[0] == target for call in inspect.call_args_list))

    def test_containment_checks_shared_components_once_and_revalidates_each_operation(self):
        child = self.root / "state.db"
        with patch("anima_core.path_safety.os.lstat", wraps=os.lstat) as inspect:
            self.assertEqual(child, ensure_within(self.root, child))
            self.assertEqual(child, ensure_within(self.root, child))
        self.assertEqual(2, sum(call.args[0] == self.root for call in inspect.call_args_list))
        self.assertEqual(2, sum(call.args[0] == child for call in inspect.call_args_list))
        with patch("anima_core.path_safety._is_reparse", side_effect=lambda path: path == self.root):
            with self.assertRaises(PathSafetyError):
                ensure_within(self.root, child)
        with self.assertRaises(PathSafetyError):
            ensure_within(self.root, self.root.parent / (self.root.name + "-other") / "x")

    def test_overlay_writes_inspect_ancestors_once_per_operation_and_reject_redirects(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        layout = OverlayLayout.create(dataset, "bulk")
        for write in (
            lambda: layout.write_annotation("nested\\item", ".json", b"{}"),
            lambda: layout.write_resource("nested\\item.json", b"{}"),
            lambda: layout.write_prepared("classify", "id", ".json", b"{}"),
        ):
            with patch("anima_core.path_safety.os.lstat", wraps=os.lstat) as inspect:
                write()
                write()
            self.assertEqual(2, sum(c.args[0] == layout.root for c in inspect.call_args_list))
            with patch("anima_core.path_safety._is_reparse", side_effect=lambda p: p == layout.root):
                with self.assertRaises(PathSafetyError):
                    write()
        with self.assertRaises(PathSafetyError):
            layout.write_resource("..\\escape", b"bad")
        with self.assertRaises(PathSafetyError):
            layout.write_annotation("..\\escape", ".json", b"bad")
        self.assertFalse((layout.root / "escape").exists())
        self.assertFalse((layout.root / "escape.json").exists())

    def test_prepared_artifact_digest_binds_the_intended_bytes_before_disk_write(self):
        from anima_core.overlay import OverlayError
        from anima_core.path_safety import atomic_write_bytes
        dataset = self.root / "dataset"
        dataset.mkdir()
        layout = OverlayLayout.create(dataset, "bulk")

        def corrupt(root, relative, data):
            return atomic_write_bytes(root, relative, b'{"wrong":true}')

        with patch("anima_core.overlay.atomic_write_bytes", side_effect=corrupt):
            prepared, digest = layout.write_prepared("classify", "id", ".json", b"{}")
        with self.assertRaises(OverlayError):
            layout.commit_prepared(str(prepared.relative_to(layout.root)), digest, "item", ".json")
        self.assertFalse(layout.annotation_path("item", ".json").exists())

    def test_failed_hardlink_stage_does_not_remove_a_swapped_in_directory(self):
        dataset, stage = self.root / "dataset", self.root / "stage"
        dataset.mkdir()
        (dataset / "x.png").write_bytes(b"image")

        def fail_link(*args):
            stage.rename(self.root / "old-stage")
            stage.mkdir()
            (stage / "keep.txt").write_bytes(b"unrelated")
            raise OSError("interrupted")

        with patch("anima_core.export_staging.os.link", fail_link):
            with self.assertRaises(OSError):
                create_hardlink_staging(dataset, stage)
        self.assertEqual(b"unrelated", (stage / "keep.txt").read_bytes())

    def test_restore_does_not_remove_a_stage_it_failed_to_create(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        backup = self.root / "backup.zip"
        backup.touch()
        layout = OverlayLayout.create(dataset, "bulk")
        created = []

        def conflict(source, stage, **kwargs):
            stage.mkdir()
            created.append(stage / "keep.txt")
            created[-1].write_bytes(b"unrelated")
            raise FileExistsError("concurrent creation")

        with patch("anima_core.annotation_restore.create_hardlink_staging", conflict):
            with self.assertRaises(AnnotationRestoreError):
                AnnotationRestoreCoordinator(layout).restore(backup)
        self.assertEqual(b"unrelated", created[0].read_bytes())

    def test_restore_never_promotes_a_swapped_in_stage(self):
        dataset = self.root / "dataset"
        dataset.mkdir()
        (dataset / "a.png").write_bytes(b"original")
        layout = OverlayLayout.create(dataset, "bulk")
        backup = self.root / "backup.zip"
        backup.touch()
        foreign = []
        def switch_backup(_, stage, **kwargs):
            stage.rename(stage.with_name("unpublished"))
            stage.mkdir()
            foreign.append(stage / "keep.txt")
            foreign[0].write_bytes(b"unrelated")
            return 1
        with patch("anima_core.annotation_restore.restore_to_staging", switch_backup):
            with self.assertRaises(AnnotationRestoreError):
                AnnotationRestoreCoordinator(layout).restore(backup)
        self.assertEqual(b"original", (dataset / "a.png").read_bytes())
        self.assertEqual(b"unrelated", foreign[0].read_bytes())

    def test_restore_overlaps_independent_fsyncs_and_checks_each_file(self):
        import threading
        import time
        from anima_core.path_safety import atomic_write_stream
        original = self.root / "original"
        original.mkdir()
        stage = self.root / "stage"
        stage.mkdir()
        rows = []
        for i in range(42):
            rows.append({"sample_id": i + 1, "annotation_key": str(i), "in_processing_scope": True})
            (original / f"{i}.txt").write_bytes(bytes([i]) * 1200)
            (stage / f"{i}.json").write_bytes(b"stale")
        backup = write_backup(original, self.root / "backup.zip", lambda cursor: [] if cursor else rows)
        guard = threading.Lock()
        active = peak = 0
        def publish(*args):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.004)
                return atomic_write_stream(*args)
            finally:
                with guard:
                    active -= 1
        with patch("anima_core.annotation_backup.atomic_write_stream", publish):
            self.assertEqual(84, restore_to_staging(backup, stage))
        self.assertIn(peak, range(2, 5))
        self.assertEqual(0, active)
        for i in range(42):
            self.assertEqual(bytes([i]) * 1200, (stage / f"{i}.txt").read_bytes())
            self.assertFalse((stage / f"{i}.json").exists())

    def test_backup_read_failure_releases_open_manifest_before_returning_to_the_caller(self):
        original = self.root / "original"
        original.mkdir()
        stage = self.root / "stage"
        stage.mkdir()
        rows = []
        for i in range(24):
            rows.append({"sample_id": i + 1, "annotation_key": str(i), "in_processing_scope": True})
            (original / f"{i}.txt").write_bytes(b"source")
        backup = write_backup(original, self.root / "input.zip", lambda cursor: [] if cursor else rows)

        for operation in (verify_backup, restore_to_staging):
            with self.subTest(operation=operation.__name__):
                handles = []

                def fail(archive, *_args, **_kwargs):
                    handles.append(archive.fp)
                    raise AnnotationBackupError("injected archive read failure")

                args = (backup,) if operation is verify_backup else (backup, stage)
                with patch("anima_core.annotation_backup._verify_entry", fail):
                    try:
                        operation(*args)
                    except AnnotationBackupError as exc:
                        self.assertEqual("injected archive read failure", str(exc))
                        self.assertTrue(handles)
                        # Keep the traceback alive, as a caller preparing a retry would.
                        try:
                            self.assertTrue(all(handle.closed for handle in handles))
                        finally:
                            for handle in handles:
                                handle.close()
                    else:
                        self.fail("backup read error was lost")
                self.assertEqual(backup, verify_backup(backup))

    def test_large_annotation_backup_and_restore_stream_bytes(self):
        original = self.root / "original"
        original.mkdir()
        staging = self.root / "stage"
        staging.mkdir()
        content = b"x" * 4_000_000
        (original / "a.txt").write_bytes(content)

        def page(cursor):
            return [] if cursor else [{"sample_id": 1, "annotation_key": "a", "in_processing_scope": True}]

        with patch.object(zipfile.ZipFile, "read", side_effect=AssertionError("entire ZIP entry in memory")):
            path = write_backup(original, self.root / "archive.zip", page)
            self.assertEqual(2, restore_to_staging(path, staging))
        self.assertEqual(content, (staging / "a.txt").read_bytes())

    def test_backup_never_overwrites_or_unlinks_destinations_created_by_another_writer(self):
        target = self.root / "new.zip"
        partial = self.root / "new.zip.partial"
        make_temp = tempfile.mkstemp

        def compete(*args, **kwargs):
            partial.write_bytes(b"other writer")
            return make_temp(*args, **kwargs)

        with patch("anima_core.annotation_backup.tempfile.mkstemp", compete):
            with self.assertRaises((AnnotationBackupError, FileExistsError)):
                write_backup(self.root, target, lambda cursor: [])
        self.assertEqual(b"other writer", partial.read_bytes())
        partial.unlink()

        def late_conflict(cursor):
            target.write_bytes(b"other backup")
            return []

        with self.assertRaises((AnnotationBackupError, FileExistsError)):
            write_backup(self.root, target, late_conflict)
        self.assertEqual(b"other backup", target.read_bytes())
        self.assertFalse(partial.exists())

    def test_backup_collision_checks_match_the_windows_manifest(self):
        source = self.root / "data"
        source.mkdir()
        names = ("straße", "strasse")
        for key in names:
            (source / (key + ".txt")).write_text(key, encoding="utf-8")
        rows = [{"sample_id": i, "annotation_key": key, "in_processing_scope": 1}
                for i, key in enumerate(names, 1)]
        target = write_backup(source, self.root / "utf8.zip", lambda cursor: [] if cursor else rows)
        staging = self.root / "stage"
        staging.mkdir()
        self.assertEqual(4, restore_to_staging(target, staging))
        for key in names:
            self.assertEqual(key, (staging / (key + ".txt")).read_text(encoding="utf-8"))

        with zipfile.ZipFile(self.root / "duplicates.zip", "w") as archive:
            archive.writestr("manifest.jsonl", "\n".join(json.dumps({"path": n, "exists": False})
                                                      for n in ("a.txt", "A.txt")))
        with self.assertRaises(AnnotationBackupError):
            verify_backup(self.root / "duplicates.zip")

    def test_corrupt_backup_metadata_cannot_be_reused_or_overwrite_staging(self):
        archive = self.root / "backup.zip"
        target = self.root / "a.txt"
        target.write_bytes(b"existing")
        for entry in ({"path": ["x"], "exists": True}, {"path": "a.txt", "exists": "no"},
                      {"path": "a.txt", "exists": True},
                      {"path": "a.txt", "exists": True, "sha256": "0" * 64, "mtimeNs": 0, "size": 3}):
            with self.subTest(entry=entry):
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("manifest.jsonl", json.dumps(entry))
                    z.writestr("a.txt", b"new")
                with self.assertRaises(AnnotationBackupError):
                    verify_backup(archive)
                with self.assertRaises(AnnotationBackupError):
                    restore_to_staging(archive, self.root)
                self.assertEqual(b"existing", target.read_bytes())

    def _repair_inputs(self, count):
        self.db.insert_job(_job("child", self.root))
        for job in ("bulk", "child"):
            self.db.insert_samples(job, _samples(count))
        self.db.create_repair_link("child", "bulk")
        self.db.connection.execute(
            """INSERT INTO issues(issue_id, job_id, sample_id, relative_image_path, module_id, code,
                   severity, blocking, retriable, repair_start_module, message, attempt, updated_at)
               SELECT 'issue-'||sample_id, job_id, sample_id, relative_image_path, 'classify', 'retry',
                   'error',1,1,'classify','old',2,'now' FROM samples WHERE job_id='bulk'"""
        )

    def test_repair_page_work_is_bounded_by_the_requested_range(self):
        self._repair_inputs(5000)
        steps = 0
        def tick():
            nonlocal steps
            steps += 100
            return 0
        self.db.connection.set_progress_handler(tick, 100)
        try:
            page = self.db.stage_repair_target_page("child", "bulk", after_sample_id=1000, limit=25)
        finally:
            self.db.connection.set_progress_handler(None, 0)
        self.assertEqual(list(range(1001, 1026)), page)
        self.assertLess(steps, 25_000)

    def test_repair_refreshes_only_committed_artifacts_without_trusting_a_later_edit(self):
        self._repair_inputs(2)
        self.assertEqual([1, 2], self.db.stage_repair_target_page("child", "bulk", after_sample_id=None))
        self.db.connection.execute(
            """UPDATE samples SET original_txt_sha256=?,original_txt_state='nonblank' WHERE job_id='bulk'""",
            ("a" * 64,),
        )
        self.db.connection.execute(
            """UPDATE sample_state SET current_module_id='export',
               status=CASE sample_id WHEN 1 THEN 'completed' ELSE 'skipped' END WHERE job_id='child'"""
        )
        self.db.connection.execute(
            "INSERT INTO export_artifacts VALUES ('child', 1, 'json', 'prepared.json', ?)", ("b" * 64,),
        )
        self.db.connection.execute("UPDATE jobs SET status='succeeded' WHERE job_id='child'")
        (self.root / "1.json").write_bytes(b"unrelated change after commit")
        self.assertEqual(1, self.db.update_repair_parent_baselines("child"))
        first, second = self.db.page_samples("bulk")
        self.assertEqual((None, "b" * 64), (first["original_txt_sha256"], first["original_json_sha256"]))
        self.assertEqual(("missing_or_blank", "nonblank"), (first["original_txt_state"], first["original_json_state"]))
        self.assertEqual(("a" * 64, None), (second["original_txt_sha256"], second["original_json_sha256"]))

    def test_publishing_a_partial_repair_never_closes_the_skipped_parent_issue(self):
        from anima_core.export_settlement import record_published_export

        self._repair_inputs(2)
        self.assertEqual([1, 2], self.db.stage_repair_target_page("child", "bulk", after_sample_id=None))
        conn = self.db.connection
        conn.execute("UPDATE samples SET original_txt_state='nonblank',original_txt_sha256=? WHERE job_id='bulk'",
                     ("a" * 64,))
        conn.execute("""UPDATE sample_state SET current_module_id='export',
                        status=CASE WHEN sample_id=1 THEN 'completed' ELSE 'skipped' END WHERE job_id='child'""")
        conn.execute("INSERT INTO export_artifacts VALUES ('child',1,'txt','1.txt',?)", ("b" * 64,))
        for status in ("running", "exporting", "committing"):
            self.db.set_job_status("child", status, current_module_id="export")
        for _ in range(2):
            self.assertEqual("succeeded_with_issues", record_published_export(self.db, "child", unlabeled=1))
            self.assertEqual(["b" * 64, "a" * 64], [
                row["original_txt_sha256"] for row in self.db.page_samples("bulk")
            ])
            self.assertEqual([2], [r[0] for r in conn.execute(
                "SELECT sample_id FROM issues WHERE job_id='bulk' AND resolved_at IS NULL"
            )])
            self.assertEqual((1, 1), self.db.repair_candidate_summary("bulk"))

    def test_repair_parent_issue_settlement_pages_linked_rows(self):
        import tracemalloc
        self._repair_inputs(6000)
        self.db.connection.execute("""INSERT INTO repair_targets SELECT 'child',sample_id,'classify'
                                      FROM samples WHERE job_id='child'""")
        self.db.connection.execute("""INSERT INTO repair_target_issues SELECT 'child',sample_id,issue_id
                                      FROM issues WHERE job_id='bulk'""")
        self.db.connection.execute(
            """INSERT INTO issues(issue_id, job_id, sample_id, relative_image_path, module_id, code,
                   severity, blocking, retriable, repair_start_module, message, attempt, updated_at)
               SELECT 'child-'||sample_id, job_id, sample_id, relative_image_path, 'classify', 'retry',
                   'warning',0,1,'classify','new',1,'now' FROM samples WHERE job_id='child' AND sample_id%3=0"""
        )
        self.assertEqual(0, self.db.resolve_repaired_parent_issues("child"))
        self.db.connection.execute("UPDATE jobs SET status='succeeded' WHERE job_id='child'")
        self.db.connection.execute("UPDATE sample_state SET current_module_id='export',status='completed' WHERE job_id='child'")
        self.db.connection.execute(
            """INSERT INTO export_artifacts SELECT 'child',sample_id,'txt',annotation_key||'.txt',?
               FROM samples WHERE job_id='child'""", ("a" * 64,),
        )
        tracemalloc.start()
        try:
            self.assertEqual(4000, self.db.resolve_repaired_parent_issues("child"))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(2000, self.db.connection.execute(
            """SELECT count(*) FROM issues WHERE job_id='bulk' AND resolved_at IS NULL
               AND message='new' AND attempt=3 AND severity='warning'"""
        ).fetchone()[0])
        self.assertLess(peak, 1_200_000)

    def test_history_deduplication_does_not_scan_other_images_with_the_same_text(self):
        def record(i):
            return self.db.record_nl_history(
                dataset_root_key="bulk", dataset_root=str(self.root), sample_identity=str(i),
                relative_image_path=f"{i}.png", annotation_key=str(i), source="original_json", text="Same caption.",
            )

        for i in range(400):
            record(i)
        steps = 0

        def tick():
            nonlocal steps
            steps += 50
            return 0

        self.db.connection.set_progress_handler(tick, 50)
        self.assertEqual(record(400), record(400))
        self.assertLess(steps, 1500)
