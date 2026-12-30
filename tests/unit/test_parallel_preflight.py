"""The ordered manifest writer is the only process allowed to touch job state."""
from __future__ import annotations

import hashlib
import multiprocessing
import os
import sys
import tempfile
import threading
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core/src"), str(ROOT / "tests/unit")]

from anima_core.db import StateDatabase
from anima_core.manifest import ManifestBuilder, ManifestCancelled, ManifestError
from test_scheduler import _job


def _child_exit(value):
    os._exit(7)


def _block(value):
    threading.Event().wait(30)


class ParallelPreflightTests(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "images"
        self.root.mkdir()
        self.db = StateDatabase.open(self.root.parent / "state.db")
        self.addCleanup(self.db.close)
        self.db.insert_job(_job("scan", self.root))
        self.builder = ManifestBuilder(self.root, recursive=False, invalid_image_action="skip")
        self.pids = {p.pid for p in multiprocessing.active_children()}
        source = self.root / "img.00.png"
        Image.new("RGB", (8, 8)).save(source)
        data = source.read_bytes()
        for n in range(1, 35):
            source.with_name(f"img.{n:02d}.png").write_bytes(data)
        self.annotation = "标签".encode()
        (self.root / "img.17.txt").write_bytes(self.annotation)
        (self.root / "img.08.png").write_bytes(b"not a png")
        (self.root / "img.08.json").write_bytes(b"{}")
        (self.root / "sub").mkdir()
        (self.root / "sub/img.00.png").write_bytes(data)
        (self.root / "sub/img.00.txt").write_bytes(b"outside")

    def tearDown(self):
        self.assertFalse({p.pid for p in multiprocessing.active_children()} - self.pids)

    def scan(self, **kwargs):
        with patch("anima_core.manifest.scan_limits", return_value=(2, 64)), \
             patch.object(self.builder, "_record", side_effect=AssertionError("parent decoded image")):
            return self.builder.scan_into(self.db, "scan", batch_size=2, **kwargs)

    def test_preserves_serial_metadata_order_scope_and_parent_filters(self):
        expected = [row.storage_values() for row in self.builder._iter_scan_records_with_scope()]
        filters = warnings.filters[:]
        ticks = []
        manifest = self.scan(on_progress=lambda n, total: ticks.append((n, total)))
        self.assertEqual(36, manifest.sampleCount)
        self.assertEqual([(n, 35) for n in range(1, 36)], ticks)
        rows = self.db.page_samples("scan")
        self.assertEqual(expected, [{k: row[k] for k in expected[0]} for row in rows])
        self.assertEqual(hashlib.sha256(self.annotation).hexdigest(), rows[17]["original_txt_sha256"])
        self.assertEqual((1, len(self.annotation)), (self.builder.annotation_files, self.builder.annotation_bytes))
        issue, = self.db.page_issues("scan", limit=10)
        self.assertEqual((9, "image_decode_failed", 0), (issue["sample_id"], issue["code"], issue["blocking"]))
        self.assertEqual(filters, warnings.filters)

    def test_cancellation_discards_pending_groups_and_partial_state(self):
        ticks = []
        with self.assertRaises(ManifestCancelled):
            self.scan(on_progress=lambda n, _: ticks.append(n), cancel_check=lambda: len(ticks) == 11)
        self.assertEqual(list(range(1, 12)), ticks)
        self.assertEqual(0, self.db.count("samples", "scan"))
        self.assertEqual(0, self.db.count("issues", "scan"))

    def test_child_read_error_and_parent_write_error_are_recoverable(self):
        invalid = self.root / "img.23.txt"
        invalid.write_bytes(b"\xff")
        with self.assertRaises(ManifestError):
            self.scan()
        self.assertEqual(0, self.db.count("samples", "scan"))
        invalid.unlink()
        with patch.object(self.db, "insert_samples", side_effect=OSError("disk full")), \
             self.assertRaisesRegex(OSError, "disk full"):
            self.scan()
        self.assertEqual(0, self.db.count("samples", "scan"))

    def test_cross_group_collision_clears_prior_inserts(self):
        from PIL import Image
        Image.new("RGB", (8, 8)).save(self.root / "img.15.jpg")
        with self.assertRaisesRegex(ManifestError, "collision"):
            self.scan()
        self.assertEqual(0, self.db.count("samples", "scan"))

    def test_limits_back_off_for_small_inputs_low_memory_or_single_core(self):
        from anima_core.manifest_pool import scan_limits
        with patch("anima_core.manifest_pool._available_bytes", return_value=16 << 30), \
             patch("os.cpu_count", return_value=24):
            self.assertEqual(1, scan_limits(100)[0])
            self.assertEqual(4, scan_limits(10000)[0])
            self.assertLessEqual(scan_limits(10000)[1], 96_000_000)
            with patch("os.cpu_count", return_value=1):
                self.assertEqual(1, scan_limits(10000)[0])
        for free in (0, 256 << 20):
            with patch("anima_core.manifest_pool._available_bytes", return_value=free):
                self.assertEqual(1, scan_limits(10000)[0])

    def test_crash_timeout_and_early_close_reap_all_readers(self):
        from anima_core.manifest_pool import ordered_scan
        with self.assertRaisesRegex(RuntimeError, "reader"):
            list(ordered_scan(_child_exit, range(20), 2, 100, lambda: None))
        with self.assertRaises(TimeoutError):
            list(ordered_scan(_block, range(20), 2, 100, lambda: None, timeout=0.25))
        submitted = []
        def stream():
            for n in range(10000):
                submitted.append(n)
                yield n
        pending = ordered_scan(str, stream(), 2, 100, lambda: None)
        self.assertEqual("0", next(pending))
        self.assertLessEqual(len(submitted), 4)
        pending.close()
