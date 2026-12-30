"""Admission happens outside DB transactions, before loading a model or leasing work."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "core/src"), str(ROOT / "tests/unit")]

from anima_core.db import StateDatabase
from anima_core.file_progress import FileProgress
from anima_core.scheduler import BoundedScheduler
from test_scheduler import _job, _samples


class TemperatureTests(unittest.TestCase):
    def setUp(self):
        from anima_core.gpu_temperature import GpuGuard
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.db = StateDatabase.open(self.root / "state.db")
        self.addCleanup(self.db.close)
        self.db.insert_job(_job("hot", self.root, module_batch_size={"caption": 1}))
        self.db.insert_samples("hot", _samples(2))
        self.scheduler = BoundedScheduler(self.db)
        self.scheduler.start_module("hot", "caption", enabled=True)
        self.job = self.db.get_job("hot")
        self.progress = FileProgress()
        self.clock = 0.0
        self.temperatures = Mock(return_value=50)
        self.waiting = []
        self.guard = GpuGuard(probe=self.temperatures, clock=lambda: self.clock, sleep=self.tick)

    def tick(self, seconds):
        self.assertFalse(self.db.connection.in_transaction)
        self.assertEqual(0, self.db.count_in_flight("hot"))
        self.waiting.append(self.progress.snapshot("hot"))
        self.clock += seconds

    def run_gpu(self, work):
        return self.guard.run(self.db, self.scheduler, self.progress, "hot", "caption", work)

    def claim(self):
        return self.scheduler.claim_batch("hot", "caption", "model", self.job["config_hash"])

    def test_initial_heat_then_cool_then_next_claim_rechecks_and_caches(self):
        self.temperatures.side_effect = [70, 61, 60, 75, 59]
        def work():
            self.assertGreaterEqual(self.clock, 4)
            self.assertIsNone(self.progress.snapshot("hot"))
            leases = self.claim()
            self.assertEqual(3, self.temperatures.call_count)
            self.scheduler.release_unstarted(leases[0])
            self.clock += 4
            self.assertEqual(1, len(self.claim()))
            return "ok"
        self.assertEqual("ok", self.run_gpu(work))
        self.assertEqual(5, self.temperatures.call_count)
        self.assertEqual({70, 61, 75}, {item["checked"] for item in self.waiting})
        self.assertTrue(all(item["phase"] == "gpu_cooling" for item in self.waiting))
        self.assertIsNone(self.progress.snapshot("hot"))
        self.assertIsNone(self.scheduler.claim_gate)

    def test_manual_pause_before_model_and_cancel_during_batch_wait(self):
        self.temperatures.return_value = 73
        def pause(seconds):
            self.tick(seconds)
            self.db.pause_active_module("hot", "caption", active_status="running")
        self.guard.sleep = pause
        self.assertEqual("paused", self.run_gpu(lambda: self.fail("must not spawn")))
        self.assertIsNone(self.progress.snapshot("hot"))
        self.db.resume_paused_module("hot", "caption", target_status="running")
        self.temperatures.return_value = 59
        self.clock += 4
        def cancel(seconds):
            self.tick(seconds)
            self.db.begin_cancellation("hot")
        self.guard.sleep = cancel
        def run():
            self.clock += 4
            self.temperatures.return_value = 72
            self.assertEqual([], self.claim())
            return self.db.get_job("hot")["status"]
        self.assertEqual("cancelling", self.run_gpu(run))
        self.assertIsNone(self.progress.snapshot("hot"))

    def test_hot_sensor_loss_pauses_without_lease_or_endless_retry(self):
        self.temperatures.side_effect = lambda: 78 if self.clock < 1 else None
        self.assertEqual("paused", self.run_gpu(lambda: self.fail("hot device")))
        self.assertLessEqual(self.clock, 40)
        self.assertEqual("paused", self.db.get_job("hot")["status"])
        self.assertEqual(0, self.db.count_in_flight("hot"))
        self.assertIn("gpu_sensor_lost", {item["phase"] for item in self.waiting})

    def test_unavailable_from_start_does_not_break_cpu_support_and_cleanup_on_failure(self):
        self.temperatures.return_value = None
        with self.assertRaisesRegex(RuntimeError, "worker"):
            self.run_gpu(lambda: (_ for _ in ()).throw(RuntimeError("worker")))
        self.assertEqual("done", self.run_gpu(lambda: "done"))
        self.assertEqual(1, self.temperatures.call_count)
        self.assertIsNone(self.scheduler.claim_gate)
        self.assertIsNone(self.progress.snapshot("hot"))

    def test_only_gpu_candidates_wait(self):
        from anima_core.gpu_temperature import needs_gpu_slot
        self.assertFalse(needs_gpu_slot("caption", {"inputTxtMode": "tag", "taggerFallbackOnMissingTxt": False}))
        self.assertTrue(needs_gpu_slot("caption", {"inputTxtMode": "nl", "taggerFallbackOnMissingTxt": False}))
        self.assertFalse(needs_gpu_slot("dropout", {"quality": {"device": "cpu", "enabled": True}}))
        self.assertFalse(needs_gpu_slot("dropout", {"quality": {"device": "cuda", "enabled": False}}))
        self.assertTrue(needs_gpu_slot("dropout", {"quality": {"device": "auto", "enabled": True}}))
        self.assertFalse(needs_gpu_slot("ocr", {"device": "auto"}, runtime="ocr-paddle"))
        self.assertTrue(needs_gpu_slot("ocr", {"device": "auto"}, runtime="ocr-paddle-gpu"))
        for module in ("nl", "token_budget", "export", "classify", "count_review", "replace"):
            self.assertFalse(needs_gpu_slot(module, {}))

    def test_real_dispatch_checks_before_start_and_clears_on_stop(self):
        import json
        from anima_core.pipeline import PipelineService
        from anima_core.overlay import OverlayLayout
        overlay = OverlayLayout.create(self.root, "hot")
        self.db.connection.execute("UPDATE jobs SET overlay_root=? WHERE job_id='hot'", (str(overlay.root),))
        service = PipelineService(self.root / "state.db")
        self.addCleanup(service.close)
        self.assertIsInstance(service.gpu_guard, type(self.guard))
        service.gpu_guard = self.guard
        self.temperatures.return_value = 72
        self.guard.sleep = lambda _: self.db.pause_active_module("hot", "caption", active_status="running")
        with patch.object(service, "_spawn_transport", side_effect=AssertionError("started during cooldown")):
            status = service._run_active_module(
                self.db, self.scheduler, "hot", "caption", json.loads(self.job["config_json"]),
            )
        self.assertEqual("paused", status)
        self.assertIsNone(service.file_progress.snapshot("hot"))

    def test_single_model_slot_honors_stop_without_releasing_another_owner(self):
        with self.guard._slot:
            self.db.pause_active_module("hot", "caption", active_status="running")
            self.assertEqual("paused", self.run_gpu(lambda: self.fail("overlapped models")))
            self.assertTrue(self.guard._slot.locked())
        self.assertIsNone(self.progress.snapshot("hot"))

    def test_smi_reads_decimal_and_hottest_gpu_and_never_runs_shell(self):
        from anima_core.gpu_temperature import read_temperature
        with patch("anima_core.gpu_temperature.subprocess.run") as cli:
            cli.return_value = subprocess.CompletedProcess([], 0, stdout="38.25\n70.02\n")
            self.assertAlmostEqual(70.02, read_temperature())
            self.assertLessEqual(cli.call_args.kwargs["timeout"], 2)
            self.assertFalse(cli.call_args.kwargs.get("shell"))
            for bad in ("", "N/A", "-1", "NaN", "999", "34\nunknown"):
                cli.return_value = subprocess.CompletedProcess([], 0, stdout=bad)
                self.assertIsNone(read_temperature())
            for exc in (FileNotFoundError(), subprocess.TimeoutExpired([], 2)):
                cli.side_effect = exc
                self.assertIsNone(read_temperature())
