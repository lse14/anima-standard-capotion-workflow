from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core/src"))
from anima_core.export_staging import create_hardlink_staging
from anima_core.path_safety import PathSafetyError
from anima_core.staging_targets import StagingTargets, TargetMismatch


class StagingTargetTests(unittest.TestCase):
    def test_only_exact_business_targets_are_omitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "data", Path(tmp) / "stage"
            (source / "nested").mkdir(parents=True)
            owned = ("nested/one.json", "nested/one.txt", "two.three.json")
            preserve = ("nested/no.json", "one.txt", "nested/one.png", "two.three.png",
                        "nested/one.txt.bak", "one.json", "nested/one.ocr.json", "other.txt")
            for path in (*owned, *preserve):
                (source / path).write_bytes(path.encode())
            keys = ["nested\\one", "two.three"]
            with StagingTargets(iter(keys)) as expected:
                create_hardlink_staging(source, target, replacing=expected)
                self.assertFalse(expected.replaces("NESTED\\ONE.json"))
                self.assertFalse(expected.replaces("nested\\one.TXT"))
                for key in keys:
                    expected.consume(key)
            for path in owned:
                self.assertFalse((target / path).exists())
                self.assertEqual(path.encode(), (source / path).read_bytes())
            for path in preserve:
                self.assertTrue((source / path).samefile(target / path))

    def test_removing_an_absent_file_walks_ancestors_once(self):
        from anima_core import path_safety
        from anima_core.export_staging import replace_business_annotation

        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            with patch.object(path_safety, "_check_existing_components", wraps=path_safety._check_existing_components) as walks:
                replace_business_annotation(stage, "image", ".txt", None)
            self.assertEqual([(stage / "image.txt",)], [call.args for call in walks.call_args_list])
            with self.assertRaises(PathSafetyError):
                replace_business_annotation(stage / "missing", "image", ".txt", None)

    def test_a_changed_or_incomplete_plan_cannot_finish(self):
        for actual in (["a"], ["a", "c"], ["a", "a"], ["b", "a", "c"]):
            with self.subTest(actual=actual), self.assertRaises(TargetMismatch):
                with StagingTargets(iter(["a", "b"])) as targets:
                    for key in actual:
                        targets.consume(key)
        with self.assertRaises(TargetMismatch), StagingTargets(["a", "a"]):
            self.fail("duplicate key not detected")
        with self.assertRaises(PathSafetyError), StagingTargets(["..\\a"]):
            self.fail("unsafe key not detected")

    def test_parallel_link_work_is_bounded_and_drains_before_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, stage = Path(tmp) / "dataset", Path(tmp) / "stage"
            source.mkdir()
            for i in range(48):
                (source / f"{i:02d}.png").write_bytes(b"png")
            active = peak = calls = 0
            guard = threading.Lock()
            original = os.link
            def link(old, new):
                nonlocal active, peak, calls
                with guard:
                    active += 1
                    peak = max(peak, active)
                    calls += 1
                    fail = calls == 4
                try:
                    time.sleep(0.01)
                    if fail:
                        raise OSError("injected link error")
                    return original(old, new)
                finally:
                    with guard:
                        active -= 1
            with patch("anima_core.export_staging.os.link", link), self.assertRaisesRegex(OSError, "injected"):
                create_hardlink_staging(source, stage)
            self.assertGreater(peak, 1)
            self.assertLessEqual(peak, 4)
            self.assertLessEqual(calls, 16)
            self.assertEqual(0, active)
            self.assertFalse(stage.exists())
            self.assertEqual(48, len(list(source.iterdir())))
