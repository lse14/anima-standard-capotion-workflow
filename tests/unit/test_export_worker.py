from __future__ import annotations

import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "workers" / "export" / "src")); sys.path.insert(0, str(ROOT / "shared" / "anima_caption_format"))
from anima_export_worker.protocol import parse_process
from anima_export_worker.worker import ExportWorker

class ExportWorkerTests(unittest.TestCase):
    def _batch(self, root, size):
        from anima_export_worker.protocol import ExportWorkItemV1
        dataset = root / "dataset"
        dataset.mkdir()
        overlay = root / "overlay"
        (overlay / "annotations").mkdir(parents=True)
        (overlay / "overlay-manifest.json").write_text(json.dumps({
            "schemaVersion": 1, "jobId": "job-export", "datasetRoot": str(dataset),
        }), encoding="utf-8")
        caption = {"replaceUnderscoresWithSpaces": True, "preserveEscapes": True, "triggersEnabled": False, "triggerTerms": []}
        worker = ExportWorker()
        worker.initialize({"schemaVersion": 1, "payloadType": "export_hello_request", "jobId": "job-export",
                           "configHash": "a" * 64, "datasetRoot": str(dataset), "overlayRoot": str(overlay),
                           "format": "both", "captionFormat": caption})
        items = []
        for i in range(1, size + 1):
            (dataset / f"{i}.json").write_text(json.dumps({"tags": [f"sample{i}"]}), encoding="utf-8")
            items.append(ExportWorkItemV1(i, f"lease-{i}", f"{i}.png", str(i)))
        return worker, items, overlay

    def test_small_json_export_does_not_preallocate_its_protocol_limit(self):
        import tracemalloc
        with tempfile.TemporaryDirectory() as tmp:
            worker, items, overlay = self._batch(Path(tmp), 1)
            tracemalloc.start()
            try:
                outcome = worker.process(items)["outcomes"][0]
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual("prepared", outcome["status"])
            self.assertLess(peak, 524288)
            (Path(tmp) / "dataset" / "1.json").write_bytes(b" " * 1_048_576 + b"{}")
            self.assertEqual("issue", worker.process(items)["outcomes"][0]["status"])

    def test_reused_or_unsafe_lease_is_rejected_before_any_artifact_is_written(self):
        from dataclasses import replace
        from anima_export_worker.worker import ExportWorkerError
        with tempfile.TemporaryDirectory() as tmp:
            worker, items, overlay = self._batch(Path(tmp), 2)
            for lease in ("lease-1", "LEASE-1", "a:stream", "NUL", "cOn.file"):
                with self.subTest(lease=lease):
                    with self.assertRaises(ExportWorkerError):
                        worker.process([items[0], replace(items[1], lease_id=lease)])
                    self.assertFalse((overlay / "prepared").exists())

    def test_writes_overlap_but_normalization_is_serial_and_results_stay_ordered(self):
        import threading
        import time
        from anima_export_worker.worker import _write, normalize_annotation
        with tempfile.TemporaryDirectory() as tmp:
            worker, items, overlay = self._batch(Path(tmp), 28)
            lock = threading.Lock()
            active = peak = converted = written = 0
            main = threading.get_ident()
            def normalize(*args, **kwargs):
                nonlocal converted
                self.assertEqual(main, threading.get_ident())
                with lock:
                    converted += 1
                    self.assertLessEqual(converted * 2 - written, 10)
                return normalize_annotation(*args, **kwargs)
            def write(path, data):
                nonlocal active, peak, written
                with lock:
                    active += 1
                    peak = max(peak, active)
                try:
                    time.sleep(0.004)
                    return _write(path, data)
                finally:
                    with lock:
                        active -= 1
                        written += 1
            with patch("anima_export_worker.worker._write", write), patch("anima_export_worker.worker.normalize_annotation", normalize):
                outcomes = worker.process(items)["outcomes"]
            self.assertIn(peak, range(2, 5))
            self.assertEqual((28, 56, 0), (converted, written, active))
            self.assertEqual([item.sample_id for item in items], [row["sampleId"] for row in outcomes])
            for row in outcomes:
                self.assertEqual(["json", "txt"], [artifact["kind"] for artifact in row["artifacts"]])
                self.assertIn(f"sample{row['sampleId']}", (overlay / "prepared" / "export" / (row["leaseId"] + ".txt")).read_text())

    def test_export_publish_retries_short_windows_denial(self):
        import os
        from anima_export_worker.worker import _write
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "result.json"
            denied = PermissionError("temporarily locked")
            denied.winerror = 5
            publish = os.replace
            def once(source, target):
                if not getattr(once, "retried", False):
                    once.retried = True
                    raise denied
                publish(source, target)
            with patch("anima_export_worker.worker.os.replace", once):
                _write(file, b"complete")
            self.assertEqual(b"complete", file.read_bytes())

    def test_excessive_or_corrupt_inputs_are_bounded_individual_issues(self):
        caption = {"replaceUnderscoresWithSpaces": True, "preserveEscapes": True, "triggersEnabled": False, "triggerTerms": []}
        for raw in (b"x" * 2_000_000, b'{"tags":' + b"[" * 2000 + b"]" * 2000 + b"}", br'{"tags":["\ud800"]}',
                    json.dumps({"tags": [1] * 25000}).encode(), json.dumps({"k" * 9000: 1}).encode()):
            with self.subTest(length=len(raw)), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                dataset, overlay = root / "dataset", root / "overlay"
                dataset.mkdir()
                (overlay / "annotations").mkdir(parents=True)
                (overlay / "overlay-manifest.json").write_text(json.dumps({
                    "schemaVersion": 1, "jobId": "job-export", "datasetRoot": str(dataset),
                }), encoding="utf-8")
                (dataset / "bad.json").write_bytes(raw)
                (dataset / "ok.json").write_bytes(b'{"tags":["ok"]}')
                worker = ExportWorker()
                worker.initialize({"schemaVersion": 1, "payloadType": "export_hello_request", "jobId": "job-export",
                                   "configHash": "a" * 64, "datasetRoot": str(dataset), "overlayRoot": str(overlay),
                                   "format": "both", "captionFormat": caption})
                items = parse_process({"schemaVersion": 1, "payloadType": "export_process_request", "items": [
                    {"schemaVersion": 1, "sampleId": i, "leaseId": f"lease-{i}", "relativeImagePath": name + ".png",
                     "annotationKey": name} for i, name in enumerate(("bad", "ok"), 1)
                ]})
                with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
                    outcomes = worker.process(items)["outcomes"]
                self.assertEqual(["issue", "prepared"], [row["status"] for row in outcomes])
                self.assertLessEqual(len(json.dumps(outcomes[0]["fieldErrors"]).encode()), 1_024)
                self.assertEqual(raw, (dataset / "bad.json").read_bytes())

    def test_worker_uses_the_shared_caption_format_package(self) -> None:
        import anima_export_worker.worker as worker_module

        self.assertEqual("anima_caption_format", worker_module.normalize_annotation.__module__.split(".")[0])

    def test_prepares_only_overlay_artifacts_and_aggregates_invalid_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); dataset=root/"dataset"; dataset.mkdir(); overlay=root/".dataset.anima-overlay-job"; (overlay/"annotations").mkdir(parents=True)
            (overlay/"overlay-manifest.json").write_text(json.dumps({"schemaVersion":1,"jobId":"job-export","datasetRoot":str(dataset)}),encoding="utf-8")
            source={"quality":[],"count":"solo","character":"","series":"","artist":"","appearance":[],"tags":["smile"],"environment":[],"nl":""}
            (overlay/"annotations"/"sample.json").write_text(json.dumps(source),encoding="utf-8")
            worker=ExportWorker(); worker.initialize({"schemaVersion":1,"payloadType":"export_hello_request","jobId":"job-export","configHash":"a"*64,"datasetRoot":str(dataset),"overlayRoot":str(overlay),"format":"both","captionFormat":{"replaceUnderscoresWithSpaces":True,"preserveEscapes":True,"triggersEnabled":False,"triggerTerms":[]}})
            items=parse_process({"schemaVersion":1,"payloadType":"export_process_request","items":[{"schemaVersion":1,"sampleId":1,"leaseId":"lease-export-1","relativeImagePath":"sample.png","annotationKey":"sample"}]})
            outcome=worker.process(items)["outcomes"][0]
            self.assertEqual("prepared",outcome["status"]); self.assertEqual({"json","txt"},{artifact["kind"] for artifact in outcome["artifacts"]})
            self.assertTrue((overlay/"prepared"/"export"/"lease-export-1.json").is_file()); self.assertTrue((overlay/"prepared"/"export"/"lease-export-1.txt").is_file()); self.assertFalse((dataset/"sample.json").exists())
            repeated=parse_process({"schemaVersion":1,"payloadType":"export_process_request","items":[{"schemaVersion":1,"sampleId":2,"leaseId":"lease-export-2","relativeImagePath":"sample.png","annotationKey":"sample"}]})
            repeated_outcome=worker.process(repeated)["outcomes"][0]
            self.assertEqual("prepared",repeated_outcome["status"])
            self.assertEqual((overlay/"prepared"/"export"/"lease-export-1.json").read_bytes(),(overlay/"prepared"/"export"/"lease-export-2.json").read_bytes())
            self.assertEqual((overlay/"prepared"/"export"/"lease-export-1.txt").read_bytes(),(overlay/"prepared"/"export"/"lease-export-2.txt").read_bytes())
            (overlay/"annotations"/"sample.json").write_text('{"tags":NaN,"tags":[]}',encoding="utf-8")
            issue=worker.process(items)["outcomes"][0]
            self.assertEqual("issue",issue["status"]); self.assertEqual("final_json_invalid",issue["code"]); self.assertEqual(1,len(issue["fieldErrors"]))

    def _worker(self,root,payload,fmt,caption):
        dataset=root/"dataset"; dataset.mkdir(); overlay=root/".dataset.anima-overlay-job"; (overlay/"annotations").mkdir(parents=True)
        (overlay/"overlay-manifest.json").write_text(json.dumps({"schemaVersion":1,"jobId":"job-export","datasetRoot":str(dataset)}),encoding="utf-8")
        (overlay/"annotations"/"sample.json").write_text(json.dumps(payload),encoding="utf-8")
        worker=ExportWorker(); worker.initialize({"schemaVersion":1,"payloadType":"export_hello_request","jobId":"job-export","configHash":"a"*64,"datasetRoot":str(dataset),"overlayRoot":str(overlay),"format":fmt,"captionFormat":caption})
        items=parse_process({"schemaVersion":1,"payloadType":"export_process_request","items":[{"schemaVersion":1,"sampleId":1,"leaseId":"lease-export-1","relativeImagePath":"sample.png","annotationKey":"sample"}]})
        return worker.process(items)["outcomes"][0]

    def test_unserializable_trigger_becomes_a_per_item_issue_instead_of_escaping(self) -> None:
        # F22: FlatTextSerializationError used to leave main() and fail the whole job.
        payload={"quality":[],"count":"solo","character":"","series":"","artist":"","appearance":[],"tags":["smile"],"environment":[],"nl":""}
        with tempfile.TemporaryDirectory() as temporary:
            outcome=self._worker(Path(temporary),payload,"both",{"replaceUnderscoresWithSpaces":True,"preserveEscapes":True,"triggersEnabled":True,"triggerTerms":["bad, term"]})
        self.assertEqual("issue",outcome["status"]); self.assertEqual("final_json_invalid",outcome["code"])
        self.assertEqual([{"code":"tag_not_flat_txt_representable"}],outcome["fieldErrors"])

    def test_json_only_export_is_not_blocked_by_display_layer_collisions(self) -> None:
        # F08: `count`/`tags` sharing a bucket label and a trigger collision only matter for TXT.
        payload={"quality":[],"count":"solo","character":"","series":"blue eyes","artist":"","appearance":["blue_eyes"],"tags":["solo"],"environment":[],"nl":""}
        caption={"replaceUnderscoresWithSpaces":True,"preserveEscapes":True,"triggersEnabled":True,"triggerTerms":["solo"]}
        with tempfile.TemporaryDirectory() as temporary:
            outcome=self._worker(Path(temporary),payload,"json",caption)
        self.assertEqual("prepared",outcome["status"]); self.assertEqual([{"kind","relativePath","sha256"}],[set(a) for a in outcome["artifacts"]])
        self.assertEqual(["json"],[a["kind"] for a in outcome["artifacts"]])
        with tempfile.TemporaryDirectory() as temporary:
            blocked=self._worker(Path(temporary),payload,"both",caption)
        self.assertEqual("issue",blocked["status"])
        self.assertEqual({"formatted_tag_collision","trigger_tag_collision"},{e["code"] for e in blocked["fieldErrors"]})

if __name__ == "__main__": unittest.main()
