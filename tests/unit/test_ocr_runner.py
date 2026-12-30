from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))

from anima_core.contracts import JobConfig, sha256_json  # noqa: E402
from anima_core.db import StateDatabase  # noqa: E402
from anima_core.ocr_overlay import OcrWorkingSidecarView  # noqa: E402
from anima_core.ocr_runtime_binding import GIB, normalize_ocr_execution, recommend_tuning, write_execution_request  # noqa: E402
from anima_core.ocr_sidecar import OcrSidecarError, is_reusable, parse_ocr_sidecar, serialize_ocr_sidecar  # noqa: E402
from anima_core.overlay import OverlayLayout  # noqa: E402
from anima_core.path_safety import file_fingerprint, windows_key  # noqa: E402
from anima_core.pipeline_dispatch import PipelineDispatchMixin  # noqa: E402
from anima_core.profiles import module_availability  # noqa: E402
from anima_core.scheduler import BoundedScheduler  # noqa: E402
from anima_core.stdio_transport import StdioJsonlTransportError  # noqa: E402
from anima_core.worker_protocol import ProtocolEnvelopeV1  # noqa: E402


OCR_RESOURCE_ID = "ocr-ppocrv5-server-paddle-v1"
OCR_RESOURCE_MANIFEST = r"ocr-models\ocr-ppocrv5-server-paddle-v1\resource.json"
OCR_RESOURCE_FINGERPRINT = "b" * 64
_VRAM_REPORTING_TOLERANCE_BYTES = 16 * 1024 ** 2
INFERENCE = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useTextlineOrientation": True,
    "textRecScoreThresh": 0,
    "textDetLimitSideLen": 1920,
    "textDetLimitType": "max",
}


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)).replace("/", "\\"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


class OcrRuntimeTuningTests(unittest.TestCase):
    def test_near_24_gib_cuda_report_uses_the_24_gib_tier(self) -> None:
        reported_vram = 24 * GIB - 12 * 1024 ** 2

        self.assertEqual(
            (2560, 4),
            (
                recommend_tuning(device="cuda", total_vram_bytes=reported_vram).textDetLimitSideLen,
                recommend_tuning(device="cuda", total_vram_bytes=reported_vram).textBatchSize,
            ),
        )
        self.assertEqual(
            (2304, 2),
            (
                recommend_tuning(
                    device="cuda",
                    total_vram_bytes=24 * GIB - _VRAM_REPORTING_TOLERANCE_BYTES - 1,
                ).textDetLimitSideLen,
                recommend_tuning(
                    device="cuda",
                    total_vram_bytes=24 * GIB - _VRAM_REPORTING_TOLERANCE_BYTES - 1,
                ).textBatchSize,
            ),
        )


def _success_sidecar(
    relative_path: str,
    image_bytes: bytes,
    *,
    resource_fingerprint: str = OCR_RESOURCE_FINGERPRINT,
    threshold: float = 0.5,
    text: str = "Hello",
    confidence: float = 0.9,
    inference: dict[str, object] | None = None,
) -> bytes:
    value = {
        "schemaVersion": 1,
        "relativeImagePath": relative_path,
        "image": {
            "width": 10,
            "height": 8,
            "sizeBytes": len(image_bytes),
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
        },
        "status": "success",
        "engine": {
            "backend": "paddle",
            "resourceId": OCR_RESOURCE_ID,
            "resourceFingerprint": resource_fingerprint,
        },
        "settings": {"llmMinConfidence": threshold, "inference": dict(INFERENCE if inference is None else inference)},
        "items": [
            {
                "index": 0,
                "text": text,
                "confidence": confidence,
                "polygonPixels": [[0, 0], [4, 0], [4, 4], [0, 4]],
                "polygon": [[0, 0], [0.4, 0], [0.4, 0.5], [0, 0.5]],
                "bboxPixels": [0, 0, 4, 4],
                "bbox": [0, 0, 0.4, 0.5],
                "position": "top-left",
                "textlineOrientationDegrees": 0,
                "includedForLlm": confidence >= threshold,
            }
        ],
        "error": None,
    }
    return serialize_ocr_sidecar(parse_ocr_sidecar(json.dumps(value).encode("utf-8")))


def _failed_sidecar(relative_path: str, image_bytes: bytes) -> bytes:
    value = json.loads(_success_sidecar(relative_path, image_bytes))
    value["status"] = "failed"
    value["items"] = []
    value["error"] = {
        "code": "ocr_inference_failed",
        "message": "OCR inference failed for this image.",
        "retriable": True,
    }
    return serialize_ocr_sidecar(parse_ocr_sidecar(json.dumps(value).encode("utf-8")))


def _success_outcome(item: dict[str, object], *, duplicate: bool = False) -> dict[str, object]:
    entries = [
        {
            "text": "Hello",
            "confidence": 0.9,
            "polygonPixels": [[0, 0], [4, 0], [4, 4], [0, 4]],
            "bboxPixels": [0, 0, 4, 4],
            "textlineOrientationDegrees": 0,
        }
    ]
    if duplicate:
        entries.append(
            {
                "text": "Hello",
                "confidence": 0.4,
                "polygonPixels": [[5, 4], [10, 4], [10, 8], [5, 8]],
                "bboxPixels": [5, 4, 10, 8],
                "textlineOrientationDegrees": 180,
            }
        )
    return {
        "schemaVersion": 1,
        "status": "success",
        "sampleId": item["sampleId"],
        "leaseId": item["leaseId"],
        "relativeImagePath": item["relativeImagePath"],
        "image": {
            "width": 10,
            "height": 8,
            "sizeBytes": item["imageSize"],
            "sha256": item["imageSha256"],
        },
        "items": entries,
    }


def _no_text_outcome(item: dict[str, object]) -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "status": "no_text",
        "sampleId": item["sampleId"],
        "leaseId": item["leaseId"],
        "relativeImagePath": item["relativeImagePath"],
        "image": {
            "width": 10,
            "height": 8,
            "sizeBytes": item["imageSize"],
            "sha256": item["imageSha256"],
        },
        "items": [],
    }


def _failed_outcome(item: dict[str, object], *, oversize: bool = False) -> dict[str, object]:
    width, height = (20_000, 2_001) if oversize else (10, 8)
    error: dict[str, object] = {
        "code": "ocr_image_too_large" if oversize else "ocr_inference_failed",
        "message": (
            "OCR image dimensions exceed the first-release safety limit."
            if oversize
            else "OCR inference failed for this image."
        ),
        "retriable": not oversize,
    }
    if oversize:
        error["details"] = {
            "actualPixels": width * height,
            "maxPixels": 40_000_000,
            "maxSide": 16_384,
        }
    return {
        "schemaVersion": 1,
        "status": "failed",
        "sampleId": item["sampleId"],
        "leaseId": item["leaseId"],
        "relativeImagePath": item["relativeImagePath"],
        "image": {
            "width": width,
            "height": height,
            "sizeBytes": item["imageSize"],
            "sha256": item["imageSha256"],
        },
        "items": [],
        "error": error,
    }


class FakeOcrTransport:
    def __init__(self, outcome_factory=_success_outcome, *, error_code: str | None = None) -> None:
        self.outcome_factory = outcome_factory
        self.error_code = error_code
        self.hello_calls = 0
        self.process_calls = 0
        self.process_paths: list[str] = []
        self.batch_sizes: list[int] = []
        self.hello_payloads: list[dict[str, object]] = []

    @staticmethod
    def _response(request: ProtocolEnvelopeV1, method: str, payload: dict[str, object]) -> ProtocolEnvelopeV1:
        return ProtocolEnvelopeV1(
            protocolVersion="1.0",
            kind="response",
            messageId=f"reply-{request.messageId}",
            runtimeId=request.runtimeId,
            owner="ocr",
            method=method,
            payload=payload,
            replyTo=request.messageId,
            jobId=request.jobId,
            configHash=request.configHash,
        )

    def exchange(self, request: ProtocolEnvelopeV1) -> ProtocolEnvelopeV1:
        if self.error_code is not None:
            return self._response(request, "error", {"code": self.error_code})
        if request.method == "hello":
            self.hello_calls += 1
            self.hello_payloads.append(dict(request.payload))
            payload: dict[str, object] = {
                "schemaVersion": 1,
                "payloadType": "ocr_hello_result",
                "ready": True,
                "executable": r"C:\ocr-paddle\python.exe",
                "pythonVersion": "3.11.15",
                "modelSessionLoads": 1,
                "resourceFingerprint": request.payload["resourceFingerprint"],
            }
            if "expectedRuntimeId" in request.payload:
                runtime_id = request.payload["expectedRuntimeId"]
                observed = "cuda" if runtime_id == "ocr-paddle-gpu" else "cpu"
                payload.update({
                    "requestedDevice": request.payload["requestedDevice"],
                    "observedDevice": observed,
                    "runtimeId": runtime_id,
                    "runtimeFingerprint": request.payload["expectedRuntimeFingerprint"],
                    "paddleVersion": "3.2.2",
                    "compiledWithCuda": observed == "cuda",
                    "cudaVersion": "12.6" if observed == "cuda" else None,
                    "gpuName": "Test GPU" if observed == "cuda" else None,
                    "totalVramBytes": 24 * 1024 ** 3 if observed == "cuda" else None,
                })
            return self._response(
                request,
                "hello",
                payload,
            )
        if request.method == "process_batch":
            self.process_calls += 1
            items = request.payload["items"]
            assert isinstance(items, list)
            self.batch_sizes.append(len(items))
            self.process_paths.extend(str(item["relativeImagePath"]) for item in items if isinstance(item, dict))
            return self._response(
                request,
                "result",
                {
                    "schemaVersion": 1,
                    "payloadType": "ocr_process_result",
                    "items": [self.outcome_factory(dict(item)) for item in items if isinstance(item, dict)],
                },
            )
        raise AssertionError(f"unexpected OCR worker method: {request.method}")


class OcrFixture:
    def __init__(
        self,
        root: Path,
        *,
        sample_count: int = 1,
        enabled: bool = True,
        threshold: float = 0.5,
        force_reprocess: bool = False,
        resource_fingerprint: str = OCR_RESOURCE_FINGERPRINT,
        schema_version: int = 10,
        ocr_device: str = "auto",
        image_content: bytes | None = None,
    ) -> None:
        self.root = root
        self.dataset = root / "dataset"
        self.dataset.mkdir()
        self.image_bytes: dict[int, bytes] = {}
        self.relative_paths: dict[int, str] = {}
        for sample_id in range(1, sample_count + 1):
            relative = f"cats\\image-{sample_id}.jpg"
            source = self.dataset / "cats" / f"image-{sample_id}.jpg"
            source.parent.mkdir(parents=True, exist_ok=True)
            image_bytes = image_content if image_content is not None else f"image-{sample_id}-bytes".encode("ascii")
            source.write_bytes(image_bytes)
            (source.with_suffix(".json")).write_text('{"nl":"baseline"}', encoding="utf-8")
            self.image_bytes[sample_id] = image_bytes
            self.relative_paths[sample_id] = relative

        self.layout = OverlayLayout.create(self.dataset, "job-ocr-runner")
        if schema_version == 10:
            write_execution_request(
                self.layout.resource_path("ocr-execution-request-v1.json"),
                normalize_ocr_execution(None),
            )
        self.database = StateDatabase.open(root / "state.db")
        self.config = JobConfig(
            workMode="in_place",
            overwriteMode="incremental",
            sourceRoot=str(self.dataset),
            schemaVersion=schema_version,
        )
        self.config.ocr.update(
            {
                "enabled": enabled,
                "llmMinConfidence": threshold,
                "forceReprocess": force_reprocess,
                "resourceId": OCR_RESOURCE_ID,
                "resourceManifestRelativePath": OCR_RESOURCE_MANIFEST,
                "resourceFingerprint": resource_fingerprint,
                "device": ocr_device,
            }
        )
        if schema_version >= 6:
            self.config.tokenBudget["enabled"] = False
        frozen = self.config.to_dict()
        self.config_hash = sha256_json(frozen)
        self.database.insert_job(
            {
                "job_id": "job-ocr-runner",
                "config_schema_version": schema_version,
                "config_json": json.dumps(frozen),
                "config_hash": self.config_hash,
                "profile": "e621",
                "work_mode": "in_place",
                "overwrite_mode": "incremental",
                "source_root": str(self.dataset),
                "output_root": None,
                "dataset_root": str(self.dataset),
                "dataset_root_key": windows_key(self.dataset),
                "manifest_schema_version": 1,
                "recursive": 0,
                "sample_count": sample_count,
                "manifest_generated_at": "2026-08-02T00:00:00Z",
                "status": "running",
                "current_module_id": "ocr",
                "last_event_id": 0,
                "pinned": 0,
                "api_budget_extra": 0,
                "api_budget_revision": 0,
                "overlay_root": str(self.layout.root),
                "commit_journal_path": None,
                "resume_status": None,
                "created_at": "2026-08-02T00:00:00Z",
                "started_at": None,
                "cancel_requested_at": None,
                "finished_at": None,
            }
        )
        self.database.insert_samples(
            "job-ocr-runner",
            [
                {
                    "sample_id": sample_id,
                    "relative_image_path": self.relative_paths[sample_id],
                    "annotation_key": f"cats\\image-{sample_id}",
                    "source": "e621",
                    "in_processing_scope": True,
                    "image_format": "jpeg",
                    "image_frame_count": 1,
                    "original_txt_state": "missing_or_blank",
                    "original_json_state": "nonblank",
                    "image_file_id": file_fingerprint(self.source_path(sample_id))["file_id"],
                    "image_size": len(self.image_bytes[sample_id]),
                    "image_mtime_ns": self.source_path(sample_id).stat().st_mtime_ns,
                    "original_txt_sha256": None,
                    "original_json_sha256": hashlib.sha256(
                        (self.dataset / "cats" / f"image-{sample_id}.json").read_bytes()
                    ).hexdigest(),
                }
                for sample_id in range(1, sample_count + 1)
            ],
        )
        self.database.initialize_module_summary("job-ocr-runner", "ocr", total=sample_count)
        self.database.set_module_summary("job-ocr-runner", "ocr", status="running")
        self.database.reset_next_module_page("job-ocr-runner", "ocr", limit=sample_count)
        lease_counter = iter(range(1, 10_000))
        self.scheduler = BoundedScheduler(
            self.database,
            lease_id_factory=lambda: f"lease-ocr-{next(lease_counter)}",
        )
        self.view = OcrWorkingSidecarView(self.dataset, self.layout)

    def source_path(self, sample_id: int) -> Path:
        return self.dataset / "cats" / f"image-{sample_id}.jpg"

    def runner(self, module: object, transport: FakeOcrTransport):
        return module.OcrRunner(
            self.database,
            self.scheduler,
            transport,
            self.view,
            job_id="job-ocr-runner",
            worker_instance_id="ocr-worker-1",
            resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
            resource_fingerprint=str(self.config.ocr["resourceFingerprint"]),
            runtime_fingerprint="a" * 64,
            binding_path=self.layout.resource_path("ocr-runtime-binding-v1.json"),
        )

    def close(self) -> None:
        self.database.close()
        if self.layout.root.exists():
            self.layout.discard()


class OcrRunnerTests(unittest.TestCase):
    @staticmethod
    def _api():
        spec = importlib.util.find_spec("anima_core.ocr_runner")
        if spec is None:
            raise AssertionError("OCR runner module is missing")
        return importlib.import_module("anima_core.ocr_runner")

    def test_gpu_worker_initialization_failure_recommends_cpu(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                runner = fixture.runner(module, FakeOcrTransport(error_code="ocr_initialization_failed"))
                runner.runtime_id = "ocr-paddle-gpu"
                with self.assertRaises(module.OcrRunnerFatalError) as raised:
                    runner._exchange("hello", {}, fixture.config_hash)
                self.assertIn("Choose Auto or CPU", str(raised.exception))
            finally:
                fixture.close()

    def test_v10_runner_sends_the_frozen_image_batch_in_one_worker_request(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), sample_count=3, schema_version=10, force_reprocess=True)
            fixture.config.moduleBatchSize["ocr"] = 3
            fixture.database.connection.execute(
                "UPDATE jobs SET config_json=?, config_hash=?, config_schema_version=? WHERE job_id=?",
                (json.dumps(fixture.config.to_dict()), fixture.config.config_hash, 10, "job-ocr-runner"),
            )
            try:
                binding_path = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
                write_execution_request(
                    fixture.layout.resource_path("ocr-execution-request-v1.json"),
                    normalize_ocr_execution(None),
                )
                transport = FakeOcrTransport()
                report = module.OcrRunner(
                    fixture.database,
                    fixture.scheduler,
                    transport,
                    fixture.view,
                    job_id="job-ocr-runner",
                    worker_instance_id="ocr-worker-1",
                    resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
                    resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                    runtime_fingerprint="a" * 64,
                    binding_path=binding_path,
                ).run()
                self.assertEqual("completed", report.status)
                self.assertEqual([3], transport.batch_sizes)
                self.assertEqual(1, transport.process_calls)
                self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
            finally:
                fixture.close()

    @contextmanager
    def _long_job(self, *, size=12, batch=3, limit=4, action=None, device="cuda", on_process=None):
        from anima_core.pipeline_dispatch import _OcrRuntimeSelection

        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), sample_count=size, ocr_device=device)
            try:
                db = fixture.database
                job_id = "job-ocr-runner"
                fixture.config.moduleBatchSize["ocr"] = batch
                config = fixture.config.to_dict()
                db.connection.execute(
                    "UPDATE jobs SET config_json=?, config_hash=? WHERE job_id=?",
                    (json.dumps(config), sha256_json(config), job_id),
                )
                sessions = []
                lifecycle = []
                runtime = "ocr-paddle-gpu" if device == "cuda" else "ocr-paddle"
                selection = _OcrRuntimeSelection(runtime, "a" * 64, 24 * GIB if device == "cuda" else None, None)
                service = PipelineDispatchMixin()
                service._selected_resource = lambda *_: (OCR_RESOURCE_MANIFEST, OCR_RESOURCE_FINGERPRINT)
                service._select_ocr_runtime = lambda *_: selection

                @contextmanager
                def open_worker(requested_runtime):
                    self.assertEqual(runtime, requested_runtime)
                    self.assertEqual(0, db.count_in_flight(job_id))
                    self.assertEqual(["opened", "closed"] * len(sessions), lifecycle)
                    worker = FakeOcrTransport()
                    exchange = worker.exchange
                    worker.owners = set()
                    sessions.append(worker)
                    lifecycle.append("opened")

                    def observe(request):
                        if request.method == "hello":
                            self.assertEqual(0, db.count_in_flight(job_id))
                        else:
                            worker.owners.update(row[0] for row in db.connection.execute(
                                "SELECT DISTINCT worker_instance_id FROM sample_state WHERE status='leased'",
                            ))
                        reply = exchange(request)
                        if on_process and request.method == "process_batch":
                            reply = on_process(fixture, request, reply)
                        if action and len(sessions) == 2 and request.method == "hello":
                            action(fixture, reply)
                        return reply

                    worker.exchange = observe
                    try:
                        yield worker
                    finally:
                        lifecycle.append("closed")

                service._spawn_ocr_transport = open_worker
                def run():
                    return service._run_active_module(db, fixture.scheduler, job_id, "ocr", config)

                with patch.object(self._api(), "OCR_PROCESS_IMAGE_LIMIT", limit, create=True):
                    yield fixture, run, sessions, lifecycle
            finally:
                fixture.close()

    def test_long_ocr_releases_old_process_between_full_batches_without_an_extra_last_start(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device), self._long_job(device=device) as (fixture, run, sessions, lifecycle):
                self.assertEqual("completed", run())
                self.assertEqual(["opened", "closed"] * 2, lifecycle)
                self.assertEqual([[3, 3], [3, 3]], [worker.batch_sizes for worker in sessions])
                self.assertEqual([1, 1], [worker.hello_calls for worker in sessions])
                self.assertEqual(sessions[0].hello_payloads, sessions[1].hello_payloads)
                self.assertTrue(sessions[0].owners.isdisjoint(sessions[1].owners))
                self.assertEqual([1, 1], [len(worker.owners) for worker in sessions])
                self.assertEqual(list(fixture.relative_paths.values()), [p for w in sessions for p in w.process_paths])
                self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
                self.assertEqual(12, fixture.database.module_summary("job-ocr-runner", "ocr")["completed"])

    def test_long_ocr_checks_cooling_before_rotating_the_model(self):
        def heat(fixture, request, reply):
            def stop():
                self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
                fixture.database.pause_active_module("job-ocr-runner", "ocr", active_status="running")
                return "paused"
            fixture.scheduler.claim_gate = stop
            return reply

        with self._long_job(limit=3, on_process=heat) as (fixture, run, sessions, lifecycle):
            self.assertEqual("paused", run())
            self.assertEqual(["opened", "closed"], lifecycle)
            self.assertEqual([3], sessions[0].batch_sizes)

    def test_long_ocr_does_not_count_reusable_sidecars_as_inference(self):
        with self._long_job(device="cpu", size=6, limit=3) as (fixture, run, sessions, lifecycle):
            for index in (1, 2, 3):
                relative = fixture.relative_paths[index]
                target = fixture.dataset / "ocr_annotations" / relative
                target = target.with_name(target.name + ".ocr.json")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(_success_sidecar(relative, fixture.image_bytes[index]))
            self.assertEqual("completed", run())
            self.assertEqual(["opened", "closed"], lifecycle)
            self.assertEqual([[3]], [worker.batch_sizes for worker in sessions])

    def test_long_ocr_respects_pause_during_a_fresh_hello_before_leasing_again(self):
        def pause(fixture, _reply):
            fixture.database.set_job_status("job-ocr-runner", "paused", current_module_id="ocr")

        with self._long_job(action=pause) as (fixture, run, sessions, lifecycle):
            self.assertEqual("paused", run())
            self.assertEqual(["opened", "closed"] * 2, lifecycle)
            self.assertEqual([[3, 3], []], [worker.batch_sizes for worker in sessions])
            self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
            self.assertEqual(6, fixture.database.count_module_unsettled("job-ocr-runner", "ocr"))

    def test_long_ocr_rejects_changed_device_and_missing_or_modified_binding_on_restart(self):
        def mismatch(_fixture, reply):
            reply.payload["gpuName"] = "A different GPU"

        def missing(fixture, _reply):
            fixture.layout.resource_path("ocr-runtime-binding-v1.json").unlink()

        def modified(fixture, _reply):
            target = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
            value = json.loads(target.read_bytes())
            value["effective"]["textBatchSize"] = 1
            target.write_text(json.dumps(value), encoding="utf-8")

        for change in (mismatch, missing, modified):
            with self.subTest(change=change.__name__), self._long_job(action=change) as (fixture, run, sessions, lifecycle):
                with self.assertRaises(self._api().OcrRunnerFatalError):
                    run()
                self.assertEqual(["opened", "closed"] * 2, lifecycle)
                self.assertEqual([[3, 3], []], [worker.batch_sizes for worker in sessions])
                self.assertEqual(6, fixture.database.module_summary("job-ocr-runner", "ocr")["completed"])
                self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
                self.assertEqual(6, fixture.database.count_module_unsettled("job-ocr-runner", "ocr"))
                if change is missing:
                    self.assertFalse(fixture.layout.resource_path("ocr-runtime-binding-v1.json").exists())

    def _assert_failed_source(self, fixture, code, failed=2):
        db, job = fixture.database, "job-ocr-runner"
        summary = db.module_summary(job, "ocr")
        self.assertEqual((2, 1, 1), (summary["completed"], summary["failed"], summary["issue_count"]))
        self.assertEqual(0, db.count_in_flight(job))
        self.assertEqual(0, db.count_module_unsettled(job, "ocr"))
        issue, = db.page_issues(job, limit=3)
        self.assertEqual((failed, code, 1), (issue["sample_id"], issue["code"], issue["blocking"]))
        self.assertNotIn(str(fixture.dataset), issue["message"])
        for index, relative in fixture.relative_paths.items():
            path = fixture.layout.ocr_sidecar_path(relative)
            if index == failed:
                self.assertFalse(path.exists())
                self.assertEqual("failed", db.get_sample_state(job, index)["status"])
            else:
                sidecar = parse_ocr_sidecar(path.read_bytes(), expected_relative_image_path=relative)
                self.assertEqual(hashlib.sha256(fixture.image_bytes[index]).hexdigest(), sidecar.image.sha256)

    @staticmethod
    def _replace_image(fixture, index=2):
        original = fixture.source_path(index)
        incoming = original.with_suffix(".tmp")
        incoming.write_bytes(b"x" * original.stat().st_size)
        incoming.replace(original)

    def test_ocr_unreadable_or_changed_image_does_not_block_the_rest_of_the_batch(self):
        for failure in ("missing", "locked", "replaced", "during_hash"):
            with self.subTest(failure=failure), self._long_job(size=3) as (fixture, run, sessions, _):
                original = self._api().stream_sha256
                if failure == "missing":
                    fixture.source_path(2).unlink()
                if failure == "replaced":
                    self._replace_image(fixture)

                def hashing(path):
                    if path == fixture.source_path(2) and failure == "locked":
                        raise PermissionError("test-only lock")
                    result = original(path)
                    if path == fixture.source_path(2) and failure == "during_hash":
                        self._replace_image(fixture)
                    return result

                with patch.object(self._api(), "stream_sha256", side_effect=hashing):
                    self.assertEqual("completed_with_issues", run())
                self.assertEqual([fixture.relative_paths[i] for i in (1, 3)], sessions[0].process_paths)
                code = "ocr_image_missing" if failure in ("locked", "missing") else "ocr_source_fingerprint_mismatch"
                self._assert_failed_source(fixture, code)

    def test_ocr_discards_changed_source_after_inference_and_reuse(self):
        for reuse in (False, True):
            def change_before_reply(fixture, request, reply):
                if not reuse:
                    self._replace_image(fixture)
                return reply

            with self.subTest(reuse=reuse), self._long_job(
                size=3, device="cpu", on_process=change_before_reply,
            ) as (fixture, run, sessions, _):
                read = OcrWorkingSidecarView.read_bytes

                def change_during_read(view, relative):
                    data = read(view, relative)
                    if reuse and relative == fixture.relative_paths[2]:
                        self._replace_image(fixture)
                    return data

                if reuse:
                    relative = fixture.relative_paths[2]
                    target = fixture.dataset / "ocr_annotations" / relative
                    target = target.with_name(target.name + ".ocr.json")
                    target.parent.mkdir(parents=True)
                    target.write_bytes(_success_sidecar(relative, fixture.image_bytes[2]))
                with patch.object(OcrWorkingSidecarView, "read_bytes", change_during_read):
                    self.assertEqual("completed_with_issues", run())
                self.assertEqual([2 if reuse else 3], sessions[0].batch_sizes)
                self._assert_failed_source(fixture, "ocr_source_fingerprint_mismatch")

    def test_ocr_worker_fingerprint_rejection_retries_only_unsettled_intact_sources(self):
        def reject_changed(fixture, request, reply):
            if len(request.payload["items"]) == 3:
                self._replace_image(fixture)
                return FakeOcrTransport._response(request, "error", {"code": "ocr_source_fingerprint_mismatch"})
            return reply

        with self._long_job(size=3, on_process=reject_changed) as (fixture, run, sessions, lifecycle):
            self.assertEqual("completed_with_issues", run())
            self.assertEqual(["opened", "closed"] * 2, lifecycle)
            self.assertEqual([[3], [2]], [worker.batch_sizes for worker in sessions])
            self.assertEqual([fixture.relative_paths[i] for i in (1, 3)], sessions[1].process_paths)
            self.assertEqual(sessions[0].hello_payloads, sessions[1].hello_payloads)
            self._assert_failed_source(fixture, "ocr_source_fingerprint_mismatch")

    def test_ocr_unexplained_fingerprint_rejection_stops_instead_of_looping(self):
        def unexpected(fixture, request, reply):
            return FakeOcrTransport._response(request, "error", {"code": "ocr_source_fingerprint_mismatch"})

        with self._long_job(size=3, on_process=unexpected) as (fixture, run, sessions, lifecycle):
            with self.assertRaises(self._api().OcrRunnerFatalError):
                run()
            self.assertEqual(["opened", "closed"], lifecycle)
            self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
            self.assertEqual(3, fixture.database.count_module_unsettled("job-ocr-runner", "ocr"))

    def test_ocr_restart_checks_prepared_content_and_source_before_publication(self):
        for problem in ("invalid_json", "wrong_image", "wrong_model", "changed_source", "wrong_threshold"):
            with self.subTest(problem=problem), self._long_job(size=1, device="cpu") as (fixture, run, sessions, _):
                lease, = fixture.scheduler.claim_batch(
                    "job-ocr-runner", "ocr", "before-restart", fixture.database.get_job("job-ocr-runner")["config_hash"],
                )
                relative = fixture.relative_paths[1]
                data = fixture.image_bytes[1]
                payload = _success_sidecar(
                    relative, b"x" * len(data) if problem == "wrong_image" else data,
                    resource_fingerprint="c" * 64 if problem == "wrong_model" else OCR_RESOURCE_FINGERPRINT,
                    threshold=0.25 if problem == "wrong_threshold" else 0.5,
                )
                if problem == "invalid_json":
                    payload = b"{}"
                staged, digest = fixture.layout.write_ocr_prepared(lease.leaseId, payload)
                fixture.scheduler.stage_prepared(
                    lease, relative_path=str(staged.relative_to(fixture.layout.root)), sha256=digest,
                )
                if problem == "changed_source":
                    self._replace_image(fixture, 1)
                with self.assertRaises(self._api().OcrRunnerFatalError):
                    fixture.runner(self._api(), FakeOcrTransport()).run()
                self.assertFalse(fixture.layout.ocr_sidecar_path(relative).exists())
                self.assertEqual(payload, staged.read_bytes())
                self.assertEqual("prepared", fixture.database.get_sample_state("job-ocr-runner", 1)["status"])
                self.assertEqual(0, fixture.database.module_summary("job-ocr-runner", "ocr")["completed"])

    def test_ocr_start_without_prepared_sidecars_never_pages_every_sample(self):
        with self._long_job(size=3) as (fixture, run, sessions, _):
            with patch.object(fixture.database, "recovery_state_page", side_effect=AssertionError("full sample scan")):
                self.assertEqual("completed", run())
            self.assertEqual([3], sessions[0].batch_sizes)

    def test_ocr_resume_compares_runtime_binding_with_recorded_evidence_before_leasing(self):
        for case in ("missing", "retuned", "device", "unchanged"):
            def pause_once(fixture, request, reply):
                if request.payload["items"][0]["sampleId"] == 1:
                    fixture.database.set_job_status("job-ocr-runner", "paused", current_module_id="ocr")
                return reply

            with self.subTest(case=case), self._long_job(
                size=6, limit=64, on_process=pause_once,
            ) as (fixture, run, sessions, _):
                job = "job-ocr-runner"
                db = fixture.database
                self.assertEqual("paused", run())
                self.assertEqual(3, db.count_module_unsettled(job, "ocr"))
                evidence = db.get_runtime_evidence(job)
                binding_path = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
                if case == "missing":
                    binding_path.unlink()
                elif case != "unchanged":
                    value = json.loads(binding_path.read_bytes())
                    if case == "device":
                        value["requested"]["device"] = "auto"
                    else:
                        value["recommended"]["textBatchSize"] = value["effective"]["textBatchSize"] = 2
                    binding_path.write_text(json.dumps(value), encoding="utf-8")
                db.set_job_status(job, "running", current_module_id="ocr")
                if case == "unchanged":
                    self.assertEqual("completed", run())
                    self.assertEqual([[3], [3]], [worker.batch_sizes for worker in sessions])
                else:
                    with self.assertRaises(self._api().OcrRunnerFatalError):
                        run()
                    self.assertEqual(3, db.count_module_unsettled(job, "ocr"))
                    self.assertEqual(0, sessions[-1].hello_calls)
                    self.assertEqual(case != "missing", binding_path.exists())
                self.assertEqual(evidence, db.get_runtime_evidence(job))
                self.assertEqual(0, db.count_in_flight(job))

    def test_ocr_resume_blocks_prepared_results_from_another_detection_size(self):
        def pause_after_batch(fixture, request, reply):
            fixture.database.set_job_status("job-ocr-runner", "paused", current_module_id="ocr")
            return reply

        with self._long_job(size=4, on_process=pause_after_batch) as (fixture, run, sessions, _):
            job = "job-ocr-runner"
            db = fixture.database
            self.assertEqual("paused", run())
            self.assertEqual(2560, db.get_runtime_evidence(job)["ocr"]["effective"]["textDetLimitSideLen"])
            db.set_job_status(job, "running", current_module_id="ocr")
            lease, = fixture.scheduler.claim_batch(job, "ocr", "old-worker", db.get_job(job)["config_hash"])
            payload = _success_sidecar(fixture.relative_paths[4], fixture.image_bytes[4], inference=INFERENCE)
            prepared, digest = fixture.layout.write_ocr_prepared(lease.leaseId, payload)
            fixture.scheduler.stage_prepared(lease, relative_path=str(prepared.relative_to(fixture.layout.root)), sha256=digest)
            runner = fixture.runner(self._api(), FakeOcrTransport())
            runner.runtime_id = "ocr-paddle-gpu"
            with self.assertRaises(self._api().OcrRunnerFatalError):
                runner.run()
            self.assertEqual("prepared", db.get_sample_state(job, 4)["status"])
            self.assertEqual(payload, prepared.read_bytes())
            self.assertFalse(fixture.layout.ocr_sidecar_path(fixture.relative_paths[4]).exists())

    def test_long_ocr_paths_are_split_before_the_frame_limit(self):
        from dataclasses import replace
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), sample_count=72, schema_version=10, force_reprocess=True)
            try:
                fixture.config.moduleBatchSize["ocr"] = 72
                fixture.database.connection.execute(
                    "UPDATE jobs SET config_json=?, config_hash=? WHERE job_id=?",
                    (json.dumps(fixture.config.to_dict()), fixture.config.config_hash, "job-ocr-runner"),
                )
                write_execution_request(fixture.layout.resource_path("ocr-execution-request-v1.json"),
                                        normalize_ocr_execution(None))
                transport = FakeOcrTransport()
                runner = fixture.runner(module, transport)
                original = runner._work_item
                def long_item(*args, **kwargs):
                    item = original(*args, **kwargs)
                    return replace(item, imagePath="C:\\" + ("a" * 150 + "\\") * 99 + item.relativeImagePath)
                runner._work_item = long_item
                self.assertEqual("completed", runner.run().status)
                self.assertEqual(72, sum(transport.batch_sizes))
                self.assertGreater(len(transport.batch_sizes), 1)
                self.assertEqual(0, fixture.database.count_in_flight("job-ocr-runner"))
            finally:
                fixture.close()

    def test_bounded_local_sidecar_and_aggregate_progress(self):
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), sample_count=3, schema_version=10)
            try:
                runner = fixture.runner(module, FakeOcrTransport())
                fixture.layout.ocr_sidecar_path("sample.png").write_bytes(b"x" * 2_000_000)
                with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
                    self.assertIsNone(runner._maybe_reuse("sample.png", image_size=1, image_sha256="a" * 64, threshold=0.5))
                with patch("time.monotonic", return_value=1.0):
                    for _ in range(100):
                        runner._publish("running")
                    runner._publish("failed", message="terminal")
                self.assertEqual(["running", "failed"], [
                    event["status"] for event in fixture.database.event_page("job-ocr-runner", 0)
                ])
            finally:
                fixture.close()

    def test_gpu_worker_transport_failure_recommends_cpu(self) -> None:
        module = self._api()

        class BrokenTransport:
            def exchange(self, _request: ProtocolEnvelopeV1) -> ProtocolEnvelopeV1:
                raise StdioJsonlTransportError("worker closed stdout without a response")

        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                runner = fixture.runner(module, BrokenTransport())
                runner.runtime_id = "ocr-paddle-gpu"
                with self.assertRaises(module.OcrRunnerFatalError) as raised:
                    runner._exchange("hello", {}, fixture.config_hash)
                self.assertIn("Choose Auto or CPU", str(raised.exception))
            finally:
                fixture.close()

    def test_failed_event_persists_terminal_ocr_message(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                runner = fixture.runner(module, FakeOcrTransport())
                runner._publish("failed", message="The OCR CUDA runtime is unavailable or incompatible with this GPU. Choose Auto or CPU.")
                events = fixture.database.event_page("job-ocr-runner", 0)
                self.assertEqual(1, len(events))
                self.assertIn("Choose Auto or CPU", events[0]["message"])
            finally:
                fixture.close()

    def test_disabled_ocr_neither_starts_worker_nor_hashes_images(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), enabled=False)
            try:
                transport = FakeOcrTransport()
                with patch.object(module, "stream_sha256", side_effect=AssertionError("disabled OCR hashed an image")):
                    self.assertEqual("skipped", fixture.runner(module, transport).run().status)
                self.assertEqual((0, 0), (transport.hello_calls, transport.process_calls))
            finally:
                fixture.close()

    def test_v10_ocr_configuration_is_accepted_by_the_runner(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), schema_version=10)
            try:
                write_execution_request(
                    fixture.layout.resource_path("ocr-execution-request-v1.json"),
                    normalize_ocr_execution(None),
                )
                transport = FakeOcrTransport()
                report = module.OcrRunner(
                    fixture.database,
                    fixture.scheduler,
                    transport,
                    fixture.view,
                    job_id="job-ocr-runner",
                    worker_instance_id="ocr-worker-1",
                    resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
                    resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                    runtime_id="ocr-paddle",
                    runtime_fingerprint="a" * 64,
                    binding_path=fixture.layout.resource_path("ocr-runtime-binding-v1.json"),
                ).run()
                self.assertEqual("completed", report.status)
                self.assertEqual((1, 1), (transport.hello_calls, transport.process_calls))
            finally:
                fixture.close()

    def test_v10_binds_runtime_before_the_first_batch_lease(self) -> None:
        module = self._api()
        required = {"runtime_id", "runtime_fingerprint", "binding_path"}
        supported = required <= set(inspect.signature(module.OcrRunner).parameters)
        self.assertTrue(supported, "Task 3.4 runner must receive its immutable runtime-binding boundary")
        if not supported:
            return
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), schema_version=10)
            try:
                binding_path = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
                write_execution_request(
                    fixture.layout.resource_path("ocr-execution-request-v1.json"),
                    normalize_ocr_execution(None),
                )
                claimed_after_binding: list[bool] = []
                original_claim = fixture.scheduler.claim_batch

                def claim(*args: object, **kwargs: object):
                    claimed_after_binding.append(binding_path.is_file())
                    return original_claim(*args, **kwargs)

                fixture.scheduler.claim_batch = claim  # type: ignore[method-assign]
                runner = module.OcrRunner(
                    fixture.database,
                    fixture.scheduler,
                    FakeOcrTransport(),
                    fixture.view,
                    job_id="job-ocr-runner",
                    worker_instance_id="ocr-worker-1",
                    resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
                    resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                    runtime_id="ocr-paddle",
                    runtime_fingerprint="a" * 64,
                    binding_path=binding_path,
                )
                self.assertEqual("completed", runner.run().status)
                self.assertTrue(claimed_after_binding)
                self.assertTrue(all(claimed_after_binding))
            finally:
                fixture.close()

    def test_v10_sends_frozen_effective_tuning_with_the_first_hello(self) -> None:
        module = self._api()
        required = {"runtime_id", "runtime_fingerprint", "binding_path", "total_vram_bytes"}
        self.assertTrue(required <= set(inspect.signature(module.OcrRunner).parameters))
        if not required <= set(inspect.signature(module.OcrRunner).parameters):
            return
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), schema_version=10, ocr_device="cuda")
            try:
                binding_path = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
                write_execution_request(
                    fixture.layout.resource_path("ocr-execution-request-v1.json"),
                    normalize_ocr_execution(None),
                )
                transport = FakeOcrTransport()
                report = module.OcrRunner(
                    fixture.database,
                    fixture.scheduler,
                    transport,
                    fixture.view,
                    job_id="job-ocr-runner",
                    worker_instance_id="ocr-worker-1",
                    resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
                    resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                    runtime_id="ocr-paddle-gpu",
                    runtime_fingerprint="a" * 64,
                    binding_path=binding_path,
                    total_vram_bytes=24 * 1024 ** 3,
                ).run()
                self.assertEqual("completed", report.status)
                self.assertEqual(
                    {"textDetLimitSideLen": 2560, "textBatchSize": 4},
                    transport.hello_payloads[0]["executionTuning"],
                )
                evidence = fixture.database.get_runtime_evidence("job-ocr-runner")
                self.assertEqual("cuda", evidence["ocr"]["observedDevice"])
                self.assertEqual("ocr-paddle-gpu", evidence["ocr"]["runtimeId"])
            finally:
                fixture.close()

    def test_v10_reuses_the_device_aware_runtime_binding(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), schema_version=10, ocr_device="cuda")
            try:
                binding_path = fixture.layout.resource_path("ocr-runtime-binding-v1.json")
                write_execution_request(
                    fixture.layout.resource_path("ocr-execution-request-v1.json"),
                    normalize_ocr_execution(None),
                )
                transport = FakeOcrTransport()
                report = module.OcrRunner(
                    fixture.database,
                    fixture.scheduler,
                    transport,
                    fixture.view,
                    job_id="job-ocr-runner",
                    worker_instance_id="ocr-worker-1",
                    resource_manifest_relative_path=OCR_RESOURCE_MANIFEST,
                    resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                    runtime_id="ocr-paddle-gpu",
                    runtime_fingerprint="a" * 64,
                    binding_path=binding_path,
                    total_vram_bytes=24 * 1024 ** 3,
                ).run()
                self.assertEqual("completed", report.status)
                self.assertEqual(
                    {"textDetLimitSideLen": 2560, "textBatchSize": 4},
                    transport.hello_payloads[0]["executionTuning"],
                )
            finally:
                fixture.close()

    def test_effective_detection_limit_participates_in_sidecar_reuse_without_runtime_or_batch_fields(self) -> None:
        tuned = {**INFERENCE, "textDetLimitSideLen": 2560}
        image_bytes = b"sidecar-tuning"
        try:
            sidecar = parse_ocr_sidecar(
                _success_sidecar("image.jpg", image_bytes, inference=tuned),
                expected_relative_image_path="image.jpg",
            )
        except OcrSidecarError as exc:
            self.fail(f"Task 3.4 sidecars must accept the frozen effective detection limit: {exc}")
        self.assertTrue(is_reusable(
            sidecar,
            image_size=len(image_bytes),
            image_sha256=hashlib.sha256(image_bytes).hexdigest(),
            resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
            inference_settings=tuned,
        ))
        self.assertFalse(is_reusable(
            sidecar,
            image_size=len(image_bytes),
            image_sha256=hashlib.sha256(image_bytes).hexdigest(),
            resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
            inference_settings=INFERENCE,
        ))
        self.assertEqual(set(INFERENCE), set(sidecar.settings.inference))

    def test_ocr_module_is_startable_by_profile_availability(self) -> None:
        self.assertEqual("pending", module_availability("e621", "ocr", enabled=True))
        self.assertEqual("skipped", module_availability("e621", "ocr", enabled=False))

    def test_disabled_ocr_dispatch_does_not_select_a_resource_or_spawn_a_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), enabled=False)
            try:
                dispatch = object.__new__(PipelineDispatchMixin)
                dispatch._selected_resource = lambda *_: (_ for _ in ()).throw(AssertionError("disabled OCR selected a resource"))
                dispatch._spawn_transport = lambda *_: (_ for _ in ()).throw(AssertionError("disabled OCR spawned a worker"))
                config = json.loads(str(fixture.database.get_job("job-ocr-runner")["config_json"]))

                self.assertEqual(
                    "skipped",
                    dispatch._run_active_module(
                        fixture.database,
                        fixture.scheduler,
                        "job-ocr-runner",
                        "ocr",
                        config,
                    ),
                )
            finally:
                fixture.close()

    def test_reuses_legal_formal_sidecar_and_rewrites_only_llm_threshold_in_task_overlay(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), threshold=0.95)
            try:
                relative = fixture.relative_paths[1]
                target = fixture.dataset / "ocr_annotations" / "cats" / "image-1.jpg.ocr.json"
                target.parent.mkdir(parents=True)
                target.write_bytes(_success_sidecar(relative, fixture.image_bytes[1], threshold=0.5, confidence=0.9))
                transport = FakeOcrTransport()

                report = fixture.runner(module, transport).run()
                rewritten = parse_ocr_sidecar(
                    fixture.layout.ocr_sidecar_path(relative).read_bytes(),
                    expected_relative_image_path=relative,
                )

                self.assertEqual("completed", report.status)
                self.assertEqual((1, 0), (transport.hello_calls, transport.process_calls))
                self.assertEqual((0.95, False), (rewritten.settings.llmMinConfidence, rewritten.items[0].includedForLlm))
                self.assertEqual("completed", fixture.database.get_sample_state("job-ocr-runner", 1)["status"])
            finally:
                fixture.close()

    def test_corrupt_failed_changed_resource_changed_image_and_force_sidecars_reinfer(self) -> None:
        module = self._api()
        cases = ("corrupt", "failed", "resource", "image", "force")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                fixture = OcrFixture(
                    Path(temporary),
                    force_reprocess=case == "force",
                    image_content=b"changed-image-bytes" if case == "image" else None,
                    resource_fingerprint="c" * 64 if case == "resource" else OCR_RESOURCE_FINGERPRINT,
                )
                try:
                    relative = fixture.relative_paths[1]
                    if case == "corrupt":
                        fixture.layout.write_ocr_sidecar(relative, b"{not-json")
                    elif case == "failed":
                        fixture.layout.write_ocr_sidecar(relative, _failed_sidecar(relative, fixture.image_bytes[1]))
                    else:
                        fixture.layout.write_ocr_sidecar(
                            relative,
                            _success_sidecar(
                                relative,
                                b"image-1-bytes" if case == "image" else fixture.image_bytes[1],
                                resource_fingerprint=OCR_RESOURCE_FINGERPRINT,
                            ),
                        )
                    transport = FakeOcrTransport()

                    self.assertEqual("completed", fixture.runner(module, transport).run().status)
                    self.assertEqual(1, transport.process_calls)
                    if case == "image":
                        sidecar = parse_ocr_sidecar(
                            fixture.layout.ocr_sidecar_path(relative).read_bytes(),
                            expected_relative_image_path=relative,
                        )
                        self.assertEqual(
                            (len(b"changed-image-bytes"), hashlib.sha256(b"changed-image-bytes").hexdigest()),
                            (sidecar.image.sizeBytes, sidecar.image.sha256),
                        )
                finally:
                    fixture.close()

    def test_success_keeps_worker_order_duplicate_text_and_business_annotations_unchanged(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), sample_count=2)
            before = _hash_tree(fixture.dataset)
            try:
                transport = FakeOcrTransport(lambda item: _success_outcome(item, duplicate=True))
                report = fixture.runner(module, transport).run()

                self.assertEqual(("completed", 2), (report.status, report.maxResidentLeases))
                self.assertEqual((1, 1), (transport.hello_calls, transport.process_calls))
                self.assertEqual([2], transport.batch_sizes)
                self.assertEqual([fixture.relative_paths[1], fixture.relative_paths[2]], transport.process_paths)
                for sample_id in (1, 2):
                    sidecar = parse_ocr_sidecar(
                        fixture.layout.ocr_sidecar_path(fixture.relative_paths[sample_id]).read_bytes(),
                        expected_relative_image_path=fixture.relative_paths[sample_id],
                    )
                    self.assertEqual(["Hello", "Hello"], [item.text for item in sidecar.items])
                    self.assertEqual([0, 1], [item.index for item in sidecar.items])
                self.assertEqual(before, _hash_tree(fixture.dataset))
            finally:
                fixture.close()

    def test_no_text_is_a_normal_completed_result(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                report = fixture.runner(module, FakeOcrTransport(_no_text_outcome)).run()
                sidecar = parse_ocr_sidecar(
                    fixture.layout.ocr_sidecar_path(fixture.relative_paths[1]).read_bytes()
                )
                self.assertEqual(("completed", "no_text", 0), (report.status, sidecar.status, report.issueCount))
            finally:
                fixture.close()

    def test_success_sidecar_is_staged_before_completion_and_prepared_file_is_consumed(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                with patch.object(
                    fixture.database,
                    "stage_prepared_artifact",
                    wraps=fixture.database.stage_prepared_artifact,
                ) as stage_prepared:
                    self.assertEqual("completed", fixture.runner(module, FakeOcrTransport()).run().status)
                self.assertEqual(1, stage_prepared.call_count)
                self.assertEqual((), tuple((fixture.layout.root / "prepared" / "ocr").glob("*")))
            finally:
                fixture.close()

    def test_normal_inference_failure_replaces_stale_text_and_settles_nonblocking_retriable_issue(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary), force_reprocess=True)
            try:
                relative = fixture.relative_paths[1]
                fixture.layout.write_ocr_sidecar(relative, _success_sidecar(relative, fixture.image_bytes[1], text="stale"))
                report = fixture.runner(module, FakeOcrTransport(_failed_outcome)).run()
                sidecar = parse_ocr_sidecar(fixture.layout.ocr_sidecar_path(relative).read_bytes())
                issue = fixture.database.page_issues("job-ocr-runner", limit=1)[0]
                summary = fixture.database.module_summary("job-ocr-runner", "ocr")

                self.assertEqual(("completed_with_issues", "failed"), (report.status, sidecar.status))
                self.assertEqual((0, "ocr_inference_failed", "warning", 0, 1, "ocr"), (
                    int(summary["failed"]),
                    issue["code"],
                    issue["severity"],
                    int(issue["blocking"]),
                    int(issue["retriable"]),
                    issue["repair_start_module"],
                ))
                self.assertEqual("completed", fixture.database.get_sample_state("job-ocr-runner", 1)["status"])
                self.assertEqual((), sidecar.items)
            finally:
                fixture.close()

    def test_image_too_large_settles_nonblocking_nonretriable_issue_with_strict_details(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            fixture = OcrFixture(Path(temporary))
            try:
                report = fixture.runner(module, FakeOcrTransport(lambda item: _failed_outcome(item, oversize=True))).run()
                sidecar = parse_ocr_sidecar(fixture.layout.ocr_sidecar_path(fixture.relative_paths[1]).read_bytes())
                issue = fixture.database.page_issues("job-ocr-runner", limit=1)[0]

                self.assertEqual(("completed_with_issues", "ocr_image_too_large"), (report.status, sidecar.error.code))
                self.assertEqual((40_020_000, 40_000_000, 16_384), (
                    sidecar.error.details.actualPixels,
                    sidecar.error.details.maxPixels,
                    sidecar.error.details.maxSide,
                ))
                self.assertEqual((0, 0), (int(issue["blocking"]), int(issue["retriable"])))
                self.assertEqual("completed", fixture.database.get_sample_state("job-ocr-runner", 1)["status"])
            finally:
                fixture.close()

    def test_worker_protocol_or_runtime_failure_blocks_the_module(self) -> None:
        module = self._api()
        for error_code in ("ocr_initialization_failed", "ocr_protocol_violation"):
            with self.subTest(error_code=error_code), tempfile.TemporaryDirectory() as temporary:
                fixture = OcrFixture(Path(temporary))
                try:
                    with self.assertRaises(module.OcrRunnerFatalError):
                        fixture.runner(module, FakeOcrTransport(error_code=error_code)).run()
                    self.assertEqual("failed", fixture.database.get_job("job-ocr-runner")["status"])
                    self.assertEqual("failed", fixture.database.module_summary("job-ocr-runner", "ocr")["status"])
                finally:
                    fixture.close()

    def test_streaming_hash_and_database_schema_do_not_persist_image_digest(self) -> None:
        module = self._api()
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "image.jpg"
            target.write_bytes(b"abcdefghij")
            self.assertEqual(
                hashlib.sha256(b"abcdefghij").hexdigest(),
                module.stream_sha256(target, chunk_size=3),
            )
            database = StateDatabase.open(Path(temporary) / "state.db")
            try:
                columns = {
                    row["name"]
                    for table in ("samples", "sample_state")
                    for row in database.connection.execute(f"PRAGMA table_info({table})")
                }
                self.assertNotIn("image_sha256", columns)
                self.assertNotIn("ocr_image_sha256", columns)
            finally:
                database.close()


if __name__ == "__main__":
    unittest.main()
