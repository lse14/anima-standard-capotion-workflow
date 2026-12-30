from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers" / "policy" / "src"))

from anima_policy_worker.protocol import parse_process
from anima_policy_worker.resource import load_policy_resource
from anima_policy_worker.worker import PolicyWorker


def _hello(
    dataset: Path,
    overlay: Path,
    *,
    drop_nl: float,
    drop_appearance: float,
    artist_enabled: bool = True,
    appearance_nl_enabled: bool = True,
    artist_root_name: str = "dataset",
) -> dict[str, object]:
    return {
        "schemaVersion": 1,
        "payloadType": "policy_hello_request",
        "jobId": "job-policy",
        "configHash": "a" * 64,
        "datasetRoot": str(dataset),
        "overlayRoot": str(overlay),
        "artistRootName": artist_root_name,
        "resourceManifestRelativePath": None,
        "resourceFingerprint": None,
        "policy": {
            "policyVersion": "dataset-batch-policy-v1",
            "seed": "worker-test-seed",
            "artist": {"enabled": artist_enabled, "dropoutProbability": 0.0},
            "quality": {
                "enabled": False,
                "dropoutProbability": 0.0,
                "device": "auto",
                "batchSize": 4,
                "resourceId": "lse14-scorer-5k-v1",
            },
            "appearanceNl": {
                "enabled": appearance_nl_enabled,
                "solo": {"dropNl": drop_nl, "dropAppearance": drop_appearance},
                "nonSolo": {"dropNl": drop_nl, "dropAppearance": drop_appearance},
                "unknown": {"dropNl": drop_nl, "dropAppearance": drop_appearance},
            },
        },
    }


def _business(*, appearance: list[str], nl: str) -> dict[str, object]:
    return {
        "quality": [],
        "count": "solo",
        "character": "amy_rose",
        "series": "",
        "artist": "",
        "appearance": appearance,
        "tags": ["smile"],
        "environment": ["outdoors"],
        "nl": nl,
    }


@unittest.skipUnless(importlib.util.find_spec("torch"), "Run with the embedded policy runtime")
class QualityMemoryTests(unittest.TestCase):
    def test_clip_preparation_overlaps_inference_and_joins_on_jtp_failure(self):
        from concurrent.futures import ThreadPoolExecutor
        from PIL import Image
        import torch
        from anima_policy_worker import lse14_backend as backend

        scorer = object.__new__(backend.Lse14Scorer)
        scorer.device = torch.device("cpu")
        ready = threading.Event()
        ran = threading.Event()
        ended = threading.Event()
        owner = threading.get_ident()
        observations = []
        def preprocess(image):
            observations.append((threading.get_ident(), torch.is_inference_mode_enabled()))
            ready.set()
            self.assertTrue(ran.wait(3))
            ended.set()
            return torch.zeros(3, 8, 8)
        def jtp(*args):
            self.assertEqual(owner, threading.get_ident())
            self.assertTrue(ready.wait(3))
            ran.set()
            return torch.zeros(1, 7504)
        scorer.jtp3 = jtp
        scorer.clip_preprocess = preprocess
        scorer.clip = lambda _: torch.ones(1, 768)
        scorer.waifu = lambda _: torch.ones(1)
        scorer.fusion = lambda features: features[:, -1]
        with ThreadPoolExecutor(max_workers=1) as pool, Image.new("RGB", (16, 16)) as image:
            scorer._clip_pool = pool
            self.assertEqual([1.0], scorer.score([image]))
            self.assertNotEqual(owner, observations[0][0])
            self.assertTrue(observations[0][1])
            ready.clear()
            ran.clear()
            ended.clear()
            def fail(*args):
                jtp()
                raise RuntimeError("model error")
            scorer.jtp3 = fail
            with self.assertRaisesRegex(RuntimeError, "model error"):
                scorer.score([image])
            self.assertTrue(ended.is_set())

    def test_jtp3_loads_strict_weights_without_initializing_a_full_duplicate_model(self):
        import torch
        from safetensors.torch import save_file
        from anima_policy_worker import lse14_backend as backend

        created_on = []
        def factory():
            model = torch.nn.Linear(2, 2, bias=False)
            created_on.append(model.weight.device.type)
            return model

        metadata = {"modelspec.architecture": backend.JTP3_ARCHITECTURE,
                    "classifier.labels": "\n".join(["class"] * backend.JTP3_CLASS_COUNT)}
        weights = torch.arange(4, dtype=torch.float16).reshape(2, 2)
        with tempfile.TemporaryDirectory() as temporary, patch.object(backend, "_Jtp3Model", side_effect=factory):
            path = Path(temporary) / "model.safetensors"
            save_file({"weight": weights}, str(path), metadata=metadata)
            loaded = backend._load_jtp3(path, torch.device("cpu"))
            self.assertEqual(["meta"], created_on)
            self.assertEqual(torch.float32, loaded.weight.dtype)
            self.assertTrue(torch.equal(weights.float(), loaded.weight))
            self.assertFalse(loaded.training or loaded.weight.requires_grad)
            invalid = Path(temporary) / "bad.safetensors"
            save_file({"unexpected": weights}, str(invalid), metadata=metadata)
            with self.assertRaises(RuntimeError):
                backend._load_jtp3(invalid, torch.device("cpu"))

    def test_scorer_retains_only_the_clip_visual_encoder_and_the_verified_preprocessor(self):
        import torch
        from anima_policy_worker import lse14_backend as backend

        model = torch.nn.Module()
        model.visual = torch.nn.Linear(2, 2)
        model.text = torch.nn.Linear(2, 2)
        preprocess = object()
        files = {name: Path("fixture") for name in (
            "jtp3/jtp-3-hydra.safetensors", "clip/ViT-L-14.pt", "waifu/model.safetensors", "fusion/5kdataset.safetensors",
        )}
        with patch.object(backend.open_clip, "create_model_and_transforms", return_value=(model, None, preprocess)), \
                patch.object(backend, "_load_jtp3"), patch.object(backend, "_load_waifu"), patch.object(backend, "_load_fusion"):
            scorer = backend.Lse14Scorer(files, "cpu")
        self.assertIs(scorer.clip, model.visual)
        self.assertIs(scorer.clip_preprocess, preprocess)
        self.assertFalse(scorer.clip.training or scorer.clip.weight.requires_grad)

    def test_quality_feed_forward_reuses_gate_and_preserves_exact_projection_shapes(self):
        import torch
        from anima_policy_worker import lse14_backend as backend

        projections = []
        class Expand(torch.nn.Module):
            def forward(self, value):
                projections.append(value.shape)
                return torch.cat([value, value], dim=-1)

        class Pick(torch.nn.Module):
            def forward(self, value):
                return value[..., :2]

        # Splitting projection rows changed scores for the last image on CUDA.
        batch, classes = 2, 2_051
        with torch.device("meta"):
            pool = backend._HydraPool(classes)
        pool.q = torch.nn.Parameter(torch.zeros(32, classes, 64))
        pool.kv = pool.qk_norm = pool.ff_norm = pool.ff_out = torch.nn.Identity()
        pool.ff_in, pool.out_proj = Expand(), Pick()
        with torch.inference_mode():
            hidden = torch.zeros(batch, 1, 4096)
            hidden[0, ..., 2048:] = 1
            hidden[1, ..., 2048:] = 2
            with patch.object(backend.functional, "silu", wraps=torch.nn.functional.silu) as activate:
                actual = pool(hidden, torch.ones(batch, 1, 1, 1, dtype=torch.bool))
            start = torch.tensor([1., 2.])
            refined = start + torch.nn.functional.silu(start) * start
            expected = (torch.nn.functional.silu(refined) * refined).unsqueeze(1).expand(-1, classes)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual([(batch, classes, 2_048)], projections)
        self.assertIs(activate.call_args_list[0].kwargs.get("inplace"), True)


class PolicyWorkerTests(unittest.TestCase):
    def test_quality_rejects_only_an_oversized_unaligned_clip_projection(self):
        from PIL import Image, ImageCms
        from anima_policy_worker.protocol import PolicyWorkItemV1, parse_hello
        from anima_policy_worker.quality_images import prepare_jtp3_image

        seen = []
        class Scorer:
            load_count = 1
            device_name = "cpu"

            def score(self, images):
                for image in images:
                    prepare_jtp3_image(image)
                    seen.append(image.size)
                return [3.5] * len(images)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, overlay = root / "dataset", root / "overlay"
            dataset.mkdir()
            overlay.mkdir()
            hello = _hello(dataset, overlay, drop_nl=0.0, drop_appearance=0.0, artist_enabled=False)
            hello["policy"]["quality"]["enabled"] = True
            hello.update(resourceManifestRelativePath="model/resource.json", resourceFingerprint="1" * 64)
            worker = PolicyWorker()
            worker.hello = parse_hello(hello)
            worker.dataset_root, worker.overlay_root, worker.scorer = dataset, overlay, Scorer()
            items = []
            for i, size in enumerate(((16, 16), (3, 3001), (32, 16)), 1):
                path = dataset / f"{i}.png"
                picture = Image.new("L", size, i)
                picture.save(path, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
                (dataset / f"{i}.json").write_text(json.dumps(_business(appearance=["fur"], nl=str(i))), encoding="utf-8")
                info = path.stat()
                items.append(PolicyWorkItemV1(i, f"lease{i}", path.name, str(i), info.st_size, info.st_mtime_ns, None))
            outcomes = worker.process(items)["outcomes"]
            self.assertEqual([1, 2, 3], [item["sampleId"] for item in outcomes])
            self.assertEqual(["prepared", "issue", "prepared"], [item["status"] for item in outcomes])
            self.assertEqual(outcomes[1]["code"], "policy_image_decode_failed")
            self.assertEqual(outcomes[1]["repairStartModule"], "dropout")
            self.assertIn("CLIP", outcomes[1]["message"])
            self.assertEqual(seen, [(16, 16), (32, 16)])

    def test_policy_overlaps_only_bounded_writes_and_isolates_one_failure(self):
        import threading
        import time
        from anima_policy_worker.protocol import PolicyWorkItemV1
        from anima_policy_worker.worker import _atomic_write
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, overlay = root / "dataset", root / "overlay"
            dataset.mkdir()
            overlay.mkdir()
            (overlay / "overlay-manifest.json").write_text(json.dumps({
                "schemaVersion": 1, "jobId": "job-policy", "datasetRoot": str(dataset),
            }), encoding="utf-8")
            worker = PolicyWorker()
            worker.initialize(_hello(dataset, overlay, drop_nl=0.0, drop_appearance=0.0, artist_enabled=False), install_root=root)
            items = []
            for n in range(1, 17):
                (dataset / f"{n}.json").write_text(json.dumps(_business(appearance=["fur"], nl=str(n))), encoding="utf-8")
                items.append(PolicyWorkItemV1(n, f"lease{n}", f"{n}.png", str(n), 0, 0, None))
            guard = threading.Lock()
            active = peak = 0

            def write(path, data):
                nonlocal active, peak
                with guard:
                    active += 1
                    peak = max(peak, active)
                try:
                    time.sleep(.01)
                    if path.name == "lease5.json":
                        raise OSError("private failure")
                    return _atomic_write(path, data)
                finally:
                    with guard:
                        active -= 1

            with patch("anima_policy_worker.worker._atomic_write", write):
                outcomes = worker.process(items)["outcomes"]
            self.assertEqual(0, active)
            for n, outcome in enumerate(outcomes, 1):
                self.assertEqual(n, outcome["sampleId"])
                if n == 5:
                    self.assertEqual("policy_output_write_failed", outcome["code"])
                else:
                    raw = (overlay / "prepared" / "dropout" / f"lease{n}.json").read_bytes()
                    self.assertEqual(str(n), json.loads(raw)["nl"])
                    self.assertEqual(outcome["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertLessEqual(peak, 4)
            # Case variants identify the same prepared artifact on Windows.
            from anima_policy_worker.worker import PolicyWorkerError
            duplicate = PolicyWorkItemV1(2, "LEASE1", "2.png", "2", 0, 0, None)
            with self.assertRaises(PolicyWorkerError):
                worker.process([items[0], duplicate])
            self.assertGreater(peak, 1)

    def test_write_failures_retry_dropout_without_reclassifying_valid_json(self):
        from anima_policy_worker.protocol import PolicyWorkItemV1
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, overlay = root / "dataset", root / "overlay"
            dataset.mkdir()
            overlay.mkdir()
            (overlay / "overlay-manifest.json").write_text(json.dumps({
                "schemaVersion": 1, "jobId": "job-policy", "datasetRoot": str(dataset),
            }), encoding="utf-8")
            worker = PolicyWorker()
            worker.initialize(_hello(dataset, overlay, drop_nl=0.0, drop_appearance=0.0), install_root=root)
            source = dataset / "image.json"
            source.write_text(json.dumps(_business(appearance=["smile"], nl="A person smiles.")), encoding="utf-8")
            item = PolicyWorkItemV1(1, "lease", "image.png", "image", 0, 0, None)
            valid = dataset / "1_sample"
            valid.mkdir()
            (valid / "image.json").write_bytes(source.read_bytes())
            good = PolicyWorkItemV1(2, "second", r"1_sample\image.png", r"1_sample\image", 0, 0, None)
            invalid, prepared = worker.process([item, good])["outcomes"]
            self.assertEqual("policy_artist_path_invalid", invalid["code"])
            self.assertEqual("prepared", prepared["status"])
            worker = PolicyWorker()
            worker.initialize(_hello(dataset, overlay, drop_nl=0.0, drop_appearance=0.0, artist_enabled=False), install_root=root)
            with patch("anima_policy_worker.worker._atomic_write", side_effect=OSError("private path")):
                result = worker.process([item])["outcomes"][0]
            self.assertEqual(("policy_output_write_failed", "dropout", True),
                             (result["code"], result["repairStartModule"], result["retriable"]))
            self.assertNotIn("private path", result["message"])
            with patch.object(Path, "open", side_effect=PermissionError("locked")):
                read_issue = worker.process([item])["outcomes"][0]
            self.assertEqual(("policy_json_read_failed", "dropout"), (read_issue["code"], read_issue["repairStartModule"]))
            self.assertEqual("prepared", worker.process([item])["outcomes"][0]["status"])
            source.write_bytes(b"{invalid")
            invalid = worker.process([item])["outcomes"][0]
            self.assertEqual(("policy_json_invalid", "classify"), (invalid["code"], invalid["repairStartModule"]))

    def test_small_json_and_failed_publishes_use_bounded_memory_and_short_retries(self):
        import tracemalloc
        from anima_policy_worker.protocol import PolicyWorkItemV1
        from anima_policy_worker.worker import _atomic_write
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            worker = PolicyWorker()
            worker.dataset_root = worker.overlay_root = root
            (root / "image.json").write_bytes(b"{}")
            item = PolicyWorkItemV1(1, "lease", "image.png", "image", 0, 0, None)
            tracemalloc.start()
            try:
                self.assertEqual({}, worker._read_json(item))
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 131_072)
            for winerror, expected in ((32, 5), (33, 1), (5, 1), (112, 1)):
                error = PermissionError("disk error")
                error.winerror = winerror
                with patch("anima_policy_worker.worker.os.replace", side_effect=error) as publish, patch(
                    "anima_policy_worker.worker.time.sleep",
                ):
                    with self.assertRaises(PermissionError):
                        _atomic_write(root / "out.json", b"test")
                self.assertEqual(expected, publish.call_count)
                self.assertFalse(list(root.glob("*.tmp")))

    def test_policy_publish_owns_its_temporary_and_retries_a_sharing_conflict(self):
        import os
        from anima_policy_worker.worker import _atomic_write
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / "artifact.json"
            other = file.with_name(f".{file.name}.{os.getpid()}.tmp")
            other.write_bytes(b"unrelated")
            denied = PermissionError("temporarily locked")
            denied.winerror = 32
            publish = os.replace
            def once(source, target):
                if not getattr(once, "retried", False):
                    once.retried = True
                    raise denied
                publish(source, target)
            with patch("anima_policy_worker.worker.os.replace", once):
                _atomic_write(file, b"complete")
            self.assertEqual(b"complete", file.read_bytes())
            self.assertEqual(b"unrelated", other.read_bytes())

    def test_catalog_resource_returns_its_verified_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "dropout-models" / "test-model"
            entrypoints = {
                "clip": "clip/model.pt",
                "fusion": "fusion/model.safetensors",
                "jtp3": "jtp3/model.safetensors",
                "waifu": "waifu/model.safetensors",
            }
            files: dict[str, dict[str, object]] = {}
            for role, relative in entrypoints.items():
                target = package / Path(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                content = f"{role}-model".encode("ascii")
                target.write_bytes(content)
                normalized = relative.replace("/", "\\")
                files[normalized] = {
                    "sizeBytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            manifest = {
                "schemaVersion": 1,
                "kind": "dropout-model",
                "resourceId": "test-model",
                "resourceVersion": "test-v1",
                "profile": "e621",
                "displayName": {"zh-CN": "Test", "en": "Test"},
                "description": {"zh-CN": "Test", "en": "Test"},
                "runtimeFormat": "lse14-scorer-5k-v1",
                "entrypoints": {role: relative.replace("/", "\\") for role, relative in entrypoints.items()},
                "files": files,
                "metadata": {},
                "documentation": [],
            }
            unsigned = {
                key: manifest[key]
                for key in (
                    "schemaVersion", "kind", "resourceId", "resourceVersion", "profile",
                    "runtimeFormat", "entrypoints", "files", "metadata",
                )
            }
            fingerprint = hashlib.sha256(
                json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            (package / "resource.json").write_text(json.dumps(manifest), encoding="utf-8")

            loaded, paths = load_policy_resource(
                root, r"dropout-models\test-model\resource.json", fingerprint
            )
            self.assertEqual(fingerprint, loaded["fingerprint"])
            self.assertEqual(4, len(paths))

    def _run(self, payload: dict[str, object], *, drop_nl: float, drop_appearance: float) -> tuple[dict[str, object], dict[str, object]]:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            artist = dataset / "1_Crow (Siranui)"
            artist.mkdir()
            image = artist / "image.png"
            image.write_bytes(b"fingerprint-only")
            source_json = artist / "image.json"
            source_json.write_text(json.dumps(payload), encoding="utf-8")
            overlay = root / ".anima-job-policy"
            overlay.mkdir()
            (overlay / "overlay-manifest.json").write_text(
                json.dumps({"schemaVersion": 1, "jobId": "job-policy", "datasetRoot": str(dataset)}),
                encoding="utf-8",
            )
            worker = PolicyWorker()
            initialized = worker.initialize(
                _hello(dataset, overlay, drop_nl=drop_nl, drop_appearance=drop_appearance),
                install_root=root,
            )
            self.assertEqual(0, initialized["modelLoadCount"])
            info = image.stat()
            items = parse_process({
                "schemaVersion": 1,
                "payloadType": "policy_process_request",
                "items": [{
                    "schemaVersion": 1,
                    "sampleId": 1,
                    "leaseId": "lease-policy-1",
                    "relativeImagePath": r"1_Crow (Siranui)\image.png",
                    "annotationKey": r"1_Crow (Siranui)\image",
                    "imageSize": info.st_size,
                    "imageMtimeNs": info.st_mtime_ns,
                    "imageFileId": None,
                }],
            })
            outcome = worker.process(items)["outcomes"][0]
            self.assertEqual("prepared", outcome["status"])
            prepared = overlay / Path(str(outcome["preparedRelativePath"]).replace("\\", "/"))
            result = json.loads(prepared.read_text(encoding="utf-8"))
            self.assertEqual(payload, json.loads(source_json.read_text(encoding="utf-8")))
            return result, outcome

    def test_hundred_percent_nl_dropout_preserves_appearance(self) -> None:
        result, outcome = self._run(
            _business(appearance=["white hair"], nl="A person smiles."),
            drop_nl=1.0,
            drop_appearance=0.0,
        )
        self.assertEqual("drop_nl", outcome["decision"]["appearanceNlAction"])
        self.assertEqual(["white hair"], result["appearance"])
        self.assertEqual(["smile"], result["tags"])
        self.assertEqual("", result["nl"])

    def test_hundred_percent_appearance_dropout_preserves_nl(self) -> None:
        result, outcome = self._run(
            _business(appearance=["white hair"], nl="A person smiles."),
            drop_nl=0.0,
            drop_appearance=1.0,
        )
        self.assertEqual("drop_appearance", outcome["decision"]["appearanceNlAction"])
        self.assertEqual([], result["appearance"])
        self.assertEqual(["smile"], result["tags"])
        self.assertEqual("A person smiles.", result["nl"])

    def test_empty_appearance_protects_existing_nl(self) -> None:
        result, outcome = self._run(
            _business(appearance=[], nl="A person smiles."),
            drop_nl=1.0,
            drop_appearance=0.0,
        )
        self.assertEqual("unchanged", outcome["decision"]["appearanceNlAction"])
        self.assertEqual([], result["appearance"])
        self.assertEqual("A person smiles.", result["nl"])

    def test_disabled_quality_does_not_open_an_invalid_image(self) -> None:
        result, outcome = self._run(
            _business(appearance=["white hair"], nl="A person smiles."),
            drop_nl=0.0,
            drop_appearance=0.0,
        )
        self.assertEqual("prepared", outcome["status"])
        self.assertEqual([], result["quality"])

    def test_dropout_uses_preflight_validated_artist_path_without_revalidating(self) -> None:
        with patch(
            "anima_policy_worker.policy.artist_from_image_path",
            side_effect=AssertionError("artist folder must only be validated during import preflight"),
        ):
            result, outcome = self._run(
                _business(appearance=["white hair"], nl="A person smiles."),
                drop_nl=0.0,
                drop_appearance=0.0,
            )
        self.assertEqual("prepared", outcome["status"])
        self.assertEqual("@Crow (Siranui)", result["artist"])

    def test_disabled_artist_does_not_require_an_artist_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            image = dataset / "image.png"
            image.write_bytes(b"not-read-when-quality-is-disabled")
            source_json = dataset / "image.json"
            source_json.write_text(json.dumps(_business(appearance=["white hair"], nl="A person smiles.")), encoding="utf-8")
            overlay = root / ".anima-job-policy"
            overlay.mkdir()
            (overlay / "overlay-manifest.json").write_text(
                json.dumps({"schemaVersion": 1, "jobId": "job-policy", "datasetRoot": str(dataset)}),
                encoding="utf-8",
            )
            worker = PolicyWorker()
            worker.initialize(
                _hello(dataset, overlay, drop_nl=0.0, drop_appearance=0.0, artist_enabled=False),
                install_root=root,
            )
            info = image.stat()
            item = parse_process({
                "schemaVersion": 1,
                "payloadType": "policy_process_request",
                "items": [{
                    "schemaVersion": 1,
                    "sampleId": 1,
                    "leaseId": "lease-policy-1",
                    "relativeImagePath": "image.png",
                    "annotationKey": "image",
                    "imageSize": info.st_size,
                    "imageMtimeNs": info.st_mtime_ns,
                    "imageFileId": None,
                }],
            })
            outcome = worker.process(item)["outcomes"][0]
            self.assertEqual("prepared", outcome["status"])

    def test_flat_dataset_uses_validated_dataset_root_name_for_artist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "10_uiokv"
            dataset.mkdir()
            image = dataset / "image.png"
            image.write_bytes(b"fingerprint-only")
            (dataset / "image.json").write_text(
                json.dumps(_business(appearance=["white hair"], nl="A person smiles.")),
                encoding="utf-8",
            )
            overlay = root / ".anima-job-policy"
            overlay.mkdir()
            (overlay / "overlay-manifest.json").write_text(
                json.dumps({"schemaVersion": 1, "jobId": "job-policy", "datasetRoot": str(dataset)}),
                encoding="utf-8",
            )
            try:
                worker = PolicyWorker()
                worker.initialize(
                    _hello(
                        dataset,
                        overlay,
                        drop_nl=0.0,
                        drop_appearance=0.0,
                        artist_root_name="10_uiokv",
                    ),
                    install_root=root,
                )
                info = image.stat()
                items = parse_process({
                    "schemaVersion": 1,
                    "payloadType": "policy_process_request",
                    "items": [{
                        "schemaVersion": 1,
                        "sampleId": 1,
                        "leaseId": "lease-policy-flat",
                        "relativeImagePath": "image.png",
                        "annotationKey": "image",
                        "imageSize": info.st_size,
                        "imageMtimeNs": info.st_mtime_ns,
                        "imageFileId": None,
                    }],
                })
                outcome = worker.process(items)["outcomes"][0]
            except Exception as exc:
                self.fail(f"flat named datasets must be accepted: {exc}")
            self.assertEqual("prepared", outcome["status"])
            prepared = overlay / Path(str(outcome["preparedRelativePath"]).replace("\\", "/"))
            self.assertEqual("@uiokv", json.loads(prepared.read_text(encoding="utf-8"))["artist"])


if __name__ == "__main__":
    unittest.main()
