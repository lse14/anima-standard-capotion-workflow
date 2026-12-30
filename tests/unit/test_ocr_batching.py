from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers" / "ocr" / "src"))

from anima_ocr_worker.protocol import parse_process
from anima_ocr_worker.worker import OcrWorker
import anima_ocr_worker.worker as worker_module


def _raw_empty() -> dict[str, object]:
    return {"rec_texts": [], "rec_scores": [], "rec_polys": [], "rec_boxes": []}


class _BatchModel:
    def __init__(self) -> None:
        self.batch_calls: list[int] = []
        self.single_calls = 0

    def predict(self, _image: object) -> list[object]:
        self.single_calls += 1
        return [_raw_empty()]

    def predict_batch(self, images: list[object]) -> list[object]:
        self.batch_calls.append(len(images))
        return [_raw_empty() for _ in images]


class OcrBatchingTests(unittest.TestCase):
    @staticmethod
    def _request(count):
        return {"schemaVersion": 1, "payloadType": "ocr_process_request", "items": [
            {"schemaVersion": 1, "sampleId": i, "leaseId": f"lease-{i}", "relativeImagePath": f"{i}.png",
             "imagePath": f"C:\\dataset\\{i}.png", "imageSize": 1, "imageSha256": hashlib.sha256(b"x").hexdigest()}
            for i in range(1, count + 1)
        ]}

    def test_two_small_decodes_overlap_but_only_main_thread_calls_the_model(self):
        worker = OcrWorker()
        worker.hello = object()
        worker.model = _BatchModel()
        barrier = threading.Barrier(2, timeout=2)
        caller = threading.get_ident()
        model_calls = []
        def decode(item):
            barrier.wait()
            return worker_module.DecodedImage(Image.new("RGB", (2, 2)), 2, 2, 1, item.image_sha256)
        def predict(images):
            model_calls.append((threading.get_ident(), len(images)))
            return [_raw_empty() for _ in images]
        worker.model.predict_batch = predict
        with mock.patch.object(worker_module, "decode_and_verify", decode), \
             mock.patch.object(worker_module, "verify_source_fingerprint", return_value=None):
            results = worker.process(self._request(2))
        self.assertEqual([1, 2], [v["sampleId"] for v in results["items"]])
        self.assertEqual([(caller, 2)], model_calls)

    def test_prefetches_only_one_image_during_prediction_and_releases_it_on_error(self):
        worker = OcrWorker()
        worker.hello = object()
        worker.model = _BatchModel()
        started = threading.Event()
        preparing = threading.Event()
        images = {}
        def decode(item):
            if item.sample_id == 3:
                started.wait(timeout=2)
            image = Image.new("RGB", (2, 2))
            images[item.sample_id] = image
            if item.sample_id == 3:
                preparing.set()
            return worker_module.DecodedImage(image, 2, 2, 1, item.image_sha256)
        def fail(group, results):
            started.set()
            self.assertTrue(preparing.wait(timeout=2))
            self.assertEqual({1, 2, 3}, set(images))
            raise worker_module.OcrSourceFingerprintError("changed during prediction")
        with mock.patch.object(worker_module, "decode_and_verify", decode), \
             mock.patch.object(worker_module, "MAX_PIXELS", 8), mock.patch.object(worker, "_predict_group", fail):
            with self.assertRaisesRegex(worker_module.OcrSourceFingerprintError, "during prediction"):
                worker.process(self._request(4))
        for image in images.values():
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_uneven_group_boundary_prefetches_only_if_the_carry_is_small(self):
        worker = OcrWorker()
        worker.hello = object()
        worker.model = _BatchModel()
        third = threading.Event()
        observations = []
        def decode(item):
            if item.sample_id == 3:
                third.set()
            width = 3999 if item.sample_id == 1 else 201
            return worker_module.DecodedImage(Image.new("RGB", (2, 2)), width, 10000, 1, item.image_sha256)
        def predict(images):
            observations.append((len(images), third.wait(2)))
            return [_raw_empty()] * len(images)
        worker.model.predict_batch = predict
        with mock.patch.object(worker_module, "decode_and_verify", decode), \
             mock.patch.object(worker_module, "verify_source_fingerprint", return_value=None):
            worker.process(self._request(3))
        self.assertEqual([(1, True), (2, True)], observations)

    def test_opaque_rgb_never_composites_and_transparency_and_orientation_match(self):
        from PIL import ImageOps
        with tempfile.TemporaryDirectory() as folder:
            for mode, transparency in (("RGB", False), ("RGBA", False), ("RGB", True), ("P", True), ("L", False)):
                path = Path(folder) / "input.png"
                source = Image.new(mode, (24, 13))
                if mode == "RGBA":
                    source.putpixel((0, 1), (13, 27, 31, 143))
                exif = Image.Exif()
                exif[274] = 6
                source.save(path, exif=exif, **({"transparency": (0, 0, 0) if mode == "RGB" else 0} if transparency else {}))
                data = path.read_bytes()
                item = worker_module.OcrWorkItem(1, "lease", "input.png", str(path), len(data), hashlib.sha256(data).hexdigest())
                with Image.open(path) as opened:
                    rgba = ImageOps.exif_transpose(opened).convert("RGBA")
                    expected = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
                with mock.patch.object(Image, "alpha_composite", wraps=Image.alpha_composite) as composite:
                    actual = worker_module.decode_and_verify(item)
                with actual.image:
                    self.assertEqual(expected.size, actual.image.size)
                    self.assertEqual(expected.tobytes(), actual.image.tobytes())
                if mode == "RGB" and not transparency:
                    self.assertFalse(composite.called)

    def test_worker_limits_decoded_pixels_closes_every_image_and_keeps_input_order(self):
        model = _BatchModel()
        worker = OcrWorker()
        worker.hello = object()
        worker.model = model
        images = []

        def decode(item):
            if item.sample_id == 3:
                raise worker_module.OcrImageDecodeError("broken")
            image = Image.new("RGB", (2, 2))
            images.append(image)
            # Report large dimensions without allocating real 20 MP buffers.
            return worker_module.DecodedImage(image, 4000, 5000, 1, item.image_sha256)

        with mock.patch.object(worker_module, "decode_and_verify", decode), \
                mock.patch.object(worker_module, "verify_source_fingerprint", return_value=None):
            result = worker.process(self._request(6))
        self.assertEqual([2, 2, 1], model.batch_calls)
        self.assertEqual([1, 2, 3, 4, 5, 6], [item["sampleId"] for item in result["items"]])
        self.assertEqual(["no_text", "no_text", "failed", "no_text", "no_text", "no_text"],
                         [item["status"] for item in result["items"]])
        for image in images:
            with self.assertRaises(ValueError):
                image.getpixel((0, 0))

    def test_ocr_encoding_work_does_not_grow_quadratically_with_the_batch(self):
        worker = OcrWorker()
        worker.model = _BatchModel()
        worker.hello = object()
        sizes = []
        encode = json.dumps

        def observe(value, **kwargs):
            if isinstance(value, dict) and value.get("payloadType") == "ocr_process_result":
                sizes.append(len(value["items"]))
            return encode(value, **kwargs)

        def decode(item):
            return worker_module.DecodedImage(Image.new("RGB", (2, 2)), 2, 2, 1, item.image_sha256)

        with mock.patch.object(worker_module, "decode_and_verify", decode), \
                mock.patch.object(worker_module, "verify_source_fingerprint", return_value=None), \
                mock.patch.object(json, "dumps", observe):
            result = worker.process(self._request(128))
        self.assertEqual(128, len(result["items"]))
        self.assertLessEqual(sum(sizes), 3 * 128)

    def test_ocr_closes_images_even_when_a_fingerprint_changes_during_decoding(self):
        worker = OcrWorker()
        worker.model = _BatchModel()
        worker.hello = object()
        image = Image.new("RGB", (2, 2))
        with mock.patch.object(worker_module, "decode_and_verify", side_effect=[
            worker_module.DecodedImage(image, 2, 2, 1, "a" * 64),
            worker_module.OcrSourceFingerprintError("changed"),
        ]):
            with self.assertRaises(worker_module.OcrSourceFingerprintError):
                worker.process(self._request(2))
        with self.assertRaises(ValueError):
            image.getpixel((0, 0))

    def test_ocr_output_keeps_space_for_later_images_even_after_one_large_result(self):
        worker = OcrWorker()
        worker.model = _BatchModel()
        worker.hello = object()

        def decode(item):
            return worker_module.DecodedImage(Image.new("RGB", (2, 2)), 2, 2, 1, item.image_sha256)

        def prediction(item, decoded, raw):
            result = worker_module._identity(item, decoded.width, decoded.height)
            if item.sample_id == 1:
                return dict(result, status="success", items=[{"text": "x" * 1350}])
            return dict(result, status="no_text", items=[])

        with mock.patch.object(worker_module, "decode_and_verify", decode), \
                mock.patch.object(worker, "_process_prediction", prediction), \
                mock.patch.object(worker_module, "MAX_OUTPUT_PAYLOAD_BYTES", 1800):
            result = worker.process(self._request(4))
        self.assertLessEqual(len(json.dumps(result, separators=(",", ":")).encode("utf-8")), 1800)
        self.assertEqual(["failed", "no_text", "no_text", "no_text"], [item["status"] for item in result["items"]])
        self.assertEqual(worker_module.OUTPUT_SIZE_FAILURE_MESSAGE, result["items"][0]["error"]["message"])

    def test_worker_uses_native_multi_image_model_entrypoint_for_a_request_batch(self) -> None:
        model = _BatchModel()
        worker = OcrWorker()
        worker.hello = type("Hello", (), {"expected_runtime_id": None})()
        worker.model = model  # type: ignore[assignment]
        with mock.patch.object(worker_module, "verify_source_fingerprint", side_effect=lambda item: Path(item.image_path)):
            with mock.patch.object(worker_module, "decode_and_verify", side_effect=lambda item: worker_module.DecodedImage(Image.new("RGB", (2, 2)), 2, 2, item.image_size, item.image_sha256)):
                items_payload = []
                for sample_id in range(1, 4):
                    items_payload.append({
                        "schemaVersion": 1,
                        "sampleId": sample_id,
                        "leaseId": f"lease-{sample_id}",
                        "relativeImagePath": f"{sample_id}.png",
                        "imagePath": f"C:\\dataset\\{sample_id}.png",
                        "imageSize": 1,
                        "imageSha256": hashlib.sha256(b"x").hexdigest(),
                    })
                request = {"schemaVersion": 1, "payloadType": "ocr_process_request", "items": items_payload}
                parsed = parse_process(request)
                result = worker.process(request)
        self.assertEqual([3], model.batch_calls)
        self.assertEqual(0, model.single_calls)
        self.assertEqual(["no_text"] * 3, [item.get("status") for item in result["items"]])


if __name__ == "__main__":
    unittest.main()
