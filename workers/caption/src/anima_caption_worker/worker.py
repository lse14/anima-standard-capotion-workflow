from __future__ import annotations

import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .formatting import CaptionFormattingError, format_caption
from .image import (
    CaptionImageDecodeError,
    CaptionSourceFingerprintError,
    load_image_rgb,
    validate_dataset_root,
    verify_current_source,
)
from .model import (
    CaptionInferenceError,
    CaptionMetadataError,
    CaptionModelError,
    SessionFactory,
    TaggerAdapter,
    create_tagger_adapter,
    resolve_thresholds,
)
from .protocol import CaptionPayloadError, validate_hello_payload, validate_work_item
from .resource import CaptionResourceError, WorkerCaptionResource, load_caption_resource


def bounded_message(message: str, limit: int = 1_024) -> str:
    """Truncate an error message to the parent's UTF-8 byte limit.

    The core validates `message` by encoded byte length, while slicing a Python
    string counts characters. Text with three-byte characters would therefore
    pass the slice and still be rejected, which fails a whole worker batch.
    """
    raw = message.encode("utf-8")
    if len(raw) <= limit:
        return message
    return raw[:limit].decode("utf-8", errors="ignore")


class CaptionWorkerInitializationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class CaptionWorker:
    def __init__(self) -> None:
        self.hello: dict[str, object] | None = None
        self.resource: WorkerCaptionResource | None = None
        self.model: TaggerAdapter | None = None
        self.dataset_root: Path | None = None
        self.thresholds: dict[str, float] | None = None

    def initialize(
        self,
        payload: object,
        *,
        install_root: Path,
        session_factory: SessionFactory | None = None,
    ) -> dict[str, object]:
        if self.model is not None or self.hello is not None:
            raise CaptionWorkerInitializationError("caption_protocol_violation", "caption worker is already initialized")
        try:
            hello = validate_hello_payload(payload)
        except CaptionPayloadError as exc:
            raise CaptionWorkerInitializationError("caption_protocol_violation", str(exc)) from exc
        try:
            dataset_root = validate_dataset_root(str(hello["datasetRoot"]))
        except CaptionSourceFingerprintError as exc:
            raise CaptionWorkerInitializationError("caption_source_fingerprint_mismatch", str(exc)) from exc
        try:
            resource = load_caption_resource(
                install_root,
                str(hello["resourceManifestRelativePath"]),
                str(hello["resourceFingerprint"]),
            )
        except (CaptionResourceError, OSError, ValueError) as exc:
            raise CaptionWorkerInitializationError("caption_resource_invalid", str(exc)) from exc
        if resource.profile != hello["profile"]:
            raise CaptionWorkerInitializationError(
                "caption_profile_mismatch",
                "caption resource profile does not match hello",
            )
        try:
            model = create_tagger_adapter(resource, session_factory=session_factory)
            thresholds = resolve_thresholds(hello["thresholdPolicy"], model.metadata.default_thresholds)
        except CaptionMetadataError as exc:
            raise CaptionWorkerInitializationError("caption_metadata_mismatch", str(exc)) from exc
        except CaptionModelError as exc:
            raise CaptionWorkerInitializationError("caption_model_load_failed", str(exc)) from exc
        self.hello = hello
        self.resource = resource
        self.model = model
        self.dataset_root = dataset_root
        self.thresholds = thresholds
        return {
            "schemaVersion": 1,
            "payloadType": "caption_hello_result",
            "executable": sys.executable,
            "pythonVersion": ".".join(map(str, sys.version_info[:3])),
            "ready": True,
            "provider": model.provider,
            "gpuFallback": model.gpu_fallback,
            "modelSessionLoads": model.session_loads,
            "tagCount": len(model.metadata.tag_names),
            "resourceFingerprint": resource.fingerprint,
        }

    @staticmethod
    def _issue(item: dict[str, object], code: str, message: str, *, retriable: bool) -> dict[str, object]:
        result: dict[str, object] = {
            "schemaVersion": 1,
            "payloadType": "caption_issue",
            "sampleId": item["sampleId"],
            "leaseId": item["leaseId"],
            "source": item["source"],
            "relativeImagePath": item["relativeImagePath"],
            "code": code,
            "severity": "error",
            "blocking": True,
            "retriable": retriable,
            "message": bounded_message(message),
        }
        if retriable:
            result["repairStartModule"] = "caption"
        return result

    def _prepare(self, value: object) -> tuple[dict[str, object], object | None]:
        if self.hello is None or self.model is None or self.dataset_root is None or self.thresholds is None:
            raise CaptionWorkerInitializationError("caption_protocol_violation", "caption worker is not initialized")
        item = validate_work_item(value)
        try:
            image = load_image_rgb(self.dataset_root, item)
            try:
                tensor = self.model.preprocess(image)
            finally:
                image.close()
        except CaptionSourceFingerprintError:
            raise
        except CaptionImageDecodeError as exc:
            return self._issue(
                item,
                "caption_image_decode_failed",
                f"Image decode failed: {exc}",
                retriable=True,
            ), None
        return item, tensor

    def _predict(self, item: dict[str, object], tensor: object | None) -> dict[str, object]:
        if tensor is None:
            return item  # Item-local decode issue, already formatted.
        assert self.hello is not None and self.model is not None and self.thresholds is not None
        assert self.dataset_root is not None
        try:
            predictions = self.model.predict(tensor, self.thresholds)
            verify_current_source(self.dataset_root, item)
        except CaptionInferenceError as exc:
            return self._issue(
                item,
                "caption_inference_failed",
                f"Caption inference failed: {exc}",
                retriable=True,
            )
        if not predictions:
            return self._issue(
                item,
                "caption_no_tags",
                "No model tags matched the frozen thresholds.",
                retriable=False,
            )
        try:
            formatted = format_caption(predictions, self.hello["captionFormat"])
        except CaptionFormattingError as exc:
            return self._issue(
                item,
                "caption_inference_failed",
                f"Caption formatting failed: {exc}",
                retriable=True,
            )
        return {
            "schemaVersion": 1,
            "payloadType": "caption_result",
            "sampleId": item["sampleId"],
            "leaseId": item["leaseId"],
            "source": item["source"],
            "relativeImagePath": item["relativeImagePath"],
            "tags": [
                {"rawTag": prediction.raw_tag, "score": prediction.score, "category": prediction.category}
                for prediction in predictions
            ],
            "formattedTxt": formatted,
            "provider": self.model.provider,
            "modelSessionLoads": self.model.session_loads,
        }

    def process(self, value: object) -> dict[str, object]:
        return self._predict(*self._prepare(value))

    def iter_batch(self, items: list[dict[str, object]]) -> Iterator[dict[str, object]]:
        """One CPU tensor ahead. The model session and the bounded reply stay on the caller."""
        if len(items) < 2:
            yield from map(self.process, items)
            return
        current = self._prepare(items[0])
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="caption-read") as reader:
            for item in items[1:]:
                ahead = reader.submit(self._prepare, item)
                yield self._predict(*current)
                current = ahead.result()
        yield self._predict(*current)

    def process_batch(self, items: list[dict[str, object]]) -> list[dict[str, object]]:
        return list(self.iter_batch(items))
