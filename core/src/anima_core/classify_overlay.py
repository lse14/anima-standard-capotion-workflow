from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .annotation_json import (
    JSON_FIELDS,
    MAX_JSON_BYTES,
    ClassifyJsonError,
    parse_annotation_json,
    serialize_annotation_json,
)
from .annotation_publication import Artifact, JsonWrite, recover_annotation
from .contracts import WorkLease
from .classify_protocol import ClassifyResultV1, ClassifyWorkItemV1
from .db import StateDatabase
from .overlay import OverlayError, OverlayLayout
from .path_safety import windows_paths_equal
from .raw_e621 import RawE621Annotation


def original_count(value: Mapping[str, object] | None) -> str | int | None:
    if value is None:
        return None
    direct = value.get("count")
    if direct is not None:
        if type(direct) is int or isinstance(direct, str):
            return direct
        raise ClassifyJsonError("annotation JSON count must be a string or integer")
    nested = value.get("tags")
    if isinstance(nested, Mapping) and "count" in nested:
        candidate = nested["count"]
        if type(candidate) is int or isinstance(candidate, str):
            return candidate
        raise ClassifyJsonError("legacy tags.count must be a string or integer")
    return None


def compose_classify_json(
    existing: Mapping[str, object] | None,
    result: ClassifyResultV1,
    *,
    overwrite_mode: str,
    overwrite_json: bool,
    raw_e621: RawE621Annotation | None = None,
    nl_override: str | None = None,
) -> dict[str, object]:
    if overwrite_mode not in {"incremental", "rebuild"} or type(overwrite_json) is not bool:
        raise ClassifyJsonError("classify JSON write policy is invalid")
    projection = result.projection.to_dict()
    if raw_e621 is not None:
        projection["artist"] = raw_e621.artist
        projection["character"] = raw_e621.character
        data = projection
    else:
        if existing is not None and "character" in existing:
            projection["character"] = existing["character"]
        if existing is None or overwrite_mode == "rebuild" or overwrite_json:
            data = projection
        else:
            # Fixed nine-field order first, extra fields appended in their original insertion
            # order, so the same payload always serializes to the same bytes.
            values = {**existing, "count": result.countDecision.value}
            data = {field: values[field] for field in JSON_FIELDS if field in values}
            data.update({key: value for key, value in values.items() if key not in JSON_FIELDS})
    return {**data, "nl": nl_override} if nl_override is not None else data


@dataclass(frozen=True)
class ClassifyOverlayWriter:
    """Durably stage and commit a core-composed classify JSON overlay artifact."""

    database: StateDatabase
    layout: OverlayLayout
    job_id: str

    def __post_init__(self) -> None:
        job = self.database.get_job(self.job_id)
        if self.layout.job_id != self.job_id:
            raise OverlayError("classify overlay does not match the job")
        if not windows_paths_equal(self.layout.dataset_root, str(job["dataset_root"])):
            raise OverlayError("classify overlay does not match the immutable dataset root")
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root or not windows_paths_equal(self.layout.root, overlay_root):
            raise OverlayError("classify overlay root does not match the persisted job")

    @classmethod
    def open_for_job(cls, database: StateDatabase, job_id: str) -> "ClassifyOverlayWriter":
        job = database.get_job(job_id)
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root:
            raise OverlayError("classify job has no prepared annotation overlay")
        return cls(database, OverlayLayout.open_existing(overlay_root, job_id), job_id)

    def _prepare(self, item: ClassifyWorkItemV1, data: bytes) -> Artifact:
        if not data or data.startswith(b"\xef\xbb\xbf"):
            raise OverlayError("classify JSON must be non-empty UTF-8 without BOM")
        parse_annotation_json(data)
        prepared, digest = self.layout.write_prepared("classify", item.leaseId, ".json", data)
        relative = os.path.relpath(prepared, self.layout.root).replace("/", "\\")
        return relative, digest

    def _register(
        self, item: ClassifyWorkItemV1, count_decision: Mapping[str, object], relative: str, digest: str,
    ) -> None:
        self.database.stage_classify_prepared_artifact(
            self.job_id,
            item.sampleId,
            lease_id=item.leaseId,
            relative_path=relative,
            sha256=digest,
            count_decision=count_decision,
        )

    def plan_write(
        self, lease: WorkLease, item: ClassifyWorkItemV1, data: bytes, count_decision: Mapping[str, object],
    ) -> JsonWrite:
        if lease.sampleId != item.sampleId or lease.leaseId != item.leaseId:
            raise OverlayError("classification item does not match lease")
        return JsonWrite(
            lease, item.annotationKey, lambda: self._prepare(item, data),
            register=lambda path, digest: self._register(item, count_decision, path, digest),
        )

    def write(
        self,
        item: ClassifyWorkItemV1,
        data: bytes,
        *,
        count_decision: Mapping[str, object],
    ) -> None:
        relative, digest = self._prepare(item, data)
        self._register(item, count_decision, relative, digest)
        self.layout.commit_prepared(relative, digest, item.annotationKey, ".json")

    def recover_prepared(self, job_id: str, sample_id: int, prepared_relative_path: str, expected_sha256: str) -> bool:
        if job_id != self.job_id:
            raise OverlayError("classify recovery identity is invalid")
        row = self.database.get_sample_with_state(job_id, sample_id)
        return recover_annotation(self.layout, row, "classify", prepared_relative_path, expected_sha256)
