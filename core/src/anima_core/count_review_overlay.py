from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial

from .annotation_json import ClassifyJsonError, parse_annotation_json, serialize_annotation_json
from .annotation_publication import Artifact, JsonWrite, recover_annotation, publish_annotations
from .scheduler import BoundedScheduler
from .count_review_protocol import FINAL_COUNT_VALUES
from .contracts import WorkLease
from .db import StateDatabase
from .overlay import BaselineView, OverlayError, OverlayLayout, WorkingAnnotationView
from .path_safety import windows_paths_equal


@dataclass(frozen=True)
class CountReviewOverlayWriter:
    database: StateDatabase
    layout: OverlayLayout
    view: WorkingAnnotationView
    job_id: str

    def __post_init__(self) -> None:
        job = self.database.get_job(self.job_id)
        if self.layout.job_id != self.job_id or not windows_paths_equal(
            self.layout.dataset_root, str(job["dataset_root"])
        ):
            raise OverlayError("count review overlay does not match the immutable job")
        if not isinstance(job["overlay_root"], str) or not windows_paths_equal(
            self.layout.root, str(job["overlay_root"])
        ):
            raise OverlayError("count review overlay root does not match the persisted job")

    @classmethod
    def open_for_job(
        cls,
        database: StateDatabase,
        job_id: str,
    ) -> "CountReviewOverlayWriter":
        job = database.get_job(job_id)
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root:
            raise OverlayError("count review job has no annotation overlay")
        layout = OverlayLayout.open_existing(overlay_root, job_id)
        view = WorkingAnnotationView(
            baseline=BaselineView(layout.dataset_root),
            overlay=layout,
        )
        return cls(database, layout, view, job_id)

    def _prepare(
        self,
        lease: WorkLease,
        *,
        annotation_key: str,
        final_count: str,
    ) -> Artifact:
        if lease.jobId != self.job_id or lease.moduleId != "count_review" or not lease.leaseId:
            raise OverlayError("count review artifact does not belong to an active lease")
        if final_count not in FINAL_COUNT_VALUES:
            raise OverlayError("count review final count is invalid")
        try:
            projection = parse_annotation_json(self.view.read(annotation_key, ".json"))
        except ClassifyJsonError as exc:
            raise OverlayError("working JSON is invalid during count review") from exc
        if projection is None:
            raise OverlayError("working JSON is missing during count review")
        result = dict(projection)
        result["count"] = final_count
        data = serialize_annotation_json(result)
        prepared, digest = self.layout.write_prepared(
            "count_review", lease.leaseId, ".json", data
        )
        relative = os.path.relpath(prepared, self.layout.root).replace("/", "\\")
        return relative, digest

    def write_batch(
        self, scheduler: BoundedScheduler, updates: list[tuple[WorkLease, str, str]],
    ) -> None:
        writes = [
            JsonWrite(lease, key, partial(self._prepare, lease, annotation_key=key, final_count=count))
            for lease, key, count in updates
        ]
        publish_annotations(scheduler, self.layout, writes)

    def write(self, lease: WorkLease, *, annotation_key: str, final_count: str) -> None:
        relative, digest = self._prepare(lease, annotation_key=annotation_key, final_count=final_count)
        self.database.stage_prepared_artifact(
            self.job_id,
            lease.sampleId,
            lease_id=lease.leaseId,
            relative_path=relative,
            sha256=digest,
        )
        self.layout.commit_prepared(relative, digest, annotation_key, ".json")

    def recover_prepared(
        self,
        job_id: str,
        sample_id: int,
        prepared_relative_path: str,
        expected_sha256: str,
    ) -> bool:
        if job_id != self.job_id:
            raise OverlayError("count_review recovery identity is invalid")
        row = self.database.get_sample_with_state(job_id, sample_id)
        return recover_annotation(self.layout, row, "count_review", prepared_relative_path, expected_sha256)
