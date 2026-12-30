"""Shared OCR sidecar checks and settlement for worker and application restarts."""
from __future__ import annotations

import hashlib
import re
from typing import Iterator

from .contracts import SampleIssue
from .db import StateDatabase
from .db_scheduler import _complete_leased_sample_with_issue
from .ocr_runtime_binding import verified_runtime_binding
from .ocr_sidecar import OcrSidecar, parse_ocr_sidecar, read_ocr_sidecar_bytes
from .overlay import OverlayError, OverlayLayout
from .path_safety import checked_manifest_image, manifest_image_matches, safe_relative_path, sha256_file


class OcrResultError(ValueError):
    pass


def stable_ocr_issue_id(job_id: str, sample_id: int, code: str) -> str:
    return hashlib.sha256(f"{job_id}\0{sample_id}\0ocr\0{code}".encode("utf-8")).hexdigest()


def complete_ocr_warning(
    database: StateDatabase, job_id: str, sample_id: int, lease_id: str,
    attempt: int, sidecar: OcrSidecar,
) -> None:
    error = sidecar.error
    if not lease_id or sidecar.status != "failed" or error is None:
        raise OcrResultError("OCR failed sidecar requires an active lease and an error")
    issue = SampleIssue(
        issueId=stable_ocr_issue_id(job_id, sample_id, error.code),
        jobId=job_id,
        sampleId=sample_id,
        relativeImagePath=sidecar.relativeImagePath,
        moduleId="ocr",
        code=error.code,
        severity="warning",
        blocking=False,
        retriable=error.retriable,
        repairStartModule="ocr",
        message=error.message[:1024],
        attempt=attempt,
    )
    _complete_leased_sample_with_issue(
        database, job_id, "ocr", sample_id, lease_id=lease_id,
        issue=issue, allowed_statuses=("prepared",),
    )


def prepared_ocr_results(database: StateDatabase, job_id: str) -> Iterator[tuple[int, str, str, str]]:
    # A worker can leave only its active page prepared. Avoid scanning all
    # completed/pending images on every launch, including a brand new job.
    cursor = None
    while True:
        rows = database.connection.execute(
            """SELECT sample_id,lease_id,prepared_artifact_relative_path,prepared_artifact_sha256
               FROM sample_state INDEXED BY idx_state_lease
               WHERE job_id=? AND current_module_id='ocr' AND status='prepared'
                 AND (? IS NULL OR sample_id>?)
               ORDER BY sample_id LIMIT 500""", (job_id, cursor, cursor),
        ).fetchall()
        if not rows:
            return
        for sample_id, lease_id, relative, digest in rows:
            if not all(isinstance(field, str) for field in (lease_id, relative, digest)):
                raise OcrResultError("OCR prepared state is incomplete")
            yield sample_id, lease_id, relative, digest
        cursor = rows[-1][0]


def recover_ocr_prepared(
    database: StateDatabase, layout: OverlayLayout, job_id: str, sample_id: int,
    relative: str, digest: str, ocr: dict[str, object],
) -> bool | str:
    """Validate before publishing. Return False only for a missing or damaged unpublished file."""
    row = database.get_sample_with_state(job_id, sample_id)
    lease_id = row["lease_id"]
    if (
        layout.job_id != job_id or row["current_module_id"] != "ocr" or row["status"] != "prepared"
        or not isinstance(lease_id, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        or safe_relative_path(relative) != f"prepared\\ocr\\{lease_id}.json"
        or row["prepared_artifact_relative_path"] != relative or row["prepared_artifact_sha256"] != digest
    ):
        raise OcrResultError("OCR recovery metadata is invalid")
    image_relative = str(row["relative_image_path"])
    target = layout.ocr_sidecar_path(image_relative)
    prepared = layout.resolve_prepared(relative)
    published = target.is_file()
    if not published and not prepared.is_file():
        return False
    raw = read_ocr_sidecar_bytes(target if published else prepared)
    if hashlib.sha256(raw).hexdigest() != digest:
        if published:
            raise OcrResultError("OCR committed sidecar digest does not match prepared state")
        return False
    sidecar = parse_ocr_sidecar(raw, expected_relative_image_path=image_relative)
    if (
        ocr.get("enabled") is not True
        or sidecar.engine.resourceId != ocr.get("resourceId")
        or sidecar.engine.resourceFingerprint != ocr.get("resourceFingerprint")
        or sidecar.settings.llmMinConfidence != ocr.get("llmMinConfidence")
    ):
        raise OcrResultError("OCR prepared sidecar does not match the frozen configuration")
    binding_path = layout.resource_path("ocr-runtime-binding-v1.json")
    evidence = database.get_runtime_evidence(job_id).get("ocr")
    if evidence is not None or binding_path.exists():
        binding = verified_runtime_binding(binding_path, ocr, evidence)
        if sidecar.settings.inference["textDetLimitSideLen"] != binding.effectiveTextDetLimitSideLen:
            raise OcrResultError("OCR prepared sidecar does not match the detection limit")
    image = checked_manifest_image(layout.dataset_root, row)
    if (
        sidecar.image.sizeBytes != row["image_size"]
        or sidecar.image.sha256 != sha256_file(image)
        or not manifest_image_matches(layout.dataset_root, row)
    ):
        raise OcrResultError("OCR prepared sidecar image identity is invalid")
    if published:
        if prepared.is_file() and sha256_file(prepared) == digest:
            prepared.unlink()
    else:
        committed = layout.commit_ocr_prepared(relative, digest, image_relative)
        if sha256_file(committed) != digest:
            raise OverlayError("OCR prepared sidecar commit digest is invalid")
    if sidecar.status != "failed":
        return True
    complete_ocr_warning(database, job_id, sample_id, lease_id, int(row["attempt"]), sidecar)
    return "settled"
