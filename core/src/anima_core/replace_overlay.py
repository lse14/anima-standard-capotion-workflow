from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from .annotation_json import parse_annotation_json, serialize_annotation_json
from .annotation_publication import Artifact, JsonWrite, recover_annotation
from .contracts import WorkLease, sha256_json
from .db import StateDatabase
from .overlay import OverlayError, OverlayLayout
from .path_safety import safe_relative_path, windows_paths_equal


SHA256 = re.compile(r"^[0-9a-f]{64}$")
PROVENANCE_PREFIX = "replace\\provenance\\"


def _provenance_relative(annotation_key: str) -> str:
    return PROVENANCE_PREFIX + safe_relative_path(annotation_key) + ".txt"


@dataclass(frozen=True)
class ReplaceOverlayWriter:
    """Persist one validated Replace JSON projection through the annotation overlay."""

    database: StateDatabase
    layout: OverlayLayout
    job_id: str

    def __post_init__(self) -> None:
        job = self.database.get_job(self.job_id)
        if self.layout.job_id != self.job_id or not windows_paths_equal(self.layout.dataset_root, str(job["dataset_root"])):
            raise OverlayError("replace overlay does not match the immutable job")
        if not isinstance(job["overlay_root"], str) or not windows_paths_equal(self.layout.root, str(job["overlay_root"])):
            raise OverlayError("replace overlay root does not match the persisted job")

    def provenance(self, annotation_key: str) -> str | None:
        """Replacement is a single non-recursive round, so a re-run must not replace twice."""
        path = self.layout.resource_path(_provenance_relative(annotation_key))
        try:
            with path.open("rb") as handle:
                value = handle.read(65).decode("ascii")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as exc:
            raise OverlayError("replace provenance cannot be read") from exc
        if SHA256.fullmatch(value) is None:
            raise OverlayError("invalid replace provenance")
        return value

    def mark_provenance(self, annotation_key: str, fingerprint: str) -> None:
        self.layout.write_resource(_provenance_relative(annotation_key), fingerprint.encode("utf-8"))

    def _prepare(self, lease_id: str, projection: dict[str, object]) -> Artifact:
        data = serialize_annotation_json(projection)
        if parse_annotation_json(data) != projection:
            raise OverlayError("replace projection does not round-trip as strict JSON")
        prepared, digest = self.layout.write_prepared("replace", lease_id, ".json", data)
        relative = os.path.relpath(prepared, self.layout.root).replace("/", "\\")
        return relative, digest

    def plan_write(self, lease: WorkLease, key: str, projection: dict[str, object], fingerprint: str) -> JsonWrite:
        return JsonWrite(
            lease, key, lambda: self._prepare(str(lease.leaseId), projection),
            after_publish=lambda: self.mark_provenance(key, fingerprint),
        )

    def write(self, *, sample_id: int, lease_id: str, annotation_key: str, projection: dict[str, object], provenance: str | None = None) -> None:
        relative, digest = self._prepare(lease_id, projection)
        self.database.stage_prepared_artifact(
            self.job_id, sample_id, lease_id=lease_id, relative_path=relative, sha256=digest,
        )
        self.layout.commit_prepared(relative, digest, annotation_key, ".json")
        if provenance is not None:
            self.mark_provenance(annotation_key, provenance)

    def recover_prepared(self, job_id: str, sample_id: int, prepared_relative_path: str, expected_sha256: str) -> bool:
        if job_id != self.job_id:
            raise OverlayError("replace recovery identity is invalid")
        row = self.database.get_sample_with_state(job_id, sample_id)
        # Check the frozen index before the first possible annotation rename.
        job = self.database.get_job(job_id)
        config = json.loads(job["config_json"])
        if not isinstance(config, dict) or sha256_json(config) != job["config_hash"]:
            raise OverlayError("replace recovery configuration changed")
        replace = config.get("replace")
        if not isinstance(replace, dict):
            raise OverlayError("invalid frozen replacement configuration")
        field = "customIndexSha256" if replace.get("indexMode") == "custom" else "resourceFingerprint"
        fingerprint = replace.get(field)
        if fingerprint is not None and (not isinstance(fingerprint, str) or not SHA256.fullmatch(fingerprint)):
            raise OverlayError("invalid frozen replacement fingerprint")
        if not recover_annotation(self.layout, row, "replace", prepared_relative_path, expected_sha256):
            return False
        if fingerprint is not None:
            self.mark_provenance(str(row["annotation_key"]), fingerprint)
        return True
