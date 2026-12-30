from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

from .annotation_json import (
    MAX_JSON_BYTES, MAX_NL_BYTES, ClassifyJsonError, parse_annotation_json,
    read_annotation_bytes, serialize_annotation_json,
)
from .db import StateDatabase
from .db_nl_export import defer_missing_nl_response
from .moss_sidecar import MAX_MOSS_BYTES, MossSidecarError, parse_moss_json, serialize_moss_json
from .overlay import OverlayError, OverlayLayout, WorkingAnnotationView
from .path_safety import safe_relative_path, sha256_file, windows_paths_equal


SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class NlOverlayWriter:
    database: StateDatabase
    layout: OverlayLayout
    view: WorkingAnnotationView
    job_id: str

    def __post_init__(self) -> None:
        job = self.database.get_job(self.job_id)
        if self.layout.job_id != self.job_id or not windows_paths_equal(self.layout.dataset_root, str(job["dataset_root"])):
            raise OverlayError("NL overlay does not match the immutable job")
        if not isinstance(job["overlay_root"], str) or not windows_paths_equal(self.layout.root, str(job["overlay_root"])):
            raise OverlayError("NL overlay root does not match the persisted job")

    def _moss_enabled(self) -> bool:
        try:
            config = json.loads(str(self.database.get_job(self.job_id)["config_json"]))
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise OverlayError("frozen NL configuration is invalid") from exc
        return isinstance(config, dict) and isinstance(config.get("nl"), dict) and config["nl"].get("promptVersion") == "nl-default-prompt-moss-v1"

    def commit_staged(self, job_id: str, sample_id: int, lease_id: str) -> bool:
        if job_id != self.job_id:
            raise OverlayError("NL staged response belongs to another job")
        row = self.database.get_sample_with_state(job_id, sample_id)
        if row["current_module_id"] != "nl" or row["status"] != "response_staged" or row["lease_id"] != lease_id:
            raise OverlayError("NL staged response does not belong to the active lease")
        staged = self.database.staged_nl(job_id, sample_id, lease_id=lease_id)
        if hashlib.sha256(str(staged["nl"]).encode("utf-8")).hexdigest() != staged["sha256"]:
            raise OverlayError("staged NL digest does not match")
        try:
            projection = parse_annotation_json(self.view.read(str(row["annotation_key"]), ".json"))
        except ClassifyJsonError as exc:
            raise OverlayError("working JSON is invalid while committing staged NL") from exc
        if projection is None:
            raise OverlayError("working JSON is missing while committing staged NL")
        self.write_value(sample_id=sample_id, lease_id=lease_id, annotation_key=str(row["annotation_key"]), projection=projection, nl=str(staged["nl"]), allowed_statuses=("response_staged",), history_source="api")
        # The scheduler removes the response in the same transaction as
        # completion. Keep it recoverable until that transaction succeeds.
        return True

    def write_value(
        self, *, sample_id: int, lease_id: str, annotation_key: str, projection: dict[str, object], nl: str,
        allowed_statuses: tuple[str, ...] = ("leased",), history_source: str = "api",
    ) -> None:
        if not isinstance(nl, str) or len(nl.encode("utf-8")) > MAX_NL_BYTES:
            raise OverlayError("NL output exceeds its limit")
        previous = projection.get("nl")
        if isinstance(previous, str) and previous.strip() and previous != nl:
            source = "original_json" if self.database.get_sample_with_state(self.job_id, sample_id)["original_json_state"] == "nonblank" else "nl_txt" if self.database.get_sample_with_state(self.job_id, sample_id)["original_txt_state"] == "nonblank" else "unknown"
            self.database.archive_nl_for_sample(self.job_id, sample_id, source=source, text=previous)
        result = dict(projection)
        result["nl"] = nl
        data = serialize_annotation_json(result)
        prepared, digest = self.layout.write_prepared("nl", lease_id, ".json", data)
        relative = os.path.relpath(prepared, self.layout.root).replace("/", "\\")
        self.database.stage_prepared_artifact(
            self.job_id, sample_id, lease_id=lease_id, relative_path=relative, sha256=digest,
            allowed_statuses=allowed_statuses,
        )
        # Persist the result before the filesystem replacement.  Recovery can
        # safely repeat this idempotent archive if a process stops between
        # staging and the replacement.
        if nl.strip():
            self.database.archive_nl_for_sample(self.job_id, sample_id, source=history_source, text=nl)
        self.layout.commit_prepared(relative, digest, annotation_key, ".json")

    def write_moss_value(
        self, *, sample_id: int, lease_id: str, relative_image_path: str,
        moss: dict[str, object], allowed_statuses: tuple[str, ...] = ("request_started",),
    ) -> None:
        if not self._moss_enabled():
            raise OverlayError("MOSS output requires a MOSS NL configuration")
        try:
            data = serialize_moss_json(moss)
        except MossSidecarError as exc:
            raise OverlayError("MOSS output is invalid") from exc
        prepared, digest = self.layout.write_moss_prepared(lease_id, data)
        relative = os.path.relpath(prepared, self.layout.root).replace("/", "\\")
        self.database.stage_prepared_artifact(
            self.job_id, sample_id, lease_id=lease_id, relative_path=relative, sha256=digest,
            allowed_statuses=allowed_statuses,
        )
        self.layout.commit_moss_prepared(relative, digest, relative_image_path)

    def _rebuild_staged(self, sample_id: int, lease_id: str, key: str, expected_digest: str) -> bool:
        try:
            staged = self.database.staged_nl(self.job_id, sample_id, lease_id=lease_id)
        except KeyError:
            return False
        nl = str(staged["nl"])
        if hashlib.sha256(nl.encode("utf-8")).hexdigest() != staged["sha256"]:
            raise OverlayError("staged NL digest does not match")
        try:
            projection = parse_annotation_json(self.view.read(key, ".json"))
            if projection is None:
                return False
            data = serialize_annotation_json(dict(projection, nl=nl))
        except (OSError, ClassifyJsonError) as exc:
            raise OverlayError("cannot reconstruct the staged NL projection") from exc
        if hashlib.sha256(data).hexdigest() != expected_digest:
            raise OverlayError("reconstructed NL does not match the original prepared digest")
        self.layout.write_prepared("nl", lease_id, ".json", data)
        return True

    def recover_for_scheduler(
        self, job_id: str, sample_id: int, prepared_relative_path: str, expected_sha256: str,
    ) -> bool | str:
        if self.recover_prepared(job_id, sample_id, prepared_relative_path, expected_sha256):
            return True
        state = self.database.get_sample_state(job_id, sample_id)
        if defer_missing_nl_response(self.database.connection, job_id, sample_id, lease_id=state["lease_id"]):
            return "api_pending"
        return False

    def recover_prepared(self, job_id: str, sample_id: int, prepared_relative_path: str, expected_sha256: str) -> bool:
        if job_id != self.job_id or not SHA256.fullmatch(expected_sha256):
            raise OverlayError("NL recovery identity is invalid")
        row = self.database.get_sample_with_state(job_id, sample_id)
        if row["current_module_id"] != "nl" or row["status"] != "prepared":
            raise OverlayError("NL recovery state is not prepared")
        lease_id = row["lease_id"]
        if (
            not isinstance(lease_id, str)
            or safe_relative_path(prepared_relative_path) != f"prepared\\nl\\{lease_id}.json"
            or not isinstance(row["prepared_artifact_relative_path"], str)
            or safe_relative_path(row["prepared_artifact_relative_path"]) != safe_relative_path(prepared_relative_path)
            or row["prepared_artifact_sha256"] != expected_sha256
        ):
            raise OverlayError("NL recovery metadata does not match SQLite")
        moss = self._moss_enabled()
        target = self.layout.moss_sidecar_path(str(row["relative_image_path"])) if moss else self.layout.annotation_path(str(row["annotation_key"]), ".json")
        prepared = self.layout.resolve_prepared(prepared_relative_path)
        committed = target.is_file() and sha256_file(target) == expected_sha256
        if not committed and not prepared.is_file():
            if moss or not self._rebuild_staged(sample_id, lease_id, str(row["annotation_key"]), expected_sha256):
                return False
        try:
            raw = read_annotation_bytes(target if committed else prepared, MAX_MOSS_BYTES + 1 if moss else MAX_JSON_BYTES)
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                return False
            if moss:
                parse_moss_json(raw)
            else:
                recovered = parse_annotation_json(raw)
                if recovered is None or not isinstance(recovered.get("nl"), str):
                    raise OverlayError("recovered NL has no valid text field")
        except (OSError, MossSidecarError, ClassifyJsonError) as exc:
            raise OverlayError("recovered NL output is invalid") from exc
        if committed:
            if prepared.is_file() and sha256_file(prepared) == expected_sha256:
                prepared.unlink()
            return True
        if moss:
            published = self.layout.commit_moss_prepared(
                prepared_relative_path, expected_sha256, str(row["relative_image_path"]),
            )
            return sha256_file(published) == expected_sha256
        if recovered["nl"].strip():
            source = "manual" if lease_id.startswith("manual-nl-") else "api"
            self.database.archive_nl_for_sample(job_id, sample_id, source=source, text=str(recovered["nl"]))
        return sha256_file(self.layout.commit_prepared(prepared_relative_path, expected_sha256, str(row["annotation_key"]), ".json")) == expected_sha256
