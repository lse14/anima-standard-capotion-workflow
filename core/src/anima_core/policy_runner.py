"""Core-owned, bounded orchestration for Dropout's isolated policy worker."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import NamedTuple, Protocol

from .annotation_json import MAX_JSON_BYTES, ClassifyJsonError, parse_annotation_json, read_annotation_bytes
from .annotation_publication import JsonWrite, publish_annotations
from .contracts import (
    CURRENT_JOB_CONFIG_SCHEMA_VERSION,
    ProgressEvent,
    SampleIssue,
    WorkLease,
    sha256_json,
)
from .db import StateDatabase
from .db_nl_export import insert_nl_history, prepare_nl_history_record
from .file_io import map_file_work
from .overlay import OverlayError, WorkingAnnotationView
from .path_safety import PathSafetyError, ensure_within, safe_relative_path
from .scheduler import QUEUE_STOP_STATUSES, BoundedScheduler, SchedulerError, queue_stop_status
from .stdio_transport import StdioJsonlTransportError
from .worker_protocol import ProtocolEnvelopeV1, ProtocolError, encoded_item_bytes, sized_batches


RUNTIME_ID = "policy"
OWNER = "policy"
RESOURCE_MANIFEST_PATH = "dropout-models\\lse14-scorer-5k-v1\\resource.json"
PROTECTED_FIELDS = ("count", "character", "series", "tags", "environment")
QUALITY_DIAGNOSTICS = {
    (): "policy_quality_empty",
    ("low quality",): "policy_quality_low",
    ("normal quality",): "policy_quality_normal",
    ("good quality",): "policy_quality_good",
    ("masterpiece", "best quality"): "policy_quality_best",
}


def quality_diagnostic(annotation: dict[str, object]) -> str | None:
    quality = annotation.get("quality")
    if isinstance(quality, list) and all(isinstance(value, str) for value in quality):
        return QUALITY_DIAGNOSTICS.get(tuple(quality))
    return None


def complete_recovered_policy(
    database: StateDatabase, job_id: str, sample_id: int, lease_id: str, target: Path, expected_digest: str,
) -> None:
    """Recover quality counts in the same transaction that settles the exact lease."""
    raw = read_annotation_bytes(target, MAX_JSON_BYTES)
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise OverlayError("policy artifact changed during recovery")
    annotation = parse_annotation_json(raw)
    if annotation is None:
        raise OverlayError("prepared policy annotation is empty")
    diagnostic = quality_diagnostic(annotation)
    with database.transaction(immediate=True):
        database.complete_leased_sample_and_count(
            job_id, "dropout", sample_id, lease_id=lease_id, allowed_statuses=("prepared",),
        )
        if diagnostic:
            database.increment_module_diagnostic(job_id, "dropout", diagnostic, severity="info", amount=1)


class PolicyTransport(Protocol):
    def exchange(self, request: ProtocolEnvelopeV1) -> ProtocolEnvelopeV1: ...


class PolicyRunnerError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Prepared(NamedTuple):
    relative: str
    digest: str
    archive_nl: str | None
    diagnostic: str | None


class PolicyRunner:
    """The core validates and commits prepared overlay JSON; the worker never owns a lease."""

    def __init__(
        self, database: StateDatabase, scheduler: BoundedScheduler, transport: PolicyTransport,
        view: WorkingAnnotationView, *, job_id: str, worker_instance_id: str, install_root: str | Path,
        resource_manifest_relative_path: str | None = None,
        resource_fingerprint: str | None = None,
    ) -> None:
        if not worker_instance_id or len(worker_instance_id) > 128:
            raise ValueError("policy worker instance id must be a non-empty bounded string")
        self.database = database
        self.scheduler = scheduler
        self.transport = transport
        self.view = view
        self.job_id = job_id
        self.worker_instance_id = worker_instance_id
        self.install_root = Path(install_root)
        self.resource_manifest_relative_path = resource_manifest_relative_path
        self.resource_fingerprint = resource_fingerprint
        self._hello_done = False
        self._last_running_progress: float | None = None

    def _publish(self, status: str, attempt: int = 0) -> None:
        summary = self.database.module_summary(self.job_id, "dropout")
        settled = int(summary["completed"] + summary["failed"] + summary["skipped"])
        if status == "running":
            now = time.monotonic()
            if (self._last_running_progress is not None and now - self._last_running_progress < 0.25
                    and settled < int(summary["total"])):
                return
            self._last_running_progress = now
        job = self.database.get_job(self.job_id)
        self.database.append_event(ProgressEvent(
            self.job_id, int(job["last_event_id"]) + 1, "dropout", status,
            settled, int(summary["total"]), str(job["config_hash"]), attempt,
        ))

    def _fatal(self, code: str, message: str) -> PolicyRunnerError:
        return PolicyRunnerError(code, message)

    def _config(self) -> tuple[str, dict[str, object], str, str | None]:
        job = self.database.get_job(self.job_id)
        try:
            config = json.loads(str(job["config_json"]))
        except json.JSONDecodeError as exc:
            raise self._fatal("policy_protocol_violation", "frozen JobConfig is invalid JSON") from exc
        schema_version = config.get("schemaVersion") if isinstance(config, dict) else None
        if (
            not isinstance(config, dict)
            or sha256_json(config) != job["config_hash"]
            or schema_version != CURRENT_JOB_CONFIG_SCHEMA_VERSION
            or "profile" in config
            or schema_version != int(job["config_schema_version"])
            or not isinstance(config.get("dropout"), dict)
        ):
            raise self._fatal("policy_protocol_violation", "frozen policy configuration is invalid")
        dropout = dict(config["dropout"])
        if dropout.get("enabled") is not True:
            raise self._fatal("policy_protocol_violation", "policy runner cannot execute a disabled module")
        policy = {key: value for key, value in dropout.items() if key != "enabled"}
        quality = policy.get("quality")
        if not isinstance(quality, dict) or type(quality.get("enabled")) is not bool:
            raise self._fatal("policy_protocol_violation", "frozen policy quality configuration is invalid")
        worker_quality = {
            key: value
            for key, value in quality.items()
            if key not in {"resourceManifestRelativePath", "resourceFingerprint"}
        }
        policy["quality"] = worker_quality
        if quality["enabled"]:
            manifest, fingerprint, resource_id = self._resource()
            configured_id = worker_quality.get("resourceId")
            if configured_id is None:
                worker_quality["resourceId"] = resource_id
            elif configured_id != resource_id:
                raise self._fatal("policy_resource_invalid", "selected policy resource does not match JobConfig")
            return str(job["config_hash"]), policy, manifest, fingerprint
        return str(job["config_hash"]), policy, "", None

    def _manifest_resource_id(self, relative_path: str) -> str:
        try:
            relative = Path(safe_relative_path(relative_path).replace("\\", os.sep))
            path = ensure_within(self.install_root, self.install_root / relative)
            value = json.loads(path.read_text(encoding="utf-8"))
        except (PathSafetyError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise self._fatal("policy_resource_invalid", "policy resource manifest is unreadable") from exc
        resource_id = value.get("resourceId") if isinstance(value, dict) else None
        if (
            not isinstance(resource_id, str)
            or not resource_id
            or len(resource_id) > 128
            or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-" for character in resource_id)
        ):
            raise self._fatal("policy_resource_invalid", "policy resource manifest id is invalid")
        return resource_id

    def _resource(self) -> tuple[str, str, str]:
        if self.resource_manifest_relative_path is not None or self.resource_fingerprint is not None:
            if (
                not isinstance(self.resource_manifest_relative_path, str)
                or not self.resource_manifest_relative_path
                or not isinstance(self.resource_fingerprint, str)
                or len(self.resource_fingerprint) != 64
            ):
                raise self._fatal("policy_resource_invalid", "frozen policy resource reference is invalid")
            return (
                self.resource_manifest_relative_path,
                self.resource_fingerprint,
                self._manifest_resource_id(self.resource_manifest_relative_path),
            )
        path = self.install_root / Path(RESOURCE_MANIFEST_PATH.replace("\\", os.sep))
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise self._fatal("policy_resource_invalid", "policy resource manifest is unreadable") from exc
        fingerprint = value.get("fingerprint") if isinstance(value, dict) else None
        if (
            not isinstance(value, dict) or value.get("schemaVersion") != 1 or value.get("owner") != "policy"
            or value.get("resourceId") != "lse14-scorer-5k-v1" or not isinstance(fingerprint, str)
            or len(fingerprint) != 64
        ):
            raise self._fatal("policy_resource_invalid", "policy resource manifest identity is invalid")
        return RESOURCE_MANIFEST_PATH, fingerprint, str(value["resourceId"])

    def _exchange(self, method: str, payload: dict[str, object], config_hash: str) -> dict[str, object]:
        request = ProtocolEnvelopeV1(
            protocolVersion="1.0", kind="request", messageId=f"policy-{uuid.uuid4().hex}", runtimeId=RUNTIME_ID,
            owner=OWNER, method=method, payload=payload, jobId=self.job_id, configHash=config_hash,
        )
        try:
            response = self.transport.exchange(request)
        except StdioJsonlTransportError:
            raise
        except Exception as exc:
            raise self._fatal("policy_protocol_violation", "policy transport failed") from exc
        if not isinstance(response, ProtocolEnvelopeV1) or (
            response.kind != "response" or response.replyTo != request.messageId or response.runtimeId != RUNTIME_ID
            or response.owner != OWNER or response.jobId != self.job_id or response.configHash != config_hash
        ):
            raise self._fatal("policy_protocol_violation", "policy response envelope identity mismatch")
        if response.method == "error":
            code = response.payload.get("code")
            raise self._fatal(code if isinstance(code, str) and code.startswith("policy_") else "policy_protocol_violation", "policy worker failed")
        expected = "hello" if method == "hello" else "result"
        if response.method != expected:
            raise self._fatal("policy_protocol_violation", "policy response method mismatch")
        return response.payload

    def _hello(self, config_hash: str, policy: dict[str, object], manifest: str, fingerprint: str | None) -> None:
        job = self.database.get_job(self.job_id)
        overlay = job["overlay_root"]
        if not isinstance(overlay, str) or not overlay:
            raise self._fatal("policy_overlay_invalid", "policy job has no annotation overlay")
        payload = self._exchange("hello", {
            "schemaVersion": 1, "payloadType": "policy_hello_request", "jobId": self.job_id,
            "configHash": config_hash, "datasetRoot": str(job["dataset_root"]), "overlayRoot": overlay,
            "artistRootName": Path(str(job["source_root"])).name,
            "resourceManifestRelativePath": manifest if fingerprint is not None else None,
            "resourceFingerprint": fingerprint, "policy": policy,
        }, config_hash)
        expected_loads = 1 if fingerprint is not None else 0
        if (
            type(payload.get("schemaVersion")) is not int or payload.get("schemaVersion") != 1
            or payload.get("payloadType") != "policy_hello_result" or payload.get("ready") is not True
            or type(payload.get("modelLoadCount")) is not int or payload.get("modelLoadCount") != expected_loads
            or payload.get("resourceFingerprint") != fingerprint
            or payload.get("qualityEnabled") is not (fingerprint is not None)
            or (fingerprint is None and payload.get("device") is not None)
            or (fingerprint is not None and payload.get("device") not in ("cpu", "cuda"))
        ):
            raise self._fatal("policy_protocol_violation", "policy hello result is invalid")
        self.database.set_runtime_evidence(self.job_id, "dropout", {
            "availability": "available",
            "runtimeId": RUNTIME_ID,
            "qualityEnabled": payload["qualityEnabled"],
            "device": payload["device"],
            "modelLoadCount": payload["modelLoadCount"],
            "resourceFingerprint": payload["resourceFingerprint"],
        })
        self._hello_done = True

    def _work_item(self, lease: WorkLease, row: sqlite3.Row) -> dict[str, object]:
        if not lease.leaseId:
            raise self._fatal("policy_protocol_violation", "policy lease id is missing")
        return {
            "schemaVersion": 1, "sampleId": lease.sampleId, "leaseId": lease.leaseId,
            "relativeImagePath": str(row["relative_image_path"]), "annotationKey": str(row["annotation_key"]),
            "imageSize": int(row["image_size"]), "imageMtimeNs": int(row["image_mtime_ns"]),
            "imageFileId": row["image_file_id"],
        }

    def _issue(self, lease: WorkLease, row: sqlite3.Row, outcome: dict[str, object]) -> SampleIssue:
        code, message, retriable, repair = (outcome.get("code"), outcome.get("message"), outcome.get("retriable"), outcome.get("repairStartModule"))
        if (
            not isinstance(code, str) or not code.startswith("policy_") or len(code) > 128
            or not isinstance(message, str) or not isinstance(retriable, bool) or repair not in ("classify", "dropout")
        ):
            raise self._fatal("policy_protocol_violation", "policy issue outcome is invalid")
        return SampleIssue(
            issueId=hashlib.sha256(f"{self.job_id}\0{lease.sampleId}\0dropout\0{code}".encode("utf-8")).hexdigest(),
            jobId=self.job_id, sampleId=lease.sampleId, relativeImagePath=str(row["relative_image_path"]),
            moduleId="dropout", code=code, severity="error", blocking=True, retriable=retriable,
            message=message[:1024], attempt=lease.attempt, repairStartModule=repair,  # type: ignore[arg-type]
        )

    def _validate_prepared(self, lease: WorkLease, row: sqlite3.Row, outcome: dict[str, object]) -> _Prepared:
        if not lease.leaseId:
            raise self._fatal("policy_protocol_violation", "policy lease id is missing")
        relative = outcome.get("preparedRelativePath")
        digest = outcome.get("sha256")
        expected = f"prepared\\dropout\\{lease.leaseId}.json"
        if relative != expected or not isinstance(digest, str) or len(digest) != 64:
            raise self._fatal("policy_protocol_violation", "policy prepared artifact identity is invalid")
        try:
            prepared = self.view.overlay.resolve_prepared(expected)
            raw = read_annotation_bytes(prepared, MAX_JSON_BYTES)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise self._fatal("policy_result_persistence_failed", "policy prepared artifact digest is invalid")
            before = parse_annotation_json(self.view.read(str(row["annotation_key"]), ".json"))
            after = parse_annotation_json(raw)
        except (OSError, PathSafetyError, OverlayError, ClassifyJsonError) as exc:
            raise self._fatal("policy_result_persistence_failed", "policy JSON cannot be validated") from exc
        if before is None or after is None or any(before.get(field) != after.get(field) for field in PROTECTED_FIELDS):
            raise self._fatal("policy_protocol_violation", "policy output changed a protected field")
        previous_nl = before.get("nl")
        next_nl = after.get("nl")
        archive = previous_nl if isinstance(previous_nl, str) and previous_nl.strip() and previous_nl != next_nl else None
        return _Prepared(expected, digest, archive, quality_diagnostic(after))

    def _plan_write(self, job: sqlite3.Row, lease: WorkLease, row: sqlite3.Row, result: _Prepared) -> JsonWrite:
        history = None

        def prepare() -> tuple[str, str]:
            nonlocal history
            # Hash the image outside the database transaction. The worker has
            # already written the private artifact for this lease.
            if result.archive_nl is not None:
                history = prepare_nl_history_record(
                    row, self.job_id, lease.sampleId, dataset_root=job["dataset_root"],
                    dataset_root_key=job["dataset_root_key"], source="dropout", text=result.archive_nl,
                )
            return result.relative, result.digest

        def register(path: str, digest: str) -> None:
            if history is not None:
                insert_nl_history(self.database.connection, **history)
            self.scheduler.stage_prepared(lease, relative_path=path, sha256=digest)

        def completed() -> None:
            if result.diagnostic:
                self.database.increment_module_diagnostic(
                    self.job_id, "dropout", result.diagnostic, severity="info", amount=1,
                )

        return JsonWrite(lease, str(row["annotation_key"]), prepare, register, on_complete=completed)

    def _leased_row(self, lease: WorkLease) -> sqlite3.Row:
        try:
            return self.database.get_leased_sample(
                self.job_id, "dropout", lease.sampleId, lease_id=str(lease.leaseId),
                worker_instance_id=self.worker_instance_id,
            )
        except ValueError as exc:
            raise self._fatal("policy_protocol_violation", "policy lease is no longer active") from exc

    def _validate_batch(
        self, batch: list[tuple[WorkLease, sqlite3.Row, dict[str, object]]],
        payload: dict[str, object], expected_loads: int,
    ) -> list[tuple[WorkLease, sqlite3.Row, _Prepared | SampleIssue]]:
        outcomes = payload.get("outcomes")
        if (
            type(payload.get("schemaVersion")) is not int or payload.get("schemaVersion") != 1
            or payload.get("payloadType") != "policy_batch_result"
            or type(payload.get("modelLoadCount")) is not int or payload.get("modelLoadCount") != expected_loads
            or not isinstance(outcomes, list) or len(outcomes) != len(batch)
        ):
            raise self._fatal("policy_protocol_violation", "policy batch result is invalid")
        pending = {(lease.sampleId, lease.leaseId): (lease, row) for lease, row, _ in batch}
        entries = []
        for outcome in outcomes:
            if (
                not isinstance(outcome, dict) or type(outcome.get("schemaVersion")) is not int
                or outcome.get("schemaVersion") != 1 or type(outcome.get("sampleId")) is not int
                or not isinstance(outcome.get("leaseId"), str)
            ):
                raise self._fatal("policy_protocol_violation", "policy outcome is invalid")
            key = (outcome["sampleId"], outcome["leaseId"])
            if key not in pending or outcome.get("relativeImagePath") != pending[key][1]["relative_image_path"]:
                raise self._fatal("policy_protocol_violation", "policy outcome identity does not match a lease")
            lease, row = pending.pop(key)
            if outcome.get("status") not in ("prepared", "issue"):
                raise self._fatal("policy_protocol_violation", "policy outcome status is invalid")
            entries.append((lease, row, outcome))

        def validate(entry):
            lease, row, outcome = entry
            if outcome["status"] == "prepared":
                return lease, row, self._validate_prepared(lease, row, outcome)
            return lease, row, self._issue(lease, row, outcome)

        results = list(map_file_work(validate, entries))
        # Validation is side-effect-free. A stale or malformed later reply must
        # not publish any earlier result from the same response.
        for lease, _, _ in results:
            self._leased_row(lease)
        return results

    def _release(self, active: list[WorkLease]) -> None:
        for lease in active:
            state = self.database.get_sample_state(self.job_id, lease.sampleId)
            if state["status"] == "leased" and state["lease_id"] == lease.leaseId:
                self.scheduler.release_unstarted(lease)

    def run(self) -> str:
        config_hash, policy, manifest, fingerprint = self._config()
        active: list[WorkLease] = []
        try:
            self._publish("running")
            while True:
                job = self.database.get_job(self.job_id)
                if job["status"] in QUEUE_STOP_STATUSES:
                    self._publish(str(job["status"]))
                    return str(job["status"])
                if job["status"] != "running" or job["current_module_id"] != "dropout":
                    raise self._fatal("policy_protocol_violation", "policy module is not active")
                active = self.scheduler.claim_batch(self.job_id, "dropout", self.worker_instance_id, config_hash)
                if not active:
                    if stopped := queue_stop_status(self.database, self.job_id):
                        self._publish(stopped)
                        return stopped
                    if self.database.count_module_unsettled(self.job_id, "dropout"):
                        raise self._fatal("policy_protocol_violation", "policy has unsettled but unclaimable work")
                    summary = self.database.module_summary(self.job_id, "dropout")
                    status = self.scheduler.finish_module(self.job_id, "dropout", with_issues=int(summary["issue_count"]) > 0)
                    self._publish(status)
                    return status
                entries = []
                for lease in active:
                    row = self._leased_row(lease)
                    item = self._work_item(lease, row)
                    entries.append((encoded_item_bytes(item) + 512, (lease, row, item)))
                if not self._hello_done:
                    self._hello(config_hash, policy, manifest, fingerprint)
                for batch in sized_batches(entries):
                    status = str(self.database.get_job(self.job_id)["status"])
                    if status in QUEUE_STOP_STATUSES:
                        self._release(active)
                        self._publish(status)
                        return status
                    payload = self._exchange("process_batch", {
                        "schemaVersion": 1, "payloadType": "policy_process_request",
                        "items": [item for _, _, item in batch],
                    }, config_hash)
                    results = self._validate_batch(batch, payload, int(fingerprint is not None))
                    job = self.database.get_job(self.job_id)
                    writes = []
                    for lease, row, result in results:
                        if isinstance(result, SampleIssue):
                            self.scheduler.fail_with_issue(lease, result)
                            active.remove(lease)
                        else:
                            writes.append(self._plan_write(job, lease, row, result))
                    publish_annotations(self.scheduler, self.view.overlay, writes, settled=active.remove)
                    self._publish("running", batch[-1][0].attempt)
        except (PolicyRunnerError, SchedulerError, ProtocolError):
            self._release(active)
            self.database.set_module_summary(self.job_id, "dropout", status="failed", finished=True)
            self.database.set_job_status(self.job_id, "failed", current_module_id="dropout")
            self._publish("failed")
            raise
