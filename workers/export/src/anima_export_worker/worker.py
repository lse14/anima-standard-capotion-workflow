from __future__ import annotations

import hashlib, json, os, re, tempfile, time
from pathlib import Path, PureWindowsPath
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from collections.abc import Sequence

from anima_caption_format import normalize_annotation, serialize_flat_txt
from anima_caption_format.flat_txt import FlatTextSerializationError
from anima_caption_format.normalizer import FieldError, MAX_JSON_BYTES
from .protocol import ExportHelloV1, ExportProtocolError, ExportWorkItemV1, parse_hello

_SAFE_LEASE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_MAX_PENDING_BYTES = 4 * 1024 * 1024
_MAX_PENDING_FILES = 8

class ExportWorkerError(RuntimeError):
    def __init__(self, code: str, message: str): super().__init__(message); self.code = code

def _within(root: Path, relative: str) -> Path:
    candidate = (root / Path(relative.replace("\\", os.sep))).resolve()
    if not candidate.is_relative_to(root):
        raise ExportWorkerError("export_path_invalid", "path escaped its root")
    return candidate

def _write(path: Path, data: bytes) -> str:
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as destination:
            destination.write(data)
            destination.flush()
            os.fsync(destination.fileno())
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 4:
                    raise
                time.sleep(0.05)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    # Core checks the published file against the digest of the intended content.
    return hashlib.sha256(data).hexdigest()

def _field_errors(errors: Sequence[FieldError]) -> list[dict[str, str | None]]:
    """Keep each repair code even when a malformed document has thousands of errors."""
    details: list[dict[str, str | None]] = []
    seen: set[FieldError] = set()
    size = 2
    for error in errors:
        if error in seen:
            continue
        seen.add(error)
        entry = {"field": error.field, "code": error.code}
        size += len(json.dumps(entry)) + 2
        if size > 1024:
            return [{"code": code} for code in dict.fromkeys(item.code for item in errors)]
        details.append(entry)
    return details


class _ArtifactWrites:
    """Overlap small fsyncs without queueing an entire batch of serialized files."""

    def __init__(self, pool: ThreadPoolExecutor) -> None:
        self.pool = pool
        self.pending: deque[tuple[Future[str], dict[str, str], int]] = deque()
        self.queued_bytes = 0
        self.directory: Path | None = None

    def _finish_one(self) -> None:
        future, artifact, size = self.pending.popleft()
        artifact["sha256"] = future.result()
        self.queued_bytes -= size

    def submit(self, root: Path, relative: str, kind: str, data: bytes) -> dict[str, str]:
        while self.pending and (len(self.pending) >= _MAX_PENDING_FILES
                                or self.queued_bytes + len(data) > _MAX_PENDING_BYTES):
            self._finish_one()
        # Resolve and create the parent before the first writer can run.
        # On Windows resolve() races with mkdir() on missing ancestors.
        if self.directory is None:
            directory = _within(root, "prepared\\export")
            if directory != root / "prepared" / "export":
                raise ExportWorkerError("export_path_invalid", "unexpected export directory")
            directory.mkdir(parents=True, exist_ok=True)
            self.directory = directory
        path = _within(root, relative)
        if path != self.directory / Path(relative).name:
            raise ExportWorkerError("export_path_invalid", "unexpected export destination")
        artifact = {"kind": kind, "relativePath": relative}
        if len(data) > _MAX_PENDING_BYTES:
            artifact["sha256"] = _write(path, data)
        else:
            self.pending.append((self.pool.submit(_write, path, data), artifact, len(data)))
            self.queued_bytes += len(data)
        return artifact

    def finish(self) -> None:
        while self.pending:
            self._finish_one()


class ExportWorker:
    def __init__(self) -> None: self.hello: ExportHelloV1 | None = None; self.dataset_root: Path | None = None; self.overlay_root: Path | None = None
    def initialize(self, payload: object) -> dict[str, object]:
        try:
            hello = parse_hello(payload); dataset = Path(hello.dataset_root).resolve(strict=True); overlay = Path(hello.overlay_root).resolve(strict=True)
            marker = json.loads((overlay / "overlay-manifest.json").read_text(encoding="utf-8"))
            if marker.get("schemaVersion") != 1 or marker.get("jobId") != hello.job_id or Path(str(marker.get("datasetRoot", ""))).resolve(strict=True) != dataset: raise ValueError("overlay identity mismatch")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError, ExportProtocolError) as exc: raise ExportWorkerError("export_initialization_failed", str(exc)) from exc
        self.hello, self.dataset_root, self.overlay_root = hello, dataset, overlay
        return {"schemaVersion": 1, "payloadType": "export_hello_result", "ready": True}
    def _source(self, item: ExportWorkItemV1) -> Path:
        assert self.dataset_root and self.overlay_root
        overlay = _within(self.overlay_root / "annotations", item.annotation_key + ".json")
        return overlay if overlay.is_file() else _within(self.dataset_root, item.annotation_key + ".json")
    def process(self, items: Sequence[ExportWorkItemV1]) -> dict[str, object]:
        if self.hello is None or not items or self.overlay_root is None:
            raise ExportWorkerError("export_protocol_violation", "worker is not initialized")
        # Lease IDs name files, so a repeated ID also collides across samples
        # and case variants on Windows. Check all destinations before writing.
        leases: set[str] = set()
        for item in items:
            lease = item.lease_id
            if (not _SAFE_LEASE.fullmatch(lease) or PureWindowsPath(lease + ".txt").is_reserved()
                    or lease.lower() in leases):
                raise ExportWorkerError("export_protocol_violation", "unsafe or duplicate export lease")
            leases.add(lease.lower())
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="export-write") as pool:
            writes = _ArtifactWrites(pool)
            outcomes = [self._prepare(item, writes) for item in items]
            writes.finish()
        return {"schemaVersion": 1, "payloadType": "export_batch_result", "outcomes": outcomes}

    def _prepare(self, item: ExportWorkItemV1, writes: _ArtifactWrites) -> dict[str, object]:
        assert self.hello is not None and self.overlay_root is not None
        identity = {
            "schemaVersion": 1, "sampleId": item.sample_id, "leaseId": item.lease_id,
            "relativeImagePath": item.relative_image_path,
        }

        def issue(errors: list[dict[str, str | None]]) -> dict[str, object]:
            return {**identity, "status": "issue", "code": "final_json_invalid", "fieldErrors": errors}

        try:
            with self._source(item).open("rb") as source:
                raw = source.read(32 * 1024)
                if len(raw) == 32 * 1024:
                    raw += source.read(MAX_JSON_BYTES + 1 - len(raw))
        except FileNotFoundError:
            raw = b""
        except OSError:
            return issue([{"code": "json_read_failed"}])
        result = normalize_annotation(raw, self.hello.caption_policy, export_format=self.hello.format)
        if not result.valid:
            return issue(_field_errors(result.field_errors))
        try:
            text = serialize_flat_txt(result.payload, self.hello.caption_policy) if self.hello.format != "json" else None
        except FlatTextSerializationError:
            return issue([{"code": "tag_not_flat_txt_representable"}])
        artifacts = []
        for kind, data in (("json", result.json_bytes), ("txt", text)):
            if data is None or (kind == "json" and self.hello.format == "flat_txt"):
                continue
            relative = f"prepared\\export\\{item.lease_id}.{kind}"
            artifacts.append(writes.submit(self.overlay_root, relative, kind, data))
        return {**identity, "status": "prepared", "artifacts": artifacts, "conversions": result.conversions}
