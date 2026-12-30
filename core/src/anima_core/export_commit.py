"""Core-owned directory commit for Export prepared artifacts."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

from .annotation_backup import BackupScope, verify_backup, write_backup
from .dataset_workspace import DatasetWorkspace
from .commit_journal import (
    CommitJournal,
    CommitJournalError,
    classify_export_recovery,
    legacy_export_paths,
    CommitPhase,
    JournalState,
    load as load_journal,
    write as write_journal,
)
from .contracts import NL_MOSS_PROMPT_VERSION, sha256_json
from .db import StateDatabase
from .export_settlement import record_published_export
from .locks import release_export_lock
from .workspace_cleanup import remove_owned_tree
from .db_primitives import repair_target_clause
from .file_io import map_file_work
from .directory_commit import DirectoryCommitError, SwitchIdentity, directory_id, restore_rollback
from .file_progress import Report, counted, ignore_progress
from .staging_targets import StagingTargets
from .export_staging import StagingError, create_hardlink_staging, replace_business_annotation, replace_moss_sidecar, replace_ocr_sidecar, reveal_staging
from .export_summary import UNLABELED_IMAGES_CODE, unlabeled_output_folder
from .moss_sidecar import MAX_MOSS_BYTES, MossSidecarError, parse_moss_json
from .overlay import MOSS_ANNOTATIONS_DIRECTORY, OverlayLayout
from .ocr_sidecar import OcrSidecarError, parse_ocr_sidecar, read_ocr_sidecar_bytes
from .path_safety import (
    PathSafetyError, assert_no_reparse_tree, canonicalize, ensure_within, long_path,
    manifest_image_matches, read_annotation_state, safe_relative_path, same_file_identity,
    sha256_file,
)
from .replace_overlay import ReplaceOverlayWriter
from .replace_provenance import ReplaceProvenanceChange, apply_provenance_changes, provenance_database_path


STAGING_ENTRY_BYTES = 4096
"""Conservative per-sample directory-entry cost of a hard-linked staging tree."""


class ExportCommitError(RuntimeError):
    pass


class ExportCommitStopped(ExportCommitError):
    """A stop request won the race to enter the directory switch."""


def _verified_artifact(source: Path, expected_digest: str) -> Callable[[BinaryIO], None]:
    """Hash the actual stream written to the temporary file before publishing it."""
    def write(target: BinaryIO) -> None:
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            while chunk := stream.read(64 * 1024):
                target.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected_digest:
            raise ExportCommitError("verified export artifact is missing or changed")

    return write


@dataclass(frozen=True)
class ExportCommitResult:
    exported: int
    backupZip: Path
    unlabeled: int
    unlabeledFolder: str


def _advance_journal(
    layout: OverlayLayout,
    *,
    job_id: str,
    state: JournalState,
    phase: CommitPhase,
    dataset: Path,
    staging: Path,
    rollback: Path,
    backup: Path,
) -> CommitJournal:
    journal = CommitJournal.v2(
        job_id, state, dataset, staging, rollback, backup, phase=phase,
    )
    write_journal(layout, journal)
    return journal


def export_settings(job: sqlite3.Row) -> tuple[str, bool, bool]:
    """Use the same frozen export settings for normal commits and recovery."""
    try:
        config = json.loads(str(job["config_json"]))
        if (not isinstance(config, dict) or config.get("schemaVersion") != 10
                or job["config_schema_version"] != 10 or sha256_json(config) != job["config_hash"]):
            raise ExportCommitError("frozen export configuration does not match the task")
        format_value = config["export"]["format"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ExportCommitError("frozen export configuration is invalid") from exc
    if not isinstance(format_value, str) or format_value not in {"json", "flat_txt", "both"}:
        raise ExportCommitError("frozen export format is invalid")
    ocr_config = config.get("ocr")
    if ocr_config is None:
        ocr_enabled = False
    elif isinstance(ocr_config, dict) and isinstance(ocr_config.get("enabled"), bool):
        ocr_enabled = ocr_config["enabled"]
    else:
        raise ExportCommitError("frozen OCR configuration is invalid")
    nl_config = config.get("nl")
    moss_enabled = (
        isinstance(nl_config, dict)
        and nl_config.get("enabled") is True
        and nl_config.get("promptVersion") == NL_MOSS_PROMPT_VERSION
    )
    return format_value, ocr_enabled, moss_enabled


class ExportCommitCoordinator:
    """Turns verified overlay artifacts into one recoverable directory switch."""

    def __init__(
        self, database: StateDatabase, layout: OverlayLayout, *, job_id: str, report: Report = ignore_progress,
    ) -> None:
        self.report = report
        self._scoped_total: int | None = None
        self._backup_total: int | None = None
        self._exported_total: int | None = None
        self.database = database
        self.layout = layout
        self.job_id = job_id

    def _active_job(self) -> sqlite3.Row:
        job = self.database.get_job(self.job_id)
        if job["status"] in {"paused", "cancelling", "cancelled_recoverable"}:
            raise ExportCommitStopped("export stopped before the directory switch")
        if job["status"] != "exporting" or job["current_module_id"] != "export":
            raise ExportCommitError("export commit is not active")
        return job

    def _configuration(self) -> tuple[str, Path, bool, bool]:
        job = self._active_job()
        format_value, ocr_enabled, moss_enabled = export_settings(job)
        return str(format_value), Path(str(job["dataset_root"])), ocr_enabled, moss_enabled

    @staticmethod
    def _expected_kinds(format_value: str) -> set[str]:
        return {"json"} if format_value == "json" else ({"txt"} if format_value == "flat_txt" else {"json", "txt"})

    @staticmethod
    def _replace_directory_with_retry(source: Path, destination: Path) -> None:
        """Retry short-lived Windows directory locks from sync/indexing tools."""
        source, destination = long_path(source), long_path(destination)
        for attempt in range(20):
            try:
                os.replace(source, destination)
                return
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32} or attempt == 19:
                    raise
                time.sleep(0.5)

    def _artifact_pages(self):
        cursor: int | None = None
        while True:
            page = self.database.page_export_artifact_groups(self.job_id, after_sample_id=cursor, limit=500)
            if not page:
                return
            yield page
            cursor = int(page[-1]["sample_id"])

    def _replacement_keys(self):
        for page in self._artifact_pages():
            # Each sample can have a TXT and JSON row in the same page.
            samples = {int(row["sample_id"]): str(row["annotation_key"]) for row in page}
            yield from samples.values()

    def _artifacts(self, format_value: str):
        expected = self._expected_kinds(format_value)
        for page in self._artifact_pages():
            grouped: dict[int, tuple[str, dict[str, tuple[str, str]]]] = {}
            for row in page:
                sample_id = int(row["sample_id"])
                grouped.setdefault(sample_id, (str(row["annotation_key"]), {}))
                kind = row["kind"]
                if kind is not None:
                    if kind not in expected or not isinstance(row["relative_path"], str) or not isinstance(row["sha256"], str):
                        raise ExportCommitError("export artifact index is invalid")
                    grouped[sample_id][1][str(kind)] = (str(row["relative_path"]), str(row["sha256"]))
            for sample_id, (key, artifacts) in grouped.items():
                if set(artifacts) != expected:
                    raise ExportCommitError(f"sample {sample_id} has incomplete verified export artifacts")
                yield key, artifacts

    def _copy_to_staging(
        self, staging: Path, format_value: str, *, replacing: StagingTargets | None = None,
    ) -> int:
        def sources():
            for key, artifacts in self._artifacts(format_value):
                if replacing is not None:
                    replacing.consume(key)
                yield key, artifacts

        def write_sample(entry: tuple[str, dict[str, tuple[str, str]]]) -> None:
            annotation_key, artifacts = entry
            for kind, (relative, digest) in artifacts.items():
                source = self.layout.resolve_prepared(relative)
                if not source.is_file():
                    raise ExportCommitError("verified export artifact is missing or changed")
                replace_business_annotation(
                    staging, annotation_key, ".json" if kind == "json" else ".txt", _verified_artifact(source, digest),
                )
            if format_value == "json":
                replace_business_annotation(staging, annotation_key, ".txt", None)
            elif format_value == "flat_txt":
                replace_business_annotation(staging, annotation_key, ".json", None)

        # UNIQUE(job_id, annotation_key) uses Windows ordinal comparison. One
        # operation owns both suffixes, so an annotation is never written twice.
        total = replacing.total if replacing else None
        return sum(1 for _ in counted(map_file_work(write_sample, sources()), self.report, "writing_annotations", total))

    def _scoped_samples(self):
        """Yield only samples eligible for this task's Export projection."""
        clause, clause_parameters = repair_target_clause(
            self.database.connection, self.job_id, "export",
        )
        cursor: int | None = None
        while True:
            cursor_clause = "" if cursor is None else " AND s.sample_id>?"
            parameters: list[object] = [self.job_id]
            if cursor is not None:
                parameters.append(cursor)
            parameters.extend(clause_parameters)
            parameters.append(500)
            rows = list(self.database.connection.execute(
                "SELECT s.* FROM samples AS s WHERE s.job_id=? AND s.in_processing_scope=1"
                + cursor_clause + clause + " ORDER BY s.sample_id LIMIT ?",
                parameters,
            ))
            if not rows:
                return
            yield from rows
            cursor = int(rows[-1]["sample_id"])

    @staticmethod
    def _has_annotation(staging: Path, annotation_key: str, *, relative_image_path: str | None = None, moss_enabled: bool = False) -> bool:
        for suffix in (".txt", ".json"):
            target = ExportCommitCoordinator._baseline_annotation(staging, annotation_key, suffix)
            try:
                if read_annotation_state(target) == "nonblank":
                    return True
            except PathSafetyError:
                # An existing malformed annotation is still user data.  It is
                # preserved and must not make the image look unannotated.
                return True
        if moss_enabled and relative_image_path is not None:
            try:
                relative = safe_relative_path(f"{MOSS_ANNOTATIONS_DIRECTORY}\\{relative_image_path}.moss.json")
                sidecar = ensure_within(staging, staging / Path(relative.replace("\\", os.sep)))
                if sidecar.is_file():
                    return True
            except PathSafetyError:
                return True
        return False

    def _copy_unlabeled_images_to_staging(self, staging: Path, *, moss_enabled: bool = False) -> tuple[int, str]:
        relative_root = safe_relative_path(unlabeled_output_folder(self.job_id))
        output_root = ensure_within(staging, staging / Path(relative_root.replace("\\", os.sep)))
        if output_root.exists():
            raise ExportCommitError("task-scoped unlabeled output already exists")
        copied = 0

        def check(entry: tuple[str, str]) -> str | None:
            key, relative = entry
            if self._has_annotation(staging, key, relative_image_path=relative, moss_enabled=moss_enabled):
                return None
            return safe_relative_path(relative)

        entries = ((str(row["annotation_key"]), str(row["relative_image_path"])) for row in self._scoped_samples())
        for relative_image_path in counted(map_file_work(check, entries), self.report, "copying_unlabeled", self._scoped_total):
            if relative_image_path is None:
                continue
            source = ensure_within(staging, staging / Path(relative_image_path.replace("\\", os.sep)))
            if not source.is_file():
                raise ExportCommitError("unlabeled source image is missing")
            target = ensure_within(output_root, output_root / Path(relative_image_path.replace("\\", os.sep)))
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(long_path(source), long_path(target))
            except OSError as link_error:
                if target.exists() or target.is_symlink():
                    raise ExportCommitError("unlabeled image target already exists") from link_error
                try:
                    shutil.copy2(source, target)
                except OSError as exc:
                    raise ExportCommitError("unlabeled image could not be staged") from exc
            copied += 1
        return copied, relative_root

    def _overlay_ocr_sidecars(self):
        """Yield only scoped, strict task-overlay sidecars in keyset pages."""
        try:
            assert_no_reparse_tree(self.layout.root / "ocr_annotations")
        except PathSafetyError as exc:
            raise ExportCommitError("OCR overlay contains a reparse point") from exc
        for row in self._scoped_samples():
            relative_image_path = str(row["relative_image_path"])
            try:
                source = self.layout.ocr_sidecar_path(relative_image_path)
                if not source.exists():
                    if source.is_symlink():
                        raise PathSafetyError("OCR overlay sidecar is a symbolic link")
                    continue
                source = canonicalize(source, must_exist=True, directory=False).value
                raw = read_ocr_sidecar_bytes(source)
                parse_ocr_sidecar(raw, expected_relative_image_path=relative_image_path)
            except (OSError, OcrSidecarError, PathSafetyError) as exc:
                raise ExportCommitError("OCR overlay sidecar is invalid") from exc
            yield relative_image_path, raw

    def _copy_ocr_sidecars_to_staging(self, staging: Path) -> int:
        copied = 0
        for relative_image_path, raw in counted(self._overlay_ocr_sidecars(), self.report, "copying_ocr"):
            try:
                replace_ocr_sidecar(staging, relative_image_path, raw)
            except StagingError as exc:
                raise ExportCommitError("OCR sidecar staging write failed") from exc
            copied += 1
        return copied

    def _overlay_moss_sidecars(self):
        """Yield only path-safe, scoped and schema-valid MOSS sidecars."""
        try:
            assert_no_reparse_tree(self.layout.root / MOSS_ANNOTATIONS_DIRECTORY)
        except PathSafetyError as exc:
            raise ExportCommitError("MOSS overlay contains a reparse point") from exc
        for row in self._scoped_samples():
            relative_image_path = str(row["relative_image_path"])
            try:
                source = self.layout.moss_sidecar_path(relative_image_path)
                if not source.exists():
                    if source.is_symlink():
                        raise PathSafetyError("MOSS overlay sidecar is a symbolic link")
                    continue
                source = canonicalize(source, must_exist=True, directory=False).value
                with source.open("rb") as stream:
                    raw = stream.read(MAX_MOSS_BYTES + 2)
                parse_moss_json(raw)
            except (OSError, MossSidecarError, PathSafetyError) as exc:
                raise ExportCommitError("MOSS overlay sidecar is invalid") from exc
            yield relative_image_path, raw

    def _copy_moss_sidecars_to_staging(self, staging: Path) -> int:
        copied = 0
        for relative_image_path, raw in counted(self._overlay_moss_sidecars(), self.report, "copying_moss"):
            try:
                replace_moss_sidecar(staging, relative_image_path, raw)
            except StagingError as exc:
                raise ExportCommitError("MOSS sidecar staging write failed") from exc
            copied += 1
        return copied

    def _provenance_changes(self, staging: Path, format_value: str):
        writer = ReplaceOverlayWriter(self.database, self.layout, self.job_id)

        def verify(entry: tuple[str, dict[str, tuple[str, str]]]) -> ReplaceProvenanceChange | None:
            key, artifacts = entry
            # Only the frozen artifact index can authorize final bytes. Check both
            # suffixes even when Replace is disabled or one was meant to be removed.
            for kind in ("json", "txt"):
                target = self._baseline_annotation(staging, key, "." + kind)
                if kind not in artifacts:
                    if target.exists():
                        raise ExportCommitError("unexpected staged export artifact")
                elif not target.is_file() or sha256_file(target) != artifacts[kind][1]:
                    raise ExportCommitError("staged export artifact is missing or changed")

            if format_value == "flat_txt":
                return ReplaceProvenanceChange.delete(key)
            fingerprint = writer.provenance(key)
            if fingerprint is None:
                return None
            return ReplaceProvenanceChange.upsert(key, fingerprint, artifacts["json"][1])

        changes = map_file_work(verify, self._artifacts(format_value))
        for change in counted(changes, self.report, "applying_provenance", self._exported_total):
            if change is not None:
                yield change

    @staticmethod
    def _baseline_annotation(dataset: Path, annotation_key: str, suffix: str) -> Path:
        relative = safe_relative_path(annotation_key + suffix)
        return ensure_within(dataset, dataset / Path(relative.replace("\\", os.sep)))

    @staticmethod
    def _probe_hardlink_support(parent: Path) -> None:
        """ROADMAP.md:1047 — create, verify and delete a probe link before touching the dataset."""
        descriptor, probe = tempfile.mkstemp(prefix=".anima-linkprobe-", suffix=".tmp", dir=parent)
        source, link = Path(probe), Path(probe + ".link")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(b"anima-hardlink-probe")
            os.link(source, link)
            if link.read_bytes() != source.read_bytes() or link.stat().st_ino != source.stat().st_ino:
                raise ExportCommitError("hard link probe produced an inconsistent file")
        except OSError as exc:
            raise ExportCommitError("dataset parent directory does not support hard links") from exc
        finally:
            for path in (link, source):
                if path.exists():
                    path.unlink()

    def _prepared_export_bytes(self) -> int:
        """Scan the flat, task-owned export directory without materializing the file list."""
        folder = ensure_within(self.layout.root, self.layout.root / "prepared" / "export")
        if not folder.exists():
            return 0
        size = 0
        with os.scandir(long_path(folder)) as entries:
            for index, entry in enumerate(entries):
                if index % 256 == 0:
                    self._active_job()
                if entry.name.endswith((".txt", ".json")) and entry.is_file(follow_symlinks=False):
                    size += entry.stat(follow_symlinks=False).st_size
        return size

    def _verify_capacity(self, dataset: Path, parent: Path, *, ocr_enabled: bool, moss_enabled: bool) -> None:
        def report(phase: str, checked: int, total: int | None) -> None:
            self._active_job()
            self.report(phase, checked, total)

        def original_size(key: str) -> int:
            size = 0
            for suffix in (".txt", ".json"):
                baseline = self._baseline_annotation(dataset, key, suffix)
                try:
                    size += baseline.stat().st_size
                except FileNotFoundError:
                    pass
            return size

        def backup_keys():
            cursor = None
            while True:
                self._active_job()
                page = self.database.page_samples(self.job_id, after_sample_id=cursor, limit=500)
                if not page:
                    return
                for row in page:
                    if row["in_processing_scope"]:
                        yield str(row["annotation_key"])
                cursor = int(page[-1]["sample_id"])

        # The backup includes all in-scope entries, even for a repair that
        # publishes only its own targets. Prepared outputs can be much larger.
        report("checking_space", 0, None)
        prepared = self._prepared_export_bytes()
        self._backup_total = self.database.count_processing_samples(self.job_id)
        self._scoped_total = self.database.count_module_samples(self.job_id, "export")
        required = self.database.count("samples", self.job_id) * STAGING_ENTRY_BYTES * 2
        sizes = map_file_work(original_size, backup_keys())
        # Overlay scans still follow for sidecars. Do not advertise 100% early.
        total = None if ocr_enabled or moss_enabled else self._backup_total
        original = sum(counted(sizes, report, "checking_space", total))
        required += original + max(original, prepared)
        if ocr_enabled:
            for index, (_, raw) in enumerate(self._overlay_ocr_sidecars()):
                if index % 256 == 0:
                    self._active_job()
                required += STAGING_ENTRY_BYTES + len(raw)
        if moss_enabled:
            for index, (_, raw) in enumerate(self._overlay_moss_sidecars()):
                if index % 256 == 0:
                    self._active_job()
                required += STAGING_ENTRY_BYTES + len(raw)
        provenance = provenance_database_path(dataset)
        required += provenance.stat().st_size if provenance.is_file() else 64 * 1024
        try:
            free = shutil.disk_usage(parent).free
        except OSError as exc:
            raise ExportCommitError("dataset volume free space cannot be measured") from exc
        if free < required:
            raise ExportCommitError(f"export commit needs {required} free bytes but only {free} are available")

    def _verify_baseline(self, dataset: Path) -> None:
        """Check original files again before backup. Only the producer pages SQLite."""
        def verify(row: sqlite3.Row) -> None:
            try:
                if not manifest_image_matches(dataset, row):
                    raise ExportCommitError("an image changed since preflight; run preflight again")
            except (OSError, PathSafetyError) as exc:
                raise ExportCommitError("baseline image cannot be re-checked") from exc
            for suffix, recorded in ((".txt", row["original_txt_sha256"]), (".json", row["original_json_sha256"])):
                baseline = self._baseline_annotation(dataset, str(row["annotation_key"]), suffix)
                try:
                    digest = sha256_file(baseline) if read_annotation_state(baseline) == "nonblank" else None
                except (OSError, PathSafetyError) as exc:
                    raise ExportCommitError("baseline annotation cannot be re-checked") from exc
                if digest != recorded:
                    raise ExportCommitError("baseline annotations changed since preflight; run preflight again")

        work = map_file_work(verify, self._scoped_samples())
        for _ in counted(work, self.report, "verifying_baseline", self._scoped_total):
            pass

    def backup_scope(self) -> BackupScope:
        return BackupScope(
            self.job_id, lambda cursor: self.database.page_samples(self.job_id, after_sample_id=cursor, limit=500),
            check_baseline=True,
        )

    def _backup(self, dataset: Path, backup_zip: Path) -> Path:
        scope = self.backup_scope()
        return write_backup(
            dataset, backup_zip, scope.page, scope=scope, report=self.report, samples=self._backup_total,
        )

    def commit_task(self, *, reuse_verified_backup: bool = False) -> ExportCommitResult:
        """Publish a safe pre-swap interruption immediately, even without an app restart."""
        try:
            return self.commit(reuse_verified_backup=reuse_verified_backup)
        except Exception:
            if self.database.get_job(self.job_id)["status"] in {"committing", "exporting"}:
                journal = load_journal(self.layout)
                if journal is not None and classify_export_recovery(journal) == "manual_recommit":
                    self.database.mark_interrupted(self.job_id)
            raise

    def commit(self, *, reuse_verified_backup: bool = False) -> ExportCommitResult:
        format_value, dataset, ocr_enabled, moss_enabled = self._configuration()
        summary = self.database.module_summary(self.job_id, "export")
        if summary["status"] != "completed":
            raise ExportCommitError("Export must settle every sample before staging")
        # Keep the journal's authenticated workspace paths for every recommit
        # attempt.  A damaged backup is rebuilt in the same workspace; it must
        # not silently switch to the new default layout.
        existing_journal = load_journal(self.layout)
        if existing_journal is not None:
            if not existing_journal.has_export_paths(dataset):
                raise ExportCommitError("Export journal paths do not belong to this task")
            # Recommit must reuse the journal's exact, authenticated paths so
            # legacy sibling layouts remain recoverable after new workspaces
            # became the default.
            staging = existing_journal.staging_root
            rollback = existing_journal.rollback_root
            backup = existing_journal.backup_zip
            backup_dir = backup.parent
            workspace_parent = staging.parent
        elif DatasetWorkspace.is_new_overlay(self.layout.root, dataset, self.job_id):
            workspace = DatasetWorkspace.for_dataset(dataset)
            staging = workspace.stage_root(self.job_id)
            rollback = workspace.rollback_root(self.job_id)
            backup_dir = workspace.backup_root(self.job_id)
            backup = workspace.backup_zip(self.job_id)
            workspace.journal_root(self.job_id).mkdir(parents=True, exist_ok=True)
            workspace_parent = workspace.root
        else:
            staging, rollback, backup = legacy_export_paths(dataset, self.job_id)
            backup_dir = backup.parent
            workspace_parent = dataset.parent
        if staging.exists() or rollback.exists() or (backup.exists() and not reuse_verified_backup):
            raise ExportCommitError("export commit workspace already exists")
        if reuse_verified_backup:
            verify_backup(backup, scope=self.backup_scope())
        dataset_identity = dataset.lstat()
        staging_identity = None
        self._probe_hardlink_support(workspace_parent)
        self._verify_capacity(dataset, workspace_parent, ocr_enabled=ocr_enabled, moss_enabled=moss_enabled)
        rollback_created = False
        staging_promoted = False
        try:
            # Serialize the commit boundary with begin_cancellation. Only the
            # small journal declaration belongs here, never a dataset scan.
            with self.database.transaction(immediate=True):
                self._active_job()
                _advance_journal(
                    self.layout, job_id=self.job_id, state="declared", phase="preparing",
                    dataset=dataset, staging=staging, rollback=rollback, backup=backup,
                )
                self.database.set_job_status(self.job_id, "committing", current_module_id="export")
            _advance_journal(
                self.layout, job_id=self.job_id, state="declared", phase="creating_stage",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            def record_staging(info: os.stat_result) -> None:
                nonlocal staging_identity
                staging_identity = info
                SwitchIdentity(directory_id(dataset_identity), directory_id(info)).write(self.layout.root)

            self.report("creating_stage", 0, None)
            with StagingTargets(self._replacement_keys()) as replacing:
                staging = create_hardlink_staging(
                    dataset, staging, on_created=record_staging, replacing=replacing, report=self.report,
                )
                _advance_journal(
                    self.layout, job_id=self.job_id, state="staging", phase="writing_annotations",
                    dataset=dataset, staging=staging, rollback=rollback, backup=backup,
                )
                exported = self._copy_to_staging(staging, format_value, replacing=replacing)
                self._exported_total = exported
            if moss_enabled:
                _advance_journal(
                    self.layout, job_id=self.job_id, state="staging", phase="copying_moss",
                    dataset=dataset, staging=staging, rollback=rollback, backup=backup,
                )
                self._copy_moss_sidecars_to_staging(staging)
            _advance_journal(
                self.layout, job_id=self.job_id, state="staging", phase="copying_unlabeled",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            unlabeled, unlabeled_folder = self._copy_unlabeled_images_to_staging(staging, moss_enabled=moss_enabled)
            self.database.set_module_diagnostic_count(
                self.job_id, "export", UNLABELED_IMAGES_CODE, severity="warning", count=unlabeled,
            )
            if ocr_enabled:
                _advance_journal(
                    self.layout, job_id=self.job_id, state="staging", phase="copying_ocr",
                    dataset=dataset, staging=staging, rollback=rollback, backup=backup,
                )
                self._copy_ocr_sidecars_to_staging(staging)
            _advance_journal(
                self.layout, job_id=self.job_id, state="staging", phase="applying_provenance",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            apply_provenance_changes(staging, self._provenance_changes(staging, format_value))
            _advance_journal(
                self.layout, job_id=self.job_id, state="staged", phase="verifying_baseline",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            self._verify_baseline(dataset)
            backup_dir.mkdir(exist_ok=True)
            _advance_journal(
                self.layout, job_id=self.job_id, state="staged", phase="writing_backup",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            if reuse_verified_backup:
                verify_backup(backup, scope=self.backup_scope(), report=self.report, samples=self._backup_total)
            else:
                self._backup(dataset, backup)
            _advance_journal(
                self.layout, job_id=self.job_id, state="backup_verified", phase="switching_directories",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            if not same_file_identity(dataset, dataset_identity) or not same_file_identity(staging, staging_identity):
                raise ExportCommitError("dataset or staging directory changed before commit")
            self.report("switching_directories", 0, None)
            self._replace_directory_with_retry(dataset, rollback)
            rollback_created = True
            _advance_journal(
                self.layout, job_id=self.job_id, state="rollback_created", phase="switching_directories",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            if not same_file_identity(rollback, dataset_identity) or not same_file_identity(staging, staging_identity):
                raise ExportCommitError("rollback or staging directory changed during commit")
            reveal_staging(staging)
            self._replace_directory_with_retry(staging, dataset)
            staging_promoted = True
            _advance_journal(
                self.layout, job_id=self.job_id, state="committed", phase="cleanup",
                dataset=dataset, staging=staging, rollback=rollback, backup=backup,
            )
            if not same_file_identity(dataset, staging_identity):
                raise ExportCommitError("committed dataset is unavailable")
            # Keep the committed journal until the task and its parent agree.
            record_published_export(self.database, self.job_id, unlabeled=unlabeled)
            self.report("cleanup", 0, None)
            if same_file_identity(rollback, dataset_identity):
                remove_owned_tree(rollback, expected=dataset_identity, ignore_errors=True)
            try:
                # A committed journal is resolved, so the task-local overlay is no
                # longer needed for recovery.
                self.layout.discard()
                self.database.clear_workspace_metadata(self.job_id)
                release_export_lock(self.database, self.job_id)
            except Exception:
                # The directory switch is final. Keep the claim available for
                # another cleanup attempt instead of marking the export failed.
                logging.getLogger(__name__).warning("Export cleanup deferred for %s", self.job_id, exc_info=True)
            return ExportCommitResult(exported, backup, unlabeled, unlabeled_folder)
        except ExportCommitStopped:
            raise
        except Exception as exc:
            restored = False
            journal_failure: Exception | None = None
            state: str | None = None
            current_journal: CommitJournal | None = None
            if self.layout.commit_journal_path().exists():
                try:
                    current_journal = load_journal(self.layout)
                except CommitJournalError as journal_error:
                    journal_failure = journal_error
            if (
                current_journal is not None
                and current_journal.schema_version == 2
                and current_journal.state in {"declared", "staging", "staged", "backup_verified"}
                and not rollback_created
                and dataset.is_dir()
            ):
                raise ExportCommitError("export directory commit stopped before directory switching") from exc
            try:
                if not dataset.exists() and same_file_identity(rollback, dataset_identity):
                    restored = restore_rollback(dataset, rollback)
            except (DirectoryCommitError, CommitJournalError, OSError):
                pass
            if current_journal is not None:
                try:
                    if staging_promoted:
                        state = "committed"
                    else:
                        restored = restored or (
                            rollback_created and dataset.is_dir()
                            and not rollback.exists() and staging.is_dir()
                        )
                        state = "rolled_back" if restored else "rollback_required"
                    phase: CommitPhase = "cleanup" if state in {"committed", "rolled_back"} else "switching_directories"
                    _advance_journal(
                        self.layout, job_id=self.job_id, state=state, phase=phase,
                        dataset=dataset, staging=staging, rollback=rollback, backup=backup,
                    )
                except (CommitJournalError, OSError) as journal_error:
                    journal_failure = journal_error
            # A failed commit must not leave a full hard-link mirror of the dataset behind;
            # only a rollback that still needs recovery keeps its staging tree for diagnosis.
            if (journal_failure is None and state != "rollback_required"
                    and dataset.is_dir() and same_file_identity(staging, staging_identity)):
                remove_owned_tree(staging, expected=staging_identity, ignore_errors=True)
            if self.database.get_job(self.job_id)["status"] in {"exporting", "committing"}:
                if staging_promoted and journal_failure is None:
                    self.database.mark_interrupted(self.job_id)
                    raise ExportCommitError("directory published, export records require recovery") from exc
                self.database.set_job_status(self.job_id, "failed", current_module_id="export")
            if journal_failure is not None:
                raise ExportCommitError("export rollback journal cannot be persisted") from journal_failure
            raise ExportCommitError("export directory commit failed") from exc

    @staticmethod
    def recover(layout: OverlayLayout) -> str | None:
        """Resolve a persisted module-6 directory switch before new work begins."""
        journal = load_journal(layout)
        if journal is None:
            return None
        if not journal.has_export_paths(layout.dataset_root):
            raise ExportCommitError("Export recovery paths do not belong to this task")
        dataset, staging, rollback = journal.dataset_root, journal.staging_root, journal.rollback_root
        try:
            identities = SwitchIdentity.read(layout.root)
            stage_info = staging.lstat() if staging.exists() else None
            old_info = rollback.lstat() if rollback.exists() else None
            if identities:
                if stage_info:
                    identities.verify(staging, identities.staging)
                if old_info:
                    identities.verify(rollback, identities.original)

            # Until the first rename is journaled a crash must put the original
            # back. A failed second rename may have done that already.
            rolled_back = journal.state in {"prepared", "backup_verified", "rollback_required", "rolled_back"}
            if journal.state == "rollback_created" and dataset.is_dir() and old_info is None:
                rolled_back = bool(stage_info) or bool(identities and directory_id(dataset.lstat()) == identities.original)
            if rolled_back:
                if not dataset.exists() and old_info:
                    restore_rollback(dataset, rollback)
                if not dataset.is_dir() or rollback.exists():
                    raise ExportCommitError("commit recovery has no consistent original directory")
                if identities:
                    identities.verify(dataset, identities.original)
                if stage_info:
                    remove_owned_tree(staging, expected=stage_info)
                state: JournalState = "rolled_back"
            elif journal.state in {"committed", "rollback_created"}:
                if not dataset.exists() and journal.state == "rollback_created" and stage_info:
                    reveal_staging(staging)
                    ExportCommitCoordinator._replace_directory_with_retry(staging, dataset)
                if not dataset.is_dir() or staging.exists():
                    raise ExportCommitError("commit recovery has no consistent published directory")
                if identities:
                    identities.verify(dataset, identities.staging)
                if old_info:
                    remove_owned_tree(rollback, expected=old_info)
                state = "committed"
            else:
                raise ExportCommitError("unknown commit journal state")
            if state != journal.state:
                _advance_journal(
                    layout, job_id=journal.job_id, state=state, phase="cleanup",
                    dataset=dataset, staging=staging, rollback=rollback, backup=journal.backup_zip,
                )
            return state
        except (OSError, ValueError, DirectoryCommitError, CommitJournalError) as exc:
            raise ExportCommitError("export commit recovery failed") from exc
