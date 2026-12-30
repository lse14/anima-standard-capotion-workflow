"""Confirmed, fail-closed recovery for interrupted pre-swap Export commits."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import threading
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .annotation_backup import AnnotationBackupError, BackupScope, BackupScopeError, verify_backup
from .commit_journal import CommitJournal, CommitJournalError, classify_export_recovery, load as load_commit_journal
from .contracts import canonical_json, sha256_json
from .db import StateDatabase
from .directory_commit import DirectoryCommitError, SwitchIdentity
from .file_progress import FileProgress
from .export_commit import ExportCommitCoordinator, ExportCommitError, export_settings
from .locks import DatasetLockError, RetainedDatasetLocks
from .overlay import OverlayLayout
from .workspace_cleanup import remove_owned_tree
from .path_safety import canonicalize, sha256_file


class ExportRecommitError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RecommitInventory:
    path: str
    fileCount: int
    directoryCount: int
    apparentBytes: int
    errorCount: int
    skippedCount: int
    truncated: bool
    exitCode: int
    exists: bool
    type: str
    digest: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "exists": self.exists,
            "type": self.type,
            "fileCount": self.fileCount,
            "directoryCount": self.directoryCount,
            "apparentBytes": self.apparentBytes,
            "errorCount": self.errorCount,
            "skippedCount": self.skippedCount,
            "truncated": self.truncated,
            "exitCode": self.exitCode,
        }


def _is_reparse_stat(value: os.stat_result) -> bool:
    attributes = getattr(value, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return stat.S_ISLNK(value.st_mode) or bool(attributes & reparse_flag)


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _path_identity(path: Path) -> tuple[int, ...] | None:
    try:
        return _identity(path.lstat())
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ExportRecommitError("inventory_unsafe", "cannot identify a cleanup path") from exc


def _scan_inventory(root: Path, *, max_entries: int) -> RecommitInventory:
    path = str(root)
    try:
        root_stat = os.lstat(root)
    except FileNotFoundError:
        return RecommitInventory(path, 0, 0, 0, 0, 0, False, 0, False, "missing")
    except OSError:
        return RecommitInventory(path, 0, 0, 0, 1, 1, False, 1, False, "unreadable")
    if _is_reparse_stat(root_stat):
        return RecommitInventory(path, 0, 0, 0, 1, 1, False, 1, True, "reparse_point")
    if not stat.S_ISDIR(root_stat.st_mode):
        size = int(root_stat.st_size) if stat.S_ISREG(root_stat.st_mode) else 0
        return RecommitInventory(path, int(stat.S_ISREG(root_stat.st_mode)), 0, size, 1, 1, False, 1, True, "file")

    files = directories = apparent_bytes = errors = skipped = 0
    truncated = False
    seen = 1
    stack = [(root, root_stat)]
    digest = hashlib.sha256()

    # Spool fixed-size fingerprints to a temporary database. Directory order is
    # unspecified and a flat stage can contain hundreds of thousands of files.
    with closing(sqlite3.connect("")) as spool:
        spool.execute("CREATE TABLE inventory(digest BLOB PRIMARY KEY) WITHOUT ROWID")

        def record(name: str, info: os.stat_result, content: str | None = None) -> None:
            data = canonical_json([name, _identity(info), content]).encode("utf-8")
            spool.execute("INSERT INTO inventory VALUES (?)", (hashlib.sha256(data).digest(),))

        while stack and not truncated:
            current, original = stack.pop()
            try:
                if not os.path.samestat(original, current.lstat()):
                    raise OSError("inventory directory changed")
                directories += 1
                record(str(current), original)
                with os.scandir(current) as entries:
                    for entry in entries:
                        if seen >= max_entries:
                            truncated = True
                            break
                        seen += 1
                        try:
                            info = os.lstat(entry.path)
                            if _is_reparse_stat(info):
                                errors += 1
                                skipped += 1
                            elif stat.S_ISDIR(info.st_mode):
                                stack.append((Path(entry.path), info))
                            elif stat.S_ISREG(info.st_mode):
                                # Mirrored images are hard links to the original dataset.
                                # Hash unique files that would otherwise be lost on cleanup.
                                content = sha256_file(entry.path) if info.st_nlink == 1 else None
                                record(entry.path, info, content)
                                files += 1
                                apparent_bytes += info.st_size
                            else:
                                skipped += 1
                        except OSError:
                            errors += 1
                            skipped += 1
                if _identity(current.lstat()) != _identity(original):
                    raise OSError("inventory directory changed")
            except OSError:
                errors += 1
                skipped += 1
        for (value,) in spool.execute("SELECT digest FROM inventory ORDER BY digest"):
            digest.update(value)
    exit_code = 0 if errors == 0 and skipped == 0 and not truncated else 1
    return RecommitInventory(
        path, files, directories, apparent_bytes, errors, skipped,
        truncated, exit_code, True, "directory", digest.hexdigest(),
    )


@dataclass(frozen=True)
class _RecommitContext:
    job_id: str
    dataset: Path
    layout: OverlayLayout
    journal: CommitJournal
    format_value: str
    ocr_enabled: bool
    moss_enabled: bool


class ExportRecommitService:
    def __init__(
        self, database_path: str | Path, *, max_inventory_entries: int = 2_000_000,
        file_progress: FileProgress | None = None,
    ) -> None:
        self.file_progress = file_progress or FileProgress()
        if type(max_inventory_entries) is not int or max_inventory_entries < 1:
            raise ValueError("max_inventory_entries must be a positive integer")
        self.database_path = Path(database_path)
        self.max_inventory_entries = max_inventory_entries
        self._active_lock = threading.Lock()
        self._active_jobs: set[str] = set()

    def _context(self, database: StateDatabase, job_id: str) -> _RecommitContext:
        job = database.get_job(job_id)
        if (
            job["status"] != "interrupted"
            or job["current_module_id"] != "export"
            or database.module_summary(job_id, "export")["status"] != "completed"
        ):
            raise ExportRecommitError("not_recommittable", "job is not an interrupted completed Export")
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root:
            raise ExportRecommitError("overlay_unavailable", "job has no Export recovery overlay")
        try:
            layout = OverlayLayout.open_existing(overlay_root, job_id)
            journal = load_commit_journal(layout)
        except Exception as exc:
            raise ExportRecommitError("journal_invalid", "Export recovery journal is invalid") from exc
        if journal is None or classify_export_recovery(journal) != "manual_recommit":
            raise ExportRecommitError("not_recommittable", "Export journal does not require manual recommit")
        # During a directory swap the formal dataset can be temporarily absent;
        # the authenticated journal still provides the recovery identity.
        dataset = canonicalize(str(job["dataset_root"]), must_exist=False, directory=True).value
        if not journal.has_export_paths(dataset):
            raise ExportRecommitError("invalid_stage_path", "journal stage path does not match the task")
        try:
            identities = SwitchIdentity.read(layout.root)
            if identities:
                identities.verify(dataset, identities.original)
                if journal.staging_root.exists():
                    identities.verify(journal.staging_root, identities.staging)
        except (DirectoryCommitError, ValueError, OSError) as exc:
            raise ExportRecommitError("inventory_unsafe", "Export directory identity changed") from exc
        try:
            format_value, ocr_enabled, moss_enabled = export_settings(job)
        except ExportCommitError as exc:
            raise ExportRecommitError("config_invalid", "frozen Export configuration is invalid") from exc
        return _RecommitContext(job_id, dataset, layout, journal, format_value, ocr_enabled, moss_enabled)

    @staticmethod
    def _overlay_state(
        database: StateDatabase, context: _RecommitContext,
    ) -> dict[str, object]:
        coordinator = ExportCommitCoordinator(database, context.layout, job_id=context.job_id)
        # Preserve the canonical JSON list hash without retaining the records.
        digest = hashlib.sha256(b"[")
        count = 0

        def add(record: dict[str, object]) -> None:
            nonlocal count
            if count:
                digest.update(b",")
            digest.update(canonical_json(record).encode("utf-8"))
            count += 1

        try:
            for annotation_key, artifacts in coordinator._artifacts(context.format_value):
                for kind, (relative_path, expected_digest) in sorted(artifacts.items()):
                    source = context.layout.resolve_prepared(relative_path)
                    actual_digest = sha256_file(source) if source.is_file() else None
                    if actual_digest != expected_digest:
                        raise ExportCommitError("verified Export artifact changed")
                    add({"annotationKey": annotation_key, "kind": kind,
                         "relativePath": relative_path, "sha256": actual_digest})
            for enabled, kind, iterator in (
                (context.ocr_enabled, "ocr", coordinator._overlay_ocr_sidecars),
                (context.moss_enabled, "moss", coordinator._overlay_moss_sidecars),
            ):
                if enabled:
                    for relative_image_path, raw in iterator():
                        add({"relativeImagePath": relative_image_path, "kind": kind,
                             "sha256": hashlib.sha256(raw).hexdigest()})
        except Exception:
            return {
                "path": str(context.layout.root), "artifactsValid": False,
                "artifactCount": count, "artifactFingerprint": None,
            }
        digest.update(b"]")
        return {
            "path": str(context.layout.root), "artifactsValid": True,
            "artifactCount": count, "artifactFingerprint": digest.hexdigest(),
        }

    @staticmethod
    def _backup_state(path: Path, scope: BackupScope) -> dict[str, object]:
        partial = path.with_suffix(path.suffix + ".partial")
        target_exists = path.exists() or path.is_symlink()
        partial_exists = partial.exists() or partial.is_symlink()
        cleanup_safe = True
        valid = False
        if target_exists:
            try:
                target_stat = os.lstat(path)
                cleanup_safe = stat.S_ISREG(target_stat.st_mode) and not _is_reparse_stat(target_stat)
                if cleanup_safe:
                    verify_backup(path, scope=scope)
                    valid = True
            except BackupScopeError:
                cleanup_safe = False
            except (OSError, AnnotationBackupError):
                valid = False
        if partial_exists:
            try:
                partial_stat = os.lstat(partial)
                cleanup_safe = cleanup_safe and stat.S_ISREG(partial_stat.st_mode) and not _is_reparse_stat(partial_stat)
            except OSError:
                cleanup_safe = False
        if valid and partial_exists:
            state = "valid_with_partial"
        elif valid:
            state = "valid"
        elif target_exists:
            state = "invalid"
        elif partial_exists:
            state = "partial"
        else:
            state = "missing"
        return {
            "path": str(path),
            "state": state,
            "partialPath": str(partial),
            "partialExists": partial_exists,
            "cleanupSafe": cleanup_safe,
        }

    def _build_preview(
        self, database: StateDatabase, job_id: str, *, persist_child_baselines: bool = False,
    ) -> dict[str, object]:
        context = self._context(database, job_id)
        # Replay committed child results oldest first only on a confirmed retry.
        if persist_child_baselines:
            for child in reversed(database.repair_children(job_id)):
                if child["status"] in {"succeeded", "succeeded_with_issues"}:
                    database.update_repair_parent_baselines(str(child["job_id"]))
        backup_path = context.journal.backup_zip
        partial = backup_path.with_suffix(backup_path.suffix + ".partial")
        identities = (_path_identity(context.journal.staging_root), _path_identity(backup_path), _path_identity(partial))
        inventory = _scan_inventory(
            context.journal.staging_root,
            max_entries=self.max_inventory_entries,
        )
        coordinator = ExportCommitCoordinator(database, context.layout, job_id=job_id)
        try:
            coordinator._verify_baseline(context.dataset)
            baseline_matches = True
        except Exception:
            baseline_matches = False
        overlay = self._overlay_state(database, context)
        backup = self._backup_state(context.journal.backup_zip, coordinator.backup_scope())
        rollback_exists = context.journal.rollback_root.exists() or context.journal.rollback_root.is_symlink()
        stage_safe = (
            inventory.type in {"directory", "missing"}
            and inventory.errorCount == 0
            and inventory.skippedCount == 0
            and not inventory.truncated
            and inventory.exitCode == 0
        )
        safe = (
            stage_safe
            and baseline_matches
            and bool(overlay["artifactsValid"])
            and not rollback_exists
            and bool(backup["cleanupSafe"])
            and identities == (_path_identity(context.journal.staging_root), _path_identity(backup_path), _path_identity(partial))
        )
        preview: dict[str, object] = {
            "jobId": job_id,
            "recoveryKind": "export_recommit",
            "journalSchemaVersion": context.journal.schema_version,
            "journalState": context.journal.state,
            "journalPhase": context.journal.phase,
            "journalUpdatedAt": context.journal.updated_at,
            "stage": inventory.to_dict(),
            "dataset": {"path": str(context.dataset), "baselineMatches": baseline_matches},
            "overlay": overlay,
            "rollback": {"path": str(context.journal.rollback_root), "exists": rollback_exists},
            "backup": backup,
            "safeToRecommit": safe,
        }
        preview["inventoryFingerprint"] = sha256_json([preview, inventory.digest, identities])
        return preview

    def preview(self, job_id: str) -> dict[str, object]:
        database = StateDatabase.open(self.database_path)
        try:
            return self._build_preview(database, job_id)
        finally:
            database.close()

    @staticmethod
    def _remove_confirmed_file(path: Path, expected: tuple[int, ...] | None) -> None:
        value = os.lstat(path)
        if _identity(value) != expected or not stat.S_ISREG(value.st_mode) or _is_reparse_stat(value):
            raise ExportRecommitError("cleanup_unsafe", "backup cleanup target is not a regular file")
        path.unlink()

    def recommit(
        self,
        job_id: str,
        *,
        confirmed: bool,
        inventory_fingerprint: str,
    ) -> dict[str, object]:
        if not confirmed:
            raise ExportRecommitError("confirmation_required", "explicit recommit confirmation is required")
        if not isinstance(inventory_fingerprint, str) or len(inventory_fingerprint) != 64:
            raise ExportRecommitError("fingerprint_invalid", "inventory fingerprint is invalid")
        with self._active_lock:
            if job_id in self._active_jobs:
                raise ExportRecommitError("recommit_active", "Export recommit is already running")
            self._active_jobs.add(job_id)
        try:
            current = self.preview(job_id)
            if current["inventoryFingerprint"] != inventory_fingerprint:
                raise ExportRecommitError("fingerprint_conflict", "inventory fingerprint changed before recommit")
            if not current["safeToRecommit"]:
                raise ExportRecommitError("inventory_unsafe", "recommit inventory is incomplete or unsafe")

            locks = RetainedDatasetLocks()
            database = StateDatabase.open(self.database_path)
            try:
                context = self._context(database, job_id)
                try:
                    locks.reopen(database, job_id, context.dataset)
                except (DatasetLockError, OSError, ValueError) as exc:
                    raise ExportRecommitError("recommit_active", f"cannot lock workspace for recommit. {exc}") from exc
                stage = context.journal.staging_root
                backup = context.journal.backup_zip
                stage_id = _path_identity(stage)
                backup_id = _path_identity(backup)
                partial_id = _path_identity(backup.with_suffix(backup.suffix + ".partial"))
                final_check = self._build_preview(database, job_id, persist_child_baselines=True)
                if final_check["inventoryFingerprint"] != inventory_fingerprint:
                    raise ExportRecommitError("fingerprint_conflict", "inventory fingerprint changed before cleanup")
                if _path_identity(stage) != stage_id:
                    raise ExportRecommitError("fingerprint_conflict", "stage fingerprint changed before cleanup")
                if stage_id is not None:
                    stage_stat = os.lstat(stage)
                    if _identity(stage_stat) != stage_id or not stat.S_ISDIR(stage_stat.st_mode) or _is_reparse_stat(stage_stat):
                        raise ExportRecommitError("stage_cleanup_unsafe", "confirmed Export stage is no longer a safe directory")
                    remove_owned_tree(stage, expected=stage_stat)
                    if stage.exists():
                        raise ExportRecommitError("stage_cleanup_failed", "confirmed Export stage could not be removed")

                backup_state = final_check["backup"]
                assert isinstance(backup_state, dict)
                state = str(backup_state["state"])
                partial = Path(str(backup_state["partialPath"]))
                if state == "invalid":
                    self._remove_confirmed_file(backup, backup_id)
                if bool(backup_state["partialExists"]):
                    self._remove_confirmed_file(partial, partial_id)
                reuse_backup = state in {"valid", "valid_with_partial"}

                database.set_job_status(
                    job_id, "exporting", current_module_id="export", resume_status=None,
                )
                try:
                    with self.file_progress.track(job_id) as report:
                        result = ExportCommitCoordinator(
                            database, context.layout, job_id=job_id, report=report,
                        ).commit_task(reuse_verified_backup=reuse_backup)
                except (AnnotationBackupError, ExportCommitError, CommitJournalError, OSError) as exc:
                    raise ExportRecommitError("recommit_failed", str(exc)) from exc
                status = str(database.get_job(job_id)["status"])
                return {
                    "jobId": job_id,
                    "status": status,
                    "exported": result.exported,
                    "unlabeled": result.unlabeled,
                    "unlabeledFolder": result.unlabeledFolder,
                    "backupZip": str(result.backupZip),
                }
            finally:
                locks.park(job_id)
                database.close()
        finally:
            with self._active_lock:
                self._active_jobs.discard(job_id)
