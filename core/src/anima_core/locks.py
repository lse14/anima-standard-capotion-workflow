from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import re
import stat
import threading
from collections.abc import Iterator, MutableMapping
from functools import wraps
from dataclasses import dataclass
from pathlib import Path
from weakref import WeakValueDictionary

from .contracts import utc_now
from .db import StateDatabase
from .path_safety import PathSafetyError, canonicalize, windows_path_is_within, windows_paths_equal


class DatasetLockError(RuntimeError):
    pass


class DatasetClaimConflict(DatasetLockError):
    def __init__(self, claiming_job_id: str) -> None:
        self.claiming_job_id = claiming_job_id
        super().__init__(f"dataset is claimed by task {claiming_job_id}")


GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
CREATE_NEW = 1
OPEN_EXISTING = 3
FILE_ATTRIBUTE_HIDDEN = 0x2
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


def _lock_path(dataset_root: Path) -> Path:
    information = os.stat(dataset_root, follow_symlinks=False)
    if not information.st_ino:
        raise DatasetLockError(f"cannot obtain a stable Windows file identity for: {dataset_root}")
    identity = f"{information.st_dev}:{information.st_ino}".encode("ascii")
    digest = hashlib.sha256(identity).hexdigest()[:24]
    return dataset_root.parent / f".anima-dataset-{digest}.lock"


def _lock_record(dataset: Path, job_id: str) -> bytes:
    value = {"schemaVersion": 1, "jobId": job_id, "datasetRoot": str(dataset), "acquiredAt": utc_now()}
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _open_windows_lock(path: Path, *, existing: bool) -> int:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    create_file.restype = ctypes.c_void_p
    # Never truncate an unexpected file that appeared after the ownership check.
    disposition = OPEN_EXISTING if existing else CREATE_NEW
    handle = create_file(str(path), GENERIC_READ | GENERIC_WRITE, 0, None, disposition, FILE_ATTRIBUTE_HIDDEN, None)
    if handle in (None, INVALID_HANDLE_VALUE):
        error = ctypes.get_last_error()
        raise DatasetLockError(f"dataset lock is already held or cannot be created: {path} (winerror={error})")
    return int(handle)


def _write_windows_lock(handle: int, payload: bytes) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    set_pointer = kernel32.SetFilePointerEx
    set_pointer.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_uint32]
    set_pointer.restype = ctypes.c_int
    set_end = kernel32.SetEndOfFile
    set_end.argtypes = [ctypes.c_void_p]
    set_end.restype = ctypes.c_int
    write_file = kernel32.WriteFile
    write_file.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    write_file.restype = ctypes.c_int
    flush = kernel32.FlushFileBuffers
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    if not set_pointer(ctypes.c_void_p(handle), 0, None, 0) or not set_end(ctypes.c_void_p(handle)):
        raise DatasetLockError("unable to reset dataset lock metadata")
    buffer = ctypes.create_string_buffer(payload)
    written = ctypes.c_uint32()
    if not write_file(ctypes.c_void_p(handle), buffer, len(payload), ctypes.byref(written), None) or written.value != len(payload):
        raise DatasetLockError("unable to write dataset lock metadata")
    if not flush(ctypes.c_void_p(handle)):
        raise DatasetLockError("unable to flush dataset lock metadata")


def _close_windows_handle(handle: int) -> None:
    if os.name == "nt":
        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(ctypes.c_void_p(handle))


def _remove_dataset_lock_file(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise DatasetLockError(f"cannot remove dataset lock file: {path}") from exc


@dataclass
class DatasetLock:
    database: StateDatabase
    dataset_root: Path
    job_id: str
    lock_path: Path
    handle: int
    released: bool = False
    handle_closed: bool = False

    restore_journal: Path | None = None

    @classmethod
    def acquire(
        cls, database: StateDatabase, dataset_root: str | Path, job_id: str,
        *, restore_journal: Path | None = None,
    ) -> "DatasetLock":
        dataset = canonicalize(dataset_root, must_exist=True, directory=True).value
        path = _lock_path(dataset)
        if os.name != "nt":
            raise DatasetLockError("first release requires Windows lock semantics")
        path, existed = _verified_lock_path(dataset, job_id, str(path), reopen=True)
        handle = _open_windows_lock(path, existing=existed)
        try:
            with database.transaction(immediate=True):
                # An independent retry may own a subdirectory of this dataset.
                # A directory swap would also replace its open workspace.
                for other in database.connection.execute(
                    """SELECT c.dataset_root,c.job_id FROM dataset_claims c JOIN jobs j ON j.job_id=c.job_id
                       WHERE c.job_id<>? AND (j.status NOT IN ('succeeded','succeeded_with_issues')
                       OR j.commit_journal_path IS NOT NULL)""", (job_id,),
                ):
                    root = str(other["dataset_root"])
                    if windows_path_is_within(root, dataset) or windows_path_is_within(dataset, root):
                        raise DatasetClaimConflict(str(other["job_id"]))
                if restore_journal is not None:
                    reserved = database.connection.execute(
                        """UPDATE jobs SET commit_journal_path=? WHERE job_id=?
                           AND dataset_root=? COLLATE WIN_ORDINAL_NOCASE
                           AND status IN ('succeeded','succeeded_with_issues')
                           AND overlay_root IS NULL AND commit_journal_path IS NULL""",
                        (str(restore_journal), job_id, str(dataset)),
                    )
                    if reserved.rowcount != 1:
                        raise DatasetLockError("task is still committing or restoring annotations")
                existing = database.connection.execute(
                    "SELECT job_id FROM dataset_claims WHERE dataset_root=?", (str(dataset),)
                ).fetchone()
                if existing is not None and existing["job_id"] != job_id:
                    raise DatasetClaimConflict(str(existing["job_id"]))
                if existing is None:
                    database.connection.execute(
                        """INSERT INTO dataset_claims(
                               dataset_root,dataset_root_key,job_id,lock_path,acquired_at
                           ) VALUES (?,?,?,?,?)""",
                        (str(dataset), str(dataset), job_id, str(path), utc_now()),
                    )
                else:
                    database.connection.execute(
                        """UPDATE dataset_claims SET dataset_root=?,dataset_root_key=?,lock_path=?,acquired_at=?
                           WHERE dataset_root=? AND job_id=?""",
                        (str(dataset), str(dataset), str(path), utc_now(), str(dataset), job_id),
                    )
                if not existed:
                    _write_windows_lock(handle, _lock_record(dataset, job_id))
        except Exception:
            _close_windows_handle(handle)
            if not existed:
                _remove_dataset_lock_file(path)
            raise
        return cls(database, dataset, job_id, path, handle, restore_journal=restore_journal)

    @classmethod
    def reopen_restore(
        cls, database: StateDatabase, dataset: Path, job_id: str, journal_path: Path,
    ) -> "DatasetLock":
        # The original lock name follows the pre-swap file ID. The dataset
        # itself can be absent, or already have the staging directory's ID.
        row = database.connection.execute(
            """SELECT c.lock_path FROM dataset_claims c JOIN jobs j ON j.job_id=c.job_id
               WHERE c.job_id=? AND c.dataset_root=? AND j.commit_journal_path=?""",
            (job_id, str(dataset), str(journal_path)),
        ).fetchone()
        if row is None:
            raise DatasetLockError("annotation restore has no matching dataset claim")
        path, exists = _verified_lock_path(dataset, job_id, row["lock_path"], reopen=True)
        handle = _open_windows_lock(path, existing=exists)
        if not exists:
            try:
                _write_windows_lock(handle, _lock_record(dataset, job_id))
            except Exception:
                _close_windows_handle(handle)
                raise
        return cls(database, dataset, job_id, path, handle, restore_journal=journal_path)

    def release(self, *, recovery_complete: bool) -> None:
        if self.released:
            return
        if not recovery_complete:
            raise DatasetLockError("dataset lock cannot be released before recovery is complete")
        if not self.handle_closed:
            _close_windows_handle(self.handle)
            self.handle_closed = True
        remove_stale_claim_file(self.dataset_root, self.job_id, str(self.lock_path))
        with self.database.transaction(immediate=True):
            if self.restore_journal is not None:
                cleared = self.database.connection.execute(
                    "UPDATE jobs SET commit_journal_path=NULL WHERE job_id=? AND commit_journal_path=?",
                    (self.job_id, str(self.restore_journal)),
                )
                if cleared.rowcount != 1:
                    raise DatasetLockError("annotation restore changed before release")
            self.database.connection.execute(
                "DELETE FROM dataset_claims WHERE dataset_root=? AND job_id=?",
                (str(self.dataset_root), self.job_id),
            )
        self.released = True

    def __enter__(self) -> "DatasetLock":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self.release(recovery_complete=True)
            return
        self.close_for_recovery()

    def close_for_recovery(self) -> None:
        """Retain the durable claim until startup can verify the pending journal."""
        if not self.handle_closed:
            _close_windows_handle(self.handle)
            self.handle_closed = True
        self.released = True



# A worker thread can finish a task that was prepared by a request thread.
# Keep the handle and its SQLite connection with the original service, while
# allowing the commit path to release exactly that owner. Restores are scoped
# context managers and are never registered here.
_handoff_guard = threading.RLock()
_owners: WeakValueDictionary[tuple[Path, str], RetainedDatasetLocks] = WeakValueDictionary()


def serialized_handoff(method):
    """Serialize short ownership transfers, never model, directory or backup work."""
    @wraps(method)
    def guarded(*args, **kwargs):
        with _handoff_guard:
            return method(*args, **kwargs)
    return guarded


class RetainedDatasetLocks(MutableMapping[str, DatasetLock]):
    def __init__(self) -> None:
        self._locks: dict[str, DatasetLock] = {}

    def __getitem__(self, key: str) -> DatasetLock:
        return self._locks[key]

    def __setitem__(self, key: str, lock: DatasetLock) -> None:
        with _handoff_guard:
            if key != lock.job_id or lock.restore_journal is not None or lock.released:
                raise DatasetLockError("invalid workspace lock ownership")
            identity = (lock.database.path, key)
            if identity in _owners or key in self._locks:
                raise DatasetLockError("workspace already owns a dataset lock")
            self._locks[key] = lock
            _owners[identity] = self

    def __delitem__(self, key: str) -> None:
        with _handoff_guard:
            lock = self._locks.pop(key)
            _owners.pop((lock.database.path, key), None)

    def __iter__(self) -> Iterator[str]:
        return iter(self._locks)

    def __len__(self) -> int:
        return len(self._locks)

    @staticmethod
    @serialized_handoff
    def owner_for(database_path: str | Path, job_id: str) -> RetainedDatasetLocks | None:
        return _owners.get((Path(database_path).expanduser().resolve(), job_id))

    @serialized_handoff
    def reopen(self, database: StateDatabase, job_id: str, dataset_root: str | Path) -> bool:
        """Hold the same OS lock before touching recovered work, including manual recommit."""
        dataset = canonicalize(dataset_root, must_exist=True, directory=True).value
        expected = _lock_path(dataset)
        owner = _owners.get((database.path, job_id))
        if owner is not None:
            lock = owner[job_id]
            if (lock.handle_closed or lock.released or not windows_paths_equal(lock.dataset_root, dataset)
                    or not windows_paths_equal(lock.lock_path, expected)):
                raise DatasetLockError("live dataset lock no longer matches the workspace")
            return False
        claim = database.connection.execute(
            "SELECT dataset_root,lock_path FROM dataset_claims WHERE job_id=?", (job_id,)
        ).fetchone()
        if claim is not None and (
            not windows_paths_equal(claim["dataset_root"], dataset)
            or not windows_paths_equal(claim["lock_path"], expected)
        ):
            raise DatasetLockError("stored dataset lock no longer matches the workspace")
        retained = StateDatabase.open(database.path)
        try:
            self[job_id] = DatasetLock.acquire(retained, dataset, job_id)
        except Exception:
            retained.close()
            raise
        return True

    @serialized_handoff
    def park(self, job_id: str) -> None:
        """Close only the live handle, keeping a restartable claim on disk."""
        lock = self.get(job_id)
        if lock is None:
            return
        lock.close_for_recovery()
        lock.database.close()
        del self[job_id]

    @serialized_handoff
    def park_stopped(self, running: set[str]) -> None:
        for job_id in tuple(self):
            if job_id not in running:
                self.park(job_id)

    def release(self, job_id: str) -> None:
        with _handoff_guard:
            lock = self._locks[job_id]
            lock.release(recovery_complete=True)
            lock.database.close()
            del self[job_id]

    def close(self) -> None:
        with _handoff_guard:
            for job_id in tuple(self):
                self.release(job_id)


def _verified_lock_path(
    dataset: str | Path, job_id: str, raw_path: str, *, reopen: bool = False,
) -> tuple[Path, bool]:
    try:
        path = canonicalize(raw_path, must_exist=False, directory=False).value
        exists = path.exists()
        # A missing stale lock needs no deletion. For recovery we may need
        # to re-create it, so its name and directory must still be valid.
        if exists or reopen:
            if (not windows_paths_equal(path.parent, Path(dataset).parent)
                    or not re.fullmatch(r"\.anima-dataset-[0-9a-f]{24}\.lock", path.name)):
                raise DatasetLockError("dataset lock path is invalid")
        if not exists:
            return path, False
        with path.open("rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise DatasetLockError("dataset lock must be an independent regular file")
            data = handle.read(8193)
        if len(data) > 8192:
            raise DatasetLockError("dataset lock record is too large")
        payload = json.loads(data)
        if (not isinstance(payload, dict) or payload.get("jobId") != job_id
                or not isinstance(payload.get("datasetRoot"), str)
                or not windows_paths_equal(payload["datasetRoot"], dataset)):
            raise DatasetLockError("dataset lock belongs to another task")
    except (PathSafetyError, ValueError, TypeError, OSError, RecursionError) as exc:
        raise DatasetLockError("cannot verify the dataset lock") from exc
    return path, True


def remove_stale_claim_file(dataset: str | Path, job_id: str, raw_path: str) -> None:
    """Never unlink an arbitrary path from a damaged or mismatched database row."""
    path, exists = _verified_lock_path(dataset, job_id, raw_path)
    if exists:
        _remove_dataset_lock_file(path)


def _release_completed(database: StateDatabase, job_id: str, *, after_export: bool) -> bool:
    job = database.get_job(job_id)
    if job["status"] not in {"succeeded", "succeeded_with_issues"}:
        raise DatasetLockError("only a completed task can release its dataset lock")
    if job["commit_journal_path"] and not job["overlay_root"]:
        raise DatasetLockError("cannot release a dataset during annotation restore")
    if after_export and (job["overlay_root"] is not None or job["commit_journal_path"] is not None):
        raise DatasetLockError("cannot release the workspace before export cleanup")

    owner = _owners.get((database.path, job_id))
    if owner is not None:
        owner.release(job_id)
        return True
    # A successful recommit may be the first operation after a restart.
    with database.transaction(immediate=True):
        claim = database.connection.execute(
            """SELECT c.lock_path,c.dataset_root FROM dataset_claims c JOIN jobs j ON j.job_id=c.job_id
               WHERE c.job_id=? AND j.status IN ('succeeded','succeeded_with_issues')
                 AND (j.commit_journal_path IS NULL OR j.overlay_root IS NOT NULL)""",
            (job_id,),
        ).fetchone()
        if claim is None:
            return False
        if not windows_paths_equal(claim["dataset_root"], job["dataset_root"]):
            raise DatasetLockError("task dataset and its claim disagree")
        remove_stale_claim_file(claim["dataset_root"], job_id, claim["lock_path"])
        database.release_dataset_claim(job_id)
    return True


def sweep_completed_claims(database: StateDatabase) -> int:
    """Reconcile durable claims with verified lock files before dropping either."""
    count = 0
    after = ""
    while rows := database.connection.execute(
        """SELECT c.job_id FROM dataset_claims c JOIN jobs j ON c.job_id=j.job_id
           WHERE c.job_id>? AND j.status IN ('succeeded','succeeded_with_issues')
             AND (j.commit_journal_path IS NULL OR j.overlay_root IS NOT NULL)
           ORDER BY c.job_id LIMIT 200""", (after,),
    ).fetchall():
        for row in rows:
            after = row["job_id"]
            try:
                with _handoff_guard:
                    count += _release_completed(database, after, after_export=False)
            except (DatasetLockError, KeyError, OSError, ValueError):
                logging.getLogger(__name__).exception("retained unresolved dataset lock for task %s", after)
    return count


@serialized_handoff
def release_previous_claim(database: StateDatabase, dataset: Path) -> None:
    claim = database.connection.execute(
        """SELECT c.job_id FROM dataset_claims c JOIN jobs j ON j.job_id=c.job_id
           WHERE c.dataset_root=? AND j.commit_journal_path IS NULL
           AND j.status IN ('succeeded','succeeded_with_issues')""",
        (str(dataset),),
    ).fetchone()
    if claim is not None:
        _release_completed(database, claim["job_id"], after_export=False)


@serialized_handoff
def release_export_lock(database: StateDatabase, job_id: str) -> bool:
    return _release_completed(database, job_id, after_export=True)


@serialized_handoff
def release_completed_dataset_lock(
    locks: MutableMapping[str, DatasetLock],
    database_path: str | Path,
    job_id: str,
) -> bool:
    """Hand off a completed task for history deletion or a new operation."""
    lock = locks.get(job_id)
    if lock is not None and not isinstance(locks, RetainedDatasetLocks):
        if lock.database.get_job(job_id)["status"] not in {"succeeded", "succeeded_with_issues"}:
            raise DatasetLockError("only a completed task can release its lock for history deletion")
        lock.release(recovery_complete=True)
        lock.database.close()
        del locks[job_id]
        return True
    database = StateDatabase.open(database_path)
    try:
        return _release_completed(database, job_id, after_export=False)
    finally:
        database.close()
