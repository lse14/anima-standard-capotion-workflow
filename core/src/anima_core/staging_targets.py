"""Exact staging omissions with a disk-backed index independent of the job database."""
from __future__ import annotations

import sqlite3
from collections.abc import Iterable

from .path_safety import safe_relative_path


class TargetMismatch(RuntimeError):
    pass


class StagingTargets:
    """Each key replaces both business suffixes. Every omission needs a matching publication."""

    def __init__(self, keys: Iterable[str]):
        self._keys = keys

    def __enter__(self) -> StagingTargets:
        self._db = sqlite3.connect("")
        try:
            self._db.execute("PRAGMA cache_size=-2048")
            self._db.execute("CREATE TABLE targets(name TEXT PRIMARY KEY) WITHOUT ROWID")
            self._db.executemany(
                "INSERT INTO targets VALUES (?)", ((safe_relative_path(key),) for key in self._keys),
            )
            self.total = self._db.total_changes
        except sqlite3.IntegrityError as exc:
            self._db.close()
            raise TargetMismatch("duplicate annotation in staging targets") from exc
        except BaseException:
            self._db.close()
            raise
        return self

    def replaces(self, relative: str) -> bool:
        key, _, suffix = relative.rpartition(".")
        # Prefer a redundant link to dropping any unrelated file, including
        # a different spelling on a case-sensitive Windows directory.
        if suffix not in {"json", "txt"}:
            return False
        return self._db.execute("SELECT 1 FROM targets WHERE name=?", (key,)).fetchone() is not None

    def consume(self, key: str) -> None:
        changed = self._db.execute("DELETE FROM targets WHERE name=?", (safe_relative_path(key),))
        if changed.rowcount != 1:
            raise TargetMismatch("staging received an unexpected or repeated annotation")

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None and self._db.execute("SELECT 1 FROM targets LIMIT 1").fetchone():
                raise TargetMismatch("not all planned annotations reached staging")
        finally:
            self._db.close()
