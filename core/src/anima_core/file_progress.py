"""Per-service progress for file operations. Never used as a recovery checkpoint."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from threading import Lock
from typing import TypeVar

Report = Callable[[str, int, int | None], None]
_T = TypeVar("_T")


def ignore_progress(phase: str, checked: int, total: int | None) -> None:
    pass


class FileProgress:
    """An idle or rejected request cannot clear another request's progress."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._current: dict[str, dict[str, str | int | None]] = {}

    @contextmanager
    def track(self, job_id: str) -> Iterator[Report]:
        current = None

        def report(phase: str, checked: int, total: int | None) -> None:
            nonlocal current
            with self._lock:
                current = {"phase": phase, "checked": checked, "total": total}
                self._current[job_id] = current

        try:
            yield report
        finally:
            with self._lock:
                if current is not None and self._current.get(job_id) is current:
                    del self._current[job_id]

    def snapshot(self, job_id: str) -> dict[str, str | int | None] | None:
        with self._lock:
            current = self._current.get(job_id)
            return current.copy() if current else None


def counted(values: Iterable[_T], report: Report, phase: str, total: int | None = None) -> Iterator[_T]:
    """Report completed iterations, never scheduled or prefetched work."""
    report(phase, 0, total)
    checked = 0
    for item in values:
        yield item
        checked += 1
        if checked % 256 == 0:
            report(phase, checked, total)
    if checked % 256:
        report(phase, checked, total)
