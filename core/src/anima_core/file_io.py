"""Ordered, bounded file work. The producer owns the database and any state transitions."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from itertools import islice
from typing import TypeVar

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")
_MAX_OPERATIONS_IN_FLIGHT = 16
_IO_THREADS = 4


def file_pool() -> ThreadPoolExecutor:
    """Use only with a bounded input window, as executor.map submits eagerly."""
    return ThreadPoolExecutor(max_workers=_IO_THREADS, thread_name_prefix="anima-files")


def map_file_work(
    operation: Callable[[_Item], _Result], items: Iterable[_Item], *, pool: ThreadPoolExecutor | None = None,
    mixed_sizes: bool = False,
) -> Iterator[_Result]:
    """Keep sidecars in fixed windows. Overlap the slow tail for mixed-size file copies."""
    stream = iter(items)
    window = list(islice(stream, _MAX_OPERATIONS_IN_FLIGHT))
    if len(window) <= 1:
        yield from map(operation, window)
        return
    with file_pool() if pool is None else nullcontext(pool) as executor:
        if not mixed_sizes and pool is None:
            # The context joins the writers. Submit each small sidecar window together.
            while window:
                yield from executor.map(operation, window)
                window = list(islice(stream, _MAX_OPERATIONS_IN_FLIGHT))
            return

        pending: deque[Future[_Result]] = deque()
        refill = _MAX_OPERATIONS_IN_FLIGHT // 2 if mixed_sizes else _MAX_OPERATIONS_IN_FLIGHT
        try:
            while window:
                pending.extend(executor.submit(operation, item) for item in window)
                for _ in range(min(refill, len(pending))):
                    yield pending[0].result()
                    pending.popleft()
                window = list(islice(stream, refill))
            while pending:
                yield pending[0].result()
                pending.popleft()
        finally:
            # A failed producer or consumer may remove its temporary directory immediately.
            # A borrowed executor stays alive, so its context cannot provide this guarantee.
            for future in pending:
                future.cancel()
            for future in pending:
                if not future.cancelled():
                    future.exception()
