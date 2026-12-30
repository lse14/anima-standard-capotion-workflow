"""Short-lived, read-only image readers. Job state stays in the calling process."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from multiprocessing.connection import wait
from typing import TypeVar

_T = TypeVar("_T")
_R = TypeVar("_R")
_POOL_SLOT = threading.BoundedSemaphore(1)
_pixel_gate = None


def _available_bytes() -> int:
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                            ("remaining", ctypes.c_uint64 * 5)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.available
        else:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    return 0


def scan_limits(count: int) -> tuple[int, int]:
    """Leave a CPU free and cap the shared pixel budget at a quarter of available RAM."""
    if (count < 512 or mp.current_process().daemon
            or getattr(sys.modules.get("__main__"), "__file__", "") == "<stdin>"):
        return 1, 0
    free = _available_bytes()
    workers = min(4, (os.cpu_count() or 1) - 1, free // (1 << 30))
    return max(1, workers), max(1, min(96_000_000, free // (4 * 16)))


@contextmanager
def reserve_pixels(pixels: int) -> Iterator[None]:
    if _pixel_gate is None:
        yield
        return
    condition, available, limit = _pixel_gate
    requested = min(limit, pixels)  # Oversized decodes run alone, subject to Pillow's own limit.
    with condition:
        condition.wait_for(lambda: available.value >= requested)
        available.value -= requested
    try:
        yield
    finally:
        with condition:
            available.value += requested
            condition.notify_all()


def _reader(pipe, operation, gate) -> None:
    global _pixel_gate
    _pixel_gate = gate
    with pipe:
        while True:
            try:
                item = pipe.recv()
            except EOFError:
                return
            try:
                result = operation(item)
            except Exception as exc:
                pipe.send((False, exc))
                return
            pipe.send((True, result))
            del result


def ordered_scan(
    operation: Callable[[_T], _R], groups: Iterable[_T], workers: int, pixels: int,
    check_cancel: Callable[[], None], *, timeout: float = 180.0,
) -> Iterator[_R]:
    """Keep at most two groups per reader, including any waiting for an earlier result."""
    if not _POOL_SLOT.acquire(blocking=False):
        for group in groups:
            check_cancel()
            yield operation(group)
        return
    readers = {}
    completed = False
    try:
        context = mp.get_context("spawn")
        gate = (context.Condition(), context.RawValue("q", pixels), pixels)
        for _ in range(workers):
            check_cancel()
            parent, child = context.Pipe()
            reader = context.Process(target=_reader, args=(child, operation, gate), daemon=True)
            try:
                reader.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            readers[parent] = reader

        stream = iter(groups)
        idle = list(readers)
        active = {}
        ready = {}
        sent = received = 0
        exhausted = False
        while True:
            check_cancel()
            while idle and not exhausted and sent - received < workers * 2:
                try:
                    group = next(stream)
                except StopIteration:
                    exhausted = True
                    break
                pipe = idle.pop()
                pipe.send(group)
                active[pipe] = sent, time.monotonic()
                sent += 1
            if received in ready:
                yield ready.pop(received)
                received += 1
                continue
            if not active:
                completed = True
                return
            if any(time.monotonic() - started > timeout for _, started in active.values()):
                raise TimeoutError("preflight image reader timed out")
            for pipe in wait(active, timeout=0.1):
                index, _ = active.pop(pipe)
                try:
                    ok, result = pipe.recv()
                except (EOFError, OSError) as exc:
                    raise RuntimeError("preflight image reader exited unexpectedly") from exc
                if not ok:
                    raise result
                ready[index] = result
                idle.append(pipe)
    finally:
        try:
            for pipe, reader in readers.items():
                pipe.close()
                if not completed and reader.is_alive():
                    reader.terminate()
            for reader in readers.values():
                reader.join(timeout=0.5)
                if reader.is_alive():
                    reader.kill()
                    reader.join(timeout=0.5)
                if not reader.is_alive():
                    reader.close()
        finally:
            _POOL_SLOT.release()
