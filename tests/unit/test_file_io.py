"""File work must be bounded even when the consumer, producer or one I/O operation fails."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core/src"))
from anima_core.file_io import map_file_work


class FileWorkTests(unittest.TestCase):
    def test_slow_last_read_does_not_hold_up_the_next_window(self):
        active = peak = yielded = 0
        lock = threading.Lock()
        following = threading.Event()
        owner = threading.get_ident()
        def inputs():
            for n in range(65):
                self.assertEqual(owner, threading.get_ident())
                self.assertLess(n - yielded, 16)
                yield n
        def work(n):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if n == 15:
                    self.assertTrue(following.wait(2), "refill should start before the slow item finishes")
                if n == 16:
                    following.set()
                return n
            finally:
                with lock:
                    active -= 1
        for n in map_file_work(work, inputs(), mixed_sizes=True):
            self.assertEqual(yielded, n)
            yielded += 1
        self.assertEqual((65, 0), (yielded, active))
        self.assertLessEqual(peak, 4)

    def test_failed_initial_writers_do_not_advance_the_producer_to_the_next_window(self):
        reads = []
        def inputs():
            for n in range(32):
                reads.append(n)
                yield n
        def write(n):
            if n == 3:
                raise OSError("writer")
            return n
        with self.assertRaisesRegex(OSError, "writer"):
            list(map_file_work(write, inputs(), mixed_sizes=True))
        self.assertLessEqual(len(reads), 16)

    def test_small_sidecars_finish_the_current_window_before_enumerating_more(self):
        reads = []
        def inputs():
            for n in range(32):
                reads.append(n)
                yield n
        def check(n):
            if n == 15:
                raise OSError("invalid entry")
            return n
        with self.assertRaisesRegex(OSError, "invalid entry"):
            list(map_file_work(check, inputs()))
        self.assertEqual(list(range(16)), reads)

    def test_caller_owned_pool_has_no_outstanding_writes_after_early_exit(self):
        from itertools import product
        for stop, mixed in product(("close", "producer", "writer"), (True, False)):
            with self.subTest(stop=stop, mixed=mixed), ThreadPoolExecutor(max_workers=2) as pool:
                started = threading.Event()
                done = threading.Event()
                def inputs():
                    yield from range(16)
                    if stop == "producer":
                        raise OSError("producer")
                    yield 16
                def work(n):
                    if n == 0:
                        self.assertTrue(started.wait(3))
                        if stop == "writer":
                            raise OSError("writer")
                    if n == 1:
                        started.set()
                        time.sleep(.12)
                        done.set()
                    return n
                stream = map_file_work(work, inputs(), pool=pool, mixed_sizes=mixed)
                if stop == "close":
                    self.assertEqual(0, next(stream))
                    stream.close()
                else:
                    with self.assertRaisesRegex(OSError, stop):
                        list(stream)
                self.assertTrue(done.is_set(), "caller may remove the staging area immediately")
                self.assertEqual(3, pool.submit(int, "3").result())

    def test_trivial_streams_stay_local(self):
        self.assertEqual([], list(map_file_work(int, [])))
        self.assertEqual([threading.get_ident()], list(map_file_work(lambda _: threading.get_ident(), [None])))
