"""Cooperative GPU admission. Never sleep inside a transaction or hold new leases while cooling."""
from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections.abc import Callable

from .db import StateDatabase
from .file_progress import FileProgress
from .scheduler import BoundedScheduler


def read_temperature() -> float | None:
    """Use the hottest reported GPU. Some drivers return fractional degrees."""
    executable = "nvidia-smi"
    if os.name == "nt":
        executable = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
    try:
        result = subprocess.run(
            [executable, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        values = [float(line) for line in result.stdout.splitlines() if line.strip()]
        if result.returncode == 0 and values and all(0 < t < 150 for t in values):
            return max(values)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def needs_gpu_slot(module: str, section: object, *, runtime: str | None = None) -> bool:
    if module == "ocr":
        return runtime == "ocr-paddle-gpu"
    if isinstance(section, dict):
        if module == "caption":
            return section.get("inputTxtMode") == "nl" or section.get("taggerFallbackOnMissingTxt") is True
        if module == "dropout":
            quality = section.get("quality")
            return (isinstance(quality, dict) and quality.get("enabled") is True
                    and quality.get("device") in {"auto", "cuda"})
    return False


class GpuGuard:
    """One candidate model at a time per pipeline service, including across jobs."""

    def __init__(
        self, *, probe: Callable[[], float | None] = read_temperature,
        clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._slot = threading.Lock()
        self._probe = probe
        self._clock = clock
        self.sleep = sleep
        self._next_probe = 0.0
        self._temperature: float | None = None
        self._hot = False

    def _sample(self) -> None:
        if self._clock() < self._next_probe:
            return
        self._temperature = self._probe()
        if self._temperature is not None:
            if self._temperature >= 70:
                self._hot = True
            elif self._temperature <= 60:
                self._hot = False
        # A missing sensor on a CPU-only host must not launch a process on every page.
        self._next_probe = self._clock() + (2 if self._hot or self._temperature is not None else 30)

    def run(
        self, database: StateDatabase, scheduler: BoundedScheduler, progress: FileProgress,
        job_id: str, module: str, operation: Callable[[], str],
    ) -> str:
        def stopped() -> str | None:
            status = str(database.get_job(job_id)["status"])
            return None if status == "running" else status

        def admit() -> str | None:
            self._sample()
            if not self._hot:
                return None
            start = self._clock()
            with progress.track(job_id) as report:
                while self._hot:
                    if status := stopped():
                        return status
                    lost = self._temperature is None
                    if self._clock() - start >= (30 if lost else 600):
                        # Preserve the job instead of waiting forever or assuming a hot GPU cooled.
                        try:
                            database.pause_active_module(job_id, module, active_status="running")
                        except ValueError:
                            if status := stopped():
                                return status
                            raise
                        return "paused"
                    report("gpu_sensor_lost" if lost else "gpu_cooling", math.ceil(self._temperature or 0), None)
                    self.sleep(0.25)
                    self._sample()
            return stopped()

        if not self._slot.acquire(blocking=False):
            with progress.track(job_id) as report:
                report("gpu_waiting", 0, None)
                while not self._slot.acquire(timeout=0.25):
                    if status := stopped():
                        return status
        previous = scheduler.claim_gate
        try:
            if status := stopped() or admit():
                return status
            scheduler.claim_gate = admit
            return operation()
        finally:
            scheduler.claim_gate = previous
            self._slot.release()
