"""Bounded synchronous JSONL transport for isolated embedded workers."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Any

from .worker_protocol import MAX_FRAME_BYTES, ProtocolEnvelopeV1, ProtocolError, decode_frame


DEFAULT_TIMEOUT_SECONDS = 600.0
MAX_STDERR_TAIL_BYTES = 65_536
STDERR_READ_BYTES = 8_192


class StdioJsonlTransportError(RuntimeError):
    pass


class StdioJsonlTransport:
    """One request/response at a time; callers own protocol-level validation."""

    def __init__(self, process: subprocess.Popen[bytes], *, max_frame_bytes: int = MAX_FRAME_BYTES) -> None:
        if not 1 <= max_frame_bytes <= MAX_FRAME_BYTES:
            raise ValueError("JSONL frame limit is invalid")
        if process.stdin is None or process.stdout is None:
            raise StdioJsonlTransportError("worker process has no stdio pipes")
        self._process = process
        self._limit = max_frame_bytes
        self._closed = False
        self._condition = threading.Condition()
        self._deadline: float | None = None
        self._timed_out = False
        self._watchdog: threading.Thread | None = None
        self._nl_request_seconds = 0
        self._nl_rpm = 0
        self._stderr_tail = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        stderr = getattr(process, "stderr", None)
        if stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(stderr,),
                daemon=True,
                name="anima-worker-stderr",
            )
            try:
                self._stderr_thread.start()
            except Exception as exc:
                self._stderr_thread = None
                try:
                    self.close()
                except Exception as cleanup_error:
                    raise StdioJsonlTransportError("worker stderr drainer failed to start and clean up") from cleanup_error
                raise StdioJsonlTransportError("worker stderr drainer failed to start") from exc

    def _drain_stderr(self, stream: Any) -> None:
        while True:
            try:
                chunk = stream.read(STDERR_READ_BYTES)
            except (OSError, ValueError):
                return
            if not chunk:
                return
            with self._stderr_lock:
                self._stderr_tail.extend(chunk)
                excess = len(self._stderr_tail) - MAX_STDERR_TAIL_BYTES
                if excess > 0:
                    del self._stderr_tail[:excess]

    @property
    def stderr_tail(self) -> bytes:
        with self._stderr_lock:
            return bytes(self._stderr_tail)

    def _timeout_seconds(self, request: ProtocolEnvelopeV1) -> float:
        """Allow slow model batches and the configured NL attempts, rate limit and backoff."""
        if request.owner == "nl":
            policy = request.payload.get("apiPolicy")
            if request.method == "hello" and isinstance(policy, dict):
                seconds = sum(int(policy[key]) for key in (
                    "connectTimeoutSeconds", "writeTimeoutSeconds", "readTimeoutSeconds", "poolTimeoutSeconds",
                ))
                attempts = int(policy["mainAttempts"])
                if policy.get("backupEnabled"):
                    attempts += int(policy["backupAttempts"])
                # Include a format retry and the maximum accepted Retry-After delay.
                self._nl_request_seconds = (attempts + 1) * (seconds + 120)
                rpm = policy.get("maxRequestsPerMinute")
                self._nl_rpm = rpm if type(rpm) is int and rpm > 0 else 0
            if request.method == "process_batch":
                allowance = int(request.payload.get("httpAttemptAllowance", 0))
                windows = (allowance + self._nl_rpm - 1) // self._nl_rpm if self._nl_rpm else 0
                return max(DEFAULT_TIMEOUT_SECONDS, self._nl_request_seconds + 60 * windows + 60)
        if request.method == "process_batch" and request.owner in {"ocr", "caption", "policy"}:
            items = request.payload.get("items")
            if isinstance(items, list):
                return max(DEFAULT_TIMEOUT_SECONDS, 15 * len(items))
        return DEFAULT_TIMEOUT_SECONDS

    def _watch_deadline(self) -> None:
        # One sleeping watchdog per live transport, independent of the number of images.
        with self._condition:
            while not self._closed:
                if self._deadline is None:
                    self._condition.wait()
                    continue
                remaining = self._deadline - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                    continue
                self._timed_out = True
                break
            else:
                return
        # Closing the worker end unblocks both a full stdin pipe and an empty stdout pipe.
        try:
            self._process.kill()
        except OSError:
            if self._process.poll() is None:
                raise

    def _arm_deadline(self, request: ProtocolEnvelopeV1) -> None:
        with self._condition:
            if self._closed or self._timed_out or self._deadline is not None:
                raise StdioJsonlTransportError("worker transport is unavailable or busy")
            timeout = self._timeout_seconds(request)
            if self._watchdog is None:
                thread = threading.Thread(target=self._watch_deadline, name="anima-worker-deadline", daemon=True)
                try:
                    thread.start()
                except RuntimeError as exc:
                    raise StdioJsonlTransportError("worker deadline thread failed to start") from exc
                self._watchdog = thread
            self._deadline = time.monotonic() + timeout
            self._condition.notify()

    def exchange(self, request: ProtocolEnvelopeV1) -> ProtocolEnvelopeV1:
        if self._closed:
            raise StdioJsonlTransportError("worker transport is closed")
        if self._process.poll() is not None:
            raise StdioJsonlTransportError("worker exited before request")
        try:
            payload = json.dumps(request.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, RecursionError) as exc:
            raise StdioJsonlTransportError("worker request is not serializable") from exc
        if not payload or len(payload) > self._limit:
            raise StdioJsonlTransportError("worker request frame exceeds limit")
        self._arm_deadline(request)
        try:
            assert self._process.stdin is not None
            self._process.stdin.write(payload + b"\n")
            self._process.stdin.flush()
            assert self._process.stdout is not None
            frame = self._process.stdout.readline(self._limit + 2)
        except (OSError, ValueError) as exc:
            raise StdioJsonlTransportError("worker stdio exchange failed") from exc
        finally:
            with self._condition:
                self._deadline = None
                if self._timed_out:
                    raise StdioJsonlTransportError("worker stdio exchange timed out")
        if not frame:
            raise StdioJsonlTransportError("worker closed stdout without a response")
        if len(frame) > self._limit + 1 or not frame.endswith(b"\n"):
            raise StdioJsonlTransportError("worker response frame exceeds limit or is unterminated")
        try:
            return decode_frame(frame.removesuffix(b"\r\n"))
        except ProtocolError as exc:
            raise StdioJsonlTransportError("worker response is not a valid protocol envelope") from exc

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify()
        if self._watchdog is not None:
            self._watchdog.join(timeout=1)
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except (OSError, ValueError):
                pass
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=5)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5)
        for stream in (getattr(self._process, "stdout", None), getattr(self._process, "stderr", None)):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            self._stderr_thread.join(timeout=1)

    def __enter__(self) -> "StdioJsonlTransport":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
