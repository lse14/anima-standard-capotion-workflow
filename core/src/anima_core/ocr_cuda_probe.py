"""Short-lived Paddle probe. No neural-network runtime is loaded in Core."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from threading import Event


_MAX_BYTES = 1_024
# A cold Paddle import plus the first synchronized CUDA operation can exceed
# 15 seconds. The deadline remains finite, with prompt cancellation on exit.
_PROBE_TIMEOUT = 120.0

_PROBE = (
    "import json, math, paddle\n"
    "if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1: raise SystemExit(2)\n"
    "paddle.set_device('gpu:0')\n"
    "left = paddle.to_tensor([[2.0, 3.0]], dtype='float32')\n"
    "right = paddle.to_tensor([[4.0], [5.0]], dtype='float32')\n"
    "product = paddle.matmul(left, right)\n"
    "paddle.device.synchronize()\n"
    "value = float(product.numpy()[0][0])\n"
    "expected = 23.0\n"
    "if not math.isfinite(value) or value != expected: raise SystemExit(3)\n"
    "try:\n"
    " total = int(paddle.device.cuda.get_device_properties(0).total_memory)\n"
    "except Exception:\n"
    " total = None\n"
    "print(json.dumps({'totalVramBytes': total if total is None or total >= 0 else None}, separators=(',', ':')))\n"
)


class OcrProbeError(RuntimeError):
    """The configured runtime could not confirm a usable CUDA operator."""


def _capture_json(
    command: list[str], root: Path, environment: dict[str, str], closing: Event, *, timeout: float,
) -> bytes:
    if closing.is_set():
        raise OcrProbeError("probe cancelled")
    deadline = time.monotonic() + timeout
    # Native libraries write locale-specific, potentially large diagnostics.
    # Only the probe's small JSON response is part of this protocol.
    with subprocess.Popen(
        command, cwd=str(root), env=environment, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if closing.is_set() or remaining <= 0:
                    raise OcrProbeError("probe cancelled or timed out")
                try:
                    process.wait(timeout=min(remaining, 0.25))
                    break
                except subprocess.TimeoutExpired:
                    continue
            if process.returncode != 0 or process.stdout is None:
                raise OcrProbeError("probe execution failed")
            # The expected single line fits in the OS pipe. Never allocate a
            # buffer based on a worker-supplied length.
            response = process.stdout.read(_MAX_BYTES + 1)
            if not response or len(response) > _MAX_BYTES:
                raise OcrProbeError("invalid probe response size")
            return response
        finally:
            if process.poll() is None:
                process.kill()


def probe_cuda(interpreter: Path, root: Path, environment: dict[str, str], closing: Event) -> int | None:
    try:
        response = _capture_json(
            [str(interpreter), "-B", "-I", "-c", _PROBE], root, environment, closing, timeout=_PROBE_TIMEOUT,
        )
        result = json.loads(response.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise OcrProbeError("probe failed") from exc
    if not isinstance(result, dict) or set(result) != {"totalVramBytes"}:
        raise OcrProbeError("invalid probe response")
    total = result["totalVramBytes"]
    if total is not None and (type(total) is not int or total < 0):
        raise OcrProbeError("invalid GPU memory size")
    return total
