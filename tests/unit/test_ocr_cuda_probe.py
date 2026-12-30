from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core/src"))

from anima_core import ocr_cuda_probe


class OcrCudaProbeTests(unittest.TestCase):
    def test_probe_reads_only_the_bounded_binary_response(self):
        with tempfile.TemporaryDirectory() as td:
            closing = threading.Event()
            def probe(code):
                return ocr_cuda_probe._capture_json(
                    [sys.executable, "-B", "-I", "-c", code],
                    Path(td), dict(os.environ), closing, timeout=10,
                )

            actual = probe("import sys; sys.stderr.buffer.write(bytes([208])*256000); print(23)")
            self.assertEqual(actual.strip(), b"23")
            for code in ("raise SystemExit(3)", "print('x' * 1025)", "pass"):
                with self.subTest(code=code), self.assertRaises(ocr_cuda_probe.OcrProbeError):
                    probe(code)
            closing.set()
            with patch.object(ocr_cuda_probe.subprocess, "Popen") as spawn:
                with self.assertRaises(ocr_cuda_probe.OcrProbeError):
                    probe("print(23)")
                spawn.assert_not_called()

    def test_shutdown_and_timeout_reap_the_probe_without_waiting_for_the_child(self):
        with tempfile.TemporaryDirectory() as td:
            for abort in (True, False):
                with self.subTest(abort=abort):
                    closing = threading.Event()
                    original = ocr_cuda_probe.subprocess.Popen
                    children = []

                    def spawn(*args, **kwargs):
                        process = original(*args, **kwargs)
                        children.append(process)
                        if abort:
                            closing.set()
                        return process

                    start = time.monotonic()
                    with patch.object(ocr_cuda_probe.subprocess, "Popen", side_effect=spawn):
                        with self.assertRaises(ocr_cuda_probe.OcrProbeError):
                            ocr_cuda_probe._capture_json(
                                [sys.executable, "-B", "-I", "-c", "import time; time.sleep(30)"],
                                Path(td), dict(os.environ), closing, timeout=10 if abort else 0.1,
                            )
                    self.assertLess(time.monotonic()-start, 5)
                    self.assertEqual(len(children), 1)
                    self.assertIsNotNone(children[0].poll())
                    self.assertTrue(children[0].stdout.closed)

    def test_rejects_invalid_responses_and_keeps_unknown_vram_distinct_from_zero(self):
        values = (b"{}", b"\xff", b'{"totalVramBytes":-1}', b'{"totalVramBytes":true}',
                  b'{"totalVramBytes":1.5}', b'{"totalVramBytes":1, "other":2}')
        for payload in values:
            with self.subTest(payload=payload), patch.object(ocr_cuda_probe, "_capture_json", return_value=payload):
                with self.assertRaises(ocr_cuda_probe.OcrProbeError):
                    ocr_cuda_probe.probe_cuda(Path(sys.executable), ROOT, {}, threading.Event())
        with patch.object(ocr_cuda_probe, "_capture_json", return_value=b'{"totalVramBytes":null}'):
            self.assertIsNone(ocr_cuda_probe.probe_cuda(Path(sys.executable), ROOT, {}, threading.Event()))
