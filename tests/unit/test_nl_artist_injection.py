from __future__ import annotations

import sys
import unittest
from pathlib import Path


try:
    import httpx  # noqa: F401
except ModuleNotFoundError:
    raise unittest.SkipTest("NL worker tests must run in the nl embedded runtime")


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers" / "nl" / "src"))

from anima_nl_worker.prompt_resources import known_artist_prompt_prefix
from anima_nl_worker.protocol import NlProtocolError, NlWorkItemV1, parse_process
from anima_nl_worker.worker import NlWorker


def _v6_item(**extra: object) -> dict[str, object]:
    item: dict[str, object] = {
        "schemaVersion": 1,
        "sampleId": 1,
        "leaseId": "lease-1",
        "relativeImagePath": "12_mika\\image.png",
        "imagePath": None,
        "captionPreset": "general",
        "lengthTier": "short",
        "primaryCharacterName": None,
        "userSupplement": "",
        "jsonContext": "{\"artist\":\"\"}",
        "ocrContext": None,
    }
    item.update(extra)
    return {
        "schemaVersion": 1,
        "payloadType": "nl_process_request",
        "httpAttemptAllowance": 1,
        "items": [item],
    }


class NlArtistInjectionTests(unittest.TestCase):
    def test_prompt_body_includes_only_the_supplied_handle(self) -> None:
        prefix = known_artist_prompt_prefix("@mika")
        self.assertTrue(prefix.startswith("KNOWN_ARTIST:\n@mika\n"))
        self.assertIn("Do not invent", prefix)
        self.assertEqual("", known_artist_prompt_prefix(None))
        self.assertEqual("", known_artist_prompt_prefix("mika"))
        worker = NlWorker()
        item = NlWorkItemV1(
            sampleId=1, leaseId="lease", relativeImagePath="image.png", imagePath=None,
            jsonContext="{}", knownArtist="@mika",
        )
        content = worker._user_content(item, [{"type": "text", "text": "NL_CONTEXT_JSON:\n{}"}])
        self.assertIsInstance(content, list)
        self.assertTrue(str(content[0]["text"]).startswith("KNOWN_ARTIST:\n@mika\n"))
        self.assertNotIn("guessed", str(content[0]["text"]))

    def test_protocol_accepts_known_artist_and_rejects_a_bare_name(self) -> None:
        parsed = parse_process(_v6_item(knownArtist="@mika"))[0][0]
        self.assertEqual("@mika", parsed.knownArtist)
        with self.assertRaises(NlProtocolError):
            parse_process(_v6_item(knownArtist="mika"))


if __name__ == "__main__":
    unittest.main()
