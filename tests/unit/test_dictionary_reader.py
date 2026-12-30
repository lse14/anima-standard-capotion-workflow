from __future__ import annotations

import io
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared" / "anima_dictionary"))

import anima_dictionary as reader


class DictionaryReaderTests(unittest.TestCase):
    def parse(self, text: str, *, size: int = 16, project=None, limit: int = 1024):
        class BoundedInput(io.StringIO):
            def read(self, n=-1):
                if n < 1 or n > limit + 1:
                    raise AssertionError(f"unbounded read of size {n}")
                return super().read(n)

        with patch.object(reader, "_CHUNK", size), patch.object(reader, "_MAX_VALUE", limit), \
                patch.object(Path, "open", return_value=BoundedInput(text)) as opened:
            result = reader.read_dictionary(Path("dictionary.json"), project=project)
            opened.assert_called_once_with("r", encoding="utf-8", newline="")
            return result

    def test_entries_first_whitespace_unicode_escapes_and_chunk_boundaries(self):
        data = {"entries": {'猫"\\🐑': {"aliases": ["a,b", "\t\\{}"], "count": 11},
                            "many": [1, 2.1, -7.4e-11, True, False, None], "n": -1.45e+27},
                "metadata": {"entry_count": 3, "source": "e621"}}
        for escape in (True, False):
            text = " \t\n" + json.dumps(data, ensure_ascii=escape, indent=2).replace("\n", "\r\n") + "\r\n "
            for size in (1, 2, 3, 4, 7, 23, 31, 96):
                with self.subTest(size=size, escape=escape):
                    self.assertEqual(data, self.parse(text, size=size, project=lambda tag, raw: raw))
                    self.assertEqual(dict.fromkeys(data["entries"]), self.parse(text, size=size)["entries"])

    def test_retains_only_selected_fields_and_all_keys(self):
        raw = {"metadata": {}, "entries": {str(i): {"b": "tag", "ignored": "a" * 200} for i in range(1500)}}
        data = self.parse(json.dumps(raw), project=lambda tag, value: value["b"])
        self.assertEqual(dict.fromkeys(raw["entries"], "tag"), data["entries"])
        self.assertEqual({}, data["metadata"])

    def test_bad_structure_duplicate_fields_and_non_json_values_are_rejected(self):
        for text in ("", "null", "[]", "{}", '{"entries":[]}', '{"entries":{},}', '{"entries":{}}x',
                     '{"entries":{},"entries":{}}', '{"entries":{"a":1,"a":1}}',
                     '{"entries":{"a":1,}}', '{"entries":{"a":{"k":2,"k":3}}}', '{"entries":{"a":01}}',
                     '{"entries":{"a":NaN}}', '{"entries":{"a":Infinity}}', '{"entries":{"a":1e999}}',
                     '{"entries":{"a": "x}', '{"entries":{"a":7}', '{"entries":{null:2}}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text, size=3)

    def test_limit_is_per_value_and_error_propagates(self):
        value = '{"entries":{"a":"' + ("b" * 90) + '"}}'
        with self.assertRaises(ValueError):
            self.parse(value, limit=64)
        with self.assertRaises(ValueError):
            self.parse(value[:-5] + "b" * 8000, limit=256)
        with self.assertRaisesRegex(RuntimeError, "tag failure"):
            self.parse(value, project=lambda *_: self.fail_entry())

    @staticmethod
    def fail_entry():
        raise RuntimeError("tag failure")
