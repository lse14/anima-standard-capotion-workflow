from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers" / "classify" / "src"))

from anima_classify_worker.dictionary import (
    ClassifyDictionaryError, DanbooruDictionary, DictionaryEntry, decode_entry,
)


class ClassifyEntryProjectionTests(unittest.TestCase):
    def test_e621_preserves_pinned_fields_and_rejects_invalid_data(self):
        record = dict(tag="red_hair", canonical="red", output="red hair", aliases=[], post_count=0,
                      site_category="general", bucket="appearance", method="manual", confidence=1)
        result = decode_entry("e621", "red_hair", record)
        self.assertEqual(DictionaryEntry("red", "appearance", "red hair"), result)
        for bad in (None, dict(record, tag="other"), dict(record, output="a,b"), dict(record, extra=1),
                    dict(record, canonical=""), dict(record, bucket="invalid")):
            with self.subTest(bad=bad), self.assertRaises(ClassifyDictionaryError):
                decode_entry("e621", "red_hair", bad)

    def test_danbooru_validate_before_discarding_method_and_check_all_targets(self):
        tag = "cat"
        raw = dict(canonical=tag, bucket="tags", output=tag, method="general_fallback")
        meta = dict(schemaVersion=1, source="danbooru", entryCount=1, catalogSnapshot="",
                    catalogSourceUrl="", catalogSourceSizeBytes=0, catalogSourceSha256="",
                    supportedVocabularyFingerprints=[])
        compact = decode_entry("danbooru", tag, raw)
        for entry in (raw, compact):
            index = DanbooruDictionary({"metadata": meta, "entries": {tag: entry}})
            self.assertEqual({tag: DictionaryEntry(tag, "tags", tag)}, index.entries)
        for bad in (dict(raw, bucket="appearance"), dict(raw, method="invalid"), dict(raw, method=[]),
                    dict(raw, output="other"), dict(raw, bucket={}), dict(raw, extra="bad")):
            with self.assertRaises(ClassifyDictionaryError):
                decode_entry("danbooru", tag, bad)
        absent = decode_entry("danbooru", tag, dict(raw, canonical="absent"))
        with self.assertRaisesRegex(ClassifyDictionaryError, "canonical"):
            DanbooruDictionary({"metadata": meta, "entries": {tag: absent}})
