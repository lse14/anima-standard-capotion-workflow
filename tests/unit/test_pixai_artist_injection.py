from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))
sys.path.insert(0, str(ROOT / "workers" / "nl" / "src"))

from anima_core.api_models import _PreflightBody
from anima_core.artist_prompt import known_artist_handle
from anima_core.contracts import JobConfig, validate_job_config
from anima_core.job_preflight import JobPreparationService, JobPreflightError
from anima_core.resource_catalog import (
    PIXAI_TAGGER_RUNTIME,
    ResourceCatalogError,
    ResourceCatalogSnapshot,
    is_pixai_tagger,
    verify_tagger_dictionary_compatibility,
)
from anima_nl_worker.prompt_resources import known_artist_prompt_prefix
from anima_nl_worker.protocol import NlProtocolError, NlWorkItemV1, parse_process
from anima_nl_worker.worker import NlWorker


class _Package:
    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)

    def verify_files(self, *, verify_hashes: bool) -> None:
        del verify_hashes


class _Catalog:
    def __init__(self, snapshot: ResourceCatalogSnapshot) -> None:
        self.root = Path(".")
        self._snapshot = snapshot

    def scan(self, *, include_tokenizers: bool = True) -> ResourceCatalogSnapshot:
        del include_tokenizers
        return self._snapshot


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


class ArtistInjectionTests(unittest.TestCase):
    def test_known_artist_uses_metadata_then_directory_and_never_invents(self) -> None:
        self.assertEqual("@kannos", known_artist_handle(
            artist_field="kannos", relative_image_path="image.png", artist_root_name="9_other",
        ))
        self.assertEqual("@Crow (Siranui), @mika", known_artist_handle(
            artist_field="@Crow (Siranui), mika, @mika",
            relative_image_path="1_folder\\image.png",
            artist_root_name=None,
        ))
        self.assertIsNone(known_artist_handle(
            artist_field="bad\nname", relative_image_path="4_real\\image.png", artist_root_name=None,
        ))
        self.assertEqual("@real", known_artist_handle(
            artist_field="  ", relative_image_path="4_real/image.png", artist_root_name="dataset",
        ))
        self.assertEqual("@root", known_artist_handle(
            artist_field="", relative_image_path="image.png", artist_root_name="8_root",
        ))
        self.assertIsNone(known_artist_handle(
            artist_field="", relative_image_path="notes\\image.png", artist_root_name="dataset",
        ))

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

    def test_job_config_keeps_artist_injection_and_pixai_resource(self) -> None:
        config = JobConfig(workMode="in_place", overwriteMode="incremental", sourceRoot="C:\\data")
        config.caption["resourceId"] = "caption-pixai-tagger-v1"
        config.nl["artistInjection"] = {"enabled": True}
        validate_job_config(config)
        payload = config.to_dict()
        self.assertEqual("caption-pixai-tagger-v1", payload["caption"]["resourceId"])
        self.assertEqual({"enabled": True}, payload["nl"]["artistInjection"])
        self.assertEqual("caption-e621-eva02-large-full-v1", JobConfig(
            workMode="in_place", overwriteMode="incremental", sourceRoot="C:\\data",
        ).caption["resourceId"])
        body = _PreflightBody.model_validate({"config": payload})
        self.assertEqual({"enabled": True}, body.config["nl"]["artistInjection"])
        broken = JobConfig(workMode="in_place", overwriteMode="incremental", sourceRoot="C:\\data")
        broken.nl["artistInjection"] = {"enabled": "yes"}
        with self.assertRaisesRegex(ValueError, "artistInjection"):
            validate_job_config(broken)


class PixaiSelectionTests(unittest.TestCase):
    def test_e621_classification_is_not_a_pixai_fallback(self) -> None:
        tagger = _Package(
            kind="tagging-model", profile="danbooru", runtime_format=PIXAI_TAGGER_RUNTIME,
            fingerprint="a" * 64, metadata={"vocabularyFingerprint": "b" * 64},
        )
        classify = _Package(
            kind="classification-index", profile="e621", resource_id="classify-e621-20260724-v1",
            fingerprint="c" * 64, metadata={},
        )
        self.assertTrue(is_pixai_tagger(tagger))
        with self.assertRaisesRegex(ResourceCatalogError, "e621 index is not a fallback"):
            verify_tagger_dictionary_compatibility(tagger, classify)

    def test_preflight_keeps_pixai_when_replace_and_e621_classify_are_off(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            dataset.mkdir()
            from PIL import Image
            Image.new("RGB", (2, 2), "white").save(dataset / "image.png")
            library = root / "resource-library"
            tagger = _Package(
                kind="tagging-model", resource_id="caption-pixai-tagger-v1",
                runtime_format=PIXAI_TAGGER_RUNTIME, profile="danbooru",
                manifest_relative_path=r"tagging-models\caption-pixai-tagger-v1\resource.json",
                fingerprint="a" * 64, resource_version="pixai-labs/pixai-tagger-v1.0",
                adjustable_categories=("general", "character", "copyright", "style", "meta", "rating"),
                metadata={"vocabularyFingerprint": "b" * 64},
            )
            classify = _Package(
                kind="classification-index", resource_id="classify-e621-20260724-v1", profile="e621",
                manifest_relative_path=r"classification-indexes\classify-e621\resource.json",
                fingerprint="c" * 64, resource_version="v1",
                metadata={"wikiDataSourceId": "e621-wiki", "dictionaryEntryCount": 1},
            )
            replacement = _Package(
                kind="replacement-index", resource_id="replace-e621-20260726-v2", profile="e621",
                manifest_relative_path=r"replacement-indexes\replace-e621\resource.json",
                fingerprint="d" * 64, resource_version="v2", metadata={"ruleCount": 1},
            )
            snapshot = ResourceCatalogSnapshot(
                defaults_schema_version=3,
                defaults={
                    "replacementIndex": replacement.resource_id,
                    "taggingModel": "caption-e621-eva02-large-full-v1",
                    "classificationIndex": classify.resource_id,
                    "dropoutModel": "missing-dropout",
                },
                packages=(tagger, classify, replacement),  # type: ignore[arg-type]
                invalid=(),
            )
            service = JobPreparationService(root / "state.db", resource_catalog=_Catalog(snapshot))  # type: ignore[arg-type]
            config = JobConfig(workMode="in_place", overwriteMode="incremental", sourceRoot=str(dataset), schemaVersion=10)
            config.caption["resourceId"] = "caption-pixai-tagger-v1"
            config.classify["enabled"] = False
            config.replace["enabled"] = False
            config.ocr["enabled"] = False
            config.nl["enabled"] = False
            config.nl["apiEnabled"] = False
            config.nl["artistInjection"] = {"enabled": True}
            assert config.countReview is not None
            config.countReview["enabled"] = False
            config.dropout["enabled"] = False
            assert config.tokenBudget is not None
            config.tokenBudget["enabled"] = False
            try:
                summary = service.preflight(config.to_dict())
                self.assertEqual("caption-pixai-tagger-v1", summary.resources["caption"]["resourceId"])
                self.assertIn("artistInjection", config.to_dict()["nl"])
            finally:
                service.close()
            service = JobPreparationService(root / "state-reject.db", resource_catalog=_Catalog(snapshot))  # type: ignore[arg-type]
            rejected = JobConfig(workMode="in_place", overwriteMode="incremental", sourceRoot=str(dataset), schemaVersion=10)
            rejected.caption["resourceId"] = "caption-pixai-tagger-v1"
            rejected.replace["enabled"] = True
            rejected.classify["enabled"] = False
            rejected.ocr["enabled"] = False
            rejected.nl.update({"enabled": False, "apiEnabled": False})
            assert rejected.countReview is not None
            rejected.countReview["enabled"] = False
            assert rejected.tokenBudget is not None
            rejected.tokenBudget["enabled"] = False
            try:
                with self.assertRaisesRegex(JobPreflightError, "replace must be disabled"):
                    service.preflight(rejected.to_dict())
            finally:
                service.close()


if __name__ == "__main__":
    unittest.main()
