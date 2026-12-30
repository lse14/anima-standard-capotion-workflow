"""Build a bounded short-caption request without loading an NL runner."""

from __future__ import annotations

import json
from pathlib import PureWindowsPath

from .annotation_json import parse_annotation_object
from .contracts import NL_MOSS_CAPTION_PRESETS, NL_STANDARD_CAPTION_PRESETS
from .nl_runtime import DEFAULT_POLICY
from .path_safety import PathSafetyError, safe_relative_path


def build_short_rewrite_item(
    *,
    sample_id: int,
    lease_id: str,
    relative_image_path: str,
    image_path: str | None,
    caption_preset: str,
    primary_character_name: str | None,
    user_supplement: str,
    json_context: str | None,
    ocr_context: dict[str, object] | None,
    current_nl: str,
    known_artist: str | None = None,
) -> dict[str, object]:
    """Build one v4 rewrite request without allowing dynamic text into instructions."""
    maximum_context_bytes = DEFAULT_POLICY["maxJsonContextBytes"]
    if type(maximum_context_bytes) is not int:
        raise ValueError("short rewrite context bound is invalid")
    if type(sample_id) is not int or sample_id < 1:
        raise ValueError("short rewrite sample identity is invalid")
    if not isinstance(lease_id, str) or not lease_id or "\x00" in lease_id or len(lease_id.encode("utf-8")) > 128:
        raise ValueError("short rewrite lease identity is invalid")
    try:
        relative_image_path = safe_relative_path(relative_image_path)
    except (PathSafetyError, TypeError) as exc:
        raise ValueError("short rewrite image path is invalid") from exc
    if image_path is not None and (
        not isinstance(image_path, str)
        or "\x00" in image_path
        or len(image_path.encode("utf-8")) > 16_384
        or not PureWindowsPath(image_path).is_absolute()
    ):
        raise ValueError("short rewrite image path is invalid")
    if not isinstance(caption_preset, str) or caption_preset not in NL_STANDARD_CAPTION_PRESETS | NL_MOSS_CAPTION_PRESETS:
        raise ValueError("short rewrite caption preset is invalid")
    if caption_preset in {"character", "moss-character"}:
        if not isinstance(primary_character_name, str) or not primary_character_name or len(primary_character_name.encode("utf-8")) > 512:
            raise ValueError("short rewrite primary character name is invalid")
    elif primary_character_name is not None:
        raise ValueError("short rewrite primary character name is invalid")
    if not isinstance(user_supplement, str) or "\x00" in user_supplement or len(user_supplement.encode("utf-8")) > 16_384:
        raise ValueError("short rewrite user supplement is invalid")
    if not isinstance(current_nl, str) or "\x00" in current_nl or len(current_nl.encode("utf-8")) > 16_384:
        raise ValueError("short rewrite current NL is invalid")
    if json_context is not None and (not isinstance(json_context, str) or len(json_context.encode("utf-8")) > maximum_context_bytes):
        raise ValueError("short rewrite JSON context is invalid")
    try:
        json_value = parse_annotation_object(json_context.encode("utf-8")) if json_context is not None else None
        if json_context is not None and json_value is None:
            raise ValueError("empty short rewrite context")
        untrusted_context = json.dumps(
            {"jsonContext": json_value, "currentNl": current_nl},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("short rewrite context is invalid") from exc
    if len(untrusted_context.encode("utf-8")) > maximum_context_bytes:
        raise ValueError("short rewrite JSON context is invalid")
    if ocr_context is not None:
        positions = {
            "top-left", "top-center", "top-right", "middle-left", "middle-center", "middle-right",
            "bottom-left", "bottom-center", "bottom-right",
        }
        raw_items = ocr_context.get("items") if isinstance(ocr_context, dict) and set(ocr_context) == {"items"} else None
        if not isinstance(raw_items, list) or len(raw_items) > 1024:
            raise ValueError("short rewrite OCR context is invalid")
        for entry in raw_items:
            if (
                not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str) or entry[0] not in positions
                or not isinstance(entry[1], str) or not entry[1] or "\x00" in entry[1]
                or len(entry[1].encode("utf-8")) > 16_384
            ):
                raise ValueError("short rewrite OCR context is invalid")
    combined_context = json.dumps(
        {"jsonContext": untrusted_context, "ocrContext": ocr_context},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(combined_context) > maximum_context_bytes:
        ocr_context = None
        combined_context = json.dumps(
            {"jsonContext": untrusted_context, "ocrContext": ocr_context},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        if len(combined_context) > maximum_context_bytes:
            raise ValueError("short rewrite JSON context is invalid")
    if known_artist is not None and (
        not isinstance(known_artist, str)
        or not known_artist.startswith("@")
        or any(character in known_artist for character in "\r\n\x00")
        or len(known_artist.encode("utf-8")) > 2_048
    ):
        raise ValueError("short rewrite known artist is invalid")
    item = {
        "schemaVersion": 1,
        "sampleId": sample_id,
        "leaseId": lease_id,
        "relativeImagePath": relative_image_path,
        "imagePath": image_path,
        "captionPreset": caption_preset,
        "lengthTier": "short",
        "primaryCharacterName": primary_character_name,
        "userSupplement": user_supplement,
        "jsonContext": untrusted_context,
        "ocrContext": ocr_context,
    }
    if known_artist is not None:
        item["knownArtist"] = known_artist
    return item
