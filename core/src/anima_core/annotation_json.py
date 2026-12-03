"""Strict annotation JSON parsing with no database dependency.

The job database seeds NL history from baseline JSON. That parser has to live
outside ``classify_overlay`` because the overlay writer imports ``StateDatabase``
and the database package imports the job mixin.
"""

from __future__ import annotations

import json
from collections.abc import Mapping


MAX_JSON_BYTES = 1_048_576
JSON_FIELDS = ("quality", "count", "character", "series", "artist", "appearance", "tags", "environment", "nl")
ARRAY_FIELDS = frozenset({"quality", "appearance", "tags", "environment"})
STRING_FIELDS = frozenset(JSON_FIELDS) - ARRAY_FIELDS


class ClassifyJsonError(ValueError):
    pass


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ClassifyJsonError(f"JSON object has duplicate key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ClassifyJsonError(f"JSON contains non-finite value: {value}")


def parse_annotation_json(raw: bytes | None) -> dict[str, object] | None:
    """Parse only a non-empty, strict UTF-8 annotation JSON object."""
    if raw is None or not raw:
        return None
    if len(raw) > MAX_JSON_BYTES:
        raise ClassifyJsonError("annotation JSON exceeds 1 MiB")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ClassifyJsonError("annotation JSON is not UTF-8") from exc
    if not text.strip():
        return None
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicate_object, parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, ClassifyJsonError) as exc:
        raise ClassifyJsonError("annotation JSON is invalid") from exc
    if not isinstance(value, dict):
        raise ClassifyJsonError("annotation JSON must be an object")
    if isinstance(value.get("tags"), Mapping):
        if set(value) != {"tags"} or set(value["tags"]) != set(JSON_FIELDS):
            raise ClassifyJsonError("legacy nested annotation JSON must contain exactly the nine known fields")
        value = dict(value["tags"])
    _validate_known_fields(value)
    return value


def _validate_known_fields(value: Mapping[str, object]) -> None:
    for field in ARRAY_FIELDS:
        if field in value and (
            not isinstance(value[field], list)
            or any(not isinstance(tag, str) for tag in value[field])
        ):
            raise ClassifyJsonError(f"annotation JSON field {field} must be a string array")
    for field in STRING_FIELDS:
        if field in value and not isinstance(value[field], str):
            raise ClassifyJsonError(f"annotation JSON field {field} must be a string")
