"""Shared annotation wire format. Keep the codec independent of workers and storage."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path


MAX_NL_BYTES = 16_384
MAX_JSON_BYTES = 1_048_576
JSON_FIELDS = ("quality", "count", "character", "series", "artist", "appearance", "tags", "environment", "nl")
ARRAY_FIELDS = frozenset({"quality", "appearance", "tags", "environment"})
STRING_FIELDS = frozenset(JSON_FIELDS) - ARRAY_FIELDS


class ClassifyJsonError(ValueError):
    pass


class AnnotationTooLargeError(ClassifyJsonError):
    pass


def read_annotation_bytes(path: Path, limit: int) -> bytes:
    """Read one input within the protocol bound, even if the file grows during the read."""
    if limit < 0:
        raise ValueError("annotation byte limit must be nonnegative")
    with path.open("rb") as handle:
        # CPython reserves the requested size on every read, including tiny
        # files. Only read the remaining allowance when a full block arrived.
        first = min(limit + 1, 32 * 1024)
        raw = handle.read(first)
        if len(raw) == first and first <= limit:
            # Large review journals should not reserve the entire ceiling for a small page.
            if limit > MAX_JSON_BYTES:
                blocks = [raw]
                remaining = limit + 1 - first
                while remaining and (block := handle.read(min(remaining, 256 * 1024))):
                    blocks.append(block)
                    remaining -= len(block)
                raw = b"".join(blocks)
            else:
                raw += handle.read(limit + 1 - first)
    if len(raw) > limit:
        raise AnnotationTooLargeError(f"annotation exceeds {limit} bytes")
    return raw


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ClassifyJsonError(f"JSON object has duplicate key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ClassifyJsonError(f"JSON contains non-finite value: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ClassifyJsonError("JSON number is outside the finite range")
    return number


def parse_annotation_object(raw: bytes | None) -> dict[str, object] | None:
    """Validate file and JSON syntax before module-specific normalization."""
    if raw is None or not raw:
        return None
    if len(raw) > MAX_JSON_BYTES:
        raise ClassifyJsonError("annotation JSON exceeds 1 MiB")
    return _decode_object(raw)


def read_json_metadata(path: Path, limit: int) -> dict[str, object]:
    """Read a bounded, unambiguous metadata object without business-field normalization."""
    result = _decode_object(read_annotation_bytes(path, limit))
    if result is None:
        raise ClassifyJsonError("metadata JSON is empty")
    return result


def _decode_object(raw: bytes) -> dict[str, object] | None:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ClassifyJsonError("annotation JSON is not UTF-8") from exc
    if not text.strip():
        return None
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicate_object, parse_constant=_reject_nonfinite,
                           parse_float=_finite_float)
        # JSON escapes can introduce lone surrogates into an otherwise valid UTF-8 file.
        if "\\ud" in text or "\\uD" in text:
            json.dumps(value, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise ClassifyJsonError("annotation JSON is invalid") from exc
    if not isinstance(value, dict):
        raise ClassifyJsonError("annotation JSON must be an object")
    return value


def parse_annotation_json(raw: bytes | None) -> dict[str, object] | None:
    value = parse_annotation_object(raw)
    if value is None:
        return None
    if isinstance(value.get("tags"), Mapping):
        if set(value) != {"tags"} or set(value["tags"]) != set(JSON_FIELDS):
            raise ClassifyJsonError("legacy nested annotation JSON must contain exactly the nine known fields")
        value = dict(value["tags"])
    _validate_known_fields(value)
    return value


def serialize_annotation_json(value: Mapping[str, object]) -> bytes:
    _validate_known_fields(value)
    try:
        text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        data = text.encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ClassifyJsonError("annotation JSON cannot be serialized") from exc
    if len(data) > MAX_JSON_BYTES:
        raise ClassifyJsonError("serialized annotation JSON exceeds 1 MiB")
    return data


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
    nl = value.get("nl")
    if isinstance(nl, str):
        try:
            if "\x00" in nl or len(nl.encode("utf-8")) > MAX_NL_BYTES:
                raise ClassifyJsonError("annotation NL contains NUL or exceeds 16 KiB")
        except UnicodeEncodeError as exc:
            raise ClassifyJsonError("annotation NL cannot be encoded as UTF-8") from exc
