"""Check the manifest and derive incremental decisions from the same bounded reads."""
from __future__ import annotations

import hashlib
import stat
from pathlib import Path
from sqlite3 import Row

from .annotation_json import (
    AnnotationTooLargeError, ClassifyJsonError, MAX_JSON_BYTES, parse_annotation_json, read_annotation_bytes,
)
from .caption_protocol import MAX_FORMATTED_TXT_BYTES
from .path_safety import PathSafetyError, read_annotation_state, sha256_file
from .raw_e621 import RawE621JsonError, parse_raw_e621_annotation


class BaselineMismatch(RuntimeError):
    """The data confirmed by the user no longer matches the preflight."""


def _read_checked(path: Path, limit: int, expected: str | None) -> bytes | None:
    message = f"{path} changed or is unavailable. Run preflight again."
    try:
        try:
            info = path.lstat()
        except FileNotFoundError:
            if expected is not None:
                raise BaselineMismatch(message) from None
            return None
        if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise BaselineMismatch(message)
        if info.st_size > limit:
            # Keep validating large siblings in blocks. A matching but oversized
            # annotation still follows the existing invalid-annotation policy.
            matches = (sha256_file(path) == expected if expected is not None
                       else read_annotation_state(path) == "missing_or_blank")
            if not matches:
                raise BaselineMismatch(message)
            raise AnnotationTooLargeError("annotation exceeds the read limit")
        try:
            raw = read_annotation_bytes(path, limit)
        except AnnotationTooLargeError as exc:
            raise BaselineMismatch(message) from exc
        if expected is not None:
            if hashlib.sha256(raw).hexdigest() != expected:
                raise BaselineMismatch(message)
        elif raw.decode("utf-8-sig").strip():
            raise BaselineMismatch(message)
        return raw
    except (OSError, PathSafetyError, UnicodeError) as exc:
        raise BaselineMismatch(message) from exc


def _read_sibling(image: Path, kind: str, limit: int, row: Row | None) -> tuple[bytes | None, bool]:
    """Return bytes and a read-error flag. A changed manifest is always fatal."""
    path = image.with_suffix("." + kind)
    if row is not None:
        try:
            return _read_checked(path, limit, row[f"original_{kind}_sha256"]), False
        except AnnotationTooLargeError:
            return None, True
    try:
        return (read_annotation_bytes(path, limit) if path.is_file() else None), False
    except (OSError, ValueError):
        return None, True


def verify_annotations(image: Path, row: Row) -> None:
    """Check the staged copy, including the secondary TXT beside an existing JSON."""
    _read_sibling(image, "json", MAX_JSON_BYTES, row)
    _read_sibling(image, "txt", MAX_FORMATTED_TXT_BYTES, row)


def baseline_decision(
    image: Path, *, incremental: bool, convert_raw_e621: bool, expected: Row | None = None,
) -> tuple[str | None, str | None]:
    """Return the preserve reason and archivable NL text, with JSON taking priority."""
    raw, invalid_json = _read_sibling(image, "json", MAX_JSON_BYTES, expected)
    txt, invalid_txt = (None, False)
    if expected is not None:
        txt, invalid_txt = _read_sibling(image, "txt", MAX_FORMATTED_TXT_BYTES, expected)
    if invalid_json:
        return ("invalid_existing_json" if incremental else None), None
    try:
        parsed = parse_annotation_json(raw)
    except ClassifyJsonError:
        try:
            grouped = parse_raw_e621_annotation(raw)
        except RawE621JsonError:
            grouped = None
        if grouped is None:
            return ("invalid_existing_json" if incremental else None), None
        if not convert_raw_e621:
            return ("existing_json" if incremental else None), None
        # Grouped E621 JSON is Classify input. A nonblank TXT sibling
        # can still identify an existing annotation.
        parsed = None
    if parsed is not None:
        text = parsed.get("nl")
        nl = text if isinstance(text, str) and text.strip() else None
        return ("existing_json" if incremental else None), nl
    if incremental:
        if expected is None:
            txt, invalid_txt = _read_sibling(image, "txt", MAX_FORMATTED_TXT_BYTES, None)
        if invalid_txt:
            return "invalid_existing_txt", None
        try:
            if txt and txt.decode("utf-8-sig").strip():
                return ("invalid_existing_txt" if b"\x00" in txt else "existing_txt"), None
        except ValueError:
            return "invalid_existing_txt", None
    return None, None
