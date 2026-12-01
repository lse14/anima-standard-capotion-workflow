"""Resolve a known artist handle for the NL prompt. Never invents a name."""
from __future__ import annotations

import re


ARTIST_DIRECTORY = re.compile(r"^\d+_(?P<artist>.+)$")
MAX_HANDLE_BYTES = 2_048


def _clean_token(value: str) -> str | None:
    name = value.strip()
    if name.startswith("@"):
        name = name[1:].strip()
    if (
        not name
        or any(character in name for character in "\r\n\x00,@")
        or len(name.encode("utf-8")) > 512
    ):
        return None
    return name


def format_artist_handles(raw: str) -> str | None:
    """Format one metadata artist field as `@name` handles.

    Returns None when the field is empty or any token is not a usable name.
    An unusable field is not partially rewritten.
    """
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return None
    handles: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        name = _clean_token(part)
        if name is None:
            return None
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        handles.append(f"@{name}")
    if not handles:
        return None
    formatted = ", ".join(handles)
    if len(formatted.encode("utf-8")) > MAX_HANDLE_BYTES:
        return None
    return formatted


def directory_artist_name(relative_image_path: str, artist_root_name: str | None) -> str | None:
    """Read a `digits_name` directory. Other folder names are not artists."""
    if not isinstance(relative_image_path, str) or not relative_image_path or "\x00" in relative_image_path:
        return None
    normalized = relative_image_path.replace("/", "\\")
    if normalized.startswith("\\") or any(part in {"", ".", ".."} for part in normalized.split("\\")):
        return None
    first, separator, _rest = normalized.partition("\\")
    candidate = first if separator else artist_root_name
    if not isinstance(candidate, str):
        return None
    match = ARTIST_DIRECTORY.fullmatch(candidate)
    if match is None:
        return None
    return _clean_token(match.group("artist"))


def known_artist_handle(
    *,
    artist_field: str | None,
    relative_image_path: str,
    artist_root_name: str | None,
) -> str | None:
    """Use the existing artist field, otherwise a `digits_name` directory.

    A non-empty artist field that cannot be formatted is not replaced by the
    directory. Tag predictions and other text are not consulted.
    """
    if isinstance(artist_field, str) and artist_field.strip():
        return format_artist_handles(artist_field)
    name = directory_artist_name(relative_image_path, artist_root_name)
    if name is None:
        return None
    return format_artist_handles(name)
