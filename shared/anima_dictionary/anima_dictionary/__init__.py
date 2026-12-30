"""Streaming classification index reader. No knowledge of jobs or worker profiles."""
from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

_CHUNK = 64 * 1024
# Bound a malformed or unterminated field independently of the number of tags.
_MAX_VALUE = 8 * 1024 * 1024
_SPACE = re.compile(r"[ \r\n\t]*")
Project = Callable[[str, object], object]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate dictionary field")
    return value


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite dictionary number")
    return value


class _Reader:
    def __init__(self, source: TextIO, project: Project | None):
        self.source = source
        self.project = project
        self.decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)
        self.buffer = ""
        self.index = 0

    def _read(self) -> bool:
        # Compact only at buffer boundaries. Geometric growth bounds the work
        # spent retrying a single entry that spans multiple chunks.
        remaining = self.buffer[self.index:]
        available = _MAX_VALUE + 1 - len(remaining)
        if available <= 0:
            raise ValueError("dictionary field exceeds the size limit")
        chunk = self.source.read(min(available, max(_CHUNK, len(remaining))))
        self.buffer = remaining + chunk
        self.index = 0
        return bool(chunk)

    def peek(self) -> str:
        while True:
            self.index = _SPACE.match(self.buffer, self.index).end()
            if self.index < len(self.buffer):
                return self.buffer[self.index]
            if not self._read():
                return ""

    def _expect(self, char: str) -> None:
        if self.peek() != char:
            raise ValueError(f"expected {char!r} in dictionary")
        self.index += 1

    def _value(self) -> object:
        if not self.peek():
            raise ValueError("incomplete dictionary")
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.index)
            except json.JSONDecodeError:
                if self._read():
                    continue
                raise
            # raw_decode can accept a prefix of a split number (e.g. "1e-").
            # Always require a delimiter before accepting a complete value.
            if end - self.index > _MAX_VALUE:
                raise ValueError("dictionary field exceeds the size limit")
            if end < len(self.buffer) and self.buffer[end] in " \t\r\n,}:":
                self.index = end
                return value
            if not self._read():
                raise ValueError("invalid or incomplete dictionary value")

    def mapping(self, *, entries: bool = False) -> dict[str, object]:
        result: dict[str, object] = {}
        self._expect("{")
        if self.peek() != "}":
            while True:
                if self.peek() != '"':
                    raise ValueError("expected a dictionary key")
                key = self._value()
                if not isinstance(key, str) or key in result:
                    raise ValueError("invalid or duplicate dictionary key")
                self._expect(":")
                if not entries and key == "entries":
                    result[key] = self.mapping(entries=True)
                else:
                    raw = self._value()
                    if entries:
                        result[key] = self.project(key, raw) if self.project is not None else None
                    else:
                        result[key] = raw
                if self.peek() != ",":
                    break
                self.index += 1
        self._expect("}")
        return result


def read_dictionary(path: Path, *, project: Project | None = None) -> dict[str, object]:
    """Keep metadata and one projection per tag. By default only the tag names are needed."""
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = _Reader(source, project)
        try:
            data = reader.mapping()
        except RecursionError as exc:
            raise ValueError("excessive dictionary nesting") from exc
        if "entries" not in data or reader.peek():
            raise ValueError("missing entries or trailing dictionary data")
        return data
