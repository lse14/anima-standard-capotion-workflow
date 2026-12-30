from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from anima_caption_format import normalize_annotation, serialize_flat_txt
from anima_caption_format.flat_txt import FlatTextSerializationError
from anima_caption_format.normalizer import CaptionDisplayPolicy


TRIMMABLE_FIELDS = ("quality", "environment", "tags", "appearance")
TOKENIZER_BATCH_SIZE = 64
TOKENIZER_BATCH_BYTES = 256 * 1024


class TokenBudgetError(ValueError):
    pass


@dataclass(frozen=True)
class FitResult:
    status: str
    original_tokens: int
    final_tokens: int
    removed: dict[str, list[str]]
    annotation: dict[str, object] | None


def normalized_annotation(annotation: object, caption_format: Mapping[str, object]) -> tuple[dict[str, object], CaptionDisplayPolicy]:
    try:
        policy = CaptionDisplayPolicy.from_mapping(caption_format)
        raw = json.dumps(annotation, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, UnicodeEncodeError, ValueError) as exc:
        raise TokenBudgetError("annotation or caption format is invalid") from exc
    result = normalize_annotation(raw, policy, export_format="both")
    if not result.valid or result.payload is None:
        raise TokenBudgetError("annotation cannot be flattened for token counting")
    return result.payload, policy


def _windows(candidates: Iterable[tuple[int, bytes]]) -> Iterator[list[tuple[int, bytes]]]:
    window: list[tuple[int, bytes]] = []
    size = 0
    for key, text in candidates:
        if not isinstance(text, bytes):
            raise TokenBudgetError("flattened caption must be UTF-8 bytes")
        if window and (len(window) >= TOKENIZER_BATCH_SIZE or size + len(text) > TOKENIZER_BATCH_BYTES):
            yield window
            window = []
            size = 0
        # A single valid long caption may exceed the window. Count it alone without truncation.
        window.append((key, text))
        size += len(text)
    if window:
        yield window


def tokenizer_count_many(tokenizer: object, texts: Sequence[bytes]) -> list[int]:
    counts: list[int] = []
    batch = getattr(tokenizer, "encode_batch_fast", None)
    for window in _windows(enumerate(texts)):
        try:
            decoded = [text.decode("utf-8") for _, text in window]
            if callable(batch) and len(decoded) > 1:
                encodings = batch(decoded, add_special_tokens=False)
                if len(encodings) != len(decoded):
                    raise ValueError("wrong number of tokenizer results")
                counts.extend(len(encoded.ids) for encoded in encodings)
            else:
                counts.extend(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in decoded)
        except (AttributeError, TypeError, UnicodeError, ValueError) as exc:
            raise TokenBudgetError("tokenizer failed to count a flattened caption") from exc
    return counts


def _candidates(
    current: dict[str, object], field: str, values: list[str], policy: CaptionDisplayPolicy,
) -> Iterator[tuple[int, bytes]]:
    # The full field has already failed. Retention order matters because counts are non-monotonic.
    for keep in range(len(values) - 1, -1, -1):
        try:
            yield keep, serialize_flat_txt({**current, field: values[:keep]}, policy)
        except FlatTextSerializationError:
            # Dropping the last tag can leave nothing to serialize.
            continue


def _counts(count_many: Callable[[list[bytes]], Sequence[int]], texts: list[bytes]) -> list[int]:
    values = list(count_many(texts))
    if len(values) != len(texts) or any(type(value) is not int or value < 0 for value in values):
        raise TokenBudgetError("tokenizer count batch is invalid")
    return values


def fit(
    annotation: object,
    caption_format: Mapping[str, object],
    max_tokens: int,
    count_many: Callable[[list[bytes]], Sequence[int]],
) -> FitResult:
    if type(max_tokens) is not int or max_tokens < 1:
        raise TokenBudgetError("maxTokens is invalid")
    current, policy = normalized_annotation(annotation, caption_format)
    original = _counts(count_many, [serialize_flat_txt(current, policy)])[0]
    removed = {field: [] for field in TRIMMABLE_FIELDS}
    if original <= max_tokens:
        return FitResult("within_budget", original, original, removed, current)
    for field in TRIMMABLE_FIELDS:
        values = list(current[field])
        for window in _windows(_candidates(current, field, values, policy)):
            counts = _counts(count_many, [text for _, text in window])
            for (keep, _), count in zip(window, counts, strict=True):
                if count <= max_tokens:
                    removed[field] = values[keep:]
                    return FitResult("trimmed", original, count, removed, {**current, field: values[:keep]})
        current = {**current, field: []}
        removed[field] = values
    try:
        final = _counts(count_many, [serialize_flat_txt(current, policy)])[0]
    except FlatTextSerializationError:
        return FitResult("overflow", original, original, removed, None)
    return FitResult("overflow", original, final, removed, None)
