"""Pure JobConfig decoding for preflight, execution and recovery."""
from __future__ import annotations

import json
from typing import Protocol

from .contracts import (
    CaptionFormatPolicy, ImageDecodePolicy, JobConfig,
    local_nl_from_txt, job_config_supports_nl_v4,
    job_config_supports_ocr, sha256_json, validate_job_config,
)


class _TaskRecord(Protocol):
    def __getitem__(self, key: str, /) -> object: ...


class JobPreflightError(ValueError):
    pass


def nl_api_work_enabled(config: JobConfig) -> bool:
    return (
        config.nl.get("enabled") is True
        and config.nl.get("apiEnabled") is True
        and not local_nl_from_txt(
            config.schemaVersion, config.caption.get("inputTxtMode"), config.nl.get("promptVersion"),
        )
    )


def config_from_dict(value: object) -> JobConfig:
    if not isinstance(value, dict):
        raise JobPreflightError("JobConfig must be an object")
    try:
        caption_format = value["captionFormat"]
        image_decode = value["imageDecode"]
        if not isinstance(caption_format, dict) or not isinstance(image_decode, dict):
            raise TypeError("nested policy is invalid")
        schema_version = value.get("schemaVersion")
        if schema_version != 10:
            raise JobPreflightError(
                "legacy JobConfig is incompatible; reinitialize the state database and create a new task"
            )
        allowed_fields = {
            "schemaVersion", "workMode", "overwriteMode", "sourceRoot", "outputRoot",
            "annotationBackup", "recursive", "captionFormat", "imageDecode", "caption",
            "classify", "replace", "ocr", "nl", "countReview", "dropout", "tokenBudget", "export", "moduleBatchSize",
        }
        if set(value) - allowed_fields:
            raise JobPreflightError("JobConfig shape is invalid; task profile is not supported by schema v10")
        if not job_config_supports_ocr(schema_version) and "ocr" in value:
            raise JobPreflightError("OCR is only supported by JobConfig v5 through v9")
        count_review = value.get("countReview")
        ocr = value.get("ocr")
        config = JobConfig(
            workMode=value["workMode"], overwriteMode=value["overwriteMode"], sourceRoot=value["sourceRoot"],
            outputRoot=value.get("outputRoot"), annotationBackup=value.get("annotationBackup", "required"),
            recursive=value["recursive"], captionFormat=CaptionFormatPolicy(**{**caption_format, "triggerTerms": tuple(caption_format.get("triggerTerms", ())) }),
            imageDecode=ImageDecodePolicy(**image_decode), caption=dict(value["caption"]), classify=dict(value["classify"]),
            replace=dict(value["replace"]), ocr=dict(ocr) if ocr is not None else {}, nl=dict(value["nl"]),
            countReview=dict(count_review) if count_review is not None else None,
            dropout=dict(value["dropout"]), export=dict(value["export"]), schemaVersion=schema_version,
            tokenBudget=dict(value["tokenBudget"]) if value.get("tokenBudget") is not None else None,
            moduleBatchSize=dict(value["moduleBatchSize"]),
        )
    except (KeyError, TypeError) as exc:
        raise JobPreflightError("JobConfig shape is invalid") from exc
    try:
        validate_job_config(config)
    except ValueError as exc:
        raise JobPreflightError(str(exc)) from exc
    if nl_api_work_enabled(config) and not isinstance(config.nl.get("systemPrompt"), str):
        raise JobPreflightError("NL system prompt is invalid")
    if nl_api_work_enabled(config) and not str(config.nl.get("systemPrompt", "")).strip():
        raise JobPreflightError("API-enabled NL requires a non-empty system prompt")
    if (
        nl_api_work_enabled(config)
        and job_config_supports_nl_v4(config.schemaVersion)
        and isinstance(config.nl.get("systemPrompt"), str)
        and len(config.nl["systemPrompt"].encode("utf-8")) > 16_384
    ):
        raise JobPreflightError("v6 NL user supplement exceeds 16 KiB")
    return config


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise JobPreflightError("frozen JobConfig contains duplicate fields")
    return fields


def frozen_config_dict(job: _TaskRecord) -> dict[str, object]:
    """Check the exact stored object before any default can be filled in."""
    try:
        raw = json.loads(str(job["config_json"]), object_pairs_hook=_unique_fields)
        digest = job["config_hash"]
        schema = job["config_schema_version"]
        valid = isinstance(raw, dict) and isinstance(digest, str) and sha256_json(raw) == digest
    except (LookupError, TypeError, ValueError, RecursionError) as exc:
        raise JobPreflightError("frozen JobConfig is invalid JSON") from exc
    if not valid:
        raise JobPreflightError("frozen JobConfig hash does not match task record")
    if raw.get("schemaVersion") != schema:
        raise JobPreflightError("frozen JobConfig schema version does not match the task record")
    return raw


def frozen_config(job: _TaskRecord) -> JobConfig:
    config = config_from_dict(frozen_config_dict(job))
    if config.config_hash != job["config_hash"]:
        raise JobPreflightError("frozen JobConfig hash does not match task record")
    return config
