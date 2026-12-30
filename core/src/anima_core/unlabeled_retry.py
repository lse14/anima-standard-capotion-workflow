"""Read-only projection from a completed export to a new, unrelated v10 draft."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .contracts import sha256_json
from .custom_replace_index import inspect_custom_replace_index
from .export_summary import unlabeled_output_folder
from .manifest import ManifestBuilder
from .path_safety import canonicalize, ensure_within, safe_relative_path, validate_source_output, windows_key


FROZEN_RESOURCE_FIELDS = frozenset({
    "resourceManifestRelativePath", "resourceFingerprint", "contextLimit",
    "wikiDataSourceId", "dictionaryEntryCount", "resourceProfile", "customResourceContentSha256",
})


def retry_draft_from_frozen_config(config_json: str, *, source_root: Path) -> dict[str, Any]:
    """Preserve user settings, never a previous task's runtime, credentials or budget."""
    draft = json.loads(config_json)
    if not isinstance(draft, dict) or draft.get("schemaVersion") != 10 or not source_root.is_absolute():
        raise ValueError("unlabeled retry requires an absolute directory and a v10 task")
    draft["sourceRoot"] = str(source_root)
    draft.pop("outputRoot", None)
    if draft.get("workMode") == "full_copy":
        # The new copy must be outside both the original output and its retry input.
        dataset = source_root.parent.parent
        draft["outputRoot"] = str(dataset.with_name(f"{dataset.name}.retry-{source_root.name}"))

    try:
        sections = [draft[name] for name in ("caption", "classify", "replace", "ocr", "tokenBudget")]
        sections.append(draft["dropout"]["quality"])
        for section in sections:
            for key in FROZEN_RESOURCE_FIELDS:
                section.pop(key, None)
        if draft["classify"]["indexMode"] == "custom":
            # The original absolute path is intentionally removed at confirmation.
            draft["classify"].pop("resourceId", None)
            draft["classify"]["customResourcePath"] = ""
        draft["replace"].pop("customIndexSha256", None)
        draft["replace"].pop("customIndexRuleCount", None)
        nl = draft["nl"]
        nl.pop("apiRuntime", None)
        policy = nl.get("apiPolicy", {})
        nl["apiPolicy"] = {
            "maxRequestsPerMinute": policy.get("maxRequestsPerMinute", 60),
            "backupEnabled": policy.get("backupEnabled", False),
        }
        nl.setdefault("apiProfileId", "")
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("invalid frozen configuration for unlabeled retry") from exc
    return draft


def build_retry_draft(job: Mapping[str, Any], *, unlabeled: int) -> dict[str, Any]:
    if job["status"] != "succeeded_with_issues" or not unlabeled or job["config_schema_version"] != 10:
        raise ValueError("unlabeled retry requires a partially successful v10 export")
    job_id = str(job["job_id"])
    token = job_id.replace("-", "")
    if not token.isascii() or not token.isalnum():
        raise ValueError("invalid unlabeled retry job identity")
    dataset = canonicalize(job["dataset_root"], must_exist=True, directory=True).value
    raw = str(job["config_json"])
    frozen = json.loads(raw)
    if (not isinstance(frozen, dict) or sha256_json(frozen) != job["config_hash"]
            or windows_key(dataset) != job["dataset_root_key"]):
        raise ValueError("the selected dataset or frozen configuration changed")
    folder = safe_relative_path(unlabeled_output_folder(job_id))
    source = ensure_within(dataset, dataset / folder.replace("\\", os.sep))
    draft = retry_draft_from_frozen_config(raw, source_root=source)
    expected_root = frozen.get("outputRoot") if draft.get("workMode") == "full_copy" else frozen.get("sourceRoot")
    if not isinstance(expected_root, str) or windows_key(expected_root) != windows_key(dataset):
        raise ValueError("unlabeled retry dataset does not match the completed export")
    builder = ManifestBuilder(source, recursive=draft["recursive"])
    if builder.count_candidate_images() != unlabeled:
        raise ValueError("unlabeled image count no longer matches the export summary")

    setup: list[str] = []
    if draft["workMode"] == "full_copy" and Path(draft["outputRoot"]).exists():
        # An earlier retry may already own the suggested output. Never reuse it.
        draft["outputRoot"] = ""
        setup.append("setup")
    else:
        validate_source_output(source, draft.get("outputRoot"), draft["workMode"])
    if draft["classify"]["indexMode"] == "custom":
        setup.append("classify")
    if draft["replace"]["indexMode"] == "custom":
        original = frozen["replace"]
        try:
            index = inspect_custom_replace_index(original["customIndexPath"])
            if index.sha256 != original.get("customIndexSha256") or index.rule_count != original.get("customIndexRuleCount"):
                raise ValueError("custom index changed")
        except (KeyError, OSError, ValueError, TypeError):
            draft["replace"]["customIndexPath"] = ""
            setup.append("replace")
    return {"jobId": job_id, "config": draft, "unlabeled": unlabeled, "requiresSetup": bool(setup), "setupSections": setup}
