"""Connection identity, request bounds and policy shared by NL consumers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .contracts import NL_MOSS_PROMPT_VERSION

if TYPE_CHECKING:
    from .db import StateDatabase
    from .credentials import DpapiCredentialStore
    from .nl_profiles import NlApiProfileStore


DEFAULT_POLICY = {
    "concurrency": 3, "maxRequestsPerMinute": 60, "maxHttpAttempts": 10_000,
    "mainAttempts": 3, "backupEnabled": False, "backupAttempts": 2,
    "connectTimeoutSeconds": 10, "writeTimeoutSeconds": 30, "readTimeoutSeconds": 120,
    "poolTimeoutSeconds": 30, "temperature": 0.7, "topP": 0.95, "maxTokens": 2048,
    "maxImagePixels": 8_000_000, "maxImageSide": 4096, "jpegQuality": 95,
    "maxEncodedImageBytes": 12_582_912, "maxJsonContextBytes": 262_144,
    "maxResponseBodyBytes": 1_048_576, "maxNlBytes": 16_384,
}
WORKER_POLICY_KEYS = frozenset(DEFAULT_POLICY) - {"maxHttpAttempts"}


MOSS_BUDGET_ERROR = "nl_budget_unconfirmed: MOSS requires an image API budget. Run preflight again."


def moss_budget_confirmed(
    database: StateDatabase, job_id: str, nl: dict[str, object], input_mode: object,
) -> bool:
    """Old TXT/MOSS checks advertised zero requests, even for paid generation."""
    if input_mode != "nl" or nl.get("promptVersion") != NL_MOSS_PROMPT_VERSION or not nl.get("enabled"):
        return True
    policy = nl.get("apiPolicy")
    maximum = policy.get("maxHttpAttempts") if isinstance(policy, dict) else None
    if type(maximum) is not int or maximum < 1:
        return False
    try:
        progress = database.get_preflight_progress(job_id)
    except KeyError:
        # Synchronous preflight and derived tasks keep only the frozen limit.
        return True
    try:
        summary = json.loads(str(progress["summary_json"]))
        budget = summary["api"]["httpAttemptBudget"]
        return progress["status"] == "completed" and type(budget) is int and budget == maximum
    except (KeyError, ValueError, TypeError, RecursionError):
        return False


def nl_http_attempt_budget(candidate_count: int) -> int:
    """ROADMAP.md:833 default per-job hard budget: candidateCount + ceil(candidateCount * 5%)."""
    if candidate_count < 0:
        raise ValueError("NL candidate count must not be negative")
    return candidate_count + math.ceil(candidate_count * 0.05)


def nl_request_projection(candidate_count: int, policy: dict[str, object] | None = None, *, upload_bytes: int = 0) -> dict[str, int]:
    """Preflight projection: minimum / worst-case request counts and estimated upload bytes."""
    values = dict(DEFAULT_POLICY) | dict(policy or {})
    main = int(values["mainAttempts"])
    backup = int(values["backupAttempts"]) if values["backupEnabled"] is True else 0
    return {
        "candidateCount": candidate_count,
        "minimumRequests": candidate_count,
        "worstCaseRequests": candidate_count * (main + backup),
        "maxHttpAttempts": max(1, nl_http_attempt_budget(candidate_count)),
        "estimatedUploadBytes": upload_bytes,
    }


@dataclass(frozen=True)
class NlApiCredentials:
    endpoint: str
    model: str
    apiKey: str = field(repr=False)
    backupModel: str | None = None
    protocol: str = "openai_chat_completions"
    providerLabel: str = ""
    jsonMode: str = "prompt_only"
    revision: int = 1
    requestPolicy: dict[str, object] | None = None
    # Profiles have independent revision sequences. Only the task counter
    # orders edits across two different profiles.
    taskRevision: int | None = None

    def newer_than(self, current: "NlApiCredentials") -> bool:
        if self.taskRevision is not None:
            return self.taskRevision > (current.taskRevision or 0)
        return current.taskRevision is None and self.revision > current.revision

    @classmethod
    def from_runtime(
        cls, runtime: dict[str, object], secret: str, *, task_revision: int | None,
    ) -> "NlApiCredentials":
        return cls(
            str(runtime["endpoint"]), str(runtime["model"]), secret,
            runtime.get("backupModel") if isinstance(runtime.get("backupModel"), str) else None,
            str(runtime.get("protocol", "openai_chat_completions")),
            str(runtime.get("providerLabel", "gemini-relay")), str(runtime.get("jsonMode", "prompt_only")),
            int(runtime.get("revision", 1)),
            dict(runtime["policy"]) if task_revision is not None and isinstance(runtime.get("policy"), dict) else None,
            task_revision,
        )


def resolve_credentials(
    nl: dict[str, object], evidence: dict[str, object], *,
    profiles: NlApiProfileStore, store: DpapiCredentialStore,
) -> NlApiCredentials:
    """Only a validated task snapshot or an acknowledged switch supersedes the original connection."""
    applied = evidence.get("_nlApiRuntime")
    runtime = applied if applied is not None else nl.get("apiRuntime")
    if runtime is not None:
        revision = evidence.get("_nlApiTaskRevision", 0) if applied is not None else None
        if not isinstance(runtime, dict) or (revision is not None and (type(revision) is not int or revision < 0)):
            raise ValueError("NL API runtime is invalid")
        secret = store.load(str(runtime["credentialRef"]))
        return NlApiCredentials.from_runtime(runtime, secret, task_revision=revision)
    # Legacy snapshots have only a profile id.
    profile_id = nl.get("apiProfileId", "default")
    profile = next((item for item in profiles.load_all() if item.profileId == profile_id), None)
    if profile is None:
        raise ValueError("NL profile is unavailable")
    return NlApiCredentials(
        profile.endpoint, profile.model, store.load(profile.apiCredentialRef), profile.backupModel,
        profile.protocol, profile.providerLabel, profile.jsonMode, profile.revision,
    )


def request_policy(
    value: object, *, batch_size: int, sample_count: int, overrides: object = None,
) -> dict[str, object]:
    # A connection change must not expand the preflight candidate budget by omission.
    if overrides is not None:
        if not isinstance(value, dict) or not isinstance(overrides, dict):
            raise ValueError("NL API policy is invalid")
        value = {**value, **overrides}
    if not isinstance(value, dict) or set(value) - set(DEFAULT_POLICY) or "concurrency" in value:
        raise ValueError("NL API policy is invalid")
    policy = {key: value.get(key, default) for key, default in DEFAULT_POLICY.items()}
    policy["concurrency"] = batch_size
    if "maxHttpAttempts" not in value:
        # F30: an unfrozen budget follows the dataset size instead of a flat constant.
        policy["maxHttpAttempts"] = max(1, nl_http_attempt_budget(sample_count))
    if type(policy["concurrency"]) is not int or not 1 <= policy["concurrency"] <= 16:
        raise ValueError("NL concurrency is invalid")
    rpm = policy["maxRequestsPerMinute"]
    if rpm != "unlimited" and (type(rpm) is not int or not 1 <= rpm <= 100_000):
        raise ValueError("NL RPM is invalid")
    for name, maximum in (("maxHttpAttempts", 10_000_000), ("mainAttempts", 3), ("backupAttempts", 2), ("connectTimeoutSeconds", 120), ("writeTimeoutSeconds", 120), ("readTimeoutSeconds", 600), ("poolTimeoutSeconds", 120), ("maxTokens", 16_384)):
        if type(policy[name]) is not int or not 1 <= policy[name] <= maximum:
            raise ValueError(f"NL policy {name} is invalid")
    if type(policy["backupEnabled"]) is not bool:
        raise ValueError("NL backup policy is invalid")
    for name, expected in (("maxImagePixels", 8_000_000), ("maxImageSide", 4096), ("jpegQuality", 95), ("maxEncodedImageBytes", 12_582_912), ("maxJsonContextBytes", 262_144), ("maxResponseBodyBytes", 1_048_576), ("maxNlBytes", 16_384)):
        if policy[name] != expected:
            raise ValueError(f"NL policy {name} is frozen")
    for name in ("temperature", "topP"):
        if isinstance(policy[name], bool) or not isinstance(policy[name], (int, float)) or not 0 <= float(policy[name]) <= 2:
            raise ValueError(f"NL policy {name} is invalid")
    return policy
