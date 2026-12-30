from __future__ import annotations

import hashlib
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .annotation_json import ClassifyJsonError, parse_annotation_json
from .contracts import JobConfig, ProgressEvent, SampleRunState, pipeline_module_ids, utc_now
from .db import StateDatabase
from .db_repair_counts import MATCHING_SAMPLE
from .nl_overlay import NlOverlayWriter
from .overlay import BaselineView, OverlayLayout, WorkingAnnotationView
from .path_safety import ImageIdentityError, PathSafetyError, checked_manifest_image


@dataclass(frozen=True)
class ManualNlSelection:
    """Validate a bounded manual selection against its parent's frozen evidence."""

    issue_ids: tuple[str, ...] = ()
    sample_id: int | None = None
    for_manual_write: bool = False
    manual_text: str | None = field(default=None, repr=False)

    def seed_if_requested(
        self, database: StateDatabase, child: str, targets: list[tuple[int, str]],
    ) -> None:
        if self.manual_text is None:
            return
        ((sample_id, issue_id),) = targets
        NlManualWriteService(database, child).seed(
            sample_id=sample_id, issue_id=issue_id, nl=self.manual_text, confirmed=True, during_preparation=True,
        )

    def targets(
        self, database: StateDatabase, parent: sqlite3.Row, config: JobConfig, dataset: Path,
    ) -> list[tuple[int, str]]:
        job_id = str(parent["job_id"])
        if parent["status"] not in {"reviewing", "failed", "succeeded"}:
            raise ValueError("manual NL retry requires a reviewed NL task")
        order = pipeline_module_ids(config.schemaVersion)
        if parent["current_module_id"] not in order or order.index(parent["current_module_id"]) < order.index("nl"):
            raise ValueError("manual NL retry requires a review stage at or after NL")
        if self.sample_id is not None:
            condition = "sample_id=? ORDER BY issue_id LIMIT 1"
            keys = (self.sample_id,)
        else:
            condition = "issue_id IN (" + ",".join("?" for _ in self.issue_ids) + ")"
            keys = self.issue_ids
        rows = database.connection.execute(
            f"""SELECT sample_id,issue_id FROM issues AS i WHERE job_id=? AND module_id='nl'
                    AND resolved_at IS NULL AND retriable=0 AND sample_id IS NOT NULL
                    AND {MATCHING_SAMPLE} AND {condition}""",
            (job_id, *keys),
        )
        targets = [(int(row["sample_id"]), str(row["issue_id"])) for row in rows]
        if not targets or len(targets) != len(keys):
            raise ValueError("manual NL retry requires unresolved non-retriable NL issues")
        if len({sample_id for sample_id, _ in targets}) != len(targets):
            raise ValueError("manual NL retry requires at most one issue per sample")
        if self.manual_text is not None:
            NlManualWriteService.validate_text(self.manual_text)
        elif not self.for_manual_write:
            nl = config.nl
            if nl.get("enabled") is not True or nl.get("apiEnabled") is not True or nl.get("useImage") is not True:
                raise ValueError("manual NL retry requires image-enabled API NL configuration")
            policy = nl.get("apiPolicy")
            if not isinstance(policy, dict) or type(policy.get("maxHttpAttempts")) is not int:
                raise ValueError("frozen NL API budget is invalid")
            used = database.module_diagnostic_count(job_id, "nl", "nl_http_attempts")
            if used >= int(policy["maxHttpAttempts"]) + int(parent["api_budget_extra"]):
                raise ValueError("NL API budget is exhausted")
            for sample_id, _ in targets:
                sample = database.get_sample_with_state(job_id, sample_id)
                try:
                    checked_manifest_image(dataset, sample, check_readable=True)
                except ImageIdentityError as exc:
                    raise ValueError("manual NL retry image changed after preflight") from exc
                except (OSError, PathSafetyError) as exc:
                    raise ValueError("manual NL retry image is missing or unreadable") from exc
        return targets


class NlManualWriteService:
    """Seed a confirmed NL edit into a prepared NL repair child."""

    def __init__(self, database: StateDatabase, job_id: str) -> None:
        self.database = database
        self.job_id = job_id

    @staticmethod
    def validate_text(nl: str) -> bytes:
        try:
            encoded = nl.encode("utf-8")
        except (AttributeError, UnicodeEncodeError) as exc:
            raise ValueError("manual NL text must be valid UTF-8") from exc
        if not nl.strip():
            raise ValueError("manual NL text must not be blank")
        if len(encoded) > 16_384:
            raise ValueError("manual NL text exceeds 16 KiB")
        return encoded

    def _parent_issue(self, *, sample_id: int, issue_id: str | None) -> object:
        parent_job_id = self.database.repair_parent_job_id(self.job_id)
        if parent_job_id is None:
            raise ValueError("manual NL write requires a repair child")
        rows = self.database.connection.execute(
            """SELECT i.* FROM repair_target_issues AS r
               JOIN issues AS i ON i.issue_id=r.parent_issue_id AND i.sample_id=r.sample_id
               WHERE r.repair_job_id=? AND r.sample_id=? AND i.job_id=? AND i.module_id='nl'
                 AND i.resolved_at IS NULL AND i.retriable=0 LIMIT 2""",
            (self.job_id, sample_id, parent_job_id),
        ).fetchall()
        if len(rows) != 1 or (issue_id is not None and rows[0]["issue_id"] != issue_id):
            raise ValueError("manual NL write issue identity is invalid")
        return rows[0]

    def seed(
        self, *, sample_id: int, issue_id: str | None, nl: str, confirmed: bool, during_preparation: bool = False,
    ) -> dict[str, object]:
        if not confirmed:
            raise ValueError("manual NL write requires explicit confirmation")
        encoded = self.validate_text(nl)
        job = self.database.get_job(self.job_id)
        expected = ("preflighting", None) if during_preparation else ("preparing_workspace", "workspace")
        if (job["status"], job["current_module_id"]) != expected:
            raise ValueError("manual NL write requires a prepared repair child")
        issue = self._parent_issue(sample_id=sample_id, issue_id=issue_id)
        target = self.database.connection.execute(
            "SELECT repair_start_module FROM repair_targets WHERE repair_job_id=? AND sample_id=?",
            (self.job_id, sample_id),
        ).fetchone()
        if target is None or target["repair_start_module"] != "nl":
            raise ValueError("manual NL write sample is not an NL repair target")
        row = self.database.get_sample_with_state(self.job_id, sample_id)
        if row["status"] != "pending":
            raise ValueError("manual NL write sample is not pending")
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root:
            raise ValueError("manual NL write requires an annotation overlay")
        layout = OverlayLayout.open_existing(overlay_root, self.job_id)
        view = WorkingAnnotationView(BaselineView(layout.dataset_root), layout)
        try:
            projection = parse_annotation_json(view.read(str(row["annotation_key"]), ".json"))
        except ClassifyJsonError as exc:
            raise ValueError("manual NL write requires valid working JSON") from exc
        if projection is None:
            raise ValueError("manual NL write requires existing working JSON")
        lease_id = f"manual-nl-{uuid.uuid4().hex}"
        before = SampleRunState(
            sampleId=sample_id,
            txtProvenance=row["txt_provenance"],
            currentModuleId=row["current_module_id"],
            status=row["status"],
            attempt=int(row["attempt"]),
            leaseId=row["lease_id"],
            workerInstanceId=row["worker_instance_id"],
            leaseExpiresAt=row["lease_expires_at"],
            preparedArtifactRelativePath=row["prepared_artifact_relative_path"],
            preparedArtifactSha256=row["prepared_artifact_sha256"],
        )
        self.database.set_sample_state(
            self.job_id,
            sample_id,
            SampleRunState(
                sampleId=sample_id,
                txtProvenance=row["txt_provenance"],
                currentModuleId="nl",
                status="leased",
                attempt=int(row["attempt"]) + 1,
                leaseId=lease_id,
                workerInstanceId="manual-review",
                leaseExpiresAt=utc_now(),
            ),
        )
        try:
            NlOverlayWriter(self.database, layout, view, self.job_id).write_value(
                sample_id=sample_id,
                lease_id=lease_id,
                annotation_key=str(row["annotation_key"]),
                projection=projection,
                nl=nl,
                history_source="manual",
            )
            self.database.complete_leased_sample(
                self.job_id, sample_id, lease_id=lease_id, allowed_statuses=("prepared",),
            )
            self.database.append_event(ProgressEvent(
                self.job_id,
                int(job["last_event_id"]) + 1,
                "nl",
                "completed",
                1,
                int(job["sample_count"]),
                str(job["config_hash"]),
                int(row["attempt"]) + 1,
                sampleId=sample_id,
                issueCode=str(issue["code"]),
                message=f"manual NL write sha256={hashlib.sha256(encoded).hexdigest()}",
            ))
        except Exception:
            self.database.set_sample_state(self.job_id, sample_id, before)
            raise
        return {"jobId": self.job_id, "sampleId": sample_id, "issueId": str(issue["issue_id"]), "written": True}
