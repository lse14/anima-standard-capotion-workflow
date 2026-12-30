"""Verify the complete Token Budget projection before Export can lease any work."""
from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable

from .contracts import SampleIssue, job_config_supports_token_budget
from .db import StateDatabase
from .db_primitives import repair_target_clause
from . import file_io
from .token_budget_overlay import TokenBudgetOverlayError, TokenBudgetOverlayWriter

_PAGE = 128
_STOP = {"paused", "cancelling", "cancelled_recoverable", "discarded", "interrupted", "failed"}


def _failure(job_id: str, row: sqlite3.Row) -> SampleIssue:
    sample_id = row["sample_id"]
    return SampleIssue(
        issueId=hashlib.sha256(f"{job_id}\0{sample_id}\0token_budget\0token_budget_export_gate_failed".encode()).hexdigest(),
        jobId=job_id, sampleId=sample_id, relativeImagePath=row["relative_image_path"],
        moduleId="token_budget", code="token_budget_export_gate_failed", severity="error", blocking=True,
        retriable=True, message="Token Budget verification failed before Export", attempt=0,
        repairStartModule="token_budget",
    )


def verify_export_budget(
    database: StateDatabase, job_id: str, config: dict[str, object],
    progress: Callable[[int, int], None] | None = None,
) -> bool:
    section = config.get("tokenBudget")
    if (not job_config_supports_token_budget(config.get("schemaVersion"))
            or not isinstance(section, dict) or section.get("enabled") is not True):
        return True
    max_tokens = section.get("maxTokens")
    caption_format = config.get("captionFormat")
    if type(max_tokens) is not int or max_tokens < 1 or not isinstance(caption_format, dict):
        raise TokenBudgetOverlayError("frozen Token Budget export gate configuration is invalid")

    def stopped() -> bool:
        return database.get_job(job_id)["status"] in _STOP

    if stopped():
        return False
    writer = TokenBudgetOverlayWriter.open_for_job(database, job_id)
    targets, params = repair_target_clause(database.connection, job_id, "export")
    scope = """ FROM samples s LEFT JOIN sample_state st
                   ON st.job_id=s.job_id AND st.sample_id=s.sample_id
                WHERE s.job_id=? AND s.in_processing_scope=1
                  AND (st.status IS NULL OR st.status NOT IN ('failed','skipped'))""" + targets
    query = """SELECT s.sample_id,s.relative_image_path,s.annotation_key,st.status,
                      EXISTS(SELECT 1 FROM issues i WHERE i.job_id=s.job_id AND i.sample_id=s.sample_id
                        AND i.module_id='token_budget' AND i.blocking=1 AND i.resolved_at IS NULL) AS blocked""" + scope
    if progress is not None:
        total = database.connection.execute("SELECT COUNT(*)" + scope, (job_id, *params)).fetchone()[0]
        progress(0, total)

    def verify(row: sqlite3.Row) -> SampleIssue | None:
        # File work is independent. Only the pipeline thread touches SQLite.
        if row["status"] is None:
            raise TokenBudgetOverlayError("missing sample state during export verification")
        if not row["blocked"]:
            try:
                writer.record_for_export(
                    sample_id=row["sample_id"], annotation_key=row["annotation_key"],
                    caption_format=caption_format, max_tokens=max_tokens,
                )
            except TokenBudgetOverlayError:
                return _failure(job_id, row)
        return None

    failed = False
    cursor: int | None = None
    checked = 0
    with file_io.file_pool() as pool:
        while not stopped():
            after = " AND s.sample_id>?" if cursor is not None else ""
            bounds = (cursor, _PAGE) if cursor is not None else (_PAGE,)
            page = database.connection.execute(
                query + after + " ORDER BY s.sample_id LIMIT ?", (job_id, *params, *bounds),
            ).fetchall()
            if not page:
                break
            cursor = page[-1]["sample_id"]
            errors = [issue for issue in file_io.map_file_work(verify, page, pool=pool) if issue is not None]
            if errors:
                with database.transaction(immediate=True):
                    if stopped():
                        return False
                    for issue in errors:
                        database.upsert_issue(issue)
            failed = failed or bool(errors) or any(row["blocked"] for row in page)
            checked += len(page)
            if progress is not None:
                progress(checked, total)
    if stopped():
        return False
    if failed:
        with database.transaction(immediate=True):
            job = database.get_job(job_id)
            if (job["status"], job["current_module_id"]) in {("running", "token_budget"), ("exporting", "export")}:
                database.set_job_status(job_id, "reviewing", current_module_id="token_budget")
    return not failed
