"""Record the outcome of a verified directory switch without replaying workers."""
from __future__ import annotations

from .db import StateDatabase


def record_published_export(
    database: StateDatabase, job_id: str, *, unlabeled: int, recover_failed_switch: bool = False,
) -> str:
    """Publish the terminal status and all parent repair effects in one WAL commit."""
    target = "succeeded_with_issues" if unlabeled else "succeeded"
    with database.transaction(immediate=True):
        job = database.get_job(job_id)
        if job["status"] in {"succeeded", "succeeded_with_issues"}:
            return str(job["status"])
        if recover_failed_switch and job["status"] == "failed":
            database.mark_interrupted(job_id, allow_failed=True)
        database.set_job_status(job_id, target, current_module_id="export")
        database.update_repair_parent_baselines(job_id)
        database.resolve_repaired_parent_issues(job_id)
    return target
