"""Index and count exactly the rows visible to Token Budget review."""

from __future__ import annotations

import sqlite3

from .db_counters import counter_schema


def _open(alias: str) -> str:
    prefix = alias + "." if alias else ""
    return (
        f"{prefix}module_id='token_budget' AND {prefix}code='token_budget_overflow' "
        f"AND {prefix}resolved_at IS NULL AND {prefix}blocking=1"
    )


_TARGETS = f"""FROM issues AS i JOIN samples AS s
                  ON s.job_id=i.job_id AND s.sample_id=i.sample_id
               WHERE {_open("i")} AND s.in_processing_scope=1"""


# Schema migration runs this backfill once in the same transaction as the
# triggers. Existing issues may predate the sample, or outlive a removed one.
TOKEN_REVIEW_SCHEMA = f"""
CREATE INDEX IF NOT EXISTS idx_token_review_recovery ON sample_state(job_id,sample_id)
    WHERE current_module_id='token_budget' AND status IN ('leased','prepared')
      AND worker_instance_id='token-budget-review';
CREATE INDEX IF NOT EXISTS idx_token_review_open ON issues(job_id,sample_id)
    WHERE {_open("")};
""" + counter_schema(
    "token_review_counts",
    f"SELECT i.job_id,COUNT(*) {_TARGETS} GROUP BY i.job_id",
    {
        "issues": ("module_id,code,blocking,resolved_at", _open("{row}") + """
            AND EXISTS(SELECT 1 FROM samples WHERE job_id={row}.job_id
                AND sample_id={row}.sample_id AND in_processing_scope=1)"""),
        "samples": ("in_processing_scope", """{row}.in_processing_scope=1 AND EXISTS(
            SELECT 1 FROM issues WHERE job_id={row}.job_id AND sample_id={row}.sample_id AND """ + _open("") + ")"),
    },
)


def review_page(
    connection: sqlite3.Connection, job_id: str, after: int | None, limit: int,
) -> tuple[list[sqlite3.Row], int]:
    """Caller holds one read snapshot for the cursor and its exact total."""
    rows = list(connection.execute(
        f"""SELECT i.sample_id,s.relative_image_path {_TARGETS}
            AND i.job_id=? AND i.sample_id>? ORDER BY i.sample_id LIMIT ?""",
        (job_id, after or 0, limit + 1),
    ))
    count = connection.execute("SELECT remaining FROM token_review_counts WHERE job_id=?", (job_id,)).fetchone()
    return rows, 0 if count is None else int(count[0])
