"""Small per-job totals for keyset pages. Confirmation still checks the source rows."""

from __future__ import annotations

import sqlite3

from .db_counters import counter_schema


_TARGET = "{row}.current_module_id='count_review'"
_PENDING = "{row}.status='pending'"
_SAME_SAMPLE = "job_id={row}.job_id AND sample_id={row}.sample_id"

COUNT_REVIEW_SCHEMA = counter_schema(
    "count_review_targets",
    """SELECT job_id,COUNT(*) FROM sample_state WHERE current_module_id='count_review' GROUP BY job_id""",
    {"sample_state": ("current_module_id", _TARGET)},
) + counter_schema(
    "count_review_pending",
    """SELECT d.job_id,COUNT(*) FROM count_review_decisions AS d
       JOIN sample_state AS st ON st.job_id=d.job_id AND st.sample_id=d.sample_id
       WHERE d.status='pending' AND st.current_module_id='count_review' GROUP BY d.job_id""",
    {
        "sample_state": ("current_module_id", _TARGET + " AND EXISTS(SELECT 1 FROM count_review_decisions WHERE "
                         + _SAME_SAMPLE + " AND status='pending')"),
        "count_review_decisions": ("status", _PENDING + " AND EXISTS(SELECT 1 FROM sample_state WHERE "
                                   + _SAME_SAMPLE + " AND current_module_id='count_review')"),
    },
)


def count_review_totals(connection: sqlite3.Connection, job_id: str) -> tuple[int, int]:
    row = connection.execute(
        """SELECT (SELECT remaining FROM count_review_targets WHERE job_id=?),
                  (SELECT remaining FROM count_review_pending WHERE job_id=?)""",
        (job_id, job_id),
    ).fetchone()
    return int(row[0] or 0), int(row[1] or 0)
