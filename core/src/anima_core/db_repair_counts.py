"""Repair eligibility shared by the live preview and child task creation."""
from __future__ import annotations

import sqlite3

from .db_counters import counter_schema


_THROUGH_NL = ("caption", "classify", "replace", "ocr", "nl")
REPAIR_MODULES = _THROUGH_NL + ("dropout", "token_budget", "export")


# Shared by manual selection and automatic repair. A job-level issue has no
# sample ID, and older sample issues may legitimately omit the display path.
MATCHING_SAMPLE = """EXISTS (
    SELECT 1 FROM samples AS s
     WHERE s.job_id=i.job_id AND s.sample_id=i.sample_id AND s.in_processing_scope=1
       AND (i.relative_image_path IS NULL OR i.relative_image_path=s.relative_image_path)
)"""


def repairable_issue(alias: str = "", *, reaches_nl: bool = False) -> str:
    """Build a predicate from fixed internal aliases and supported module IDs."""
    prefix = alias + "." if alias else ""
    modules = _THROUGH_NL if reaches_nl else REPAIR_MODULES
    values = ",".join(f"'{name}'" for name in modules)
    # Oversize OCR issues predate worker-side downscaling. Only those legacy
    # non-retriable rows are eligible for automatic repair.
    return (
        f"{prefix}resolved_at IS NULL "
        f"AND {prefix}severity IN ('warning','error') "
        f"AND ({prefix}retriable=1 OR ({prefix}module_id='ocr' AND {prefix}code='ocr_image_too_large')) "
        f"AND {prefix}repair_start_module IN ({values})"
    )


def _distinct_samples(name: str, *, reaches_nl: bool) -> str:
    # A qualifying issue changes the count only if it is the first or last
    # for the sample. Exclude the updated row even when a retry replaces its
    # public issue_id. The internal SQLite rowid stays stable on these updates.
    unique = "{row}.sample_id IS NOT NULL AND " + repairable_issue("{row}", reaches_nl=reaches_nl) + """
        AND NOT EXISTS(SELECT 1 FROM issues AS sibling
            WHERE sibling.job_id={row}.job_id AND sibling.sample_id={row}.sample_id
              AND sibling.rowid<>{row}.rowid AND """ + repairable_issue("sibling", reaches_nl=reaches_nl) + ")"
    return counter_schema(
        name,
        "SELECT job_id,COUNT(DISTINCT sample_id) FROM issues WHERE "
        + repairable_issue(reaches_nl=reaches_nl) + " GROUP BY job_id",
        {"issues": ("module_id,code,retriable,severity,repair_start_module,resolved_at", unique)},
    )


REPAIR_COUNT_SCHEMA = _distinct_samples("repair_sample_counts", reaches_nl=False) + _distinct_samples(
    "repair_nl_counts", reaches_nl=True,
)


def repair_counts(connection: sqlite3.Connection, job_id: str) -> tuple[int, int]:
    row = connection.execute(
        """SELECT (SELECT remaining FROM repair_sample_counts WHERE job_id=?),
                  (SELECT remaining FROM repair_nl_counts WHERE job_id=?)""",
        (job_id, job_id),
    ).fetchone()
    return int(row[0] or 0), int(row[1] or 0)
