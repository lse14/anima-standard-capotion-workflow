"""SQLite counters shared by review and repair screens."""
from __future__ import annotations


def counter_schema(name: str, source: str, changes: dict[str, tuple[str, str]]) -> str:
    """Keep an exact per-job count using fixed internal predicates.

    Each match contributes one unit. Either side of a join may arrive
    first, move out of scope, or be deleted. The other side must still exist when
    subtracting a match. SQLite rolls back the total with the underlying edit.
    """
    statements = [f"""
CREATE TABLE IF NOT EXISTS {name} (
    job_id TEXT PRIMARY KEY REFERENCES jobs(job_id) ON DELETE CASCADE,
    remaining INTEGER NOT NULL CHECK(remaining>=0)
);
DELETE FROM {name};
INSERT INTO {name}(job_id,remaining) {source};
"""]
    for table, (columns, match) in changes.items():
        remove = f"""UPDATE {name} SET remaining=remaining-1
                     WHERE job_id=OLD.job_id AND {match.format(row='OLD')};"""
        add = f"""INSERT INTO {name}(job_id,remaining)
                  SELECT NEW.job_id,1 WHERE {match.format(row='NEW')}
                  ON CONFLICT(job_id) DO UPDATE SET remaining=remaining+1;"""
        fields = "job_id,sample_id," + columns
        changed = " OR ".join(f"OLD.{key} IS NOT NEW.{key}" for key in fields.split(","))
        for verb, event, body in (
            ("insert", f"INSERT ON {table}", add),
            ("delete", f"DELETE ON {table}", remove),
            ("update", f"UPDATE OF {fields} ON {table} WHEN {changed}", remove + "\n" + add),
        ):
            trigger = f"{name}_{table}_{verb}"
            statements.append(f"""
DROP TRIGGER IF EXISTS {trigger};
CREATE TRIGGER {trigger} AFTER {event}
BEGIN
    {body}
END;
""")
    return "".join(statements)
