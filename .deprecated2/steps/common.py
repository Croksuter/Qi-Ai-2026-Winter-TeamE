"""Shared paths, engine settings and SQL helpers every step leans on.

This file is part of every step's hash — and so is every ``common.*.sql``
file beside it: change either and every stage rebuilds, which is correct,
because all of them read these.

SQL lives in ``.sql`` files next to the step modules (``<step>.<what>.sql``),
injected into a chain by path: ``.sql(SQL_DIR / "retype.build-members.sql",
params={...})``. Placeholders use ``string.Template`` syntax (``$name``).
What stays in Python is only the SQL that is genuinely a program — the
per-table exclusion loops and the per-column contract builders below.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"
WORK_DIR = DATA_DIR / "work"
SPILL_DIR = WORK_DIR / "spill"
PROCESSED_DIR = DATA_DIR / "processed"

# Where the .sql files live: right beside the step modules.
SQL_DIR = Path(__file__).parent

THREADS = 8
# 4GB, not more: the host has 15GiB shared with an IDE and a full swap, and
# the kernel killed two 6GB builds under memory pressure. DuckDB spills to
# SPILL_DIR past this limit — slower, but it finishes.
MEMORY_LIMIT = "4GB"

# Engine settings shared by every chain. preserve_order stays off: nothing
# downstream reads insertion order — every consumer groups by user_id or
# windows with an explicit ORDER BY — so it only buys memory on the
# hundred-million-row scans. Summing doubles across eight threads is not
# bit-reproducible (~2e-14 drift): compare feature parity with a tolerance.
ENGINE = {
    "threads": THREADS,
    "memory_limit": MEMORY_LIMIT,
    "temp_directory": SPILL_DIR,
    "preserve_order": False,
}

# Window functions must not depend on DuckDB's physical scan order. Rows that
# still tie on every field below are exact transaction duplicates, so swapping
# them cannot change the resulting content multiset. The same ordering is
# baked into the sequence-construction SQL files.
TRANSACTION_ORDER_BY = (
    "transaction_date, membership_expire_date, is_cancel, is_auto_renew, "
    "payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid"
)


def exclude_users_sql(subquery: str, tables, *, temp_table: str) -> str:
    """Drop every row of ``tables`` belonging to a user ``subquery`` selects.

    The legacy filters all share this shape — materialise the offending user
    ids once, then rebuild each table without them via temp-table-and-rename
    rather than an in-place DELETE.
    """

    statements = [f"CREATE OR REPLACE TABLE {temp_table} AS {subquery};"]
    for table in tables:
        statements += [
            (
                f"CREATE OR REPLACE TABLE {table}_kept AS "
                f"SELECT * FROM {table} "
                f"WHERE user_id NOT IN (SELECT user_id FROM {temp_table});"
            ),
            f"DROP TABLE {table};",
            f"ALTER TABLE {table}_kept RENAME TO {table};",
        ]
    statements.append(f"DROP TABLE IF EXISTS {temp_table};")
    return "\n".join(statements)


def common_users_sql(tables, column: str = "user_id") -> str:
    """Assert every table carries exactly the same set of members.

    Each user-level exclusion has to land on all tables at once, or the feature
    joins silently start dropping rows.
    """

    reference = tables[0]
    checks = [
        f"""
        SELECT '{table} differs from {reference}' AS violation
        FROM (
            (SELECT DISTINCT {column} FROM {reference}
             EXCEPT SELECT DISTINCT {column} FROM {table})
            UNION ALL
            (SELECT DISTINCT {column} FROM {table}
             EXCEPT SELECT DISTINCT {column} FROM {reference})
        ) AS differences
        HAVING count(*) > 0
        """
        for table in tables[1:]
    ]
    violations = "\n        UNION ALL".join(checks)
    return f"""
    WITH violations AS ({violations})
    SELECT error('common-user invariant failed for {column}: ' || string_agg(violation, '; '))
    FROM violations
    HAVING count(*) > 0
    """
