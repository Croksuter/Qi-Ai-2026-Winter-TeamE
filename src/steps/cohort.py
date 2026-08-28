"""cohortKaggle — one cut of the retyped database per competition cutoff.

Transactions and listening logs stop at the cutoff, and that cutoff's label
folds into ``members.churn``. A transaction after the cutoff is what decides
the label, so leaving them in would hand the answer to whatever trains on
this; and no other cutoff's label survives here — the churn table is consumed
and dropped, so the one label a cohort database carries is its own.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, WORK_DIR


def cohort_sql(cutoff: str, column: str) -> str:
    """Cut the retyped database down to one cutoff and fold its label in."""

    return f"""
CREATE OR REPLACE TABLE transactions_kept AS
SELECT * FROM transactions WHERE transaction_date <= DATE '{cutoff}';
DROP TABLE transactions;
ALTER TABLE transactions_kept RENAME TO transactions;

CREATE OR REPLACE TABLE user_logs_kept AS
SELECT * FROM user_logs WHERE date <= DATE '{cutoff}';
DROP TABLE user_logs;
ALTER TABLE user_logs_kept RENAME TO user_logs;

CREATE OR REPLACE TABLE members_labelled AS
SELECT m.*, c.{column} AS churn
FROM members m
LEFT JOIN churn c USING (msno);
DROP TABLE members;
ALTER TABLE members_labelled RENAME TO members;

DROP TABLE churn;
"""


def cohort_contract(cutoff: str, column: str) -> str:
    """Assert the cut actually happened and the label survived it."""

    return f"""
WITH violations AS (
    SELECT 'transactions past the cutoff: ' || count(*)::VARCHAR AS violation
    FROM transactions WHERE transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'user logs past the cutoff: ' || count(*)::VARCHAR
    FROM user_logs WHERE date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'members carrying no churn column'
    FROM duckdb_columns()
    WHERE table_name = 'members'
    HAVING count(*) FILTER (WHERE column_name = 'churn') = 0
)
SELECT error('{column} cohort contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""


def build(retyped_db: Path, out_db: Path, cutoff: str, label_column: str, tag: str) -> None:
    (
        FeatureEngineer(db_path=retyped_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.cohort.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc=f"cut the decoded database down to the {cutoff} cutoff",
        )
        .sql(
            cohort_sql(cutoff, label_column),
            desc=f"stop the data at {cutoff} and fold the label in",
        )
        .sql(
            cohort_contract(cutoff, label_column),
            desc="nothing past the cutoff survived the cut",
        )
        .table_summary(
            ("members", "transactions", "user_logs"),
            desc=f"the {cutoff} cohort",
        )
        .export(
            db_path=out_db,
            overwrite=True,
            desc="write the cohort database",
        )
    )
