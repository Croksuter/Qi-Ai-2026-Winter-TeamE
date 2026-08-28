"""rawfeature — the labelled cohort with observed values validated.

Keeps only the members this cutoff's snapshot labels, then runs every check
that observed columns alone can decide: presence in all three tables inside
the cutoff window, a members_v3 record to hang tenure on, unambiguous
transaction days, sane listening totals, plausible expiry dates. Nothing is
derived here; every check on a derived column waits for the engineering stage.

All of it runs on data the cutoff has already truncated, so no member can be
excluded for an anomaly only the label side of the cutoff would have shown us
— the first study filtered the full ledger and had exactly that leak.

The label is ``members.churn`` renamed to ``is_churn``; no other cutoff's
label exists in this database. To reimpose the first study's narrower cohort,
join the retyped database's churn table and require ``cutoff_0131 = 0``.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, WORK_DIR, common_users_sql, exclude_users_sql

TABLES = ("transactions", "user_logs", "members")

# The cohort database carries the whole usable domain with the label NULL
# outside the cohort, so the cut is a WHERE on members.churn applied to every
# table at once.
_COHORT_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_labelled AS
SELECT target.* FROM {table} AS target
JOIN _cohort_members_temp AS cohort ON target.msno = cohort.msno;
DROP TABLE {table};
ALTER TABLE {table}_labelled RENAME TO {table};
"""
    for table in ("members", "transactions", "user_logs")
)
FILTER_TO_LABELLED_COHORT = f"""
CREATE OR REPLACE TABLE _cohort_members_temp AS
SELECT msno
FROM members
WHERE churn IN (0, 1);
{_COHORT_FILTER}
DROP TABLE IF EXISTS _cohort_members_temp;
"""

# The label column takes the name every formula downstream knows it by, and
# the integer id takes the legacy schema's name so the 34-column output stays
# schema-compatible with the first study's.
RENAME_TO_LEGACY_SCHEMA = "ALTER TABLE members RENAME COLUMN churn TO is_churn;\n" + "\n".join(
    f"ALTER TABLE {table} RENAME COLUMN msno TO user_id;" for table in TABLES
)

# The retyped database already dropped members with no transactions or no logs
# at all; this residual filter drops the ones whose first transaction or log
# falls after this cutoff.
_COMMON = " INTERSECT ".join(f"SELECT DISTINCT user_id FROM {table}" for table in TABLES)
_COMMON_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_kept AS
SELECT t.* FROM {table} t WHERE t.user_id IN (SELECT user_id FROM _common_user_temp);
DROP TABLE {table};
ALTER TABLE {table}_kept RENAME TO {table};
"""
    for table in TABLES
)
FILTER_COMMON_USERS = f"""
CREATE OR REPLACE TABLE _common_user_temp AS {_COMMON};
{_COMMON_FILTER}
DROP TABLE IF EXISTS _common_user_temp;
"""

# The cohort database carries a members row for every msno, attributes NULL
# when members_v3 never described them. registration_dur is undefined without
# a registration date, and the first study's cohort — built from members_v3
# alone — never contained these members, so they leave here too.
EXCLUDE_UNDESCRIBED_MEMBERS = exclude_users_sql(
    "SELECT user_id FROM members WHERE registration_init_time IS NULL",
    TABLES,
    temp_table="_undescribed_members_temp",
)

# Two or more non-cancel transactions on one day means the day's subscription
# state is ambiguous, so the member is unusable.
EXCLUDE_DUPLICATE_TRANSACTIONS = exclude_users_sql(
    """
WITH non_cancel_txns AS (
    SELECT * FROM transactions WHERE is_cancel = 0
),
user_date_counts AS (
    SELECT user_id, transaction_date
    FROM non_cancel_txns
    GROUP BY user_id, transaction_date
    HAVING COUNT(*) >= 2
)
SELECT DISTINCT user_id FROM user_date_counts
""",
    TABLES,
    temp_table="_duplicate_txn_users_temp",
)

# Negative or beyond-24h listening totals are corrupt readings, not zero
# listening, so they become NULL and then take their member with them.
NULLIFY_TOTAL_SECS = """
CREATE OR REPLACE TABLE user_logs_temp AS
SELECT
    * EXCLUDE (total_secs),
    CASE
        WHEN total_secs < 0 THEN NULL
        WHEN total_secs > 86400 THEN NULL
        ELSE total_secs
    END AS total_secs
FROM user_logs;
DROP TABLE user_logs;
ALTER TABLE user_logs_temp RENAME TO user_logs;
"""

EXCLUDE_NULL_TOTAL_SECS = exclude_users_sql(
    "SELECT DISTINCT user_id FROM user_logs WHERE total_secs IS NULL",
    TABLES,
    temp_table="_null_total_secs_users_temp",
)

EXCLUDE_OUT_OF_RANGE_EXPIRY = exclude_users_sql(
    """
SELECT DISTINCT user_id
FROM transactions
WHERE YEAR(membership_expire_date) < 2015
   OR YEAR(membership_expire_date) > 2017
""",
    TABLES,
    temp_table="_out_of_range_expire_users_temp",
)


def build(cohort_db: Path, out_db: Path, tag: str) -> None:
    (
        FeatureEngineer(db_path=cohort_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.rawfeature.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc="work on a disposable copy of the cohort database",
        )
        .sql(
            FILTER_TO_LABELLED_COHORT,
            desc="keep the members this cutoff's snapshot labels",
        )
        .sql(
            RENAME_TO_LEGACY_SCHEMA,
            desc="churn to is_churn and msno to user_id, the names the legacy formulas use",
        )
        .set(desc="baseline the chain on the cohort tables, before any filter runs")
        .sql(
            FILTER_COMMON_USERS,
            desc="drop members whose first transaction or log falls after this cutoff",
        )
        .sql(
            EXCLUDE_UNDESCRIBED_MEMBERS,
            desc="drop members members_v3 never described; registration_dur needs a date",
        )
        .sql(
            EXCLUDE_DUPLICATE_TRANSACTIONS,
            desc="drop members with two non-cancel transactions on one day",
        )
        .sql(
            NULLIFY_TOTAL_SECS,
            desc="listening totals outside [0, 86400] seconds are corrupt readings",
        )
        .sql(
            EXCLUDE_NULL_TOTAL_SECS,
            desc="drop members carrying an unusable listening total",
        )
        .sql(
            EXCLUDE_OUT_OF_RANGE_EXPIRY,
            desc="drop members whose membership expires outside 2015-2017",
        )
        .sql(
            common_users_sql(TABLES),
            desc="the observed-value filters must have landed on all three tables together",
        )
        .export(
            db_path=out_db,
            overwrite=True,
            desc="the cohort with observed values validated, nothing derived",
        )
    )
