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

SQL (no parameters — the table sets are fixed):

    rawfeature.filter-to-labelled-cohort.sql
    rawfeature.rename-to-legacy.sql
    rawfeature.filter-common-users.sql
    rawfeature.nullify-total-secs.sql

The user-level exclusions stay in Python below: each is the shared
``exclude_users_sql`` program applied to a small observed-value subquery.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR, common_users_sql, exclude_users_sql

TABLES = ("transactions", "user_logs", "members")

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
            SQL_DIR / "rawfeature.filter-to-labelled-cohort.sql",
            desc="keep the members this cutoff's snapshot labels",
        )
        .sql(
            SQL_DIR / "rawfeature.rename-to-legacy.sql",
            desc="churn to is_churn and msno to user_id, the names the legacy formulas use",
        )
        .set(desc="baseline the chain on the cohort tables, before any filter runs")
        .sql(
            SQL_DIR / "rawfeature.filter-common-users.sql",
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
            SQL_DIR / "rawfeature.nullify-total-secs.sql",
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
