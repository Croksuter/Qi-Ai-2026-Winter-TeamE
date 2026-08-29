"""engineeredFeature — engineering, derived-value validation, the 34 features.

One chain from the rawfeature database: split transactions into subscription
runs, pin each member to the labeller's own anchor, validate every derived
value (plan-day bounds, irreconcilable cancels, the anchor expiry landing in
the target month), then assemble the first study's 34 feature formulas,
untouched. The sequence table is dropped before export — it ships in the
sequential database instead — but not before its fingerprint (row count,
member count, a sum over every row's whole-row hash) is written to
``transactions_seq_fingerprint``, so the sequential step can prove its rebuild
is the same table and not a near copy.

The anchor keeps the labeller's definition. ``WSDMChurnLabeller.scala``
derives each member's membership expiry from transactions on or before the
cutoff and reads churn off what follows; the anchor pins the member to that
same transaction, and the cutoff contract fails the build if any transaction
a feature reads sits past the cutoff. (The legacy pipeline searched the whole
history for a target-month expiry; for the 3.7% of members whose anchor
turned out to be a target-month transaction the churn rate was 41.22% against
2.84% for the rest — the anchor was reading the answer.)

Listening logs end at the cutoff, so the expiry-aligned windows
(week_1..week_4, log_acc, max_ratio) are censored for expiries late in the
target month. That is the honest version of those features — the first study
filled the windows with logs the cutoff could never have seen.

SQL — engineering and the feature formulas ($cutoff, $data_end,
$target_start, $target_end where named):

    common.create-transactions-seq.sql        subscription runs ($data_end)
    common.add-actual-plan-days.sql           days the expiry actually moved
    common.add-plan-days-diff.sql             paid minus granted days
    engineered_feature.anchor-from-history.sql        the labeller's anchor ($cutoff)
    engineered_feature.add-total-hours.sql            seconds to hours
    engineered_feature.cutoff-contract.sql            the leakage guard
    engineered_feature.user-last-txn.sql              anchor, resolved for features
    engineered_feature.user-membership-history.sql    the run before the anchor
    engineered_feature.user-logs-filtered.sql         logs inside the window
    engineered_feature.user-logs-features.sql         22 listening features
    engineered_feature.transactions-features.sql      8 payment features
    engineered_feature.members-features.sql           2 tenure features
    engineered_feature.ml-features.sql                the 34-column join
    common.fingerprint-transactions-seq.sql           what the dropped table was ($table)

The user-level exclusions and the value contract stay in Python: each is a
program over table or column lists, not a constant.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import (
    ENGINE,
    SQL_DIR,
    TRANSACTION_ORDER_BY,
    WORK_DIR,
    common_users_sql,
    exclude_users_sql,
)

SEQ_TABLES = ("transactions", "user_logs", "members", "transactions_seq")

# ============================================================================
# Derived-value validation
# ============================================================================
# Every filter here reads a column the engineering stage produced. Excluding a
# member is commutative across these — each one only looks inside its own
# member's rows — so running them as one block changes nothing against the
# legacy interleaving.
#
# Bounds are pipeline.py's, not the legacy defaults: a non-cancel transaction
# may extend the membership by 1..410 days, and a cancel may only shorten it.
EXCLUDE_OUT_OF_RANGE_PLAN_DAYS = exclude_users_sql(
    """
SELECT DISTINCT user_id
FROM transactions_seq
WHERE
    (is_cancel = 0 AND (actual_plan_days < 1 OR actual_plan_days > 410))
    OR
    (is_cancel = 1 AND (actual_plan_days < -410 OR actual_plan_days > 0))
""",
    SEQ_TABLES,
    temp_table="_out_of_range_actual_plan_users_temp",
)

# A cancel that pushes the expiry back before the previous transaction — or
# before the one two steps back — cannot be reconciled with the ledger.
EXCLUDE_CANCEL_BEFORE_PREV_TXN = exclude_users_sql(
    f"""
WITH with_prev AS (
    SELECT
        user_id,
        membership_expire_date,
        is_cancel,
        LAG(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_transaction_date
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev
WHERE is_cancel = 1
  AND prev_transaction_date IS NOT NULL
  AND membership_expire_date < prev_transaction_date
""",
    SEQ_TABLES,
    temp_table="_cancel_expire_anomaly_users_temp",
)

EXCLUDE_CANCEL_BEFORE_PREV_PREV_EXPIRE = exclude_users_sql(
    f"""
WITH with_prev_prev AS (
    SELECT
        user_id,
        membership_expire_date,
        is_cancel,
        LAG(membership_expire_date, 2) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_prev_expire_date
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev_prev
WHERE is_cancel = 1
  AND prev_prev_expire_date IS NOT NULL
  AND membership_expire_date < prev_prev_expire_date
""",
    SEQ_TABLES,
    temp_table="_cancel_prev_prev_anomaly_users_temp",
)

EXCLUDE_CONSECUTIVE_CANCELS = exclude_users_sql(
    f"""
WITH with_prev_cancel AS (
    SELECT
        user_id,
        is_cancel,
        LAG(is_cancel) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_is_cancel
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev_cancel
WHERE is_cancel = 1 AND prev_is_cancel = 1
""",
    SEQ_TABLES,
    temp_table="_consecutive_cancel_users_temp",
)


def exclude_outside_target_month_sql(target_start: str, target_end: str) -> str:
    """The last derived value under check is the anchor itself.

    The expiry implied by history has to land inside the target month. A member
    with no history transaction, or whose membership already ran past the target
    month by the cutoff, belongs to another cutoff's cohort and leaves here.
    """

    return exclude_users_sql(
        f"""
SELECT DISTINCT user_id
FROM members
WHERE last_expire_date IS NULL
   OR last_expire_date < DATE '{target_start}'
   OR last_expire_date > DATE '{target_end}'
""",
        SEQ_TABLES,
        temp_table="_outside_target_month_temp",
    )


# ============================================================================
# The legacy validate_ml_features contract, kept intact
# ============================================================================
EXPECTED_ML_FEATURE_COLUMNS = (
    "user_id",
    "is_churn",
    "num_25_avg",
    "num_50_avg",
    "num_75_avg",
    "num_985_avg",
    "num_100_avg",
    "num_unq_avg",
    "total_hours_avg",
    "log_term_min",
    "log_term_max",
    "log_term_avg",
    "log_term_median",
    "log_days_ratio",
    "week_day_ratio",
    "log_acc",
    "max_ratio",
    "log_std",
    "week_1",
    "week_2",
    "week_3",
    "week_4",
    "num_25_ratio",
    "num_100_ratio",
    "payment_plan_months",
    "last_is_cancel",
    "last_is_auto_renew",
    "payment_method_id",
    "membership_months",
    "tx_seq_length",
    "cancel_exist",
    "had_churn",
    "registration_dur",
    "actual_plan_months",
)

RATIO_FEATURE_COLUMNS = (
    "log_days_ratio",
    "week_day_ratio",
    "log_acc",
    "max_ratio",
    "num_25_ratio",
    "num_100_ratio",
)

BINARY_FEATURE_COLUMNS = (
    "is_churn",
    "last_is_cancel",
    "last_is_auto_renew",
    "cancel_exist",
    "had_churn",
)

NONNEGATIVE_FEATURE_COLUMNS = (
    "num_25_avg",
    "num_50_avg",
    "num_75_avg",
    "num_985_avg",
    "num_100_avg",
    "num_unq_avg",
    "total_hours_avg",
    "log_term_min",
    "log_term_max",
    "log_term_avg",
    "log_term_median",
    "log_std",
    "week_1",
    "week_2",
    "week_3",
    "week_4",
    "payment_plan_months",
    "payment_method_id",
    # membership_months is checked separately: see MEMBERSHIP_MONTHS_CHECK
    "tx_seq_length",
    "registration_dur",
    "actual_plan_months",
)


# membership_months is the one feature allowed below zero. It measures
# MAX(expiry) - MIN(transaction date) over the transactions preceding the anchor
# in its subscription run, and a cancel can roll the expiry back past the first
# transaction of that run, which makes the span negative. That is a faithful
# reading of the ledger, not a corruption, so it stays — but only where such a
# cancel actually exists. Anything else going negative is a real defect and this
# check still catches it.
MEMBERSHIP_MONTHS_CHECK = """
        SELECT 'membership_months below 0 without a preceding cancel in '
               || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE membership_months < 0 AND cancel_exist = 0
        HAVING count(*) > 0
"""


def value_contract_sql(
    table: str = "ml_features",
    *,
    columns: tuple[str, ...] = EXPECTED_ML_FEATURE_COLUMNS,
    ratios: tuple[str, ...] = RATIO_FEATURE_COLUMNS,
    binaries: tuple[str, ...] = BINARY_FEATURE_COLUMNS,
    nonnegatives: tuple[str, ...] = NONNEGATIVE_FEATURE_COLUMNS,
    extra_checks: tuple[str, ...] = (),
) -> str:
    """Build the guard that reproduces ``validate_ml_features``.

    Row count, one-row-per-user grain and NULL freedom are asserted by
    :meth:`FeatureEngineer.expect`; this covers the three checks that need SQL
    of their own — exact column order, finite floats, and per-column value
    ranges. Each check contributes at most one row, and ``error()`` fires only
    when at least one of them did. The column tuples are parameters so the
    extended table can be held to the same contract with its own schema.
    """

    expected = ", ".join(f"'{column}'" for column in columns)
    checks = [
        f"""
        SELECT 'schema mismatch, found ' || list(column_name ORDER BY column_index)::VARCHAR
               AS violation
        FROM duckdb_columns()
        WHERE table_name = '{table}' AND database_name = current_database()
        HAVING list(column_name ORDER BY column_index) <> [{expected}]
        """
    ]
    checks += [
        f"""
        SELECT '{column} non-finite in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE NOT isfinite({column}) HAVING count(*) > 0
        """
        for column in columns
    ]
    checks += [
        f"""
        SELECT '{column} outside [0, 1] in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 OR {column} > 1 HAVING count(*) > 0
        """
        for column in ratios
    ]
    checks += [
        f"""
        SELECT '{column} outside {{0, 1}} in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} NOT IN (0, 1) HAVING count(*) > 0
        """
        for column in binaries
    ]
    checks += [
        f"""
        SELECT '{column} below 0 in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 HAVING count(*) > 0
        """
        for column in nonnegatives
    ]
    checks += list(extra_checks)
    violations = "\n        UNION ALL".join(checks)
    return f"""
    WITH violations AS ({violations})
    SELECT error('{table} value contract failed: ' || string_agg(violation, '; '))
    FROM violations
    HAVING count(*) > 0
    """


def build(
    rawfeature_db: Path,
    out_db: Path,
    parquet: Path,
    cutoff: str,
    target_start: str,
    target_end: str,
    tag: str,
) -> None:
    (
        FeatureEngineer(db_path=rawfeature_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.engineeredFeature.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc=f"work on a disposable copy of the {cutoff} rawfeature database",
        )
        # ---- engineering --------------------------------------------------
        .sql(
            SQL_DIR / "common.create-transactions-seq.sql",
            params={"data_end": cutoff},
            desc="split each member's transactions into continuous subscription runs",
        )
        .sql(
            SQL_DIR / "common.add-actual-plan-days.sql",
            desc="how many days each transaction actually moved the expiry",
        )
        .sql(
            SQL_DIR / "common.add-plan-days-diff.sql",
            desc="paid plan days minus the days actually granted",
        )
        .sql(
            SQL_DIR / "engineered_feature.anchor-from-history.sql",
            params={"cutoff": cutoff},
            desc="pin each member to the last transaction the label's history side can see",
        )
        .sql(
            SQL_DIR / "engineered_feature.add-total-hours.sql",
            desc="listening seconds to hours",
        )
        # ---- derived-value validation -------------------------------------
        .sql(
            EXCLUDE_OUT_OF_RANGE_PLAN_DAYS,
            desc="a renewal must extend 1-410 days and a cancel may only shorten",
        )
        .sql(
            EXCLUDE_CANCEL_BEFORE_PREV_TXN,
            desc="drop cancels that expire before the transaction preceding them",
        )
        .sql(
            EXCLUDE_CANCEL_BEFORE_PREV_PREV_EXPIRE,
            desc="drop cancels that expire before the expiry two transactions back",
        )
        .sql(
            EXCLUDE_CONSECUTIVE_CANCELS,
            desc="drop members with two cancels in a row",
        )
        .sql(
            exclude_outside_target_month_sql(target_start, target_end),
            desc=f"keep only members whose history-implied expiry lands in {target_start[:7]}",
        )
        .sql(
            common_users_sql(SEQ_TABLES),
            desc="the derived-value filters must have landed on all four tables together",
        )
        # ---- the 34 statistical features ----------------------------------
        .sql(
            SQL_DIR / "engineered_feature.user-last-txn.sql",
            desc="last effective transaction per member; cancels fall back to the prior paid one",
        )
        .expect("user_last_txn", key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "engineered_feature.cutoff-contract.sql",
            params={"cutoff": cutoff, "target_start": target_start, "target_end": target_end},
            desc="no transaction the label depends on may reach a feature",
        )
        .sql(
            SQL_DIR / "engineered_feature.user-membership-history.sql",
            desc="summarise the transactions preceding the last one in the same sequence",
        )
        .expect("user_membership_history", key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "engineered_feature.user-logs-filtered.sql",
            desc="keep only listening logs inside the final membership window",
        )
        .sql(
            SQL_DIR / "engineered_feature.user-logs-features.sql",
            desc="22 listening features; members without logs fall back to zeros and the full period",
        )
        .expect("user_logs_features", columns=23, key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "engineered_feature.transactions-features.sql",
            desc="8 payment features, reading through a cancel to the transaction it cancelled",
        )
        .expect("transactions_features", columns=9, key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "engineered_feature.members-features.sql",
            desc="2 tenure features in months",
        )
        .expect("members_features", columns=3, key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "engineered_feature.ml-features.sql",
            desc="join the three feature families onto the member grain",
        )
        .expect(
            "ml_features",
            columns=len(EXPECTED_ML_FEATURE_COLUMNS),
            nulls=0,
            key="user_id",
            reference_table="members",
        )
        .sql(
            value_contract_sql(extra_checks=(MEMBERSHIP_MONTHS_CHECK.format(table="ml_features"),)),
            desc="enforce the legacy schema, finiteness and value-range contract",
        )
        .summary(desc="the whole database set against the rawfeature tables it started from")
        .table_summary(("ml_features",), desc="the feature table, legacy's 34 columns")
        .sql(
            SQL_DIR / "common.fingerprint-transactions-seq.sql",
            params={"table": "transactions_seq_fingerprint"},
            desc="pin the sequence table down before dropping it: every row, every column",
        )
        .sql(
            "DROP TABLE transactions_seq;",
            desc="the sequence table ships in the sequential database instead",
        )
        .export(
            parquet,
            table="ml_features",
            overwrite=True,
            desc="write the feature table for training",
        )
        .export(
            db_path=out_db,
            overwrite=True,
            desc="the engineered features; the build copy goes away with the chain",
        )
    )
