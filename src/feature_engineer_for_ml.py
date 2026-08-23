"""KKBox ML feature engineering for the second study: corrected, then extended.

One chain, one file, two databases. The first study ran logistic regression on
the pipeline preserved verbatim in ``feature_engineer_for_ml.legacy.py``. The
second study keeps the problem in machine learning but widens the model family
(random forests and friends), which forces three changes the legacy code could
survive but a tree ensemble cannot.

**The anchor was leaking the label.** The legacy pipeline searched the whole
history for a transaction whose ``membership_expire_date`` falls in March 2017
and anchored the member there. But March transactions are exactly what
``WSDMChurnLabeller.scala`` uses to *decide* the label: it splits on
``transaction_date`` at the end of February, derives the membership expiry from
the history side only, and reads churn off the future side. Anchoring on a March
transaction therefore reads part of the answer:

    anchor is a March transaction   25,088 members   churn 41.22%
    anchor is February or earlier   652,815 members   churn  2.84%

Measured against a faithful reimplementation of the labeller, the legacy anchor
disagreed with the label's reference expiry for 12.4% of members, and 10.6% of
the cohort were not March-cohort members at all. Logistic regression absorbs
that only partially; a forest splits on it directly and reports a score that
will not survive contact with anything real.

This file replaces the anchor with the labeller's own definition (see
``ANCHOR_FROM_HISTORY``) and drops members whose resulting expiry is outside
March.

**The cohort was narrower than the competition's.** train_v2 and
sample_submission_zero name the same 970,960 members — the first round's test
set handed back with its labels revealed — and that is the March cohort. The
first study kept only the part of it whose February label was 0, which reads as
a clean "was subscribed, then lapsed" story but discards the two groups a churn
model most needs: 16,321 members who had already lapsed in February and
re-subscribed, of whom 67.72% lapse again, and 89,259 whose membership had no
February expiry at all. The cohort is now everyone the March snapshot labels
(see ``FILTER_TO_MARCH_COHORT``); ``train.is_churn_v1`` survives so the narrower
one can be reimposed when the two studies are compared.

The quality filters, the sequence arithmetic and the 34 feature formulas are the
legacy code untouched.

The chain works throughout on ``kkbox-for-ml.build.duckdb``, a disposable copy of
the canonical raw database that deletes itself when the chain closes, and copies
a database out at each point worth keeping. Outputs, in chain order:

    data/work/kkbox-for-ml.duckdb            corrected, legacy's 34-column schema
    data/processed/ml_features_v2.parquet

    data/work/kkbox-for-ml.extended.duckdb   the above plus 12 restored columns
    data/processed/ml_features_v2_extended.parquet

The extension is the second forced change. The first study reduced the raw data
to 34 heuristically chosen features because logistic regression needed linear,
scaled, complete inputs. A forest does not: it handles categories, missing-value
flags and monotone-but-nonlinear effects directly, so columns the first study
had to drop come back. See ``EXTENDED_FEATURES``.

Stages: ingest, merge, filters, sequences, anchor, features, export.
Normalisation, unchanged: secs -> hours (/3600), days -> months (/30).

Table names differ from the legacy file, which carried a ``_merge`` suffix from
the days when a merged table sat beside its sources. Nothing sits beside them
here — every source is dropped once consumed — so the four working tables are
just ``members``, ``train``, ``transactions`` and ``user_logs``.

``train`` also changes shape. The legacy code let the March snapshot overwrite
the February one and kept both raw snapshots around, because the cohort filter
had to join them by the original string msno that the merged tables give up when
they take integer ids. Keeping one column per snapshot —
``is_churn_v1``, ``is_churn_v2`` — answers that need inside the table itself:
the filter becomes a WHERE, both raw snapshots can go, and the two questions
(did they lapse after a February expiry, after a March one) stop being conflated
in a single ``is_churn``.

Run it directly; it takes no arguments.

    python src/feature_engineer_for_ml.py
"""

from pathlib import Path

from kkbox import FeatureEngineer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"
WORK_DIR = DATA_DIR / "work"
# The chain works on a disposable copy of the canonical raw database and copies
# a database out at each of the two points worth keeping. The build copy deletes
# itself when the chain closes, so neither output is ever the live working file
# and neither is named for a state it has not reached yet.
BUILD_DB = WORK_DIR / "kkbox-for-ml.build.duckdb"
BASE_DB_OUTPUT = WORK_DIR / "kkbox-for-ml.duckdb"
EXTENDED_DB_OUTPUT = WORK_DIR / "kkbox-for-ml.extended.duckdb"
SPILL_DIR = WORK_DIR / "spill"
FEATURE_OUTPUT = DATA_DIR / "processed" / "ml_features_v2.parquet"
EXTENDED_FEATURE_OUTPUT = DATA_DIR / "processed" / "ml_features_v2_extended.parquet"

THREADS = 8
MEMORY_LIMIT = "6GB"

# The four tables every user-level filter has to keep in step with each other.
MERGE_TABLES = ("train", "transactions", "user_logs", "members")
SEQ_TABLES = (*MERGE_TABLES, "transactions_seq")

# Window functions must not depend on DuckDB's physical scan order. Rows that
# still tie on every field below are exact transaction duplicates, so swapping
# them cannot change the resulting content multiset.
TRANSACTION_ORDER_BY = (
    "transaction_date, membership_expire_date, is_cancel, is_auto_renew, "
    "payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid"
)

# Sequence construction: a gap wider than this many days after the previous
# expiry starts a new subscription run, and the transaction-level churn flag is
# undecidable past the end of the data.
GAP_DAYS = 30
DATA_END_DATE = "2017-03-31"

# The label's own split, from WSDMChurnLabeller.scala. Transactions on or before
# HISTORY_CUTOFF decide *when* the membership expires; everything after decides
# *whether* the member came back. Nothing after the cutoff may reach a feature.
HISTORY_CUTOFF = "2017-02-28"
TARGET_MONTH_START = "2017-03-01"
TARGET_MONTH_END = "2017-03-31"

# WSDMChurnLabeller sorts a member's transactions ascending and takes the last.
# Its comparator is: transaction_date ascending; then the plan signature
# (list price, plan days and payment method concatenated as text) descending;
# then a subscription before a cancellation; then, among transactions of one
# kind, renewals by ascending expiry and cancellations by descending expiry.
# Every key is reversed below so ROW_NUMBER() = 1 picks that last element.
LABELLER_PLAN_SIG = (
    "CAST(plan_list_price AS VARCHAR) || CAST(payment_plan_days AS VARCHAR) "
    "|| CAST(payment_method_id AS VARCHAR)"
)
LABELLER_ORDER_REVERSED = """
        transaction_date DESC,
        plan_sig ASC,
        is_cancel DESC,
        CASE WHEN is_cancel = 0 THEN membership_expire_date END DESC,
        CASE WHEN is_cancel = 1 THEN membership_expire_date END ASC
"""


def exclude_users_sql(subquery: str, tables=SEQ_TABLES, *, temp_table: str) -> str:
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


# ============================================================================
# Ingest + merge tables
# ============================================================================
# The working database is already a copy of the canonical raw one, so the raw
# tables are local: give the v1 snapshots a suffix so the merged tables can take
# the plain names, build the merged tables, and drop every source once consumed.
# Nothing raw survives this step.
INGEST_AND_MERGE = """
-- the raw v1 snapshots take a _v1 suffix so the merged tables can hold the
-- plain names; train_v2 and user_logs_v2 already carry theirs
ALTER TABLE train RENAME TO train_v1;
ALTER TABLE transactions RENAME TO transactions_v1;
ALTER TABLE user_logs RENAME TO user_logs_v1;

-- members: members_v3 adopted as-is
CREATE OR REPLACE TABLE members AS SELECT * FROM members_v3;

-- train: the two snapshots are two different questions about the same member —
-- did they lapse after a February expiry, and after a March one — so they get a
-- column each rather than one overwriting the other. A member present in only
-- one snapshot keeps NULL in the other, which is what lets the cohort filter
-- below be a plain WHERE instead of a join between the two snapshots.
CREATE OR REPLACE TABLE train AS
SELECT
    COALESCE(v1.msno, v2.msno) AS msno,
    v1.is_churn AS is_churn_v1,
    v2.is_churn AS is_churn_v2
FROM train_v1 v1
FULL OUTER JOIN train_v2 v2 ON v1.msno = v2.msno;

-- transactions, user_logs: plain concatenation of both snapshots
CREATE OR REPLACE TABLE transactions AS
SELECT * FROM transactions_v1
UNION ALL
SELECT * FROM transactions_v2;

CREATE OR REPLACE TABLE user_logs AS
SELECT * FROM user_logs_v1
UNION ALL
SELECT * FROM user_logs_v2;

-- every source is consumed; the submission templates never were
DROP TABLE train_v1;
DROP TABLE train_v2;
DROP TABLE members_v3;
DROP TABLE transactions_v1;
DROP TABLE transactions_v2;
DROP TABLE user_logs_v1;
DROP TABLE user_logs_v2;
DROP TABLE IF EXISTS sample_submission_zero;
DROP TABLE IF EXISTS sample_submission_v2;
"""

# ============================================================================
# user_id domain
# ============================================================================
# Built from the full unfiltered union so the id domain stays stable: filtering
# first would silently renumber the retained cohort and break comparison against
# the published research artifacts. The mapped integer keeps the column name
# ``msno`` until rename_msno_to_user_id, exactly as the legacy code left it.
_ID_UNION = " UNION ".join(f"SELECT DISTINCT msno FROM {table}" for table in MERGE_TABLES)
_ID_REMAP = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_temp AS
SELECT m.user_id AS msno, t.* EXCLUDE (msno)
FROM {table} t JOIN user_id_map m USING (msno);
DROP TABLE {table};
ALTER TABLE {table}_temp RENAME TO {table};
"""
    for table in MERGE_TABLES
)
CREATE_USER_ID_MAP = f"""
CREATE OR REPLACE TABLE user_id_map AS
SELECT
    msno,
    (row_number() OVER (ORDER BY msno)) - 1 AS user_id
FROM ({_ID_UNION}) t
WHERE msno IS NOT NULL AND msno <> '';
{_ID_REMAP}
"""

# ============================================================================
# Common users across all four tables
# ============================================================================
_COMMON = " INTERSECT ".join(f"SELECT DISTINCT msno FROM {table}" for table in MERGE_TABLES)
_COMMON_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_kept AS
SELECT t.* FROM {table} t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE {table};
ALTER TABLE {table}_kept RENAME TO {table};
"""
    for table in MERGE_TABLES
)
FILTER_COMMON_USERS = f"""
CREATE OR REPLACE TABLE _common_msno_temp AS {_COMMON};
{_COMMON_FILTER}
DROP TABLE IF EXISTS _common_msno_temp;
"""

# ============================================================================
# March cohort
# ============================================================================
# The cohort is everyone the March snapshot labels, which is what the
# competition means by the March cohort: train_v2 and sample_submission_zero
# name the same 970,960 members, the second study's test set handed back with
# its labels revealed.
#
# The first study narrowed that further, keeping only members whose February
# label was 0 — still subscribed going in, so the March question is about a
# lapse rather than a re-subscription. That is a defensible research choice but
# it is not the competition's, and it drops the two groups a churn model most
# needs to see: 16,321 members who had already lapsed in February and came back
# (67.72% of them lapse again), and 89,259 whose membership simply had no
# February expiry. Both are ordinary March-cohort members. The restriction is
# gone; is_churn_v1 survives in `train` so it can be reimposed for comparison.
_LABELLED_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_labelled AS
SELECT target.* FROM {table} AS target
JOIN _march_cohort_members AS cohort ON target.msno = cohort.msno;
DROP TABLE {table};
ALTER TABLE {table}_labelled RENAME TO {table};
"""
    for table in MERGE_TABLES
)
FILTER_TO_MARCH_COHORT = f"""
CREATE OR REPLACE TABLE _march_cohort_members AS
SELECT msno
FROM train
WHERE is_churn_v2 IN (0, 1);
{_LABELLED_FILTER}
DROP TABLE IF EXISTS _march_cohort_members;
"""

# ============================================================================
# Gender, dates, column rename
# ============================================================================
NORMALISE_GENDER = """
CREATE OR REPLACE TABLE members_temp AS
SELECT
    CASE
        WHEN gender IS NULL THEN -1
        WHEN gender = 'male' THEN 0
        WHEN gender = 'female' THEN 1
        ELSE -1
    END AS gender,
    * EXCLUDE (gender)
FROM members;
DROP TABLE members;
ALTER TABLE members_temp RENAME TO members;
"""

# The legacy converter walked every column whose name matched a date pattern and
# whose values were 8-digit integers. On this schema that resolves to exactly
# these four columns.
_DATE_COLUMNS = (
    ("members", "registration_init_time"),
    ("transactions", "transaction_date"),
    ("transactions", "membership_expire_date"),
    ("user_logs", "date"),
)
CONVERT_DATES = "\n".join(
    f"""
ALTER TABLE {table}
ALTER COLUMN {column}
SET DATA TYPE DATE
USING CASE
    WHEN {column} IS NULL OR {column} = 0 THEN NULL
    ELSE STRPTIME(CAST({column} AS VARCHAR), '%Y%m%d')::DATE
END;
"""
    for table, column in _DATE_COLUMNS
)

RENAME_TO_USER_ID = "\n".join(
    f"ALTER TABLE {table} RENAME COLUMN msno TO user_id;" for table in MERGE_TABLES
)

# ============================================================================
# Filters
# ============================================================================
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
    MERGE_TABLES,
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
    MERGE_TABLES,
    temp_table="_null_total_secs_users_temp",
)

EXCLUDE_OUT_OF_RANGE_EXPIRY = exclude_users_sql(
    """
SELECT DISTINCT user_id
FROM transactions
WHERE YEAR(membership_expire_date) < 2015
   OR YEAR(membership_expire_date) > 2017
""",
    MERGE_TABLES,
    temp_table="_out_of_range_expire_users_temp",
)

# ============================================================================
# Sequences
# ============================================================================
CREATE_TRANSACTIONS_SEQ = f"""
CREATE OR REPLACE TABLE transactions_seq AS
WITH ordered_txn AS (
    -- Step 1: 정렬 및 이전 행 정보 가져오기
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS row_num,
        LAG(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_txn_date,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_expire_date
    FROM transactions
),
with_gap AS (
    -- Step 2: 이전 expire_date로부터의 일수 계산 및 시퀀스 끊김 여부 판단
    SELECT
        *,
        CASE
            WHEN row_num = 1 THEN 1  -- 유저의 첫 트랜잭션은 새 그룹 시작
            WHEN transaction_date - prev_expire_date > {GAP_DAYS} THEN 1  -- gap 초과시 새 그룹
            ELSE 0
        END AS is_new_group
    FROM ordered_txn
),
with_group AS (
    -- Step 3: 시퀀스 그룹 ID 계산 (cumsum of is_new_group - 1)
    SELECT
        *,
        SUM(is_new_group) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
            ROWS UNBOUNDED PRECEDING
        ) - 1 AS sequence_group_id
    FROM with_gap
),
with_seq_id AS (
    -- Step 4: 그룹 내 시퀀스 ID 계산
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id, sequence_group_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) - 1 AS sequence_id
    FROM with_group
),
with_terms AS (
    -- Step 5: before_transaction_term, before_membership_expire_term 계산
    SELECT
        *,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_txn_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_txn_date
            ELSE -1
        END AS before_transaction_term,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_expire_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_expire_date
            ELSE -1
        END AS before_membership_expire_term
    FROM with_seq_id
),
with_group_info AS (
    -- Step 6: 각 그룹의 마지막 트랜잭션 여부 및 다음 그룹 존재 여부 확인
    SELECT
        *,
        MAX(sequence_id) OVER (
            PARTITION BY user_id, sequence_group_id
        ) AS max_seq_in_group,
        MAX(sequence_group_id) OVER (
            PARTITION BY user_id
        ) AS max_group_for_user,
        LEAD(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS next_txn_date
    FROM with_terms
),
final AS (
    -- Step 7: is_churn 계산 (그룹 중간은 0, 마지막은 cutoff 기준 -1/1)
    SELECT
        user_id,
        payment_method_id,
        payment_plan_days,
        plan_list_price,
        actual_amount_paid,
        is_auto_renew,
        transaction_date,
        membership_expire_date,
        is_cancel,
        CAST(sequence_group_id AS BIGINT) AS sequence_group_id,
        CAST(sequence_id AS BIGINT) AS sequence_id,
        CAST(before_transaction_term AS BIGINT) AS before_transaction_term,
        CAST(before_membership_expire_term AS BIGINT) AS before_membership_expire_term,
        CAST(
            CASE
                WHEN sequence_id < max_seq_in_group THEN 0  -- 그룹 중간
                WHEN membership_expire_date + INTERVAL '{GAP_DAYS} days' > DATE '{DATA_END_DATE}'
                    THEN -1
                ELSE 1
            END AS BIGINT
        ) AS is_churn
    FROM with_group_info
)
SELECT * FROM final
ORDER BY user_id, {TRANSACTION_ORDER_BY};
"""

ADD_ACTUAL_PLAN_DAYS = f"""
CREATE OR REPLACE TABLE transactions_seq_temp AS
WITH with_prev_expire AS (
    SELECT
        *,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_expire_date
    FROM transactions_seq
)
SELECT
    *,
    CAST(
        CASE
            -- 유저의 첫 트랜잭션 (이전 만료일 없음)
            WHEN prev_expire_date IS NULL THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 후 트랜잭션 (갱신 전 이탈 기간 있음)
            WHEN transaction_date > prev_expire_date THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 전 트랜잭션 (연속 갱신)
            ELSE
                membership_expire_date - prev_expire_date
        END AS BIGINT
    ) AS actual_plan_days
FROM with_prev_expire;

CREATE OR REPLACE TABLE transactions_seq AS
SELECT
    user_id,
    payment_method_id,
    payment_plan_days,
    plan_list_price,
    actual_amount_paid,
    is_auto_renew,
    transaction_date,
    membership_expire_date,
    is_cancel,
    sequence_group_id,
    sequence_id,
    before_transaction_term,
    before_membership_expire_term,
    is_churn,
    actual_plan_days
FROM transactions_seq_temp
ORDER BY user_id, {TRANSACTION_ORDER_BY};

DROP TABLE IF EXISTS transactions_seq_temp;
"""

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

ADD_PLAN_DAYS_DIFF = """
ALTER TABLE transactions_seq ADD COLUMN plan_days_diff BIGINT;
UPDATE transactions_seq SET plan_days_diff = payment_plan_days - actual_plan_days;
"""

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

# ============================================================================
# Anchor — replaces the legacy March-expiry search
# ============================================================================
# WSDMChurnLabeller.scala decides a member's membership expiry from the history
# side of the cutoff alone, then reads churn off the future side. Reproducing
# that here is the whole point of this file: the legacy version searched the
# full history for a March-expiring transaction, which let a March transaction —
# label evidence — become the anchor for 3.7% of members, whose churn rate was
# 41.22% against 2.84% for the rest.
#
# The member is pinned to the last history transaction under the labeller's own
# ordering, and its expiry is taken as-is. No max-per-sequence, no cancel
# fix-up: a cancel that lands last simply carries its own shortened expiry,
# exactly as the Scala does.
ANCHOR_FROM_HISTORY = f"""
ALTER TABLE members ADD COLUMN last_expire_date DATE;
ALTER TABLE members ADD COLUMN last_seq_id BIGINT;
ALTER TABLE members ADD COLUMN p_tx_id BIGINT;
ALTER TABLE members ADD COLUMN pp_tx_id BIGINT;

CREATE OR REPLACE TABLE _anchor_temp AS
WITH history AS (
    SELECT
        user_id,
        transaction_date,
        membership_expire_date,
        is_cancel,
        sequence_group_id,
        sequence_id,
        {LABELLER_PLAN_SIG} AS plan_sig
    FROM transactions_seq
    WHERE transaction_date <= DATE '{HISTORY_CUTOFF}'
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY {LABELLER_ORDER_REVERSED}
        ) AS rn
    FROM history
),
anchor AS (
    SELECT
        user_id,
        membership_expire_date AS last_expire_date,
        sequence_group_id AS last_seq_id,
        sequence_id AS p_tx_id
    FROM ranked
    WHERE rn = 1
),
prev_txn AS (
    -- 직전 트랜잭션 (같은 sequence_group 내에서 sequence_id - 1)
    SELECT a.user_id, t.sequence_id AS pp_tx_id
    FROM anchor a
    JOIN transactions_seq t
        ON a.user_id = t.user_id
        AND a.last_seq_id = t.sequence_group_id
        AND a.p_tx_id - 1 = t.sequence_id
    WHERE a.p_tx_id > 0
)
SELECT a.user_id, a.last_expire_date, a.last_seq_id, a.p_tx_id, p.pp_tx_id
FROM anchor a
LEFT JOIN prev_txn p ON a.user_id = p.user_id;

UPDATE members m
SET
    last_expire_date = a.last_expire_date,
    last_seq_id = a.last_seq_id,
    p_tx_id = a.p_tx_id,
    pp_tx_id = a.pp_tx_id
FROM _anchor_temp a
WHERE m.user_id = a.user_id;

DROP TABLE IF EXISTS _anchor_temp;
"""

# The cohort is now what the labeller says it is: the expiry implied by history
# has to land inside the target month. A member with no history transaction, or
# whose membership already ran into April by the cutoff, belongs to another
# month's cohort and leaves here.
EXCLUDE_OUTSIDE_TARGET_MONTH = exclude_users_sql(
    f"""
SELECT DISTINCT user_id
FROM members
WHERE last_expire_date IS NULL
   OR last_expire_date < DATE '{TARGET_MONTH_START}'
   OR last_expire_date > DATE '{TARGET_MONTH_END}'
""",
    SEQ_TABLES,
    temp_table="_outside_target_month_temp",
)

# The guard that keeps this file honest. Both transactions every payment feature
# reads — the anchor and the one before it — must sit on the history side, and
# every anchor expiry must land in the target month. If a future edit
# reintroduces the legacy search, this step fails rather than quietly shipping a
# leaking feature table.
CUTOFF_CONTRACT = f"""
WITH violations AS (
    SELECT 'anchor transaction after the cutoff in ' || count(*)::VARCHAR
           || ' members' AS violation
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.p_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{HISTORY_CUTOFF}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'prior transaction after the cutoff in ' || count(*)::VARCHAR || ' members'
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.pp_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{HISTORY_CUTOFF}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'anchor expiry outside the target month in ' || count(*)::VARCHAR || ' members'
    FROM members
    WHERE last_expire_date < DATE '{TARGET_MONTH_START}'
       OR last_expire_date > DATE '{TARGET_MONTH_END}'
    HAVING count(*) > 0
)
SELECT error('cutoff contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""

# The label is the March cohort's, so it comes from the v2 snapshot by name
# rather than from a column that silently resolved to it.
#
# is_churn_v1 is NOT a feature and must never become one. February's label is
# settled by whether the member renewed during March, which is on the far side
# of HISTORY_CUTOFF — it is the same future the March label is read from. It
# stays in `train` only so the first study's narrower cohort can be reimposed
# (WHERE is_churn_v1 = 0) when the two studies are compared.
ADD_IS_CHURN_TO_MEMBERS = """
ALTER TABLE members ADD COLUMN is_churn BIGINT;
UPDATE members m
SET is_churn = t.is_churn_v2
FROM train t
WHERE m.user_id = t.user_id;
"""

ADD_TOTAL_HOURS = """
ALTER TABLE user_logs ADD COLUMN total_hours DOUBLE;
UPDATE user_logs SET total_hours = total_secs * 1.0 / 3600;
"""


def common_users_sql(tables, column: str = "user_id") -> str:
    """Assert every table carries exactly the same set of members.

    This is the invariant ``kkbox/pipeline.py`` checked between stages: each
    user-level exclusion has to land on all tables at once, or the feature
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


# ============================================================================
# Features — Phase 1: prerequisite tables
# ============================================================================
USER_LAST_TXN = """
CREATE OR REPLACE TABLE user_last_txn AS
SELECT
    m.user_id,
    m.last_expire_date,
    m.last_seq_id,
    m.p_tx_id,
    m.pp_tx_id,
    m.is_churn,
    t.transaction_date AS last_txn_date,
    t.payment_plan_days,
    t.is_cancel AS last_is_cancel,
    t.payment_method_id,
    t.is_auto_renew,
    -- cancel은 구독 시작 거래가 아니므로 직전 유효 거래(pp_tx)를 사용
    m.last_expire_date - CASE
        WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN pp.transaction_date
        ELSE t.transaction_date
    END AS membership_period,
    -- user_logs 조회 범위도 동일한 유효 거래일부터 시작
    CASE
        WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN pp.transaction_date
        ELSE t.transaction_date
    END AS log_start_date,
    m.last_expire_date AS log_end_date
FROM members m
JOIN transactions_seq t
    ON m.user_id = t.user_id
    AND m.last_seq_id = t.sequence_group_id
    AND m.p_tx_id = t.sequence_id
LEFT JOIN transactions_seq pp
    ON m.user_id = pp.user_id
    AND m.last_seq_id = pp.sequence_group_id
    AND m.pp_tx_id = pp.sequence_id
WHERE m.last_expire_date IS NOT NULL
"""

USER_MEMBERSHIP_HISTORY = """
CREATE OR REPLACE TABLE user_membership_history AS
SELECT
    m.user_id,
    m.last_seq_id,

    -- tx_seq_length: p_tx_id 이전 트랜잭션 수
    (SELECT COUNT(*)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS tx_seq_length,

    -- cancel_exist: p_tx_id 이전 트랜잭션들 중 cancel 존재 여부
    (SELECT COALESCE(MAX(CASE WHEN t2.is_cancel = 1 THEN 1 ELSE 0 END), 0)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS cancel_exist,

    -- membership_duration: 시퀀스 시작 ~ p_tx_id 직전 트랜잭션의 expire까지 (days)
    (SELECT MAX(t2.membership_expire_date) - MIN(t2.transaction_date)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS membership_duration,

    -- had_churn: 이전에 churn한 적 있는지
    CASE WHEN m.last_seq_id > 0 THEN 1 ELSE 0 END AS had_churn

FROM members m
WHERE m.last_expire_date IS NOT NULL
"""

USER_LOGS_FILTERED = """
CREATE OR REPLACE TABLE user_logs_filtered AS
SELECT
    ul.user_id,
    ul.date,
    ul.num_25,
    ul.num_50,
    ul.num_75,
    ul.num_985,
    ul.num_100,
    ul.num_unq,
    ul.total_secs,
    -- total_hours 계산 (secs -> hours)
    ul.total_secs / 3600.0 AS total_hours,
    -- 멤버십 만료일 기준 역산 일수
    ult.log_end_date - ul.date AS days_before_expire,
    ult.membership_period
FROM user_logs ul
JOIN user_last_txn ult ON ul.user_id = ult.user_id
WHERE ul.date >= ult.log_start_date
  AND ul.date < ult.log_end_date
"""

# ============================================================================
# Features — Phase 2
# ============================================================================
USER_LOGS_FEATURES = """
CREATE OR REPLACE TABLE user_logs_features AS
WITH
-- 기본 평균 피처
basic_avg AS (
    SELECT
        user_id,
        membership_period,
        SUM(num_25) * 1.0 / NULLIF(membership_period, 0) AS num_25_avg,
        SUM(num_50) * 1.0 / NULLIF(membership_period, 0) AS num_50_avg,
        SUM(num_75) * 1.0 / NULLIF(membership_period, 0) AS num_75_avg,
        SUM(num_985) * 1.0 / NULLIF(membership_period, 0) AS num_985_avg,
        SUM(num_100) * 1.0 / NULLIF(membership_period, 0) AS num_100_avg,
        SUM(num_unq) * 1.0 / NULLIF(membership_period, 0) AS num_unq_avg,
        SUM(total_secs) / 3600.0 / NULLIF(membership_period, 0) AS total_hours_avg
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),

-- 접속 텀: 양쪽 경계 텀 포함
user_log_bounds AS (
    SELECT
        user_id,
        MIN(date) AS first_log_date,
        MAX(date) AS last_log_date
    FROM user_logs_filtered
    GROUP BY user_id
),
log_gaps_inner AS (
    SELECT
        user_id,
        date - LAG(date) OVER (PARTITION BY user_id ORDER BY date) AS gap_days
    FROM user_logs_filtered
),
log_gaps_all AS (
    SELECT user_id, gap_days
    FROM log_gaps_inner
    WHERE gap_days IS NOT NULL
    UNION ALL
    -- 경계 gap: log_start_date → 첫 로그
    SELECT
        b.user_id,
        b.first_log_date - ult.log_start_date AS gap_days
    FROM user_log_bounds b
    JOIN user_last_txn ult ON b.user_id = ult.user_id
    UNION ALL
    -- 경계 gap: 마지막 로그 → log_end_date
    SELECT
        b.user_id,
        ult.log_end_date - b.last_log_date AS gap_days
    FROM user_log_bounds b
    JOIN user_last_txn ult ON b.user_id = ult.user_id
),
log_term AS (
    SELECT
        user_id,
        MIN(gap_days) / 30.0 AS log_term_min,
        MAX(gap_days) / 30.0 AS log_term_max,
        AVG(gap_days) / 30.0 AS log_term_avg,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY gap_days) / 30.0 AS log_term_median
    FROM log_gaps_all
    GROUP BY user_id
),

-- 로그가 없는 유저의 log_term: membership_period 전체
no_log_term AS (
    SELECT
        ult.user_id,
        ult.membership_period / 30.0 AS log_term_min,
        ult.membership_period / 30.0 AS log_term_max,
        ult.membership_period / 30.0 AS log_term_avg,
        ult.membership_period / 30.0 AS log_term_median
    FROM user_last_txn ult
    WHERE ult.user_id NOT IN (SELECT DISTINCT user_id FROM user_logs_filtered)
),

-- 접속 비율
log_ratio AS (
    SELECT
        user_id,
        COUNT(DISTINCT date) * 1.0 / NULLIF(membership_period, 0) AS log_days_ratio
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),

-- 주중/주말 비율
weekly_stats AS (
    SELECT
        user_id,
        DATE_TRUNC('week', date) AS week_start,
        SUM(CASE WHEN DAYOFWEEK(date) BETWEEN 1 AND 5 THEN total_hours ELSE 0 END) AS weekday_hours,
        SUM(total_hours) AS week_total_hours
    FROM user_logs_filtered
    GROUP BY user_id, DATE_TRUNC('week', date)
),
week_day AS (
    SELECT
        user_id,
        AVG(CASE WHEN week_total_hours > 0 THEN weekday_hours / week_total_hours ELSE NULL END) AS week_day_ratio
    FROM weekly_stats
    GROUP BY user_id
),

-- 청취 가속도 (분모에 1e-7 추가)
first_last AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire > membership_period - 7
                 THEN total_hours ELSE 0 END) AS first_week_hours,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7
                 THEN total_hours ELSE 0 END) AS last_week_hours
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),
log_acceleration AS (
    SELECT
        user_id,
        last_week_hours / (first_week_hours + last_week_hours + 1e-7) AS log_acc
    FROM first_last
),

-- 최대 대비 비율: 만료일에 정렬된 7일 bucket
weekly_hours AS (
    SELECT
        user_id,
        FLOOR((days_before_expire - 1) / 7.0) AS week_index,
        SUM(total_hours) AS week_hours
    FROM user_logs_filtered
    WHERE days_before_expire >= 1
    GROUP BY user_id, FLOOR((days_before_expire - 1) / 7.0)
),
max_week AS (
    SELECT
        user_id,
        MAX(week_hours) AS max_week_hours
    FROM weekly_hours
    GROUP BY user_id
),
last_week_hours_cte AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS last_week_hours
    FROM user_logs_filtered
    GROUP BY user_id
),
max_ratio_calc AS (
    SELECT
        mw.user_id,
        CASE
            WHEN mw.max_week_hours > 0
                THEN LEAST(lw.last_week_hours / mw.max_week_hours, 1.0)
            ELSE 0
        END AS max_ratio
    FROM max_week mw
    JOIN last_week_hours_cte lw ON mw.user_id = lw.user_id
),

-- 주간 표준편차
log_std_calc AS (
    SELECT
        user_id,
        COALESCE(STDDEV_SAMP(week_hours), 0) AS log_std
    FROM weekly_hours
    GROUP BY user_id
),

-- 만료 전 주별 청취량
weekly_buckets AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS week_1,
        SUM(CASE WHEN days_before_expire BETWEEN 8 AND 14 THEN total_hours ELSE 0 END) AS week_2,
        SUM(CASE WHEN days_before_expire BETWEEN 15 AND 21 THEN total_hours ELSE 0 END) AS week_3,
        SUM(CASE WHEN days_before_expire BETWEEN 22 AND 28 THEN total_hours ELSE 0 END) AS week_4
    FROM user_logs_filtered
    GROUP BY user_id
),

-- 청취 비율
play_ratio AS (
    SELECT
        user_id,
        SUM(num_25) * 1.0 / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_25_ratio,
        SUM(num_100) * 1.0 / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_100_ratio
    FROM user_logs_filtered
    GROUP BY user_id
)

-- 최종: user_last_txn을 base로 모든 유저 포함, 로그 없으면 0
SELECT
    ult.user_id,
    COALESCE(ba.num_25_avg, 0) AS num_25_avg,
    COALESCE(ba.num_50_avg, 0) AS num_50_avg,
    COALESCE(ba.num_75_avg, 0) AS num_75_avg,
    COALESCE(ba.num_985_avg, 0) AS num_985_avg,
    COALESCE(ba.num_100_avg, 0) AS num_100_avg,
    COALESCE(ba.num_unq_avg, 0) AS num_unq_avg,
    COALESCE(ba.total_hours_avg, 0) AS total_hours_avg,
    COALESCE(lt.log_term_min, nlt.log_term_min) AS log_term_min,
    COALESCE(lt.log_term_max, nlt.log_term_max) AS log_term_max,
    COALESCE(lt.log_term_avg, nlt.log_term_avg) AS log_term_avg,
    COALESCE(lt.log_term_median, nlt.log_term_median) AS log_term_median,
    COALESCE(lr.log_days_ratio, 0) AS log_days_ratio,
    COALESCE(wd.week_day_ratio, 0) AS week_day_ratio,
    COALESCE(la.log_acc, 0) AS log_acc,
    COALESCE(mr.max_ratio, 0) AS max_ratio,
    COALESCE(ls.log_std, 0) AS log_std,
    COALESCE(wb.week_1, 0) AS week_1,
    COALESCE(wb.week_2, 0) AS week_2,
    COALESCE(wb.week_3, 0) AS week_3,
    COALESCE(wb.week_4, 0) AS week_4,
    COALESCE(pr.num_25_ratio, 0) AS num_25_ratio,
    COALESCE(pr.num_100_ratio, 0) AS num_100_ratio
FROM user_last_txn ult
LEFT JOIN basic_avg ba ON ult.user_id = ba.user_id
LEFT JOIN log_term lt ON ult.user_id = lt.user_id
LEFT JOIN no_log_term nlt ON ult.user_id = nlt.user_id
LEFT JOIN log_ratio lr ON ult.user_id = lr.user_id
LEFT JOIN week_day wd ON ult.user_id = wd.user_id
LEFT JOIN log_acceleration la ON ult.user_id = la.user_id
LEFT JOIN max_ratio_calc mr ON ult.user_id = mr.user_id
LEFT JOIN log_std_calc ls ON ult.user_id = ls.user_id
LEFT JOIN weekly_buckets wb ON ult.user_id = wb.user_id
LEFT JOIN play_ratio pr ON ult.user_id = pr.user_id
"""

TRANSACTIONS_FEATURES = """
CREATE OR REPLACE TABLE transactions_features AS
SELECT
    ult.user_id,
    -- payment_plan_months: p_tx가 cancel이면 pp_tx의 payment_plan_days 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.payment_plan_days IS NOT NULL
        THEN pp.payment_plan_days / 30.0
        ELSE ult.payment_plan_days / 30.0
    END AS payment_plan_months,
    ult.last_is_cancel,
    -- last_is_auto_renew: p_tx가 cancel이면 pp_tx의 is_auto_renew 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.is_auto_renew IS NOT NULL
        THEN pp.is_auto_renew
        ELSE ult.is_auto_renew
    END AS last_is_auto_renew,
    ult.payment_method_id,
    -- membership_months: days -> months
    COALESCE(umh.membership_duration, 0) / 30.0 AS membership_months,
    COALESCE(umh.tx_seq_length, 0) AS tx_seq_length,
    COALESCE(umh.cancel_exist, 0) AS cancel_exist,
    umh.had_churn
FROM user_last_txn ult
LEFT JOIN user_membership_history umh ON ult.user_id = umh.user_id
LEFT JOIN transactions_seq pp
    ON ult.user_id = pp.user_id
    AND ult.last_seq_id = pp.sequence_group_id
    AND ult.pp_tx_id = pp.sequence_id
"""

MEMBERS_FEATURES = """
CREATE OR REPLACE TABLE members_features AS
SELECT
    m.user_id,
    -- registration_dur: last_expire_date로부터 가입일까지의 개월 수
    GREATEST((m.last_expire_date - m.registration_init_time) / 30.0, 0) AS registration_dur,
    -- actual_plan_months: p_tx cancel 여부에 따라 다르게 계산
    CASE
        WHEN p.is_cancel = 0
            THEN (p.membership_expire_date - p.transaction_date) / 30.0
        WHEN p.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN (p.membership_expire_date - pp.transaction_date) / 30.0
        ELSE (p.membership_expire_date - p.transaction_date) / 30.0
    END AS actual_plan_months
FROM members m
JOIN transactions_seq p
    ON m.user_id = p.user_id
    AND m.last_seq_id = p.sequence_group_id
    AND m.p_tx_id = p.sequence_id
LEFT JOIN transactions_seq pp
    ON m.user_id = pp.user_id
    AND m.last_seq_id = pp.sequence_group_id
    AND m.pp_tx_id = pp.sequence_id
WHERE m.last_expire_date IS NOT NULL
"""

# ============================================================================
# Features — Phase 3
# ============================================================================
ML_FEATURES = """
CREATE OR REPLACE TABLE ml_features AS
SELECT
    m.user_id,
    m.is_churn,

    -- user_logs 기반 (22개)
    ul.num_25_avg,
    ul.num_50_avg,
    ul.num_75_avg,
    ul.num_985_avg,
    ul.num_100_avg,
    ul.num_unq_avg,
    ul.total_hours_avg,
    ul.log_term_min,
    ul.log_term_max,
    ul.log_term_avg,
    ul.log_term_median,
    ul.log_days_ratio,
    ul.week_day_ratio,
    ul.log_acc,
    ul.max_ratio,
    ul.log_std,
    ul.week_1,
    ul.week_2,
    ul.week_3,
    ul.week_4,
    ul.num_25_ratio,
    ul.num_100_ratio,

    -- transactions 기반 (8개)
    tx.payment_plan_months,
    tx.last_is_cancel,
    tx.last_is_auto_renew,
    tx.payment_method_id,
    tx.membership_months,
    tx.tx_seq_length,
    tx.cancel_exist,
    tx.had_churn,

    -- members 기반 (2개)
    mem.registration_dur,
    mem.actual_plan_months

FROM members m
LEFT JOIN user_logs_features ul ON m.user_id = ul.user_id
LEFT JOIN transactions_features tx ON m.user_id = tx.user_id
LEFT JOIN members_features mem ON m.user_id = mem.user_id
WHERE m.last_expire_date IS NOT NULL
"""

# ============================================================================
# Feature contract — the legacy validate_ml_features, kept intact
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
# check still catches it. The legacy cohort never saw the case; widening to the
# competition's cohort surfaced it in one member.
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
        WHERE table_name = '{table}'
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


# ============================================================================
# Extended features — the columns logistic regression could not take
# ============================================================================
# The first study compressed the raw data into 34 engineered features because a
# linear model needs scaled, complete, monotone inputs. A forest does not, so
# these come back. Everything below is read from the history side of the cutoff
# only, and the anchor's own price falls back through a cancel exactly as the
# legacy payment features do.
#
#   registered_via       registration channel; churn 2.67%..10.98% across codes
#   city                 city code; churn 3.19%..6.35%
#   bd / bd_missing      age, 59% of it unusable; 15-24y 8.59% vs 45-59y 3.73%
#   gender / gender_missing   -1 is our own code for absent, not a KKBox value
#   plan_list_price      list price of the anchored plan; a 0 price churns 71.5%
#   is_free_plan         that 0-price case as its own flag
#   actual_amount_paid   what was actually charged
#   discount_amount      list price minus charged
#   sequence_group_count subscription runs so far; 1 run 4.02% -> 5 runs 15.09%
#   total_tx_count       transactions so far, across every run
#
# Deliberately absent: plan_days_diff and the before_*_term columns. They
# separate churn strongly (>30 days difference churns 55%) but are defined off
# the same expiry arithmetic the label uses, so they go in only after a leakage
# audit clears them.
EXTENDED_FEATURES = f"""
CREATE OR REPLACE TABLE ml_features_extra AS
WITH history AS (
    SELECT * FROM transactions_seq WHERE transaction_date <= DATE '{HISTORY_CUTOFF}'
),
tx_history AS (
    SELECT
        user_id,
        CAST(max(sequence_group_id) + 1 AS BIGINT) AS sequence_group_count,
        CAST(count(*) AS BIGINT) AS total_tx_count
    FROM history
    GROUP BY user_id
),
priced AS (
    SELECT
        ult.user_id,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.plan_list_price IS NOT NULL
            THEN pp.plan_list_price ELSE p.plan_list_price
        END AS plan_list_price,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.actual_amount_paid IS NOT NULL
            THEN pp.actual_amount_paid ELSE p.actual_amount_paid
        END AS actual_amount_paid
    FROM user_last_txn ult
    JOIN transactions_seq p
        ON ult.user_id = p.user_id
        AND ult.last_seq_id = p.sequence_group_id
        AND ult.p_tx_id = p.sequence_id
    LEFT JOIN transactions_seq pp
        ON ult.user_id = pp.user_id
        AND ult.last_seq_id = pp.sequence_group_id
        AND ult.pp_tx_id = pp.sequence_id
)
SELECT
    m.user_id,
    m.city,
    m.registered_via,
    m.gender,
    CASE WHEN m.gender = -1 THEN 1 ELSE 0 END AS gender_missing,
    -- bd carries values from -7168 to 2016; anything outside a plausible age
    -- becomes 0 and raises its flag rather than dragging a split point with it
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE 0 END AS bd,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS bd_missing,
    COALESCE(pr.plan_list_price, 0) AS plan_list_price,
    COALESCE(pr.actual_amount_paid, 0) AS actual_amount_paid,
    COALESCE(pr.plan_list_price, 0) - COALESCE(pr.actual_amount_paid, 0) AS discount_amount,
    CASE WHEN COALESCE(pr.plan_list_price, 0) = 0 THEN 1 ELSE 0 END AS is_free_plan,
    COALESCE(th.sequence_group_count, 0) AS sequence_group_count,
    COALESCE(th.total_tx_count, 0) AS total_tx_count
FROM members m
LEFT JOIN priced pr ON m.user_id = pr.user_id
LEFT JOIN tx_history th ON m.user_id = th.user_id;

CREATE OR REPLACE TABLE ml_features_widened AS
SELECT f.*, x.* EXCLUDE (user_id)
FROM ml_features f
JOIN ml_features_extra x USING (user_id);

DROP TABLE ml_features;
ALTER TABLE ml_features_widened RENAME TO ml_features;
DROP TABLE IF EXISTS ml_features_extra;
"""

EXTENDED_ONLY_COLUMNS = (
    "city",
    "registered_via",
    "gender",
    "gender_missing",
    "bd",
    "bd_missing",
    "plan_list_price",
    "actual_amount_paid",
    "discount_amount",
    "is_free_plan",
    "sequence_group_count",
    "total_tx_count",
)
EXPECTED_EXTENDED_COLUMNS = EXPECTED_ML_FEATURE_COLUMNS + EXTENDED_ONLY_COLUMNS
EXTENDED_BINARY_COLUMNS = BINARY_FEATURE_COLUMNS + ("gender_missing", "bd_missing", "is_free_plan")
# gender is -1/0/1 and discount_amount may be negative when a member overpays,
# so neither joins the non-negative set.
EXTENDED_NONNEGATIVE_COLUMNS = NONNEGATIVE_FEATURE_COLUMNS + (
    "city",
    "registered_via",
    "bd",
    "plan_list_price",
    "actual_amount_paid",
    "sequence_group_count",
    "total_tx_count",
)


# ============================================================================
# The chain
# ============================================================================
# ``preserve_order=False`` is the one engine setting the legacy code left at
# DuckDB's default. Nothing downstream reads insertion order — every consumer
# groups by user_id or windows with an explicit ORDER BY — so it only buys
# memory on the hundred-million-row scans.
#
# It does not explain the last digits of the DOUBLE features either. Summing
# doubles across eight threads is not reproducible: running the legacy module
# twice, unchanged, moves those columns by ~2e-14, exactly as far as this chain
# moves them. Compare feature parity with a tolerance, never bit-for-bit.
(
    FeatureEngineer(db_path=RAW_DB)
    .set(
        temp_db_path=BUILD_DB,
        overwrite=True,
        baseline=False,
        threads=THREADS,
        memory_limit=MEMORY_LIMIT,
        temp_directory=SPILL_DIR,
        preserve_order=False,
        desc="work on a disposable copy of the canonical raw database",
    )
    # ---- ingest + merge ---------------------------------------------------
    .sql(
        INGEST_AND_MERGE,
        desc="union both snapshots of each table and drop the raw copies",
    )
    .set(desc="baseline the chain on the merged tables, before any filter runs")
    .sql(
        CREATE_USER_ID_MAP,
        desc="number every member from the full unfiltered union, then remap each table",
    )
    .sql(
        FILTER_COMMON_USERS,
        desc="keep only members present in all four tables",
    )
    .sql(
        FILTER_TO_MARCH_COHORT,
        desc="keep the members the March snapshot labels, which is the competition cohort",
    )
    .sql(
        NORMALISE_GENDER,
        desc="gender to -1 unknown / 0 male / 1 female",
    )
    .sql(
        CONVERT_DATES,
        desc="8-digit integer dates to DATE",
    )
    .sql(
        RENAME_TO_USER_ID,
        desc="the msno column now holds the integer id, so name it that",
    )
    .sql(
        common_users_sql(MERGE_TABLES),
        desc="every merged table must now carry the same members",
    )
    # ---- filters ----------------------------------------------------------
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
        common_users_sql(MERGE_TABLES),
        desc="the filters must have landed on all four tables together",
    )
    # ---- sequences --------------------------------------------------------
    .sql(
        CREATE_TRANSACTIONS_SEQ,
        desc="split each member's transactions into continuous subscription runs",
    )
    .sql(
        ADD_ACTUAL_PLAN_DAYS,
        desc="how many days each transaction actually moved the expiry",
    )
    .sql(
        EXCLUDE_OUT_OF_RANGE_PLAN_DAYS,
        desc="a renewal must extend 1-410 days and a cancel may only shorten",
    )
    .sql(
        ADD_PLAN_DAYS_DIFF,
        desc="paid plan days minus the days actually granted",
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
    # ---- anchor -----------------------------------------------------------
    .sql(
        ANCHOR_FROM_HISTORY,
        desc="pin each member to the last transaction the label's history side can see",
    )
    .sql(
        EXCLUDE_OUTSIDE_TARGET_MONTH,
        desc="keep only members whose history-implied expiry lands in March 2017",
    )
    .sql(
        ADD_IS_CHURN_TO_MEMBERS,
        desc="carry the label onto the member table",
    )
    .sql(
        ADD_TOTAL_HOURS,
        desc="listening seconds to hours",
    )
    .sql(
        common_users_sql(SEQ_TABLES),
        desc="the sequence exclusions must have landed on all five tables together",
    )
    # ---- features ---------------------------------------------------------
    .sql(
        USER_LAST_TXN,
        desc="last effective transaction per member; cancels fall back to the prior paid one",
    )
    .expect("user_last_txn", key="user_id", reference_table="members")
    .sql(
        CUTOFF_CONTRACT,
        desc="no transaction the label depends on may reach a feature",
    )
    .sql(
        USER_MEMBERSHIP_HISTORY,
        desc="summarise the transactions preceding the last one in the same sequence",
    )
    .expect("user_membership_history", key="user_id", reference_table="members")
    .sql(
        USER_LOGS_FILTERED,
        desc="keep only listening logs inside the final membership window",
    )
    .sql(
        USER_LOGS_FEATURES,
        desc="22 listening features; members without logs fall back to zeros and the full period",
    )
    .expect("user_logs_features", columns=23, key="user_id", reference_table="members")
    .sql(
        TRANSACTIONS_FEATURES,
        desc="8 payment features, reading through a cancel to the transaction it cancelled",
    )
    .expect("transactions_features", columns=9, key="user_id", reference_table="members")
    .sql(
        MEMBERS_FEATURES,
        desc="2 tenure features in months",
    )
    .expect("members_features", columns=3, key="user_id", reference_table="members")
    .sql(
        ML_FEATURES,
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
    # ---- corrected output, legacy schema -----------------------------------
    .summary(desc="the whole database set against the merged tables it started from")
    .table_summary(("ml_features",), desc="the corrected feature table, legacy's 34 columns")
    .export(
        FEATURE_OUTPUT,
        table="ml_features",
        overwrite=True,
        desc="write the corrected feature table for training",
    )
    .export(
        db_path=BASE_DB_OUTPUT,
        overwrite=True,
        desc="copy the corrected database out before anything is added to it",
    )
    # ---- extended output ---------------------------------------------------
    .sql(
        EXTENDED_FEATURES,
        desc="restore the columns a linear model could not use",
    )
    .expect(
        "ml_features",
        columns=len(EXPECTED_EXTENDED_COLUMNS),
        nulls=0,
        key="user_id",
        reference_table="members",
    )
    .sql(
        value_contract_sql(
            columns=EXPECTED_EXTENDED_COLUMNS,
            binaries=EXTENDED_BINARY_COLUMNS,
            nonnegatives=EXTENDED_NONNEGATIVE_COLUMNS,
            extra_checks=(MEMBERSHIP_MONTHS_CHECK.format(table="ml_features"),),
        ),
        desc="hold the extended table to the same contract with its own schema",
    )
    .table_summary(("ml_features",), desc="the extended feature table")
    .export(
        EXTENDED_FEATURE_OUTPUT,
        table="ml_features",
        overwrite=True,
        desc="write the extended feature table for training",
    )
    .export(
        db_path=EXTENDED_DB_OUTPUT,
        overwrite=True,
        desc="copy the extended database out; the build copy goes away with the chain",
    )
)
