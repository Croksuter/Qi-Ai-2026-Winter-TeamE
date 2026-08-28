"""Shared paths, engine settings and SQL every step leans on.

This file is part of every step's hash: change anything here and every stage
rebuilds, which is correct — all of them read it.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"
WORK_DIR = DATA_DIR / "work"
SPILL_DIR = WORK_DIR / "spill"
PROCESSED_DIR = DATA_DIR / "processed"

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

# Sequence construction: a gap wider than this many days after the previous
# expiry starts a new subscription run.
GAP_DAYS = 30

# Window functions must not depend on DuckDB's physical scan order. Rows that
# still tie on every field below are exact transaction duplicates, so swapping
# them cannot change the resulting content multiset.
TRANSACTION_ORDER_BY = (
    "transaction_date, membership_expire_date, is_cancel, is_auto_renew, "
    "payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid"
)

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


def reading(db_path: Path | str, alias: str, body: str) -> str:
    """Wrap a statement so it reads another database read-only.

    The body is terminated if it is not already: a guard clause that ends on
    ``HAVING count(*) > 0`` would otherwise swallow the DETACH that follows it.
    """

    statement = body.strip()
    if not statement.endswith(";"):
        statement += ";"
    return f"ATTACH '{db_path}' AS {alias} (READ_ONLY);\n{statement}\nDETACH {alias};"


def as_date(column: str) -> str:
    """Decode a ``yyyymmdd`` integer column into a DATE.

    The guard is defensive — this dataset has no zeros or out-of-range values in
    any date column — but a silently wrong date is worse than a NULL.
    """

    return (
        f"CASE WHEN {column} IS NULL OR {column} = 0 THEN NULL "
        f"ELSE STRPTIME(CAST({column} AS VARCHAR), '%Y%m%d')::DATE END"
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


# ============================================================================
# Sequence construction — shared by the engineeredFeature and sequential steps
# ============================================================================
def create_transactions_seq_sql(data_end: str) -> str:
    """Split each member's transactions into continuous subscription runs.

    ``data_end`` is the cutoff: the ledger stops there, so the transaction-level
    churn flag is undecidable (-1) for any expiry within GAP_DAYS of it.
    """

    return f"""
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
                WHEN membership_expire_date + INTERVAL '{GAP_DAYS} days' > DATE '{data_end}'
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

ADD_PLAN_DAYS_DIFF = """
ALTER TABLE transactions_seq ADD COLUMN plan_days_diff BIGINT;
UPDATE transactions_seq SET plan_days_diff = payment_plan_days - actual_plan_days;
"""
