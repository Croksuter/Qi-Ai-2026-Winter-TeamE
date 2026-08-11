"""KKBox ML feature engineering, migrated onto the FeatureEngineer chain.

Source of truth for the transforms:
``.deprecated/src-legacy-2026-08-06/feature-engineer-for-ml.py``. Every SQL
statement below is that file's query verbatim, with the ``{table}`` parameters
resolved to the canonical table names it defaulted to. What changed is the
scaffolding, not the arithmetic: the per-function ``duckdb.connect`` /
``PRAGMA threads`` / ``logger.info`` boilerplate collapses into chain steps, and
``validate_ml_features`` becomes explicit contract steps.

Phase 1 - prerequisite tables
    user_last_txn, user_membership_history, user_logs_filtered
Phase 2 - features
    user_logs_features (22), transactions_features (8), members_features (2)
Phase 3 - assembly, contracts, export
    ml_features (32 features + target), then Parquet

Normalisation, unchanged from the legacy module:
    secs -> hours: / 3600
    days -> months: / 30
"""

from pathlib import Path

from kkbox import FeatureEngineer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
STAGE_DIR = DATA_DIR / "stages" / "sequences"
WORK_DIR = DATA_DIR / "work"
WORK_DB = WORK_DIR / "kkbox.features.duckdb"
FEATURE_OUTPUT = DATA_DIR / "processed" / "ml_features.migrated.parquet"

# ============================================================================
# Feature contract — copied from the legacy module so the migrated run is held
# to exactly the schema and value ranges it enforced.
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
    "membership_months",
    "tx_seq_length",
    "registration_dur",
    "actual_plan_months",
)


def value_contract_sql(table: str = "ml_features") -> str:
    """Build the guard that reproduces ``validate_ml_features``.

    Row count, one-row-per-user grain and NULL freedom are asserted by
    :meth:`FeatureEngineer.expect`; this covers the three checks that need SQL
    of their own — exact column order, finite floats, and per-column value
    ranges. Each check contributes at most one row, and ``error()`` fires only
    when at least one of them did.
    """

    expected = ", ".join(f"'{column}'" for column in EXPECTED_ML_FEATURE_COLUMNS)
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
        for column in EXPECTED_ML_FEATURE_COLUMNS
    ]
    checks += [
        f"""
        SELECT '{column} outside [0, 1] in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 OR {column} > 1 HAVING count(*) > 0
        """
        for column in RATIO_FEATURE_COLUMNS
    ]
    checks += [
        f"""
        SELECT '{column} outside {{0, 1}} in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} NOT IN (0, 1) HAVING count(*) > 0
        """
        for column in BINARY_FEATURE_COLUMNS
    ]
    checks += [
        f"""
        SELECT '{column} below 0 in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 HAVING count(*) > 0
        """
        for column in NONNEGATIVE_FEATURE_COLUMNS
    ]
    violations = "\n        UNION ALL".join(checks)
    return f"""
    WITH violations AS ({violations})
    SELECT error('{table} value contract failed: ' || string_agg(violation, '; '))
    FROM violations
    HAVING count(*) > 0
    """


# ============================================================================
# Inputs — the preprocessing checkpoints the legacy module expected to already
# sit in its working database.
# ============================================================================
LOAD_INPUTS = f"""
CREATE OR REPLACE TABLE members_merge AS
SELECT * FROM read_parquet('{STAGE_DIR / "members_merge.parquet"}');

CREATE OR REPLACE TABLE transactions_seq AS
SELECT * FROM read_parquet('{STAGE_DIR / "transactions_seq.parquet"}');

CREATE OR REPLACE TABLE user_logs_merge AS
SELECT * FROM read_parquet('{STAGE_DIR / "user_logs_merge.parquet"}');
"""

# ============================================================================
# Phase 1.1 — user_last_txn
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
FROM members_merge m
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

# ============================================================================
# Phase 1.2 — user_membership_history
# ============================================================================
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

FROM members_merge m
WHERE m.last_expire_date IS NOT NULL
"""

# ============================================================================
# Phase 1.3 — user_logs_filtered
# ============================================================================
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
FROM user_logs_merge ul
JOIN user_last_txn ult ON ul.user_id = ult.user_id
WHERE ul.date >= ult.log_start_date
  AND ul.date < ult.log_end_date
"""

# ============================================================================
# Phase 2.1 — user_logs_features (22 features)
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
-- log_start→첫로그, 로그간gap, 마지막로그→log_end 모두 포함
-- 로그 없으면 membership_period 전체가 하나의 텀
user_log_bounds AS (
    SELECT
        user_id,
        MIN(date) AS first_log_date,
        MAX(date) AS last_log_date
    FROM user_logs_filtered
    GROUP BY user_id
),
log_gaps_inner AS (
    -- 로그 간 gap (기존)
    SELECT
        user_id,
        date - LAG(date) OVER (PARTITION BY user_id ORDER BY date) AS gap_days
    FROM user_logs_filtered
),
log_gaps_all AS (
    -- 내부 gap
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

-- 최대 대비 비율
-- 만료일에 정렬된 7일 bucket. 분자와 분모가 같은 주 정의를 사용해야
-- max_ratio가 의미상 [0, 1] 범위를 유지한다.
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
    -- 기본 평균 (7개) — 로그 없으면 0
    COALESCE(ba.num_25_avg, 0) AS num_25_avg,
    COALESCE(ba.num_50_avg, 0) AS num_50_avg,
    COALESCE(ba.num_75_avg, 0) AS num_75_avg,
    COALESCE(ba.num_985_avg, 0) AS num_985_avg,
    COALESCE(ba.num_100_avg, 0) AS num_100_avg,
    COALESCE(ba.num_unq_avg, 0) AS num_unq_avg,
    COALESCE(ba.total_hours_avg, 0) AS total_hours_avg,
    -- 접속 텀 (4개) — 로그 있으면 경계포함 텀, 없으면 갱신기간 전체
    COALESCE(lt.log_term_min, nlt.log_term_min) AS log_term_min,
    COALESCE(lt.log_term_max, nlt.log_term_max) AS log_term_max,
    COALESCE(lt.log_term_avg, nlt.log_term_avg) AS log_term_avg,
    COALESCE(lt.log_term_median, nlt.log_term_median) AS log_term_median,
    -- 접속 비율 (1개) — 로그 없으면 0
    COALESCE(lr.log_days_ratio, 0) AS log_days_ratio,
    -- 주중/주말 비율 (1개) — 로그 없으면 0
    COALESCE(wd.week_day_ratio, 0) AS week_day_ratio,
    -- 청취 가속도 (1개) — 로그 없으면 0 (분모에 1e-7 있으므로 값은 ~0)
    COALESCE(la.log_acc, 0) AS log_acc,
    -- 최대 대비 비율 (1개) — 로그 없으면 0
    COALESCE(mr.max_ratio, 0) AS max_ratio,
    -- 주간 표준편차 (1개) — 로그 없으면 0
    COALESCE(ls.log_std, 0) AS log_std,
    -- 만료 전 주별 청취량 (4개) — 로그 없으면 0
    COALESCE(wb.week_1, 0) AS week_1,
    COALESCE(wb.week_2, 0) AS week_2,
    COALESCE(wb.week_3, 0) AS week_3,
    COALESCE(wb.week_4, 0) AS week_4,
    -- 청취 비율 (2개) — 로그 없으면 0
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

# ============================================================================
# Phase 2.2 — transactions_features (8 features)
# ============================================================================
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

# ============================================================================
# Phase 2.3 — members_features (2 features)
# ============================================================================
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
FROM members_merge m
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
# Phase 3.1 — ml_features (32 features + target)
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

FROM members_merge m
LEFT JOIN user_logs_features ul ON m.user_id = ul.user_id
LEFT JOIN transactions_features tx ON m.user_id = tx.user_id
LEFT JOIN members_features mem ON m.user_id = mem.user_id
WHERE m.last_expire_date IS NOT NULL
"""


# ============================================================================
# The chain
# ============================================================================
# ``preserve_order=False`` is the one setting the legacy module left at DuckDB's
# default. Nothing downstream reads insertion order — every consumer groups by
# user_id or windows with an explicit ORDER BY — so it only buys memory on the
# ten-million-row user_logs_filtered scan.
#
# It does not explain the last digits of the DOUBLE features either. Summing
# doubles across eight threads is not reproducible: running the legacy module
# twice, unchanged, moves those columns by ~2e-14, exactly as far as this chain
# moves them. Compare feature parity with a tolerance, never bit-for-bit.
(
    FeatureEngineer(db_path=WORK_DB)
    .set(
        create=True,
        baseline=False,
        threads=8,
        memory_limit="6GB",
        temp_directory=WORK_DIR / "spill",
        preserve_order=False,
        desc="build the feature database beside the canonical stage checkpoints",
    )
    .sql(
        LOAD_INPUTS,
        desc="seed members_merge, transactions_seq and user_logs_merge from the stage Parquet",
    )
    .set(desc="baseline the chain on the preprocessing inputs, before any feature exists")
    # ---- Phase 1: prerequisite tables -------------------------------------
    .sql(
        USER_LAST_TXN,
        desc="last effective transaction per user; cancels fall back to the prior paid transaction",
    )
    .expect("user_last_txn", key="user_id", reference_table="members_merge")
    .sql(
        USER_MEMBERSHIP_HISTORY,
        desc="summarise the transactions preceding the last one in the same sequence",
    )
    .expect("user_membership_history", key="user_id", reference_table="members_merge")
    .sql(
        USER_LOGS_FILTERED,
        desc="keep only listening logs inside the final membership window",
    )
    # ---- Phase 2: features -------------------------------------------------
    .sql(
        USER_LOGS_FEATURES,
        desc="22 listening features; users without logs fall back to zeros and the full period",
    )
    .expect("user_logs_features", columns=23, key="user_id", reference_table="members_merge")
    .sql(
        TRANSACTIONS_FEATURES,
        desc="8 payment features, reading through a cancel to the transaction it cancelled",
    )
    .expect("transactions_features", columns=9, key="user_id", reference_table="members_merge")
    .sql(
        MEMBERS_FEATURES,
        desc="2 tenure features in months",
    )
    .expect("members_features", columns=3, key="user_id", reference_table="members_merge")
    # ---- Phase 3: assembly, contracts, export ------------------------------
    .sql(
        ML_FEATURES,
        desc="join the three feature families onto the member grain",
    )
    .expect(
        "ml_features",
        columns=len(EXPECTED_ML_FEATURE_COLUMNS),
        nulls=0,
        key="user_id",
        reference_table="members_merge",
    )
    .sql(
        value_contract_sql(),
        desc="enforce the legacy schema, finiteness and value-range contract",
    )
    .summary(desc="every feature table set against the preprocessing inputs")
    .table_summary(("ml_features",), desc="the delivered feature table")
    .export(
        FEATURE_OUTPUT,
        table="ml_features",
        overwrite=True,
        desc="write the feature table for training",
    )
)
