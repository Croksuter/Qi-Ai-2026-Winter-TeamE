"""engineeredFeature — engineering, derived-value validation, the 34 features.

One chain from the rawfeature database: split transactions into subscription
runs, pin each member to the labeller's own anchor, validate every derived
value (plan-day bounds, irreconcilable cancels, the anchor expiry landing in
the target month), then assemble the first study's 34 feature formulas,
untouched. The sequence table is dropped before export — it ships in the
sequential database instead.

The anchor keeps the labeller's definition. ``WSDMChurnLabeller.scala``
derives each member's membership expiry from transactions on or before the
cutoff and reads churn off what follows; the anchor pins the member to that
same transaction, and ``cutoff_contract_sql`` fails the build if any
transaction a feature reads sits past the cutoff. (The legacy pipeline
searched the whole history for a target-month expiry; for the 3.7% of members
whose anchor turned out to be a target-month transaction the churn rate was
41.22% against 2.84% for the rest — the anchor was reading the answer.)

Listening logs end at the cutoff, so the expiry-aligned windows
(week_1..week_4, log_acc, max_ratio) are censored for expiries late in the
target month. That is the honest version of those features — the first study
filled the windows with logs the cutoff could never have seen.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import (
    ADD_ACTUAL_PLAN_DAYS,
    ADD_PLAN_DAYS_DIFF,
    ENGINE,
    LABELLER_ORDER_REVERSED,
    LABELLER_PLAN_SIG,
    TRANSACTION_ORDER_BY,
    WORK_DIR,
    common_users_sql,
    create_transactions_seq_sql,
    exclude_users_sql,
)

SEQ_TABLES = ("transactions", "user_logs", "members", "transactions_seq")


# ============================================================================
# Anchor
# ============================================================================
def anchor_from_history_sql(cutoff: str) -> str:
    """Pin each member to the last transaction the label's history side can see.

    The member is pinned under the labeller's own ordering, and its expiry is
    taken as-is. No max-per-sequence, no cancel fix-up: a cancel that lands
    last simply carries its own shortened expiry, exactly as the Scala does.
    The WHERE is redundant against a correctly cut cohort database and fatal
    against anything else — which is the point.
    """

    return f"""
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
    WHERE transaction_date <= DATE '{cutoff}'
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


ADD_TOTAL_HOURS = """
ALTER TABLE user_logs ADD COLUMN total_hours DOUBLE;
UPDATE user_logs SET total_hours = total_secs * 1.0 / 3600;
"""

# ============================================================================
# Derived-value validation
# ============================================================================
# Every filter here reads a column the engineering above produced. Excluding a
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


def cutoff_contract_sql(cutoff: str, target_start: str, target_end: str) -> str:
    """The guard that keeps this step honest.

    Both transactions every payment feature reads — the anchor and the one
    before it — must sit on the history side, and every anchor expiry must land
    in the target month. If a future edit reintroduces the legacy full-history
    search, or a wrongly cut database is fed in, this step fails rather than
    quietly shipping a leaking feature table.
    """

    return f"""
WITH violations AS (
    SELECT 'anchor transaction after the cutoff in ' || count(*)::VARCHAR
           || ' members' AS violation
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.p_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'prior transaction after the cutoff in ' || count(*)::VARCHAR || ' members'
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.pp_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'anchor expiry outside the target month in ' || count(*)::VARCHAR || ' members'
    FROM members
    WHERE last_expire_date < DATE '{target_start}'
       OR last_expire_date > DATE '{target_end}'
    HAVING count(*) > 0
)
SELECT error('cutoff contract failed: ' || string_agg(violation, '; '))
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
            create_transactions_seq_sql(cutoff),
            desc="split each member's transactions into continuous subscription runs",
        )
        .sql(
            ADD_ACTUAL_PLAN_DAYS,
            desc="how many days each transaction actually moved the expiry",
        )
        .sql(
            ADD_PLAN_DAYS_DIFF,
            desc="paid plan days minus the days actually granted",
        )
        .sql(
            anchor_from_history_sql(cutoff),
            desc="pin each member to the last transaction the label's history side can see",
        )
        .sql(
            ADD_TOTAL_HOURS,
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
            USER_LAST_TXN,
            desc="last effective transaction per member; cancels fall back to the prior paid one",
        )
        .expect("user_last_txn", key="user_id", reference_table="members")
        .sql(
            cutoff_contract_sql(cutoff, target_start, target_end),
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
        .summary(desc="the whole database set against the rawfeature tables it started from")
        .table_summary(("ml_features",), desc="the feature table, legacy's 34 columns")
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
