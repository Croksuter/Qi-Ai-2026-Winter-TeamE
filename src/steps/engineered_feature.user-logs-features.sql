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
