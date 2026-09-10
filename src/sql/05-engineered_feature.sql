-- engineeredFeature: subscription runs, the labeller's anchor, derived-value
-- validation, then the 34 legacy features in ml_features.

-- ==========================================================================
-- 1. transactions_seq: each member's transactions split into continuous runs
--    (a gap of more than 30 days past the previous expiry starts a new run)
-- ==========================================================================
CREATE OR REPLACE TABLE transactions_seq AS
WITH ordered AS (
    SELECT *,
        row_number() OVER by_user AS row_num,
        lag(transaction_date) OVER by_user AS prev_txn_date,
        lag(membership_expire_date) OVER by_user AS prev_expire_date
    FROM transactions
    WINDOW by_user AS (
        PARTITION BY user_id
        ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew,
                 payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
    )
),
grouped AS (
    SELECT *,
        sum(CASE WHEN row_num = 1 OR transaction_date - prev_expire_date > 30 THEN 1 ELSE 0 END)
            OVER (PARTITION BY user_id ORDER BY row_num ROWS UNBOUNDED PRECEDING) - 1 AS sequence_group_id
    FROM ordered
),
numbered AS (
    SELECT *,
        row_number() OVER (PARTITION BY user_id, sequence_group_id ORDER BY row_num) - 1 AS sequence_id
    FROM grouped
),
runs AS (
    SELECT *, max(sequence_id) OVER (PARTITION BY user_id, sequence_group_id) AS max_seq_in_group
    FROM numbered
),
derived AS (
    SELECT *,
        -- days the expiry actually moved: from the previous expiry when renewed
        -- before it, from the transaction day otherwise
        CASE WHEN prev_expire_date IS NULL OR transaction_date > prev_expire_date
             THEN membership_expire_date - transaction_date
             ELSE membership_expire_date - prev_expire_date END AS actual_plan_days
    FROM runs
)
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
    -- terms to the previous transaction / expiry; -1 on the first transaction
    CAST(CASE WHEN row_num = 1 THEN -1 ELSE transaction_date - prev_txn_date END AS BIGINT) AS before_transaction_term,
    CAST(CASE WHEN row_num = 1 THEN -1 ELSE transaction_date - prev_expire_date END AS BIGINT) AS before_membership_expire_term,
    -- transaction-level churn: 0 inside a run, -1 when the run is still open at the cutoff, 1 when it ended
    CAST(CASE WHEN sequence_id < max_seq_in_group THEN 0
              WHEN membership_expire_date + INTERVAL '30 days' > DATE '$cutoff' THEN -1
              ELSE 1 END AS BIGINT) AS is_churn,
    CAST(actual_plan_days AS BIGINT) AS actual_plan_days,
    CAST(payment_plan_days - actual_plan_days AS BIGINT) AS plan_days_diff
FROM derived
ORDER BY user_id, row_num;

-- ==========================================================================
-- 2. the anchor: the labeller's last history transaction per member
--    (WSDMChurnLabeller.scala tie-break, verbatim: on one day the smallest
--    plan_sig *string* wins; do not "fix" it, it moves ~2,000 members per cutoff)
-- ==========================================================================
CREATE OR REPLACE TABLE _anchor AS
WITH ranked AS (
    SELECT user_id, membership_expire_date, sequence_group_id, sequence_id,
        row_number() OVER (
            PARTITION BY user_id
            ORDER BY transaction_date DESC,
                     CAST(plan_list_price AS VARCHAR) || CAST(payment_plan_days AS VARCHAR) || CAST(payment_method_id AS VARCHAR) ASC,
                     is_cancel DESC,
                     CASE WHEN is_cancel = 0 THEN membership_expire_date END DESC,
                     CASE WHEN is_cancel = 1 THEN membership_expire_date END ASC
        ) AS rn
    FROM transactions_seq
    WHERE transaction_date <= DATE '$cutoff'
)
SELECT user_id,
    membership_expire_date AS last_expire_date,
    sequence_group_id AS last_seq_id,
    sequence_id AS p_tx_id,
    CASE WHEN sequence_id > 0 THEN sequence_id - 1 END AS pp_tx_id   -- the transaction before it in the same run
FROM ranked WHERE rn = 1;

CREATE OR REPLACE TABLE members_anchored AS
SELECT m.*, a.last_expire_date, a.last_seq_id, a.p_tx_id, a.pp_tx_id
FROM members m LEFT JOIN _anchor a USING (user_id);
DROP TABLE members; ALTER TABLE members_anchored RENAME TO members;
DROP TABLE _anchor;

-- ==========================================================================
-- 3. derived-value validation: drop members whose ledger cannot be reconciled
-- ==========================================================================
CREATE OR REPLACE TABLE _excluded AS
WITH lagged AS (
    SELECT user_id, is_cancel, membership_expire_date,
        lag(transaction_date) OVER w AS prev_txn_date,
        lag(membership_expire_date, 2) OVER w AS prev_prev_expire_date,
        lag(is_cancel) OVER w AS prev_is_cancel
    FROM transactions_seq
    WINDOW w AS (PARTITION BY user_id ORDER BY sequence_group_id, sequence_id)
)
-- a renewal must extend the membership by 1..410 days; a cancel may only shorten it
SELECT user_id FROM transactions_seq
WHERE (is_cancel = 0 AND (actual_plan_days < 1 OR actual_plan_days > 410))
   OR (is_cancel = 1 AND (actual_plan_days < -410 OR actual_plan_days > 0))
-- a cancel expiring before the previous transaction, or before the expiry two back
UNION SELECT user_id FROM lagged
WHERE is_cancel = 1 AND (membership_expire_date < prev_txn_date OR membership_expire_date < prev_prev_expire_date)
-- two cancels in a row
UNION SELECT user_id FROM lagged WHERE is_cancel = 1 AND prev_is_cancel = 1
-- the anchor's expiry must land inside the target month
UNION SELECT user_id FROM members
WHERE last_expire_date IS NULL OR last_expire_date < DATE '$target_start' OR last_expire_date > DATE '$target_end';

CREATE OR REPLACE TABLE members_kept AS SELECT * FROM members WHERE user_id NOT IN (SELECT user_id FROM _excluded);
DROP TABLE members; ALTER TABLE members_kept RENAME TO members;
CREATE OR REPLACE TABLE transactions_kept AS SELECT * FROM transactions WHERE user_id NOT IN (SELECT user_id FROM _excluded);
DROP TABLE transactions; ALTER TABLE transactions_kept RENAME TO transactions;
CREATE OR REPLACE TABLE transactions_seq_kept AS SELECT * FROM transactions_seq WHERE user_id NOT IN (SELECT user_id FROM _excluded);
DROP TABLE transactions_seq; ALTER TABLE transactions_seq_kept RENAME TO transactions_seq;
CREATE OR REPLACE TABLE user_logs_kept AS SELECT * FROM user_logs WHERE user_id NOT IN (SELECT user_id FROM _excluded);
DROP TABLE user_logs; ALTER TABLE user_logs_kept RENAME TO user_logs;
DROP TABLE _excluded;

-- ==========================================================================
-- 4. the feature tables
-- ==========================================================================
-- the anchor resolved for features; a cancel falls back to the transaction it cancelled
CREATE OR REPLACE TABLE user_last_txn AS
SELECT
    m.user_id, m.last_expire_date, m.last_seq_id, m.p_tx_id, m.pp_tx_id, m.is_churn,
    t.transaction_date AS last_txn_date,
    t.payment_plan_days,
    t.is_cancel AS last_is_cancel,
    t.payment_method_id,
    t.is_auto_renew,
    m.last_expire_date - CASE WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
                              THEN pp.transaction_date ELSE t.transaction_date END AS membership_period,
    CASE WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
         THEN pp.transaction_date ELSE t.transaction_date END AS log_start_date,
    m.last_expire_date AS log_end_date
FROM members m
JOIN transactions_seq t
    ON t.user_id = m.user_id AND t.sequence_group_id = m.last_seq_id AND t.sequence_id = m.p_tx_id
LEFT JOIN transactions_seq pp
    ON pp.user_id = m.user_id AND pp.sequence_group_id = m.last_seq_id AND pp.sequence_id = m.pp_tx_id;

-- the transactions preceding the anchor in its run
CREATE OR REPLACE TABLE user_membership_history AS
SELECT
    m.user_id,
    m.last_seq_id,
    count(t.user_id) AS tx_seq_length,
    coalesce(max(CASE WHEN t.is_cancel = 1 THEN 1 ELSE 0 END), 0) AS cancel_exist,
    max(t.membership_expire_date) - min(t.transaction_date) AS membership_duration,
    CASE WHEN m.last_seq_id > 0 THEN 1 ELSE 0 END AS had_churn
FROM members m
LEFT JOIN transactions_seq t
    ON t.user_id = m.user_id AND t.sequence_group_id = m.last_seq_id AND t.sequence_id < m.p_tx_id
GROUP BY m.user_id, m.last_seq_id;

-- listening logs inside the final membership window, aligned to the expiry
CREATE OR REPLACE TABLE user_logs_filtered AS
SELECT
    ul.user_id, ul.date, ul.num_25, ul.num_50, ul.num_75, ul.num_985, ul.num_100, ul.num_unq, ul.total_secs,
    ul.total_secs / 3600.0 AS total_hours,
    ult.log_end_date - ul.date AS days_before_expire,
    ult.membership_period
FROM user_logs ul
JOIN user_last_txn ult ON ul.user_id = ult.user_id
WHERE ul.date >= ult.log_start_date AND ul.date < ult.log_end_date;

-- 22 listening features; members without logs fall back to zeros and the full period
CREATE OR REPLACE TABLE user_logs_features AS
WITH
basic_avg AS (
    SELECT user_id, membership_period,
        sum(num_25) * 1.0 / nullif(membership_period, 0) AS num_25_avg,
        sum(num_50) * 1.0 / nullif(membership_period, 0) AS num_50_avg,
        sum(num_75) * 1.0 / nullif(membership_period, 0) AS num_75_avg,
        sum(num_985) * 1.0 / nullif(membership_period, 0) AS num_985_avg,
        sum(num_100) * 1.0 / nullif(membership_period, 0) AS num_100_avg,
        sum(num_unq) * 1.0 / nullif(membership_period, 0) AS num_unq_avg,
        sum(total_secs) / 3600.0 / nullif(membership_period, 0) AS total_hours_avg
    FROM user_logs_filtered GROUP BY user_id, membership_period
),
-- gaps between logs, including the two window boundaries
user_log_bounds AS (
    SELECT user_id, min(date) AS first_log_date, max(date) AS last_log_date
    FROM user_logs_filtered GROUP BY user_id
),
log_gaps_all AS (
    SELECT user_id, gap_days FROM (
        SELECT user_id, date - lag(date) OVER (PARTITION BY user_id ORDER BY date) AS gap_days
        FROM user_logs_filtered
    ) WHERE gap_days IS NOT NULL
    UNION ALL
    SELECT b.user_id, b.first_log_date - ult.log_start_date
    FROM user_log_bounds b JOIN user_last_txn ult USING (user_id)
    UNION ALL
    SELECT b.user_id, ult.log_end_date - b.last_log_date
    FROM user_log_bounds b JOIN user_last_txn ult USING (user_id)
),
log_term AS (
    SELECT user_id,
        min(gap_days) / 30.0 AS log_term_min,
        max(gap_days) / 30.0 AS log_term_max,
        avg(gap_days) / 30.0 AS log_term_avg,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY gap_days) / 30.0 AS log_term_median
    FROM log_gaps_all GROUP BY user_id
),
no_log_term AS (
    SELECT user_id, membership_period / 30.0 AS log_term
    FROM user_last_txn
    WHERE user_id NOT IN (SELECT DISTINCT user_id FROM user_logs_filtered)
),
log_ratio AS (
    SELECT user_id, count(DISTINCT date) * 1.0 / nullif(membership_period, 0) AS log_days_ratio
    FROM user_logs_filtered GROUP BY user_id, membership_period
),
-- weekday share of each week's listening
weekly_stats AS (
    SELECT user_id, date_trunc('week', date) AS week_start,
        sum(CASE WHEN dayofweek(date) BETWEEN 1 AND 5 THEN total_hours ELSE 0 END) AS weekday_hours,
        sum(total_hours) AS week_total_hours
    FROM user_logs_filtered GROUP BY user_id, date_trunc('week', date)
),
week_day AS (
    SELECT user_id,
        avg(CASE WHEN week_total_hours > 0 THEN weekday_hours / week_total_hours END) AS week_day_ratio
    FROM weekly_stats GROUP BY user_id
),
-- listening acceleration: last week against the first week of the window
first_last AS (
    SELECT user_id,
        sum(CASE WHEN days_before_expire > membership_period - 7 THEN total_hours ELSE 0 END) AS first_week_hours,
        sum(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS last_week_hours
    FROM user_logs_filtered GROUP BY user_id, membership_period
),
log_acceleration AS (
    SELECT user_id, last_week_hours / (first_week_hours + last_week_hours + 1e-7) AS log_acc
    FROM first_last
),
-- 7-day buckets counted back from the expiry
weekly_hours AS (
    SELECT user_id, floor((days_before_expire - 1) / 7.0) AS week_index, sum(total_hours) AS week_hours
    FROM user_logs_filtered WHERE days_before_expire >= 1
    GROUP BY user_id, floor((days_before_expire - 1) / 7.0)
),
max_week AS (
    SELECT user_id, max(week_hours) AS max_week_hours FROM weekly_hours GROUP BY user_id
),
max_ratio_calc AS (
    SELECT mw.user_id,
        CASE WHEN mw.max_week_hours > 0 THEN least(fl.last_week_hours / mw.max_week_hours, 1.0) ELSE 0 END AS max_ratio
    FROM max_week mw JOIN first_last fl USING (user_id)
),
log_std_calc AS (
    SELECT user_id, coalesce(stddev_samp(week_hours), 0) AS log_std FROM weekly_hours GROUP BY user_id
),
weekly_buckets AS (
    SELECT user_id,
        sum(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS week_1,
        sum(CASE WHEN days_before_expire BETWEEN 8 AND 14 THEN total_hours ELSE 0 END) AS week_2,
        sum(CASE WHEN days_before_expire BETWEEN 15 AND 21 THEN total_hours ELSE 0 END) AS week_3,
        sum(CASE WHEN days_before_expire BETWEEN 22 AND 28 THEN total_hours ELSE 0 END) AS week_4
    FROM user_logs_filtered GROUP BY user_id
),
play_ratio AS (
    SELECT user_id,
        sum(num_25) * 1.0 / nullif(sum(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_25_ratio,
        sum(num_100) * 1.0 / nullif(sum(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_100_ratio
    FROM user_logs_filtered GROUP BY user_id
)
SELECT
    ult.user_id,
    coalesce(ba.num_25_avg, 0) AS num_25_avg,
    coalesce(ba.num_50_avg, 0) AS num_50_avg,
    coalesce(ba.num_75_avg, 0) AS num_75_avg,
    coalesce(ba.num_985_avg, 0) AS num_985_avg,
    coalesce(ba.num_100_avg, 0) AS num_100_avg,
    coalesce(ba.num_unq_avg, 0) AS num_unq_avg,
    coalesce(ba.total_hours_avg, 0) AS total_hours_avg,
    coalesce(lt.log_term_min, nlt.log_term) AS log_term_min,
    coalesce(lt.log_term_max, nlt.log_term) AS log_term_max,
    coalesce(lt.log_term_avg, nlt.log_term) AS log_term_avg,
    coalesce(lt.log_term_median, nlt.log_term) AS log_term_median,
    coalesce(lr.log_days_ratio, 0) AS log_days_ratio,
    coalesce(wd.week_day_ratio, 0) AS week_day_ratio,
    coalesce(la.log_acc, 0) AS log_acc,
    coalesce(mr.max_ratio, 0) AS max_ratio,
    coalesce(ls.log_std, 0) AS log_std,
    coalesce(wb.week_1, 0) AS week_1,
    coalesce(wb.week_2, 0) AS week_2,
    coalesce(wb.week_3, 0) AS week_3,
    coalesce(wb.week_4, 0) AS week_4,
    coalesce(pr.num_25_ratio, 0) AS num_25_ratio,
    coalesce(pr.num_100_ratio, 0) AS num_100_ratio
FROM user_last_txn ult
LEFT JOIN basic_avg ba USING (user_id)
LEFT JOIN log_term lt USING (user_id)
LEFT JOIN no_log_term nlt USING (user_id)
LEFT JOIN log_ratio lr USING (user_id)
LEFT JOIN week_day wd USING (user_id)
LEFT JOIN log_acceleration la USING (user_id)
LEFT JOIN max_ratio_calc mr USING (user_id)
LEFT JOIN log_std_calc ls USING (user_id)
LEFT JOIN weekly_buckets wb USING (user_id)
LEFT JOIN play_ratio pr USING (user_id);

-- 8 payment features; a cancel reads through to the transaction it cancelled
CREATE OR REPLACE TABLE transactions_features AS
SELECT
    ult.user_id,
    CASE WHEN ult.last_is_cancel = 1 AND pp.payment_plan_days IS NOT NULL
         THEN pp.payment_plan_days / 30.0 ELSE ult.payment_plan_days / 30.0 END AS payment_plan_months,
    ult.last_is_cancel,
    CASE WHEN ult.last_is_cancel = 1 AND pp.is_auto_renew IS NOT NULL
         THEN pp.is_auto_renew ELSE ult.is_auto_renew END AS last_is_auto_renew,
    ult.payment_method_id,
    coalesce(umh.membership_duration, 0) / 30.0 AS membership_months,
    coalesce(umh.tx_seq_length, 0) AS tx_seq_length,
    coalesce(umh.cancel_exist, 0) AS cancel_exist,
    umh.had_churn
FROM user_last_txn ult
LEFT JOIN user_membership_history umh USING (user_id)
LEFT JOIN transactions_seq pp
    ON pp.user_id = ult.user_id AND pp.sequence_group_id = ult.last_seq_id AND pp.sequence_id = ult.pp_tx_id;

-- 2 tenure features in months
CREATE OR REPLACE TABLE members_features AS
SELECT
    m.user_id,
    greatest((m.last_expire_date - m.registration_init_time) / 30.0, 0) AS registration_dur,
    CASE WHEN p.is_cancel = 1 AND pp.transaction_date IS NOT NULL
         THEN (p.membership_expire_date - pp.transaction_date) / 30.0
         ELSE (p.membership_expire_date - p.transaction_date) / 30.0 END AS actual_plan_months
FROM members m
JOIN transactions_seq p
    ON p.user_id = m.user_id AND p.sequence_group_id = m.last_seq_id AND p.sequence_id = m.p_tx_id
LEFT JOIN transactions_seq pp
    ON pp.user_id = m.user_id AND pp.sequence_group_id = m.last_seq_id AND pp.sequence_id = m.pp_tx_id;

-- ml_features: the 34-column join on the member grain
CREATE OR REPLACE TABLE ml_features AS
SELECT
    m.user_id, m.is_churn,
    ul.num_25_avg, ul.num_50_avg, ul.num_75_avg, ul.num_985_avg, ul.num_100_avg, ul.num_unq_avg,
    ul.total_hours_avg, ul.log_term_min, ul.log_term_max, ul.log_term_avg, ul.log_term_median,
    ul.log_days_ratio, ul.week_day_ratio, ul.log_acc, ul.max_ratio, ul.log_std,
    ul.week_1, ul.week_2, ul.week_3, ul.week_4, ul.num_25_ratio, ul.num_100_ratio,
    tx.payment_plan_months, tx.last_is_cancel, tx.last_is_auto_renew, tx.payment_method_id,
    tx.membership_months, tx.tx_seq_length, tx.cancel_exist, tx.had_churn,
    mem.registration_dur, mem.actual_plan_months
FROM members m
LEFT JOIN user_logs_features ul USING (user_id)
LEFT JOIN transactions_features tx USING (user_id)
LEFT JOIN members_features mem USING (user_id);

-- contract: one row per member, no NULLs
SELECT error('ml_features grain: ' || count(*)::VARCHAR || ' rows, ' || count(DISTINCT user_id)::VARCHAR
             || ' users, members ' || (SELECT count(*) FROM members)::VARCHAR)
FROM ml_features
HAVING count(*) <> count(DISTINCT user_id) OR count(*) <> (SELECT count(*) FROM members);
SELECT error('ml_features has NULLs in ' || string_agg(column_name, ', '))
FROM (SUMMARIZE ml_features) WHERE null_percentage > 0 HAVING count(*) > 0;
