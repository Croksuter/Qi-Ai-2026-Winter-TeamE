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
