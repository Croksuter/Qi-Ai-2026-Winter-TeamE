CREATE OR REPLACE TABLE seq_features AS
WITH anchor_terms AS (
    SELECT
        m.user_id,
        t.before_transaction_term AS last_before_txn_term_days,
        t.before_membership_expire_term AS last_before_expire_term_days,
        t.plan_days_diff AS last_plan_days_diff
    FROM members m
    JOIN transactions_seq t
        ON m.user_id = t.user_id
        AND m.last_seq_id = t.sequence_group_id
        AND m.p_tx_id = t.sequence_id
),
term_stats AS (
    SELECT
        user_id,
        AVG(before_transaction_term) AS txn_term_mean_days,
        MAX(before_transaction_term) AS txn_term_max_days,
        AVG(before_membership_expire_term) AS expire_term_mean_days,
        MAX(before_membership_expire_term) AS expire_term_max_days
    FROM transactions_seq
    WHERE NOT (sequence_group_id = 0 AND sequence_id = 0)
    GROUP BY user_id
),
diff_stats AS (
    SELECT
        user_id,
        AVG(plan_days_diff) AS plan_days_diff_mean,
        MIN(plan_days_diff) AS plan_days_diff_min,
        MAX(plan_days_diff) AS plan_days_diff_max,
        CAST(SUM(is_cancel) AS BIGINT) AS cancel_count
    FROM transactions_seq
    GROUP BY user_id
),
run_stats AS (
    SELECT
        user_id,
        AVG(run_len) AS seq_len_mean,
        CAST(MAX(run_len) AS BIGINT) AS seq_len_max
    FROM (
        SELECT user_id, sequence_group_id, COUNT(*) AS run_len
        FROM transactions_seq
        GROUP BY user_id, sequence_group_id
    ) runs
    GROUP BY user_id
)
SELECT
    m.user_id,
    a.last_before_txn_term_days,
    a.last_before_expire_term_days,
    a.last_plan_days_diff,
    d.plan_days_diff_mean,
    d.plan_days_diff_min,
    d.plan_days_diff_max,
    -- a one-transaction member has no non-sentinel term rows; the sentinel
    -- carries over so the "no prior transaction" case keeps one spelling
    COALESCE(ts.txn_term_mean_days, -1) AS txn_term_mean_days,
    COALESCE(ts.txn_term_max_days, -1) AS txn_term_max_days,
    COALESCE(ts.expire_term_mean_days, -1) AS expire_term_mean_days,
    COALESCE(ts.expire_term_max_days, -1) AS expire_term_max_days,
    d.cancel_count,
    r.seq_len_mean,
    r.seq_len_max
FROM members m
JOIN anchor_terms a USING (user_id)
JOIN diff_stats d USING (user_id)
JOIN run_stats r USING (user_id)
LEFT JOIN term_stats ts USING (user_id)
