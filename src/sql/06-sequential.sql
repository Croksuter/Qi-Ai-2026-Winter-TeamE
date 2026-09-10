-- sequential: the transaction sequences and 16 per-member features read from
-- them. Ships members, transactions_seq and seq_features only.
-- -999 is the sentinel for "nothing to aggregate"; it sits outside every term's range.

CREATE OR REPLACE TABLE seq_features AS
WITH anchor AS (
    -- the anchor, read through a cancel to the transaction it cancelled (as user_last_txn does)
    SELECT
        m.user_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL THEN pp.sequence_group_id ELSE p.sequence_group_id END AS sequence_group_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL THEN pp.sequence_id ELSE p.sequence_id END AS sequence_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL THEN pp.before_transaction_term ELSE p.before_transaction_term END AS before_transaction_term,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL THEN pp.before_membership_expire_term ELSE p.before_membership_expire_term END AS before_membership_expire_term,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL THEN pp.plan_days_diff ELSE p.plan_days_diff END AS plan_days_diff
    FROM members m
    JOIN transactions_seq p
        ON p.user_id = m.user_id AND p.sequence_group_id = m.last_seq_id AND p.sequence_id = m.p_tx_id
    LEFT JOIN transactions_seq pp
        ON pp.user_id = m.user_id AND pp.sequence_group_id = m.last_seq_id AND pp.sequence_id = m.pp_tx_id
),
anchor_terms AS (
    -- the first transaction of a history has no term: sentinel, and has_prior_txn = 0
    SELECT user_id,
        CASE WHEN sequence_group_id = 0 AND sequence_id = 0 THEN -999 ELSE before_transaction_term END AS last_before_txn_term_days,
        CASE WHEN sequence_group_id = 0 AND sequence_id = 0 THEN -999 ELSE before_membership_expire_term END AS last_before_expire_term_days,
        plan_days_diff AS last_plan_days_diff,
        CAST(CASE WHEN sequence_group_id = 0 AND sequence_id = 0 THEN 0 ELSE 1 END AS BIGINT) AS has_prior_txn
    FROM anchor
),
-- renewals inside a run: the member's rhythm
renewal_stats AS (
    SELECT user_id,
        CAST(count(*) AS BIGINT) AS renewal_count,
        avg(before_transaction_term) AS txn_term_mean_days,
        max(before_transaction_term) AS txn_term_max_days,
        avg(before_membership_expire_term) AS expire_term_mean_days,
        max(before_membership_expire_term) AS expire_term_max_days
    FROM transactions_seq WHERE is_cancel = 0 AND sequence_id > 0 GROUP BY user_id
),
-- paid minus granted days, on non-cancel transactions only
diff_stats AS (
    SELECT user_id,
        avg(plan_days_diff) AS plan_days_diff_mean,
        min(plan_days_diff) AS plan_days_diff_min,
        max(plan_days_diff) AS plan_days_diff_max
    FROM transactions_seq WHERE is_cancel = 0 GROUP BY user_id
),
cancel_stats AS (
    SELECT user_id, CAST(sum(is_cancel) AS BIGINT) AS cancel_count FROM transactions_seq GROUP BY user_id
),
-- re-subscription gap: the first transaction of a later run
gap_stats AS (
    SELECT user_id, max(before_membership_expire_term) AS resubscribe_gap_max_days
    FROM transactions_seq WHERE sequence_group_id > 0 AND sequence_id = 0 GROUP BY user_id
),
-- lengths of the runs that ended (the current run is censored by the cutoff)
runs AS (
    SELECT user_id, sequence_group_id, count(*) AS run_len,
        max(sequence_group_id) OVER (PARTITION BY user_id) AS current_run
    FROM transactions_seq GROUP BY user_id, sequence_group_id
),
run_stats AS (
    SELECT user_id, avg(run_len) AS seq_len_mean, CAST(max(run_len) AS BIGINT) AS seq_len_max
    FROM runs WHERE sequence_group_id < current_run GROUP BY user_id
)
SELECT
    m.user_id,
    a.last_before_txn_term_days,
    a.last_before_expire_term_days,
    a.last_plan_days_diff,
    a.has_prior_txn,
    d.plan_days_diff_mean,
    d.plan_days_diff_min,
    d.plan_days_diff_max,
    coalesce(r.renewal_count, 0) AS renewal_count,
    coalesce(r.txn_term_mean_days, -999) AS txn_term_mean_days,
    coalesce(r.txn_term_max_days, -999) AS txn_term_max_days,
    coalesce(r.expire_term_mean_days, -999) AS expire_term_mean_days,
    coalesce(r.expire_term_max_days, -999) AS expire_term_max_days,
    coalesce(g.resubscribe_gap_max_days, 0) AS resubscribe_gap_max_days,
    c.cancel_count,
    coalesce(ru.seq_len_mean, 0) AS seq_len_mean,
    coalesce(ru.seq_len_max, 0) AS seq_len_max
FROM members m
JOIN anchor_terms a USING (user_id)
JOIN diff_stats d USING (user_id)
JOIN cancel_stats c USING (user_id)
LEFT JOIN renewal_stats r USING (user_id)
LEFT JOIN gap_stats g USING (user_id)
LEFT JOIN run_stats ru USING (user_id);

-- only the sequences, their features and the members ship here
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS user_logs;
DROP TABLE IF EXISTS ml_features;
DROP TABLE IF EXISTS user_last_txn;
DROP TABLE IF EXISTS user_membership_history;
DROP TABLE IF EXISTS user_logs_filtered;
DROP TABLE IF EXISTS user_logs_features;
DROP TABLE IF EXISTS transactions_features;
DROP TABLE IF EXISTS members_features;
