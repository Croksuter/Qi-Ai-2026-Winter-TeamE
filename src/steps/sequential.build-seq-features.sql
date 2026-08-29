CREATE OR REPLACE TABLE seq_features AS
WITH anchor AS (
    -- the anchor, read through a cancel to the transaction it cancelled,
    -- exactly as user_last_txn does: every last_* column in the extended
    -- table then describes the same transaction as the legacy payment features
    SELECT
        m.user_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL
             THEN pp.sequence_group_id ELSE p.sequence_group_id END AS sequence_group_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL
             THEN pp.sequence_id ELSE p.sequence_id END AS sequence_id,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL
             THEN pp.before_transaction_term ELSE p.before_transaction_term END AS before_transaction_term,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL
             THEN pp.before_membership_expire_term ELSE p.before_membership_expire_term END AS before_membership_expire_term,
        CASE WHEN p.is_cancel = 1 AND pp.user_id IS NOT NULL
             THEN pp.plan_days_diff ELSE p.plan_days_diff END AS plan_days_diff
    FROM members m
    JOIN transactions_seq p
        ON m.user_id = p.user_id
        AND m.last_seq_id = p.sequence_group_id
        AND m.p_tx_id = p.sequence_id
    LEFT JOIN transactions_seq pp
        ON m.user_id = pp.user_id
        AND m.last_seq_id = pp.sequence_group_id
        AND m.pp_tx_id = pp.sequence_id
),
anchor_terms AS (
    -- the first transaction of a history has no term. Its legacy -1 collides
    -- with a renewal one day before expiry - the most common term there is -
    -- so it leaves as the sentinel, and has_prior_txn says which it was.
    -- plan_days_diff is real on a first transaction and stays.
    SELECT
        user_id,
        CASE WHEN sequence_group_id = 0 AND sequence_id = 0
             THEN $sentinel ELSE before_transaction_term END AS last_before_txn_term_days,
        CASE WHEN sequence_group_id = 0 AND sequence_id = 0
             THEN $sentinel ELSE before_membership_expire_term END AS last_before_expire_term_days,
        plan_days_diff AS last_plan_days_diff,
        CAST(CASE WHEN sequence_group_id = 0 AND sequence_id = 0 THEN 0 ELSE 1 END AS BIGINT)
            AS has_prior_txn
    FROM anchor
),
renewal_stats AS (
    -- renewals inside a run: the member's rhythm and nothing else. Run-first
    -- rows carry a churn gap and cancels carry a rollback; both live elsewhere.
    SELECT
        user_id,
        CAST(COUNT(*) AS BIGINT) AS renewal_count,
        AVG(before_transaction_term) AS txn_term_mean_days,
        MAX(before_transaction_term) AS txn_term_max_days,
        AVG(before_membership_expire_term) AS expire_term_mean_days,
        MAX(before_membership_expire_term) AS expire_term_max_days
    FROM transactions_seq
    WHERE is_cancel = 0 AND sequence_id > 0
    GROUP BY user_id
),
diff_stats AS (
    -- paid minus granted, on the transactions that granted something; on a
    -- cancel it is paid minus a negative number, a cancel flag in disguise
    SELECT
        user_id,
        AVG(plan_days_diff) AS plan_days_diff_mean,
        MIN(plan_days_diff) AS plan_days_diff_min,
        MAX(plan_days_diff) AS plan_days_diff_max
    FROM transactions_seq
    WHERE is_cancel = 0
    GROUP BY user_id
),
cancel_stats AS (
    SELECT user_id, CAST(SUM(is_cancel) AS BIGINT) AS cancel_count
    FROM transactions_seq
    GROUP BY user_id
),
gap_stats AS (
    -- the first transaction of a later run: days from the previous expiry to
    -- the re-subscription, at least 31 by construction
    SELECT user_id, MAX(before_membership_expire_term) AS resubscribe_gap_max_days
    FROM transactions_seq
    WHERE sequence_group_id > 0 AND sequence_id = 0
    GROUP BY user_id
),
runs AS (
    SELECT
        user_id,
        sequence_group_id,
        COUNT(*) AS run_len,
        MAX(sequence_group_id) OVER (PARTITION BY user_id) AS current_run
    FROM transactions_seq
    GROUP BY user_id, sequence_group_id
),
run_stats AS (
    -- runs that ended. The current run is censored by the cutoff, and its
    -- length already ships as tx_seq_length.
    SELECT
        user_id,
        AVG(run_len) AS seq_len_mean,
        CAST(MAX(run_len) AS BIGINT) AS seq_len_max
    FROM runs
    WHERE sequence_group_id < current_run
    GROUP BY user_id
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
    COALESCE(r.renewal_count, 0) AS renewal_count,
    COALESCE(r.txn_term_mean_days, $sentinel) AS txn_term_mean_days,
    COALESCE(r.txn_term_max_days, $sentinel) AS txn_term_max_days,
    COALESCE(r.expire_term_mean_days, $sentinel) AS expire_term_mean_days,
    COALESCE(r.expire_term_max_days, $sentinel) AS expire_term_max_days,
    COALESCE(g.resubscribe_gap_max_days, 0) AS resubscribe_gap_max_days,
    c.cancel_count,
    COALESCE(ru.seq_len_mean, 0) AS seq_len_mean,
    COALESCE(ru.seq_len_max, 0) AS seq_len_max
FROM members m
JOIN anchor_terms a USING (user_id)
JOIN diff_stats d USING (user_id)
JOIN cancel_stats c USING (user_id)
LEFT JOIN renewal_stats r USING (user_id)
LEFT JOIN gap_stats g USING (user_id)
LEFT JOIN run_stats ru USING (user_id)
