WITH violations AS (
    SELECT 'anchor transaction after the cutoff in ' || count(*)::VARCHAR
           || ' members' AS violation
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.p_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '$cutoff'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'prior transaction after the cutoff in ' || count(*)::VARCHAR || ' members'
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.pp_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '$cutoff'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'anchor expiry outside the target month in ' || count(*)::VARCHAR || ' members'
    FROM members
    WHERE last_expire_date < DATE '$target_start'
       OR last_expire_date > DATE '$target_end'
    HAVING count(*) > 0
)
SELECT error('cutoff contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
