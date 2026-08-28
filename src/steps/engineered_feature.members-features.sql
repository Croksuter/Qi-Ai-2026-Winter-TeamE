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
