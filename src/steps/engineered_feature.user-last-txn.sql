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
