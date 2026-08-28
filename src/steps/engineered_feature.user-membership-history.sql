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
