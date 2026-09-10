CREATE OR REPLACE TABLE transactions_features AS
SELECT
    ult.user_id,
    -- payment_plan_months: p_tx가 cancel이면 pp_tx의 payment_plan_days 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.payment_plan_days IS NOT NULL
        THEN pp.payment_plan_days / 30.0
        ELSE ult.payment_plan_days / 30.0
    END AS payment_plan_months,
    ult.last_is_cancel,
    -- last_is_auto_renew: p_tx가 cancel이면 pp_tx의 is_auto_renew 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.is_auto_renew IS NOT NULL
        THEN pp.is_auto_renew
        ELSE ult.is_auto_renew
    END AS last_is_auto_renew,
    ult.payment_method_id,
    -- membership_months: days -> months
    COALESCE(umh.membership_duration, 0) / 30.0 AS membership_months,
    COALESCE(umh.tx_seq_length, 0) AS tx_seq_length,
    COALESCE(umh.cancel_exist, 0) AS cancel_exist,
    umh.had_churn
FROM user_last_txn ult
LEFT JOIN user_membership_history umh ON ult.user_id = umh.user_id
LEFT JOIN transactions_seq pp
    ON ult.user_id = pp.user_id
    AND ult.last_seq_id = pp.sequence_group_id
    AND ult.pp_tx_id = pp.sequence_id
