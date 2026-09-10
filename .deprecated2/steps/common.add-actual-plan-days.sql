CREATE OR REPLACE TABLE transactions_seq_temp AS
WITH with_prev_expire AS (
    SELECT
        *,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) AS prev_expire_date
    FROM transactions_seq
)
SELECT
    *,
    CAST(
        CASE
            -- 유저의 첫 트랜잭션 (이전 만료일 없음)
            WHEN prev_expire_date IS NULL THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 후 트랜잭션 (갱신 전 이탈 기간 있음)
            WHEN transaction_date > prev_expire_date THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 전 트랜잭션 (연속 갱신)
            ELSE
                membership_expire_date - prev_expire_date
        END AS BIGINT
    ) AS actual_plan_days
FROM with_prev_expire;

CREATE OR REPLACE TABLE transactions_seq AS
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
    sequence_group_id,
    sequence_id,
    before_transaction_term,
    before_membership_expire_term,
    is_churn,
    actual_plan_days
FROM transactions_seq_temp
ORDER BY user_id, transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid;

DROP TABLE IF EXISTS transactions_seq_temp;
