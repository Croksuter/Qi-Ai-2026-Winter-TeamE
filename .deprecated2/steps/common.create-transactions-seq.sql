CREATE OR REPLACE TABLE transactions_seq AS
WITH ordered_txn AS (
    -- Step 1: 정렬 및 이전 행 정보 가져오기
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) AS row_num,
        LAG(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) AS prev_txn_date,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) AS prev_expire_date
    FROM transactions
),
with_gap AS (
    -- Step 2: 이전 expire_date로부터의 일수 계산 및 시퀀스 끊김 여부 판단
    SELECT
        *,
        CASE
            WHEN row_num = 1 THEN 1  -- 유저의 첫 트랜잭션은 새 그룹 시작
            WHEN transaction_date - prev_expire_date > 30 THEN 1  -- gap 초과시 새 그룹
            ELSE 0
        END AS is_new_group
    FROM ordered_txn
),
with_group AS (
    -- Step 3: 시퀀스 그룹 ID 계산 (cumsum of is_new_group - 1)
    SELECT
        *,
        SUM(is_new_group) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
            ROWS UNBOUNDED PRECEDING
        ) - 1 AS sequence_group_id
    FROM with_gap
),
with_seq_id AS (
    -- Step 4: 그룹 내 시퀀스 ID 계산
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id, sequence_group_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) - 1 AS sequence_id
    FROM with_group
),
with_terms AS (
    -- Step 5: before_transaction_term, before_membership_expire_term 계산
    SELECT
        *,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_txn_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_txn_date
            ELSE -1
        END AS before_transaction_term,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_expire_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_expire_date
            ELSE -1
        END AS before_membership_expire_term
    FROM with_seq_id
),
with_group_info AS (
    -- Step 6: 각 그룹의 마지막 트랜잭션 여부 및 다음 그룹 존재 여부 확인
    SELECT
        *,
        MAX(sequence_id) OVER (
            PARTITION BY user_id, sequence_group_id
        ) AS max_seq_in_group,
        MAX(sequence_group_id) OVER (
            PARTITION BY user_id
        ) AS max_group_for_user,
        LEAD(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid
        ) AS next_txn_date
    FROM with_terms
),
final AS (
    -- Step 7: is_churn 계산 (그룹 중간은 0, 마지막은 cutoff 기준 -1/1)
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
        CAST(sequence_group_id AS BIGINT) AS sequence_group_id,
        CAST(sequence_id AS BIGINT) AS sequence_id,
        CAST(before_transaction_term AS BIGINT) AS before_transaction_term,
        CAST(before_membership_expire_term AS BIGINT) AS before_membership_expire_term,
        CAST(
            CASE
                WHEN sequence_id < max_seq_in_group THEN 0  -- 그룹 중간
                WHEN membership_expire_date + INTERVAL '30 days' > DATE '$data_end'
                    THEN -1
                ELSE 1
            END AS BIGINT
        ) AS is_churn
    FROM with_group_info
)
SELECT * FROM final
ORDER BY user_id, transaction_date, membership_expire_date, is_cancel, is_auto_renew, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid;
