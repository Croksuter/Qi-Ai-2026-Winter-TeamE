ALTER TABLE members ADD COLUMN last_expire_date DATE;
ALTER TABLE members ADD COLUMN last_seq_id BIGINT;
ALTER TABLE members ADD COLUMN p_tx_id BIGINT;
ALTER TABLE members ADD COLUMN pp_tx_id BIGINT;

CREATE OR REPLACE TABLE _anchor_temp AS
WITH history AS (
    SELECT
        user_id,
        transaction_date,
        membership_expire_date,
        is_cancel,
        sequence_group_id,
        sequence_id,
        CAST(plan_list_price AS VARCHAR) || CAST(payment_plan_days AS VARCHAR) || CAST(payment_method_id AS VARCHAR) AS plan_sig
    FROM transactions_seq
    WHERE transaction_date <= DATE '$cutoff'
),
ranked AS (
    -- The labeller's own tie-break, verbatim (data/raw/WSDMChurnLabeller.scala,
    -- calculateLastday, lines 101-133): on one day the row with the smallest
    -- plan_sig wins - a *string* comparison of price||days||method with no
    -- separator, quirk included, because that is what produced the labels;
    -- only among rows with the same plan_sig does a cancel beat a renewal
    -- (line 127), two renewals keep the later expiry (124), two cancels the
    -- earlier one (121). Do not "fix" the ordering: changing it moves ~2,000
    -- members per cutoff out of the labelled cohort.
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY
                transaction_date DESC,
                plan_sig ASC,
                is_cancel DESC,
                CASE WHEN is_cancel = 0 THEN membership_expire_date END DESC,
                CASE WHEN is_cancel = 1 THEN membership_expire_date END ASC
        ) AS rn
    FROM history
),
anchor AS (
    SELECT
        user_id,
        membership_expire_date AS last_expire_date,
        sequence_group_id AS last_seq_id,
        sequence_id AS p_tx_id
    FROM ranked
    WHERE rn = 1
),
prev_txn AS (
    -- 직전 트랜잭션 (같은 sequence_group 내에서 sequence_id - 1)
    SELECT a.user_id, t.sequence_id AS pp_tx_id
    FROM anchor a
    JOIN transactions_seq t
        ON a.user_id = t.user_id
        AND a.last_seq_id = t.sequence_group_id
        AND a.p_tx_id - 1 = t.sequence_id
    WHERE a.p_tx_id > 0
)
SELECT a.user_id, a.last_expire_date, a.last_seq_id, a.p_tx_id, p.pp_tx_id
FROM anchor a
LEFT JOIN prev_txn p ON a.user_id = p.user_id;

UPDATE members m
SET
    last_expire_date = a.last_expire_date,
    last_seq_id = a.last_seq_id,
    p_tx_id = a.p_tx_id,
    pp_tx_id = a.pp_tx_id
FROM _anchor_temp a
WHERE m.user_id = a.user_id;

DROP TABLE IF EXISTS _anchor_temp;
