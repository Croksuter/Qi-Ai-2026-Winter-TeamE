ATTACH '$sequential_db' AS seq_src (READ_ONLY);
CREATE OR REPLACE TABLE ml_features_extra AS
WITH tx_history AS (
    SELECT
        user_id,
        CAST(max(sequence_group_id) + 1 AS BIGINT) AS sequence_group_count,
        CAST(count(*) AS BIGINT) AS total_tx_count
    FROM seq_src.transactions_seq
    GROUP BY user_id
),
priced AS (
    SELECT
        ult.user_id,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.plan_list_price IS NOT NULL
            THEN pp.plan_list_price ELSE p.plan_list_price
        END AS plan_list_price,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.actual_amount_paid IS NOT NULL
            THEN pp.actual_amount_paid ELSE p.actual_amount_paid
        END AS actual_amount_paid
    FROM user_last_txn ult
    JOIN seq_src.transactions_seq p
        ON ult.user_id = p.user_id
        AND ult.last_seq_id = p.sequence_group_id
        AND ult.p_tx_id = p.sequence_id
    LEFT JOIN seq_src.transactions_seq pp
        ON ult.user_id = pp.user_id
        AND ult.last_seq_id = pp.sequence_group_id
        AND ult.pp_tx_id = pp.sequence_id
)
SELECT
    m.user_id,
    m.city,
    m.registered_via,
    m.gender,
    -- the retyped encoding is 0 male / 1 female / 2 else; 2 covers both a
    -- recorded NULL and a member no gender was ever recorded for
    CASE WHEN m.gender = 2 THEN 1 ELSE 0 END AS gender_missing,
    -- bd carries values from -7168 to 2016; anything outside a plausible age
    -- becomes 0 and raises its flag rather than dragging a split point with it
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE 0 END AS bd,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS bd_missing,
    COALESCE(pr.plan_list_price, 0) AS plan_list_price,
    COALESCE(pr.actual_amount_paid, 0) AS actual_amount_paid,
    COALESCE(pr.plan_list_price, 0) - COALESCE(pr.actual_amount_paid, 0) AS discount_amount,
    CASE WHEN COALESCE(pr.plan_list_price, 0) = 0 THEN 1 ELSE 0 END AS is_free_plan,
    COALESCE(th.sequence_group_count, 0) AS sequence_group_count,
    COALESCE(th.total_tx_count, 0) AS total_tx_count
FROM members m
LEFT JOIN priced pr ON m.user_id = pr.user_id
LEFT JOIN tx_history th ON m.user_id = th.user_id;

CREATE OR REPLACE TABLE ml_features_widened AS
SELECT f.*, x.* EXCLUDE (user_id), s.* EXCLUDE (user_id)
FROM ml_features f
JOIN ml_features_extra x USING (user_id)
JOIN seq_src.seq_features s USING (user_id);

DROP TABLE ml_features;
ALTER TABLE ml_features_widened RENAME TO ml_features;
DROP TABLE IF EXISTS ml_features_extra;
DETACH seq_src;
