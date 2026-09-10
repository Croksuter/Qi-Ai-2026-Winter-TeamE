-- extendedFeature: ml_features widened to 62 columns - the 12 raw columns a
-- forest can take back, plus the 16 sequential features.
ATTACH '$sequential_db' AS seq_src (READ_ONLY);

CREATE OR REPLACE TABLE _extra AS
WITH tx_history AS (
    SELECT user_id,
        CAST(max(sequence_group_id) + 1 AS BIGINT) AS sequence_group_count,
        CAST(count(*) AS BIGINT) AS total_tx_count
    FROM transactions_seq GROUP BY user_id
),
-- the anchor's price, read through a cancel like the legacy payment features
priced AS (
    SELECT ult.user_id,
        CASE WHEN ult.last_is_cancel = 1 AND pp.plan_list_price IS NOT NULL THEN pp.plan_list_price ELSE p.plan_list_price END AS plan_list_price,
        CASE WHEN ult.last_is_cancel = 1 AND pp.actual_amount_paid IS NOT NULL THEN pp.actual_amount_paid ELSE p.actual_amount_paid END AS actual_amount_paid
    FROM user_last_txn ult
    JOIN transactions_seq p
        ON p.user_id = ult.user_id AND p.sequence_group_id = ult.last_seq_id AND p.sequence_id = ult.p_tx_id
    LEFT JOIN transactions_seq pp
        ON pp.user_id = ult.user_id AND pp.sequence_group_id = ult.last_seq_id AND pp.sequence_id = ult.pp_tx_id
)
SELECT
    m.user_id,
    m.city,
    m.registered_via,
    m.gender,
    CASE WHEN m.gender = 2 THEN 1 ELSE 0 END AS gender_missing,
    -- bd outside a plausible age becomes 0 plus a flag
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE 0 END AS bd,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS bd_missing,
    coalesce(pr.plan_list_price, 0) AS plan_list_price,
    coalesce(pr.actual_amount_paid, 0) AS actual_amount_paid,
    coalesce(pr.plan_list_price, 0) - coalesce(pr.actual_amount_paid, 0) AS discount_amount,
    CASE WHEN coalesce(pr.plan_list_price, 0) = 0 THEN 1 ELSE 0 END AS is_free_plan,
    coalesce(th.sequence_group_count, 0) AS sequence_group_count,
    coalesce(th.total_tx_count, 0) AS total_tx_count
FROM members m
LEFT JOIN priced pr USING (user_id)
LEFT JOIN tx_history th USING (user_id);

-- 34 + 12 + 16
CREATE OR REPLACE TABLE ml_features_widened AS
SELECT f.*, x.* EXCLUDE (user_id), s.* EXCLUDE (user_id)
FROM ml_features f
JOIN _extra x USING (user_id)
JOIN seq_src.seq_features s USING (user_id);
DROP TABLE ml_features; ALTER TABLE ml_features_widened RENAME TO ml_features;
DROP TABLE _extra;
DETACH seq_src;

-- contract: one row per member, no NULLs
SELECT error('ml_features grain: ' || count(*)::VARCHAR || ' rows, ' || count(DISTINCT user_id)::VARCHAR
             || ' users, members ' || (SELECT count(*) FROM members)::VARCHAR)
FROM ml_features
HAVING count(*) <> count(DISTINCT user_id) OR count(*) <> (SELECT count(*) FROM members);
SELECT error('ml_features has NULLs in ' || string_agg(column_name, ', '))
FROM (SUMMARIZE ml_features) WHERE null_percentage > 0 HAVING count(*) > 0;
