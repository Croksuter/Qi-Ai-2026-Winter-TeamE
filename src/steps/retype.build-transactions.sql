ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);
CREATE OR REPLACE TABLE transactions AS
SELECT
    map.msno,
    t.payment_method_id,
    t.payment_plan_days,
    t.plan_list_price,
    t.actual_amount_paid,
    t.is_auto_renew,
    CASE WHEN t.transaction_date IS NULL OR t.transaction_date = 0 THEN NULL ELSE STRPTIME(CAST(t.transaction_date AS VARCHAR), '%Y%m%d')::DATE END AS transaction_date,
    CASE WHEN t.membership_expire_date IS NULL OR t.membership_expire_date = 0 THEN NULL ELSE STRPTIME(CAST(t.membership_expire_date AS VARCHAR), '%Y%m%d')::DATE END AS membership_expire_date,
    t.is_cancel
FROM (
    SELECT * FROM raw_src.transactions
    UNION ALL
    SELECT * FROM raw_src.transactions_v2
) t
JOIN map_src.msno_map map ON t.msno = map.msno_original;
DETACH raw_src;
DETACH map_src;
