-- retyped: integer ids, yyyymmdd -> DATE, gender 0/1/2, both snapshots stacked,
-- one churn column per cutoff. Keeps members with >= 1 transaction and >= 1 log.
ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);

-- members: one row per msno (attributes NULL when members_v3 never described it)
CREATE OR REPLACE TABLE members AS
SELECT
    map.msno,
    CAST(CASE WHEN v.gender = 'male' THEN 0 WHEN v.gender = 'female' THEN 1 ELSE 2 END AS INTEGER) AS gender,
    v.city,
    v.bd,
    v.registered_via,
    CASE WHEN v.registration_init_time IS NULL OR v.registration_init_time = 0 THEN NULL
         ELSE STRPTIME(CAST(v.registration_init_time AS VARCHAR), '%Y%m%d')::DATE END AS registration_init_time
FROM map_src.msno_map map
LEFT JOIN raw_src.members_v3 v ON map.msno_original = v.msno;

-- transactions: v1 + v2, dates decoded
CREATE OR REPLACE TABLE transactions AS
SELECT
    map.msno,
    t.payment_method_id,
    t.payment_plan_days,
    t.plan_list_price,
    t.actual_amount_paid,
    t.is_auto_renew,
    CASE WHEN t.transaction_date IS NULL OR t.transaction_date = 0 THEN NULL
         ELSE STRPTIME(CAST(t.transaction_date AS VARCHAR), '%Y%m%d')::DATE END AS transaction_date,
    CASE WHEN t.membership_expire_date IS NULL OR t.membership_expire_date = 0 THEN NULL
         ELSE STRPTIME(CAST(t.membership_expire_date AS VARCHAR), '%Y%m%d')::DATE END AS membership_expire_date,
    t.is_cancel
FROM (SELECT * FROM raw_src.transactions UNION ALL SELECT * FROM raw_src.transactions_v2) t
JOIN map_src.msno_map map ON t.msno = map.msno_original;

-- user_logs: v1 + v2, dates decoded
CREATE OR REPLACE TABLE user_logs AS
SELECT
    map.msno,
    CASE WHEN u.date IS NULL OR u.date = 0 THEN NULL
         ELSE STRPTIME(CAST(u.date AS VARCHAR), '%Y%m%d')::DATE END AS date,
    u.num_25,
    u.num_50,
    u.num_75,
    u.num_985,
    u.num_100,
    u.num_unq,
    u.total_secs
FROM (SELECT * FROM raw_src.user_logs UNION ALL SELECT * FROM raw_src.user_logs_v2) u
JOIN map_src.msno_map map ON u.msno = map.msno_original;

-- churn: one label column per competition cutoff, NULL outside that cohort
-- (0331 has no released label; 2 marks membership of the April cohort)
CREATE OR REPLACE TABLE churn AS
WITH cohort_msno AS (
    SELECT DISTINCT msno FROM raw_src.train
    UNION SELECT DISTINCT msno FROM raw_src.train_v2
    UNION SELECT DISTINCT msno FROM raw_src.sample_submission_v2
)
SELECT
    map.msno,
    CAST(v1.is_churn AS INTEGER) AS cutoff_0131,
    CAST(v2.is_churn AS INTEGER) AS cutoff_0228,
    CAST(CASE WHEN april.msno IS NOT NULL THEN 2 END AS INTEGER) AS cutoff_0331
FROM cohort_msno c
JOIN map_src.msno_map map ON c.msno = map.msno_original
LEFT JOIN raw_src.train v1 ON c.msno = v1.msno
LEFT JOIN raw_src.train_v2 v2 ON c.msno = v2.msno
LEFT JOIN raw_src.sample_submission_v2 april ON c.msno = april.msno;

DETACH raw_src;
DETACH map_src;

-- keep only members with at least one transaction and at least one log
CREATE OR REPLACE TABLE _usable AS
SELECT msno FROM transactions INTERSECT SELECT msno FROM user_logs;

CREATE OR REPLACE TABLE members_kept AS SELECT * FROM members WHERE msno IN (SELECT msno FROM _usable);
DROP TABLE members; ALTER TABLE members_kept RENAME TO members;
CREATE OR REPLACE TABLE transactions_kept AS SELECT * FROM transactions WHERE msno IN (SELECT msno FROM _usable);
DROP TABLE transactions; ALTER TABLE transactions_kept RENAME TO transactions;
CREATE OR REPLACE TABLE user_logs_kept AS SELECT * FROM user_logs WHERE msno IN (SELECT msno FROM _usable);
DROP TABLE user_logs; ALTER TABLE user_logs_kept RENAME TO user_logs;
CREATE OR REPLACE TABLE churn_kept AS SELECT * FROM churn WHERE msno IN (SELECT msno FROM _usable);
DROP TABLE churn; ALTER TABLE churn_kept RENAME TO churn;

DROP TABLE _usable;
