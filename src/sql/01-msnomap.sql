-- msnoMap: every msno in the raw data, numbered in lexicographic order.
ATTACH '$raw_db' AS raw_src (READ_ONLY);

CREATE OR REPLACE TABLE msno_map AS
SELECT
    row_number() OVER (ORDER BY msno) AS msno,
    msno AS msno_original
FROM (
    SELECT DISTINCT msno FROM raw_src.members_v3
    UNION SELECT DISTINCT msno FROM raw_src.train
    UNION SELECT DISTINCT msno FROM raw_src.train_v2
    UNION SELECT DISTINCT msno FROM raw_src.transactions
    UNION SELECT DISTINCT msno FROM raw_src.transactions_v2
    UNION SELECT DISTINCT msno FROM raw_src.user_logs
    UNION SELECT DISTINCT msno FROM raw_src.user_logs_v2
    UNION SELECT DISTINCT msno FROM raw_src.sample_submission_zero
    UNION SELECT DISTINCT msno FROM raw_src.sample_submission_v2
) every_msno
WHERE msno IS NOT NULL AND msno <> '';

DETACH raw_src;
