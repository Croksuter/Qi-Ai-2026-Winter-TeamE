ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);
CREATE OR REPLACE TABLE churn AS
WITH cohort_msno AS (
    SELECT DISTINCT msno FROM raw_src.train
    UNION
    SELECT DISTINCT msno FROM raw_src.train_v2
    UNION
    SELECT DISTINCT msno FROM raw_src.sample_submission_v2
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
