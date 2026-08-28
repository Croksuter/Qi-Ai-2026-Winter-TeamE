ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);
WITH violations AS (
    SELECT 'sample_submission_zero is not train_v2''s cohort: '
           || count(*)::VARCHAR || ' msno differ' AS violation
    FROM (
        (SELECT msno FROM raw_src.sample_submission_zero
         EXCEPT SELECT msno FROM raw_src.train_v2)
        UNION ALL
        (SELECT msno FROM raw_src.train_v2
         EXCEPT SELECT msno FROM raw_src.sample_submission_zero)
    ) difference
    HAVING count(*) > 0
)
SELECT error('cohort assumption failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0;
DETACH raw_src;
DETACH map_src;
