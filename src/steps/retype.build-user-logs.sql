ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);
CREATE OR REPLACE TABLE user_logs AS
SELECT
    map.msno,
    CASE WHEN u.date IS NULL OR u.date = 0 THEN NULL ELSE STRPTIME(CAST(u.date AS VARCHAR), '%Y%m%d')::DATE END AS date,
    u.num_25,
    u.num_50,
    u.num_75,
    u.num_985,
    u.num_100,
    u.num_unq,
    u.total_secs
FROM (
    SELECT * FROM raw_src.user_logs
    UNION ALL
    SELECT * FROM raw_src.user_logs_v2
) u
JOIN map_src.msno_map map ON u.msno = map.msno_original;
DETACH raw_src;
DETACH map_src;
