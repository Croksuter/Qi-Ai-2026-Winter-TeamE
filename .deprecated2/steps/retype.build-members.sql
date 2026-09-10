ATTACH '$raw_db' AS raw_src (READ_ONLY);
ATTACH '$msnomap_db' AS map_src (READ_ONLY);
CREATE OR REPLACE TABLE members AS
SELECT
    map.msno,
    CAST(
        CASE
            WHEN v.gender = 'male' THEN 0
            WHEN v.gender = 'female' THEN 1
            ELSE 2
        END AS INTEGER
    ) AS gender,
    v.city,
    v.bd,
    v.registered_via,
    CASE WHEN v.registration_init_time IS NULL OR v.registration_init_time = 0 THEN NULL ELSE STRPTIME(CAST(v.registration_init_time AS VARCHAR), '%Y%m%d')::DATE END AS registration_init_time
FROM map_src.msno_map map
LEFT JOIN raw_src.members_v3 v ON map.msno_original = v.msno;
DETACH raw_src;
DETACH map_src;
