CREATE OR REPLACE TABLE user_logs_temp AS
SELECT
    * EXCLUDE (total_secs),
    CASE
        WHEN total_secs < 0 THEN NULL
        WHEN total_secs > 86400 THEN NULL
        ELSE total_secs
    END AS total_secs
FROM user_logs;
DROP TABLE user_logs;
ALTER TABLE user_logs_temp RENAME TO user_logs;
