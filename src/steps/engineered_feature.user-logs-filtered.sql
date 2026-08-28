CREATE OR REPLACE TABLE user_logs_filtered AS
SELECT
    ul.user_id,
    ul.date,
    ul.num_25,
    ul.num_50,
    ul.num_75,
    ul.num_985,
    ul.num_100,
    ul.num_unq,
    ul.total_secs,
    -- total_hours 계산 (secs -> hours)
    ul.total_secs / 3600.0 AS total_hours,
    -- 멤버십 만료일 기준 역산 일수
    ult.log_end_date - ul.date AS days_before_expire,
    ult.membership_period
FROM user_logs ul
JOIN user_last_txn ult ON ul.user_id = ult.user_id
WHERE ul.date >= ult.log_start_date
  AND ul.date < ult.log_end_date
