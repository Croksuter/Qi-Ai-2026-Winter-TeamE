CREATE OR REPLACE TABLE _common_user_temp AS SELECT DISTINCT user_id FROM transactions INTERSECT SELECT DISTINCT user_id FROM user_logs INTERSECT SELECT DISTINCT user_id FROM members;

CREATE OR REPLACE TABLE transactions_kept AS
SELECT t.* FROM transactions t WHERE t.user_id IN (SELECT user_id FROM _common_user_temp);
DROP TABLE transactions;
ALTER TABLE transactions_kept RENAME TO transactions;


CREATE OR REPLACE TABLE user_logs_kept AS
SELECT t.* FROM user_logs t WHERE t.user_id IN (SELECT user_id FROM _common_user_temp);
DROP TABLE user_logs;
ALTER TABLE user_logs_kept RENAME TO user_logs;


CREATE OR REPLACE TABLE members_kept AS
SELECT t.* FROM members t WHERE t.user_id IN (SELECT user_id FROM _common_user_temp);
DROP TABLE members;
ALTER TABLE members_kept RENAME TO members;

DROP TABLE IF EXISTS _common_user_temp;
