CREATE OR REPLACE TABLE _common_msno_temp AS
SELECT msno FROM transactions
INTERSECT
SELECT msno FROM user_logs;

CREATE OR REPLACE TABLE members_kept AS
SELECT t.* FROM members t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE members;
ALTER TABLE members_kept RENAME TO members;


CREATE OR REPLACE TABLE transactions_kept AS
SELECT t.* FROM transactions t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE transactions;
ALTER TABLE transactions_kept RENAME TO transactions;


CREATE OR REPLACE TABLE user_logs_kept AS
SELECT t.* FROM user_logs t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE user_logs;
ALTER TABLE user_logs_kept RENAME TO user_logs;


CREATE OR REPLACE TABLE churn_kept AS
SELECT t.* FROM churn t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE churn;
ALTER TABLE churn_kept RENAME TO churn;

DROP TABLE IF EXISTS _common_msno_temp;
