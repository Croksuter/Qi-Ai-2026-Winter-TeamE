CREATE OR REPLACE TABLE _cohort_members_temp AS
SELECT msno
FROM members
WHERE churn IN (0, 1);

CREATE OR REPLACE TABLE members_labelled AS
SELECT target.* FROM members AS target
JOIN _cohort_members_temp AS cohort ON target.msno = cohort.msno;
DROP TABLE members;
ALTER TABLE members_labelled RENAME TO members;


CREATE OR REPLACE TABLE transactions_labelled AS
SELECT target.* FROM transactions AS target
JOIN _cohort_members_temp AS cohort ON target.msno = cohort.msno;
DROP TABLE transactions;
ALTER TABLE transactions_labelled RENAME TO transactions;


CREATE OR REPLACE TABLE user_logs_labelled AS
SELECT target.* FROM user_logs AS target
JOIN _cohort_members_temp AS cohort ON target.msno = cohort.msno;
DROP TABLE user_logs;
ALTER TABLE user_logs_labelled RENAME TO user_logs;

DROP TABLE IF EXISTS _cohort_members_temp;
