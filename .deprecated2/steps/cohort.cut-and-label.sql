CREATE OR REPLACE TABLE transactions_kept AS
SELECT * FROM transactions WHERE transaction_date <= DATE '$cutoff';
DROP TABLE transactions;
ALTER TABLE transactions_kept RENAME TO transactions;

CREATE OR REPLACE TABLE user_logs_kept AS
SELECT * FROM user_logs WHERE date <= DATE '$cutoff';
DROP TABLE user_logs;
ALTER TABLE user_logs_kept RENAME TO user_logs;

CREATE OR REPLACE TABLE members_labelled AS
SELECT m.*, c.$label_column AS churn
FROM members m
LEFT JOIN churn c USING (msno);
DROP TABLE members;
ALTER TABLE members_labelled RENAME TO members;

DROP TABLE churn;
