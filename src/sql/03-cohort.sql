-- cohortKaggle: the retyped database cut at one cutoff. Transactions and logs
-- stop at the cutoff and that cutoff's label folds into members.churn.

-- truncate transactions and logs at the cutoff
CREATE OR REPLACE TABLE transactions_kept AS
SELECT * FROM transactions WHERE transaction_date <= DATE '$cutoff';
DROP TABLE transactions; ALTER TABLE transactions_kept RENAME TO transactions;

CREATE OR REPLACE TABLE user_logs_kept AS
SELECT * FROM user_logs WHERE date <= DATE '$cutoff';
DROP TABLE user_logs; ALTER TABLE user_logs_kept RENAME TO user_logs;

-- fold this cutoff's label into members; no other cutoff's label survives
CREATE OR REPLACE TABLE members_labelled AS
SELECT m.*, c.$label_column AS churn
FROM members m
LEFT JOIN churn c USING (msno);
DROP TABLE members; ALTER TABLE members_labelled RENAME TO members;

DROP TABLE churn;
