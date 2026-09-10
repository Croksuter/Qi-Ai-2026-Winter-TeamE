-- rawfeature: the labelled cohort with observed values validated. Nothing is
-- derived here; every filter reads a column the cohort already carries.

-- legacy names: churn -> is_churn, msno -> user_id
ALTER TABLE members RENAME COLUMN churn TO is_churn;
ALTER TABLE members RENAME COLUMN msno TO user_id;
ALTER TABLE transactions RENAME COLUMN msno TO user_id;
ALTER TABLE user_logs RENAME COLUMN msno TO user_id;

-- the member set to keep: labelled by this cutoff, described by members_v3,
-- present in all three tables, minus every observed-value anomaly
CREATE OR REPLACE TABLE _kept AS
WITH anomalous AS (
    -- two non-cancel transactions on one day: the day's subscription state is ambiguous
    SELECT user_id FROM transactions WHERE is_cancel = 0
    GROUP BY user_id, transaction_date HAVING count(*) >= 2
    -- a listening total missing or outside [0, 86400] seconds
    UNION SELECT user_id FROM user_logs
    WHERE total_secs IS NULL OR total_secs < 0 OR total_secs > 86400
    -- a membership expiring outside 2015-2017
    UNION SELECT user_id FROM transactions
    WHERE year(membership_expire_date) < 2015 OR year(membership_expire_date) > 2017
)
(
    SELECT user_id FROM members WHERE is_churn IN (0, 1) AND registration_init_time IS NOT NULL
    INTERSECT SELECT user_id FROM transactions
    INTERSECT SELECT user_id FROM user_logs
)
EXCEPT SELECT user_id FROM anomalous;

-- rebuild the three tables on that member set
CREATE OR REPLACE TABLE members_kept AS SELECT * FROM members WHERE user_id IN (SELECT user_id FROM _kept);
DROP TABLE members; ALTER TABLE members_kept RENAME TO members;
CREATE OR REPLACE TABLE transactions_kept AS SELECT * FROM transactions WHERE user_id IN (SELECT user_id FROM _kept);
DROP TABLE transactions; ALTER TABLE transactions_kept RENAME TO transactions;
CREATE OR REPLACE TABLE user_logs_kept AS SELECT * FROM user_logs WHERE user_id IN (SELECT user_id FROM _kept);
DROP TABLE user_logs; ALTER TABLE user_logs_kept RENAME TO user_logs;

DROP TABLE _kept;
