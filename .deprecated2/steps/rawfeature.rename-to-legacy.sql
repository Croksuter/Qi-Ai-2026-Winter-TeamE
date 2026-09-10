ALTER TABLE members RENAME COLUMN churn TO is_churn;
ALTER TABLE transactions RENAME COLUMN msno TO user_id;
ALTER TABLE user_logs RENAME COLUMN msno TO user_id;
ALTER TABLE members RENAME COLUMN msno TO user_id;
