ALTER TABLE transactions_seq ADD COLUMN plan_days_diff BIGINT;
UPDATE transactions_seq SET plan_days_diff = payment_plan_days - actual_plan_days;
