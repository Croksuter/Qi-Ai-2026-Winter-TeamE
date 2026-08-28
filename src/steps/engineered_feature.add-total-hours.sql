ALTER TABLE user_logs ADD COLUMN total_hours DOUBLE;
UPDATE user_logs SET total_hours = total_secs * 1.0 / 3600;
