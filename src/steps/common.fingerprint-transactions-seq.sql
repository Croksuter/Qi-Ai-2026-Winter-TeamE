-- One row that pins down the whole sequence table: how many rows, how many
-- members, and an order-independent sum of every row's hash. hash(t) hashes
-- the row as a struct, so every column - name, type and value - is covered
-- without listing any; add a column and the fingerprint moves with it.
CREATE OR REPLACE TABLE $table AS
SELECT
    count(*) AS row_count,
    count(DISTINCT user_id) AS user_count,
    sum(hash(t)::HUGEINT) AS content_sum
FROM transactions_seq t;
