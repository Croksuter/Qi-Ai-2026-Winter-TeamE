-- The rebuilt sequence table must be the one the engineeredFeature step
-- derived its features from and then dropped. Any drift - a row-level filter
-- upstream, a changed ordering key, a new column - lands here, not in a
-- feature that quietly disagrees with its neighbours.
SELECT error(
    'rebuilt transactions_seq differs from the engineeredFeature one: rows '
    || e.row_count::VARCHAR || ' vs ' || a.row_count::VARCHAR
    || ', members ' || e.user_count::VARCHAR || ' vs ' || a.user_count::VARCHAR
    || ', content ' || e.content_sum::VARCHAR || ' vs ' || a.content_sum::VARCHAR
)
FROM transactions_seq_fingerprint e, _transactions_seq_fingerprint_rebuilt a
WHERE e.row_count <> a.row_count
   OR e.user_count <> a.user_count
   OR e.content_sum <> a.content_sum;

DROP TABLE _transactions_seq_fingerprint_rebuilt;
