WITH violations AS (
    SELECT 'transactions past the cutoff: ' || count(*)::VARCHAR AS violation
    FROM transactions WHERE transaction_date > DATE '$cutoff'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'user logs past the cutoff: ' || count(*)::VARCHAR
    FROM user_logs WHERE date > DATE '$cutoff'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'members carrying no churn column'
    FROM duckdb_columns()
    WHERE table_name = 'members'
    HAVING count(*) FILTER (WHERE column_name = 'churn') = 0
)
SELECT error('$label_column cohort contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
