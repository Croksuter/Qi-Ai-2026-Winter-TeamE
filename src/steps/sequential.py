"""sequential — the transaction sequences and their per-member features.

A separate database for sequence analysis, rebuilt from the engineeredFeature
cohort so the two agree member for member: the engineeredFeature database
keeps the final cohort's raw transactions, and sequence construction is a pure
per-member function of them, so rebuilding reproduces exactly the runs the
feature step derived and then dropped before export.

The 13 per-member features are the arithmetic the extension used to hold back
— plan_days_diff and the before_*_term columns. Under the legacy anchor those
could sit on the label side of the cutoff; here every one of them is computed
from transactions on or before the cutoff (the sequence table holds nothing
else), so they enter — through the value contract below — instead of waiting
on an audit the anchor correction already performed.

The first transaction of a member's history carries -1 sentinels in the term
columns. A genuine expiry term of -1 — a renewal one day before expiry — is
common, so the aggregates exclude the sentinel row by position
(sequence_group_id = 0 AND sequence_id = 0), never by value.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import (
    ADD_ACTUAL_PLAN_DAYS,
    ADD_PLAN_DAYS_DIFF,
    ENGINE,
    WORK_DIR,
    create_transactions_seq_sql,
)

BUILD_SEQ_FEATURES = """
CREATE OR REPLACE TABLE seq_features AS
WITH anchor_terms AS (
    SELECT
        m.user_id,
        t.before_transaction_term AS last_before_txn_term_days,
        t.before_membership_expire_term AS last_before_expire_term_days,
        t.plan_days_diff AS last_plan_days_diff
    FROM members m
    JOIN transactions_seq t
        ON m.user_id = t.user_id
        AND m.last_seq_id = t.sequence_group_id
        AND m.p_tx_id = t.sequence_id
),
term_stats AS (
    SELECT
        user_id,
        AVG(before_transaction_term) AS txn_term_mean_days,
        MAX(before_transaction_term) AS txn_term_max_days,
        AVG(before_membership_expire_term) AS expire_term_mean_days,
        MAX(before_membership_expire_term) AS expire_term_max_days
    FROM transactions_seq
    WHERE NOT (sequence_group_id = 0 AND sequence_id = 0)
    GROUP BY user_id
),
diff_stats AS (
    SELECT
        user_id,
        AVG(plan_days_diff) AS plan_days_diff_mean,
        MIN(plan_days_diff) AS plan_days_diff_min,
        MAX(plan_days_diff) AS plan_days_diff_max,
        CAST(SUM(is_cancel) AS BIGINT) AS cancel_count
    FROM transactions_seq
    GROUP BY user_id
),
run_stats AS (
    SELECT
        user_id,
        AVG(run_len) AS seq_len_mean,
        CAST(MAX(run_len) AS BIGINT) AS seq_len_max
    FROM (
        SELECT user_id, sequence_group_id, COUNT(*) AS run_len
        FROM transactions_seq
        GROUP BY user_id, sequence_group_id
    ) runs
    GROUP BY user_id
)
SELECT
    m.user_id,
    a.last_before_txn_term_days,
    a.last_before_expire_term_days,
    a.last_plan_days_diff,
    d.plan_days_diff_mean,
    d.plan_days_diff_min,
    d.plan_days_diff_max,
    -- a one-transaction member has no non-sentinel term rows; the sentinel
    -- carries over so the "no prior transaction" case keeps one spelling
    COALESCE(ts.txn_term_mean_days, -1) AS txn_term_mean_days,
    COALESCE(ts.txn_term_max_days, -1) AS txn_term_max_days,
    COALESCE(ts.expire_term_mean_days, -1) AS expire_term_mean_days,
    COALESCE(ts.expire_term_max_days, -1) AS expire_term_max_days,
    d.cancel_count,
    r.seq_len_mean,
    r.seq_len_max
FROM members m
JOIN anchor_terms a USING (user_id)
JOIN diff_stats d USING (user_id)
JOIN run_stats r USING (user_id)
LEFT JOIN term_stats ts USING (user_id)
"""

SEQ_FEATURE_COLUMNS = (
    "last_before_txn_term_days",
    "last_before_expire_term_days",
    "last_plan_days_diff",
    "plan_days_diff_mean",
    "plan_days_diff_min",
    "plan_days_diff_max",
    "txn_term_mean_days",
    "txn_term_max_days",
    "expire_term_mean_days",
    "expire_term_max_days",
    "cancel_count",
    "seq_len_mean",
    "seq_len_max",
)

# The sequential features' own value contract — an assertion, not a filter: the
# member set is already final, and a violation here means the arithmetic broke,
# not that a member should leave. Bounds: the data spans 27 months (~820 days),
# actual plan days sit in [-410, 410] against at most ~450 paid days, and the
# -1 sentinel is the one value allowed below a term's natural floor.
_SEQ_EXPECTED = ", ".join(f"'{column}'" for column in ("user_id", *SEQ_FEATURE_COLUMNS))
_SEQ_CHECKS = [
    f"""
    SELECT 'schema mismatch, found ' || list(column_name ORDER BY column_index)::VARCHAR
           AS violation
    FROM duckdb_columns()
    WHERE table_name = 'seq_features'
    HAVING list(column_name ORDER BY column_index) <> [{_SEQ_EXPECTED}]
    """
]
_SEQ_CHECKS += [
    f"""
    SELECT '{column} non-finite in ' || count(*)::VARCHAR || ' rows' AS violation
    FROM seq_features WHERE NOT isfinite({column}) HAVING count(*) > 0
    """
    for column in SEQ_FEATURE_COLUMNS
]
_SEQ_CHECKS += [
    f"""
    SELECT '{column} outside [{low}, {high}] in ' || count(*)::VARCHAR || ' rows' AS violation
    FROM seq_features WHERE {column} < {low} OR {column} > {high}
    HAVING count(*) > 0
    """
    for column, low, high in (
        ("last_before_txn_term_days", -1, 820),
        ("last_before_expire_term_days", -820, 820),
        ("last_plan_days_diff", -450, 900),
        ("plan_days_diff_mean", -450, 900),
        ("plan_days_diff_min", -450, 900),
        ("plan_days_diff_max", -450, 900),
        ("txn_term_mean_days", -1, 820),
        ("txn_term_max_days", -1, 820),
        ("expire_term_mean_days", -820, 820),
        ("expire_term_max_days", -820, 820),
        ("cancel_count", 0, 10000),
        ("seq_len_mean", 1, 10000),
        ("seq_len_max", 1, 10000),
    )
]
_SEQ_VIOLATIONS = "\n    UNION ALL".join(_SEQ_CHECKS)
SEQ_FEATURES_CONTRACT = f"""
WITH violations AS ({_SEQ_VIOLATIONS})
SELECT error('seq_features value contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""

# Everything the sequential database does not carry. members stays: the anchor
# columns and the label are what a sequence analysis is read against.
DROP_NON_SEQUENTIAL_TABLES = "\n".join(
    f"DROP TABLE IF EXISTS {table};"
    for table in (
        "transactions",
        "user_logs",
        "ml_features",
        "user_last_txn",
        "user_membership_history",
        "user_logs_filtered",
        "user_logs_features",
        "transactions_features",
        "members_features",
    )
)


def build(engineered_db: Path, out_db: Path, cutoff: str, tag: str) -> None:
    (
        FeatureEngineer(db_path=engineered_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.sequential.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc=f"rebuild the sequences from the {cutoff} feature cohort",
        )
        .sql(
            create_transactions_seq_sql(cutoff),
            desc="split each member's transactions into continuous subscription runs",
        )
        .sql(
            ADD_ACTUAL_PLAN_DAYS,
            desc="how many days each transaction actually moved the expiry",
        )
        .sql(
            ADD_PLAN_DAYS_DIFF,
            desc="paid plan days minus the days actually granted",
        )
        .sql(
            BUILD_SEQ_FEATURES,
            desc="13 per-member sequential features, anchored and aggregated",
        )
        .expect(
            "seq_features",
            columns=len(SEQ_FEATURE_COLUMNS) + 1,
            nulls=0,
            key="user_id",
            reference_table="members",
        )
        .sql(
            SEQ_FEATURES_CONTRACT,
            desc="hold the sequential features to their value contract",
        )
        .sql(
            DROP_NON_SEQUENTIAL_TABLES,
            desc="only the sequences, their features, the members and the label ship here",
        )
        .table_summary(("transactions_seq", "seq_features"), desc="the sequential database")
        .export(
            db_path=out_db,
            overwrite=True,
            desc="write the sequential database",
        )
    )
