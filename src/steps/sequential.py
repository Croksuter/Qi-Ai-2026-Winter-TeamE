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

SQL:

    common.create-transactions-seq.sql    subscription runs ($data_end)
    common.add-actual-plan-days.sql       days the expiry actually moved
    common.add-plan-days-diff.sql         paid minus granted days
    sequential.build-seq-features.sql     the 13 per-member features
    sequential.drop-non-sequential.sql    everything this database does not carry

The value contract stays in Python — a program over the column list, and an
assertion, not a filter: the member set is already final, and a violation
means the arithmetic broke, not that a member should leave.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR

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

# Bounds: the data spans 27 months (~820 days), actual plan days sit in
# [-410, 410] against at most ~450 paid days, and the -1 sentinel is the one
# value allowed below a term's natural floor.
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
            SQL_DIR / "common.create-transactions-seq.sql",
            params={"data_end": cutoff},
            desc="split each member's transactions into continuous subscription runs",
        )
        .sql(
            SQL_DIR / "common.add-actual-plan-days.sql",
            desc="how many days each transaction actually moved the expiry",
        )
        .sql(
            SQL_DIR / "common.add-plan-days-diff.sql",
            desc="paid plan days minus the days actually granted",
        )
        .sql(
            SQL_DIR / "sequential.build-seq-features.sql",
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
            SQL_DIR / "sequential.drop-non-sequential.sql",
            desc="only the sequences, their features, the members and the label ship here",
        )
        .table_summary(("transactions_seq", "seq_features"), desc="the sequential database")
        .export(
            db_path=out_db,
            overwrite=True,
            desc="write the sequential database",
        )
    )
