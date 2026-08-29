"""sequential — the transaction sequences and their per-member features.

A separate database for sequence analysis, rebuilt from the engineeredFeature
cohort so the two agree member for member: the engineeredFeature database
keeps the final cohort's raw transactions, and sequence construction is a pure
per-member function of them, so rebuilding reproduces exactly the runs the
feature step derived and then dropped — and that is asserted, not assumed:
the engineeredFeature database carries a fingerprint of the table it dropped
(row count, member count, a sum over every row's whole-row hash), the rebuild
computes the same three numbers and fails the build on any difference. A
row-level exclusion added upstream, a changed ordering key or a new column
would all surface here.

The 16 per-member features are the arithmetic the extension used to hold back
— plan_days_diff and the before_*_term columns — plus the counts that say
which of them are real. Under the legacy anchor those could sit on the label
side of the cutoff; here every one of them is computed from transactions on or
before the cutoff (the sequence table holds nothing else), so they enter —
through the value contract below — instead of waiting on an audit the anchor
correction already performed.

Three populations of rows carry a term, and they mean different things: a
renewal inside a run (the member's rhythm), the first transaction of a later
run (a re-subscription after a churn; the gap is at least 31 days by
construction) and a cancel (the term to a transaction that shortened the
membership). The aggregates keep them apart: txn_term_* and expire_term_* read
in-run renewals only, resubscribe_gap_max_days reads the run-first rows, and
cancel_count is the whole of what cancels contribute. plan_days_diff_* read
non-cancel rows only — on a cancel, paid minus granted is paid minus a
negative number, a cancel flag in disguise. seq_len_* read the runs that
ended; the current run is censored by the cutoff and its length already ships
as tx_seq_length.

The anchor is read through a cancel to the transaction it cancelled, exactly
as user_last_txn does for the legacy payment features, so every last_* column
in the extended table describes the same transaction.

Members with nothing to aggregate get a sentinel, never a value that could be
real. SEQ_SENTINEL sits outside every term's range; has_prior_txn = 0 says the
anchor is the first transaction of the history and its two term columns are
the sentinel; renewal_count = 0 says the four in-run term aggregates are.
A member with no earlier run has resubscribe_gap_max_days = 0 and
seq_len_* = 0, both below their natural floors (31 and 1). The legacy -1 on
the first row of a history is still there in transactions_seq, but it never
reaches a feature: the aggregates exclude that row by position and the anchor
maps it to the sentinel — a genuine expiry term of -1, a renewal one day
before expiry, is the most common value there is.

SQL:

    common.create-transactions-seq.sql        subscription runs ($data_end)
    common.add-actual-plan-days.sql           days the expiry actually moved
    common.add-plan-days-diff.sql             paid minus granted days
    common.fingerprint-transactions-seq.sql   the rebuilt table's fingerprint ($table)
    sequential.assert-fingerprint.sql         must equal the engineeredFeature one
    sequential.build-seq-features.sql         the 16 per-member features ($sentinel)
    sequential.drop-non-sequential.sql        everything this database does not carry

The value contract stays in Python — a program over the column list, and an
assertion, not a filter: the member set is already final, and a violation
means the arithmetic broke, not that a member should leave.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR

SEQ_SENTINEL = -999

SEQ_FEATURE_COLUMNS = (
    "last_before_txn_term_days",
    "last_before_expire_term_days",
    "last_plan_days_diff",
    "has_prior_txn",
    "plan_days_diff_mean",
    "plan_days_diff_min",
    "plan_days_diff_max",
    "renewal_count",
    "txn_term_mean_days",
    "txn_term_max_days",
    "expire_term_mean_days",
    "expire_term_max_days",
    "resubscribe_gap_max_days",
    "cancel_count",
    "seq_len_mean",
    "seq_len_max",
)

# Bounds: the data spans 27 months (~820 days); a non-cancel transaction moves
# the expiry by 1..410 days against at most 410 paid, so paid minus granted
# sits in [-410, 410]; an in-run renewal lands at most 30 days after the
# previous expiry and a re-subscription at least 31. The fourth field is the
# one value allowed outside the range - the sentinel for that column, or None.
_SEQ_RANGES = (
    ("last_before_txn_term_days", 0, 820, SEQ_SENTINEL),
    ("last_before_expire_term_days", -820, 820, SEQ_SENTINEL),
    ("last_plan_days_diff", -410, 410, None),
    ("has_prior_txn", 0, 1, None),
    ("plan_days_diff_mean", -410, 410, None),
    ("plan_days_diff_min", -410, 410, None),
    ("plan_days_diff_max", -410, 410, None),
    ("renewal_count", 0, 10000, None),
    ("txn_term_mean_days", 0, 820, SEQ_SENTINEL),
    ("txn_term_max_days", 0, 820, SEQ_SENTINEL),
    ("expire_term_mean_days", -820, 30, SEQ_SENTINEL),
    ("expire_term_max_days", -820, 30, SEQ_SENTINEL),
    ("resubscribe_gap_max_days", 31, 820, 0),
    ("cancel_count", 0, 10000, None),
    ("seq_len_mean", 1, 10000, 0),
    ("seq_len_max", 1, 10000, 0),
)

# A sentinel must be exactly where its flag says it is - in both directions.
_SEQ_AGREEMENTS = (
    ("has_prior_txn = 0", f"last_before_txn_term_days = {SEQ_SENTINEL}"),
    ("has_prior_txn = 0", f"last_before_expire_term_days = {SEQ_SENTINEL}"),
    ("renewal_count = 0", f"txn_term_mean_days = {SEQ_SENTINEL}"),
    ("renewal_count = 0", f"txn_term_max_days = {SEQ_SENTINEL}"),
    ("renewal_count = 0", f"expire_term_mean_days = {SEQ_SENTINEL}"),
    ("renewal_count = 0", f"expire_term_max_days = {SEQ_SENTINEL}"),
    ("m.last_seq_id = 0", "resubscribe_gap_max_days = 0"),
    ("m.last_seq_id = 0", "seq_len_mean = 0"),
    ("m.last_seq_id = 0", "seq_len_max = 0"),
)

_SEQ_EXPECTED = ", ".join(f"'{column}'" for column in ("user_id", *SEQ_FEATURE_COLUMNS))
_SEQ_CHECKS = [
    f"""
    SELECT 'schema mismatch, found ' || list(column_name ORDER BY column_index)::VARCHAR
           AS violation
    FROM duckdb_columns()
    WHERE table_name = 'seq_features' AND database_name = current_database()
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
    SELECT '{column} outside [{low}, {high}]{f" or {allowed}" if allowed is not None else ""} in '
           || count(*)::VARCHAR || ' rows' AS violation
    FROM seq_features
    WHERE NOT ({column} BETWEEN {low} AND {high}{f" OR {column} = {allowed}" if allowed is not None else ""})
    HAVING count(*) > 0
    """
    for column, low, high, allowed in _SEQ_RANGES
]
_SEQ_CHECKS += [
    f"""
    SELECT '({flag}) and ({sentinel}) disagree in ' || count(*)::VARCHAR || ' rows' AS violation
    FROM seq_features s JOIN members m USING (user_id)
    WHERE ({flag}) <> ({sentinel}) HAVING count(*) > 0
    """
    for flag, sentinel in _SEQ_AGREEMENTS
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
            SQL_DIR / "common.fingerprint-transactions-seq.sql",
            params={"table": "_transactions_seq_fingerprint_rebuilt"},
            desc="fingerprint the rebuilt sequence table the same way",
        )
        .sql(
            SQL_DIR / "sequential.assert-fingerprint.sql",
            desc="the rebuild must be the table the features were derived from",
        )
        .sql(
            SQL_DIR / "sequential.build-seq-features.sql",
            params={"sentinel": SEQ_SENTINEL},
            desc="16 per-member sequential features: anchor terms, in-run rhythm, gaps, ended runs",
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
