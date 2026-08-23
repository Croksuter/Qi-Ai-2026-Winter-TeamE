"""KKBox databases: one retyped copy of the raw data, then one per cohort cutoff.

The canonical raw database is a faithful dump of the competition CSVs: hashed
string ids, ``yyyymmdd`` integers for dates, gender as free text, and every table
split into a v1 and a v2 snapshot. Every downstream study re-does the same
decoding before it can start. This file does it once.

``retyped.kkbox.duckdb`` holds the decoded data and nothing else — no filtering,
no feature engineering, no cohort choice:

    msno_map      integer msno  <->  the original hashed string
    members       one row per msno in the whole dataset, gender as 0/1/2
    transactions  both snapshots concatenated, dates as DATE
    user_logs     both snapshots concatenated, dates as DATE
    churn         one column per competition cutoff, NULL outside that cohort

The integer id domain is the union of every msno appearing anywhere, not just
the ones members_v3 describes: 432,623 msno in the transactions and 109,993 in
train_v2 have no member record, and an id domain built from members alone would
leave them unmappable. ``members`` carries a row for each of them too, with the
member attributes NULL, so folding a label into it later loses nobody.

The three cohort databases are cuts of that one:

    kaggle-cohort.cutoff-0131.kkbox.duckdb   transactions and logs to 2017-01-31
    kaggle-cohort.cutoff-0228.kkbox.duckdb   transactions and logs to 2017-02-28
    kaggle-cohort.cutoff-0331.kkbox.duckdb   transactions and logs to 2017-03-31

Each drops the ``churn`` table and carries its own cutoff's column as
``members.churn`` instead, NULL for members outside that cohort. Transactions are
cut alongside the logs: a transaction after the cutoff is what decides the label,
so leaving them in would hand the answer to whatever trains on this.

Run it directly; it takes no arguments.

    python src/main.py
"""

from pathlib import Path

from kkbox import FeatureEngineer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"
WORK_DIR = DATA_DIR / "work"
SPILL_DIR = WORK_DIR / "spill"

RETYPED_DB = DATA_DIR / "retyped.kkbox.duckdb"
RETYPE_BUILD_DB = WORK_DIR / "retyped.build.duckdb"

THREADS = 8
MEMORY_LIMIT = "6GB"

# Each competition cutoff: the date the history stops, the churn column that
# holds its labels, and the database it lands in. The label for a cutoff is
# decided by transactions after it, which is why the data has to stop there.
COHORTS = (
    ("2017-01-31", "cutoff_0131", "kaggle-cohort.cutoff-0131.kkbox.duckdb"),
    ("2017-02-28", "cutoff_0228", "kaggle-cohort.cutoff-0228.kkbox.duckdb"),
    ("2017-03-31", "cutoff_0331", "kaggle-cohort.cutoff-0331.kkbox.duckdb"),
)

# Every table the raw database holds. Nothing is copied out of it: each step
# attaches it read-only, reads what it needs, and detaches. The canonical raw
# database is never opened for writing — not to checkpoint it, not to copy it —
# so a reader holding it open elsewhere cannot block this build, and this build
# cannot damage the one artifact that is not reproducible.
RAW_TABLES = (
    "members_v3",
    "train",
    "train_v2",
    "transactions",
    "transactions_v2",
    "user_logs",
    "user_logs_v2",
    "sample_submission_zero",
    "sample_submission_v2",
)


def reading_raw(body: str) -> str:
    """Wrap a statement so it reads the canonical raw database read-only.

    The body is terminated if it is not already: a guard clause that ends on
    ``HAVING count(*) > 0`` would otherwise swallow the DETACH that follows it.
    """

    statement = body.strip()
    if not statement.endswith(";"):
        statement += ";"
    return f"ATTACH '{RAW_DB}' AS raw_src (READ_ONLY);\n{statement}\nDETACH raw_src;"


def as_date(column: str) -> str:
    """Decode a ``yyyymmdd`` integer column into a DATE.

    The guard is defensive — this dataset has no zeros or out-of-range values in
    any date column — but a silently wrong date is worse than a NULL.
    """

    return (
        f"CASE WHEN {column} IS NULL OR {column} = 0 THEN NULL "
        f"ELSE STRPTIME(CAST({column} AS VARCHAR), '%Y%m%d')::DATE END"
    )


# ============================================================================
# msno_map — the integer id domain
# ============================================================================
# Built from every table, because members_v3 does not cover the dataset. Ordered
# by the original hash so the numbering is reproducible from the raw data alone
# rather than depending on scan order.
_MSNO_UNION = "\n    UNION ".join(
    f"SELECT DISTINCT msno FROM raw_src.{table}" for table in RAW_TABLES
)
BUILD_MSNO_MAP = reading_raw(f"""
CREATE OR REPLACE TABLE msno_map AS
SELECT
    row_number() OVER (ORDER BY msno) AS msno,
    msno AS msno_original
FROM (
    {_MSNO_UNION}
) every_msno
WHERE msno IS NOT NULL AND msno <> '';
""")

# ============================================================================
# members
# ============================================================================
# One row per msno in the domain. A member with no members_v3 record keeps NULL
# attributes and gender 2, which is the same "not one of male/female" bucket the
# recorded NULLs fall into.
BUILD_MEMBERS = reading_raw(f"""
CREATE OR REPLACE TABLE members AS
SELECT
    map.msno,
    CAST(
        CASE
            WHEN v.gender = 'male' THEN 0
            WHEN v.gender = 'female' THEN 1
            ELSE 2
        END AS INTEGER
    ) AS gender,
    v.city,
    v.bd,
    v.registered_via,
    {as_date("v.registration_init_time")} AS registration_init_time
FROM msno_map map
LEFT JOIN raw_src.members_v3 v ON map.msno_original = v.msno;
""")

# ============================================================================
# transactions, user_logs
# ============================================================================
# Both snapshots concatenated under the plain name. The v2 transaction snapshot
# reaches back before March, but none of those rows duplicate a v1 row, so the
# concatenation neither loses nor doubles anything.
BUILD_TRANSACTIONS = reading_raw(f"""
CREATE OR REPLACE TABLE transactions AS
SELECT
    map.msno,
    t.payment_method_id,
    t.payment_plan_days,
    t.plan_list_price,
    t.actual_amount_paid,
    t.is_auto_renew,
    {as_date("t.transaction_date")} AS transaction_date,
    {as_date("t.membership_expire_date")} AS membership_expire_date,
    t.is_cancel
FROM (
    SELECT * FROM raw_src.transactions
    UNION ALL
    SELECT * FROM raw_src.transactions_v2
) t
JOIN msno_map map ON t.msno = map.msno_original;
""")

BUILD_USER_LOGS = reading_raw(f"""
CREATE OR REPLACE TABLE user_logs AS
SELECT
    map.msno,
    {as_date("u.date")} AS date,
    u.num_25,
    u.num_50,
    u.num_75,
    u.num_985,
    u.num_100,
    u.num_unq,
    u.total_secs
FROM (
    SELECT * FROM raw_src.user_logs
    UNION ALL
    SELECT * FROM raw_src.user_logs_v2
) u
JOIN msno_map map ON u.msno = map.msno_original;
""")

# ============================================================================
# churn — one column per cutoff
# ============================================================================
# A row exists for every msno any cutoff ever names, and each column is NULL
# where that cutoff does not name it. cutoff_0131 and cutoff_0228 carry real
# labels; cutoff_0331 carries 2 everywhere it applies, because the April cohort's
# labels were never released — the column says "in scope", nothing more.
#
# sample_submission_zero is deliberately absent. It is the first round's test
# set, which is the *February* cutoff's cohort — the assertion below pins that
# down — so its members already appear under cutoff_0228, and filing them under
# cutoff_0331 would label a March cohort as an April one.
BUILD_CHURN = reading_raw("""
CREATE OR REPLACE TABLE churn AS
WITH cohort_msno AS (
    SELECT DISTINCT msno FROM raw_src.train
    UNION
    SELECT DISTINCT msno FROM raw_src.train_v2
    UNION
    SELECT DISTINCT msno FROM raw_src.sample_submission_v2
)
SELECT
    map.msno,
    CAST(v1.is_churn AS INTEGER) AS cutoff_0131,
    CAST(v2.is_churn AS INTEGER) AS cutoff_0228,
    CAST(CASE WHEN april.msno IS NOT NULL THEN 2 END AS INTEGER) AS cutoff_0331
FROM cohort_msno c
JOIN msno_map map ON c.msno = map.msno_original
LEFT JOIN raw_src.train v1 ON c.msno = v1.msno
LEFT JOIN raw_src.train_v2 v2 ON c.msno = v2.msno
LEFT JOIN raw_src.sample_submission_v2 april ON c.msno = april.msno;
""")

ASSERT_SUBMISSION_MARCH_IS_THE_FEBRUARY_CUTOFF = reading_raw("""
WITH violations AS (
    SELECT 'sample_submission_zero is not train_v2''s cohort: '
           || count(*)::VARCHAR || ' msno differ' AS violation
    FROM (
        (SELECT msno FROM raw_src.sample_submission_zero
         EXCEPT SELECT msno FROM raw_src.train_v2)
        UNION ALL
        (SELECT msno FROM raw_src.train_v2
         EXCEPT SELECT msno FROM raw_src.sample_submission_zero)
    ) difference
    HAVING count(*) > 0
)
SELECT error('cohort assumption failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
""")


def cohort_sql(cutoff: str, column: str) -> str:
    """Cut the retyped database down to one cutoff and fold its label in.

    Transactions stop at the cutoff for the same reason the logs do: the label
    for this cohort is read off the transactions that come after it.
    """

    return f"""
CREATE OR REPLACE TABLE transactions_kept AS
SELECT * FROM transactions WHERE transaction_date <= DATE '{cutoff}';
DROP TABLE transactions;
ALTER TABLE transactions_kept RENAME TO transactions;

CREATE OR REPLACE TABLE user_logs_kept AS
SELECT * FROM user_logs WHERE date <= DATE '{cutoff}';
DROP TABLE user_logs;
ALTER TABLE user_logs_kept RENAME TO user_logs;

CREATE OR REPLACE TABLE members_labelled AS
SELECT m.*, c.{column} AS churn
FROM members m
LEFT JOIN churn c USING (msno);
DROP TABLE members;
ALTER TABLE members_labelled RENAME TO members;

DROP TABLE churn;
"""


def cohort_contract(cutoff: str, column: str) -> str:
    """Assert the cut actually happened and the label survived it."""

    return f"""
WITH violations AS (
    SELECT 'transactions past the cutoff: ' || count(*)::VARCHAR AS violation
    FROM transactions WHERE transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'user logs past the cutoff: ' || count(*)::VARCHAR
    FROM user_logs WHERE date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'members carrying no churn column'
    FROM duckdb_columns()
    WHERE table_name = 'members'
    HAVING count(*) FILTER (WHERE column_name = 'churn') = 0
)
SELECT error('{column} cohort contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""


# ============================================================================
# The chains
# ============================================================================
rawDB = (
    FeatureEngineer(db_path=RETYPE_BUILD_DB)
    .set(
        create=True,
        baseline=False,
        threads=THREADS,
        memory_limit=MEMORY_LIMIT,
        temp_directory=SPILL_DIR,
        preserve_order=False,
        desc="build beside the canonical raw database, which stays read-only",
    )
    .sql(
        ASSERT_SUBMISSION_MARCH_IS_THE_FEBRUARY_CUTOFF,
        desc="the first round's test set is the February cutoff's cohort, not April's",
    )
    .sql(
        BUILD_MSNO_MAP,
        desc="number every msno in the dataset and keep the hash beside it",
    )
    .sql(
        BUILD_MEMBERS,
        desc="one row per msno, gender as 0 male / 1 female / 2 else",
    )
    .sql(
        BUILD_TRANSACTIONS,
        desc="concatenate both transaction snapshots and decode their dates",
    )
    .sql(
        BUILD_USER_LOGS,
        desc="concatenate both listening-log snapshots and decode their dates",
    )
    .sql(
        BUILD_CHURN,
        desc="one column per competition cutoff, NULL outside that cohort",
    )
    .expect("msno_map", key="msno", nulls=0)
    .expect("members", key="msno", reference_table="msno_map")
    .expect("churn", key="msno")
    .summary(desc="the decoded database against the raw tables it came from")
)

retypedDB = rawDB.export(
    db_path=RETYPED_DB,
    overwrite=True,
    desc="the decoded database, no filtering and no cohort choice applied",
)

cohort_0131 = (
    FeatureEngineer(db_path=RETYPED_DB)
    .set(
        temp_db_path=WORK_DIR / "cohort-0131.build.duckdb",
        overwrite=True,
        baseline=False,
        threads=THREADS,
        memory_limit=MEMORY_LIMIT,
        temp_directory=SPILL_DIR,
        preserve_order=False,
        desc="cut the decoded database down to the 2017-01-31 cutoff",
    )
    .sql(cohort_sql(*COHORTS[0][:2]), desc="stop the data at 2017-01-31 and fold the label in")
    .sql(cohort_contract(*COHORTS[0][:2]), desc="nothing past the cutoff survived the cut")
    .table_summary(("members", "transactions", "user_logs"), desc="the 2017-01-31 cohort")
    .export(db_path=DATA_DIR / COHORTS[0][2], overwrite=True, desc="write the cohort database")
)

cohort_0228 = (
    FeatureEngineer(db_path=RETYPED_DB)
    .set(
        temp_db_path=WORK_DIR / "cohort-0228.build.duckdb",
        overwrite=True,
        baseline=False,
        threads=THREADS,
        memory_limit=MEMORY_LIMIT,
        temp_directory=SPILL_DIR,
        preserve_order=False,
        desc="cut the decoded database down to the 2017-02-28 cutoff",
    )
    .sql(cohort_sql(*COHORTS[1][:2]), desc="stop the data at 2017-02-28 and fold the label in")
    .sql(cohort_contract(*COHORTS[1][:2]), desc="nothing past the cutoff survived the cut")
    .table_summary(("members", "transactions", "user_logs"), desc="the 2017-02-28 cohort")
    .export(db_path=DATA_DIR / COHORTS[1][2], overwrite=True, desc="write the cohort database")
)

cohort_0331 = (
    FeatureEngineer(db_path=RETYPED_DB)
    .set(
        temp_db_path=WORK_DIR / "cohort-0331.build.duckdb",
        overwrite=True,
        baseline=False,
        threads=THREADS,
        memory_limit=MEMORY_LIMIT,
        temp_directory=SPILL_DIR,
        preserve_order=False,
        desc="cut the decoded database down to the 2017-03-31 cutoff",
    )
    .sql(cohort_sql(*COHORTS[2][:2]), desc="stop the data at 2017-03-31 and fold the label in")
    .sql(cohort_contract(*COHORTS[2][:2]), desc="nothing past the cutoff survived the cut")
    .table_summary(("members", "transactions", "user_logs"), desc="the 2017-03-31 cohort")
    .export(db_path=DATA_DIR / COHORTS[2][2], overwrite=True, desc="write the cohort database")
)
