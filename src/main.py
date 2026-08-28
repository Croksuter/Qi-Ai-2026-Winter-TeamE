"""KKBox databases, end to end: raw -> retyped -> cohort -> ML feature stages.

The canonical raw database is a faithful dump of the competition CSVs: hashed
string ids, ``yyyymmdd`` integers for dates, gender as free text, and every table
split into a v1 and a v2 snapshot. Every downstream study re-does the same
decoding before it can start. This file does it once, then carries the two
labelled cohorts all the way to ML-ready feature tables, writing a database out
at every stage boundary:

    retyped.kkbox.duckdb                          decoded, restricted to usable members
    cutoff-XXXX.cohort-kaggle.kkbox.duckdb        one per competition cutoff
    cutoff-XXXX.raw-feature.kkbox.duckdb          observed values validated, nothing derived
    cutoff-XXXX.engineeredFeature.kkbox.duckdb    the 34 statistical features, validated
    cutoff-XXXX.sequential.kkbox.duckdb           the transaction sequences and their features
    cutoff-XXXX.engineeredFeature.extended.kkbox.duckdb   34 + 12 restored + 13 sequential

**retyped** holds the decoded data: integer ids, DATE columns, gender as 0/1/2,
and one churn column per competition cutoff, NULL outside that cohort. The
integer id domain is the union of every msno appearing anywhere, numbered before
any row is dropped, and ``msno_map`` keeps the whole domain so any msno anywhere
stays decodable. The tables themselves keep only members with at least one
transaction and at least one listening log — a member missing either can never
reach a feature table, and every study downstream of this file would drop them
anyway, so they leave here once instead of being carried through every copy.

**cohort** databases stop the transactions and the logs at their cutoff and fold
that cutoff's label in as ``members.churn``. A transaction after the cutoff is
what decides the label, so leaving them in would hand the answer to whatever
trains on this. All three cutoffs are built; the two with released labels —
January and February — continue into the feature stages, while the April
cohort's labels were never released (its column holds 2, marking scope only) so
it stops here as material for the third study.

Each labelled cutoff then runs three chains:

    raw-feature            the cohort's labelled members with observed values
                           checked — duplicate transactions, corrupt listening
                           totals, impossible expiry dates — and nothing derived
    engineeredFeature      one chain from there through engineering and its own
                           validation: subscription runs, the labeller's anchor,
                           derived-value checks (plan-day bounds, irreconcilable
                           cancels, the anchor expiry landing in the target
                           month), then the 34 legacy formulas. The sequence
                           table is dropped before export — it belongs to the
                           sequential database
    sequential             a separate database for sequence analysis, rebuilt
                           from the engineeredFeature cohort so the two agree
                           member for member: transactions_seq with its run ids
                           and gap arithmetic, plus 13 per-member sequential
                           features held to their own value contract
    engineeredFeature.extended   ml_features widened to 59 columns: the 34,
                           the 12 a linear model could not take, and the 13
                           sequential features read from the sequential database

The split is the point: every check on an observed column runs before anything
is derived, every check on a derived column runs after, and both run on data the
cutoff has already truncated — no member can be excluded for an anomaly only the
label side of the cutoff would have shown us.

The sequential features are the columns the extension used to hold back —
plan_days_diff and the before_*_term arithmetic. Under the legacy anchor those
could sit on the label side of the cutoff; under the labeller's own anchor every
one of them is computed from transactions on or before the cutoff, the cutoff
contract enforces exactly that, and so they enter — through their own value
contract — instead of waiting on an audit that the anchor correction already
performed.

The anchor keeps the labeller's own definition. ``WSDMChurnLabeller.scala``
derives each member's membership expiry from transactions on or before the
cutoff and reads churn off what follows; the anchor pins the member to that same
transaction, and a cutoff contract fails the build if any transaction a feature
reads sits past the cutoff. Listening logs also end at the cutoff, so the
expiry-aligned windows (week_1..week_4, log_acc, max_ratio) are censored for
expiries late in the target month — the honest version of those features.

``train`` carries every cutoff's label side by side, pulled from the retyped
database read-only. The off-cohort labels are NOT features and must never
become one — each is settled by renewals during some target month, the same
future a label is read from. They survive only so narrower cohorts (the first
study's ``WHERE cutoff_0131 = 0``, for instance) can be reimposed when studies
are compared.

The first study's pipeline is preserved verbatim in
``feature_engineer_for_ml.legacy.py``. The 34 feature formulas below are that
code untouched; normalisation, unchanged: secs -> hours (/3600), days -> months
(/30). The cohort databases name the integer id ``msno``; the legacy feature
schema calls it ``user_id``, and the 34-column output stays schema-compatible
with the first study's, so the column is renamed once per feature chain and
every formula reads exactly as it did.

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
PROCESSED_DIR = DATA_DIR / "processed"

RETYPED_DB = DATA_DIR / "retyped.kkbox.duckdb"
RETYPE_BUILD_DB = WORK_DIR / "retyped.build.duckdb"

THREADS = 8
MEMORY_LIMIT = "6GB"

# Each competition cutoff: the date the history stops, the churn column that
# holds its labels, and the filename tag its databases carry. The label for a
# cutoff is decided by transactions after it, which is why the data has to stop
# there.
COHORTS = (
    ("2017-01-31", "cutoff_0131", "0131"),
    ("2017-02-28", "cutoff_0228", "0228"),
    ("2017-03-31", "cutoff_0331", "0331"),
)

# The cutoffs whose labels were released, and therefore the ones that continue
# into the feature stages: history cutoff, the target month the anchor expiry
# must land in, the churn column carrying the label, and the filename tag.
# The April cohort has no labels to hold a contract against, so it stops at its
# cohort database.
FEATURE_COHORTS = (
    ("2017-01-31", "2017-02-01", "2017-02-28", "cutoff_0131", "0131"),
    ("2017-02-28", "2017-03-01", "2017-03-31", "cutoff_0228", "0228"),
)


def cohort_db(tag: str) -> Path:
    """The cohort database for a cutoff tag."""

    return DATA_DIR / f"cutoff-{tag}.cohort-kaggle.kkbox.duckdb"


def stage_db(stage: str, tag: str) -> Path:
    """A feature-stage database for a cutoff tag, e.g. cutoff-0228.raw-feature."""

    return DATA_DIR / f"cutoff-{tag}.{stage}.kkbox.duckdb"


def feature_parquet(tag: str, *, extended: bool = False) -> Path:
    """The training-ready parquet for a cutoff tag."""

    suffix = ".extended" if extended else ""
    return PROCESSED_DIR / f"cutoff-{tag}.engineeredFeature{suffix}.parquet"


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

# The four tables every user-level filter in a feature chain has to keep in
# step with each other, and the five once the sequence table exists.
COHORT_TABLES = ("train", "transactions", "user_logs", "members")
SEQ_TABLES = (*COHORT_TABLES, "transactions_seq")

# Window functions must not depend on DuckDB's physical scan order. Rows that
# still tie on every field below are exact transaction duplicates, so swapping
# them cannot change the resulting content multiset.
TRANSACTION_ORDER_BY = (
    "transaction_date, membership_expire_date, is_cancel, is_auto_renew, "
    "payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid"
)

# Sequence construction: a gap wider than this many days after the previous
# expiry starts a new subscription run.
GAP_DAYS = 30

# WSDMChurnLabeller sorts a member's transactions ascending and takes the last.
# Its comparator is: transaction_date ascending; then the plan signature
# (list price, plan days and payment method concatenated as text) descending;
# then a subscription before a cancellation; then, among transactions of one
# kind, renewals by ascending expiry and cancellations by descending expiry.
# Every key is reversed below so ROW_NUMBER() = 1 picks that last element.
LABELLER_PLAN_SIG = (
    "CAST(plan_list_price AS VARCHAR) || CAST(payment_plan_days AS VARCHAR) "
    "|| CAST(payment_method_id AS VARCHAR)"
)
LABELLER_ORDER_REVERSED = """
        transaction_date DESC,
        plan_sig ASC,
        is_cancel DESC,
        CASE WHEN is_cancel = 0 THEN membership_expire_date END DESC,
        CASE WHEN is_cancel = 1 THEN membership_expire_date END ASC
"""


def reading_raw(body: str) -> str:
    """Wrap a statement so it reads the canonical raw database read-only.

    The body is terminated if it is not already: a guard clause that ends on
    ``HAVING count(*) > 0`` would otherwise swallow the DETACH that follows it.
    """

    statement = body.strip()
    if not statement.endswith(";"):
        statement += ";"
    return f"ATTACH '{RAW_DB}' AS raw_src (READ_ONLY);\n{statement}\nDETACH raw_src;"


def reading_retyped(body: str) -> str:
    """Wrap a statement so it reads the retyped database read-only."""

    statement = body.strip()
    if not statement.endswith(";"):
        statement += ";"
    return f"ATTACH '{RETYPED_DB}' AS retyped_src (READ_ONLY);\n{statement}\nDETACH retyped_src;"


def reading_sequential(tag: str, body: str) -> str:
    """Wrap a statement so it reads a cutoff's sequential database read-only."""

    statement = body.strip()
    if not statement.endswith(";"):
        statement += ";"
    return (
        f"ATTACH '{stage_db('sequential', tag)}' AS seq_src (READ_ONLY);\n"
        f"{statement}\nDETACH seq_src;"
    )


def as_date(column: str) -> str:
    """Decode a ``yyyymmdd`` integer column into a DATE.

    The guard is defensive — this dataset has no zeros or out-of-range values in
    any date column — but a silently wrong date is worse than a NULL.
    """

    return (
        f"CASE WHEN {column} IS NULL OR {column} = 0 THEN NULL "
        f"ELSE STRPTIME(CAST({column} AS VARCHAR), '%Y%m%d')::DATE END"
    )


def exclude_users_sql(subquery: str, tables=SEQ_TABLES, *, temp_table: str) -> str:
    """Drop every row of ``tables`` belonging to a user ``subquery`` selects.

    The legacy filters all share this shape — materialise the offending user
    ids once, then rebuild each table without them via temp-table-and-rename
    rather than an in-place DELETE.
    """

    statements = [f"CREATE OR REPLACE TABLE {temp_table} AS {subquery};"]
    for table in tables:
        statements += [
            (
                f"CREATE OR REPLACE TABLE {table}_kept AS "
                f"SELECT * FROM {table} "
                f"WHERE user_id NOT IN (SELECT user_id FROM {temp_table});"
            ),
            f"DROP TABLE {table};",
            f"ALTER TABLE {table}_kept RENAME TO {table};",
        ]
    statements.append(f"DROP TABLE IF EXISTS {temp_table};")
    return "\n".join(statements)


def common_users_sql(tables, column: str = "user_id") -> str:
    """Assert every table carries exactly the same set of members.

    Each user-level exclusion has to land on all tables at once, or the feature
    joins silently start dropping rows.
    """

    reference = tables[0]
    checks = [
        f"""
        SELECT '{table} differs from {reference}' AS violation
        FROM (
            (SELECT DISTINCT {column} FROM {reference}
             EXCEPT SELECT DISTINCT {column} FROM {table})
            UNION ALL
            (SELECT DISTINCT {column} FROM {table}
             EXCEPT SELECT DISTINCT {column} FROM {reference})
        ) AS differences
        HAVING count(*) > 0
        """
        for table in tables[1:]
    ]
    violations = "\n        UNION ALL".join(checks)
    return f"""
    WITH violations AS ({violations})
    SELECT error('common-user invariant failed for {column}: ' || string_agg(violation, '; '))
    FROM violations
    HAVING count(*) > 0
    """


# ============================================================================
# retyped — msno_map, the integer id domain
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
# retyped — members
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
# retyped — transactions, user_logs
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
# retyped — churn, one column per cutoff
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

# ============================================================================
# retyped — keep only members every study can use
# ============================================================================
# A member with no transaction can never be anchored and a member with no
# listening log was dropped by every study so far, so neither can reach a
# feature table. They leave once, here, instead of being carried through the
# cohort cut and every stage copy after it. msno_map deliberately keeps the
# whole domain — the numbering is already assigned, and the map is the only
# bridge back to the raw hashes.
#
# This intersection is over the *full* data. Each cutoff still re-checks
# presence inside its own truncated window, because a member whose first
# transaction or log falls after a cutoff is absent from that cohort's tables
# even though they are present here.
_RETYPED_COMMON_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_kept AS
SELECT t.* FROM {table} t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE {table};
ALTER TABLE {table}_kept RENAME TO {table};
"""
    for table in ("members", "transactions", "user_logs", "churn")
)
FILTER_RETYPED_TO_USABLE = f"""
CREATE OR REPLACE TABLE _common_msno_temp AS
SELECT msno FROM transactions
INTERSECT
SELECT msno FROM user_logs;
{_RETYPED_COMMON_FILTER}
DROP TABLE IF EXISTS _common_msno_temp;
"""

RETYPED_DOMAIN_CONTRACT = common_users_sql(("members", "transactions", "user_logs"), "msno")


# ============================================================================
# cohort — one cut of the retyped database per cutoff
# ============================================================================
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
# raw-feature — cohort membership
# ============================================================================
# The cohort is everyone this cutoff's snapshot labels. The cohort database
# carries the whole id domain with the label NULL outside the cohort, so the
# cut is a WHERE on members.churn applied to every table at once.
_COHORT_MEMBER_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_labelled AS
SELECT target.* FROM {table} AS target
JOIN _cohort_members_temp AS cohort ON target.msno = cohort.msno;
DROP TABLE {table};
ALTER TABLE {table}_labelled RENAME TO {table};
"""
    for table in ("members", "transactions", "user_logs")
)
FILTER_TO_LABELLED_COHORT = f"""
CREATE OR REPLACE TABLE _cohort_members_temp AS
SELECT msno
FROM members
WHERE churn IN (0, 1);
{_COHORT_MEMBER_FILTER}
DROP TABLE IF EXISTS _cohort_members_temp;
"""

# Every cutoff's label side by side, from the retyped database's churn table.
# The cohort's own column duplicates members.churn on purpose: the contract
# below cross-checks the two databases against each other, and narrower cohorts
# are reimposed from the off-cohort columns (the first study's is
# WHERE cutoff_0131 = 0 on the February cohort). Off-cohort labels are NOT
# features and must never become one — each is settled by renewals during some
# target month, the same future a label is read from.
BUILD_TRAIN = reading_retyped("""
CREATE OR REPLACE TABLE train AS
SELECT
    m.msno,
    c.cutoff_0131,
    c.cutoff_0228,
    c.cutoff_0331
FROM members m
JOIN retyped_src.churn c USING (msno);
""")


def train_label_contract(column: str) -> str:
    """Both databases come out of one build of this file; if the ones on disk
    do not, the labels can silently disagree, and everything downstream is junk.
    """

    return f"""
WITH violations AS (
    SELECT 'members.churn disagrees with the retyped {column} label in '
           || count(*)::VARCHAR || ' members' AS violation
    FROM members m
    JOIN train t USING (msno)
    WHERE m.churn IS DISTINCT FROM t.{column}
    HAVING count(*) > 0

    UNION ALL
    SELECT 'train misses ' || count(*)::VARCHAR || ' cohort members'
    FROM members m
    LEFT JOIN train t USING (msno)
    WHERE t.msno IS NULL
    HAVING count(*) > 0
)
SELECT error('train label contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""


# The label column takes the name every formula below knows it by, and the
# integer id takes the legacy schema's name so the 34-column output stays
# schema-compatible with the first study's.
RENAME_TO_LEGACY_SCHEMA = "ALTER TABLE members RENAME COLUMN churn TO is_churn;\n" + "\n".join(
    f"ALTER TABLE {table} RENAME COLUMN msno TO user_id;" for table in COHORT_TABLES
)

# ============================================================================
# raw-feature — observed values inside their plausible ranges
# ============================================================================
# A member the features cannot describe leaves before anything is derived.
# Everything here reads only columns the cohort database delivered; every check
# on a *derived* column waits until after the engineering stage.
#
# The retyped database already dropped members with no transactions or no logs
# at all; this residual filter drops the ones whose first transaction or log
# falls after this cutoff.
_COMMON = " INTERSECT ".join(f"SELECT DISTINCT user_id FROM {table}" for table in COHORT_TABLES)
_COMMON_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_kept AS
SELECT t.* FROM {table} t WHERE t.user_id IN (SELECT user_id FROM _common_user_temp);
DROP TABLE {table};
ALTER TABLE {table}_kept RENAME TO {table};
"""
    for table in COHORT_TABLES
)
FILTER_COMMON_USERS = f"""
CREATE OR REPLACE TABLE _common_user_temp AS {_COMMON};
{_COMMON_FILTER}
DROP TABLE IF EXISTS _common_user_temp;
"""

# The cohort database carries a members row for every msno, attributes NULL when
# members_v3 never described them. registration_dur is undefined without a
# registration date, and the first study's cohort — built from members_v3 alone
# — never contained these members, so they leave here too.
EXCLUDE_UNDESCRIBED_MEMBERS = exclude_users_sql(
    "SELECT user_id FROM members WHERE registration_init_time IS NULL",
    COHORT_TABLES,
    temp_table="_undescribed_members_temp",
)

# Two or more non-cancel transactions on one day means the day's subscription
# state is ambiguous, so the member is unusable.
EXCLUDE_DUPLICATE_TRANSACTIONS = exclude_users_sql(
    """
WITH non_cancel_txns AS (
    SELECT * FROM transactions WHERE is_cancel = 0
),
user_date_counts AS (
    SELECT user_id, transaction_date
    FROM non_cancel_txns
    GROUP BY user_id, transaction_date
    HAVING COUNT(*) >= 2
)
SELECT DISTINCT user_id FROM user_date_counts
""",
    COHORT_TABLES,
    temp_table="_duplicate_txn_users_temp",
)

# Negative or beyond-24h listening totals are corrupt readings, not zero
# listening, so they become NULL and then take their member with them.
NULLIFY_TOTAL_SECS = """
CREATE OR REPLACE TABLE user_logs_temp AS
SELECT
    * EXCLUDE (total_secs),
    CASE
        WHEN total_secs < 0 THEN NULL
        WHEN total_secs > 86400 THEN NULL
        ELSE total_secs
    END AS total_secs
FROM user_logs;
DROP TABLE user_logs;
ALTER TABLE user_logs_temp RENAME TO user_logs;
"""

EXCLUDE_NULL_TOTAL_SECS = exclude_users_sql(
    "SELECT DISTINCT user_id FROM user_logs WHERE total_secs IS NULL",
    COHORT_TABLES,
    temp_table="_null_total_secs_users_temp",
)

EXCLUDE_OUT_OF_RANGE_EXPIRY = exclude_users_sql(
    """
SELECT DISTINCT user_id
FROM transactions
WHERE YEAR(membership_expire_date) < 2015
   OR YEAR(membership_expire_date) > 2017
""",
    COHORT_TABLES,
    temp_table="_out_of_range_expire_users_temp",
)


# ============================================================================
# engineeredFeature — sequences
# ============================================================================
def create_transactions_seq_sql(data_end: str) -> str:
    """Split each member's transactions into continuous subscription runs.

    ``data_end`` is the cutoff: the ledger stops there, so the transaction-level
    churn flag is undecidable (-1) for any expiry within GAP_DAYS of it.
    """

    return f"""
CREATE OR REPLACE TABLE transactions_seq AS
WITH ordered_txn AS (
    -- Step 1: 정렬 및 이전 행 정보 가져오기
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS row_num,
        LAG(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_txn_date,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_expire_date
    FROM transactions
),
with_gap AS (
    -- Step 2: 이전 expire_date로부터의 일수 계산 및 시퀀스 끊김 여부 판단
    SELECT
        *,
        CASE
            WHEN row_num = 1 THEN 1  -- 유저의 첫 트랜잭션은 새 그룹 시작
            WHEN transaction_date - prev_expire_date > {GAP_DAYS} THEN 1  -- gap 초과시 새 그룹
            ELSE 0
        END AS is_new_group
    FROM ordered_txn
),
with_group AS (
    -- Step 3: 시퀀스 그룹 ID 계산 (cumsum of is_new_group - 1)
    SELECT
        *,
        SUM(is_new_group) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
            ROWS UNBOUNDED PRECEDING
        ) - 1 AS sequence_group_id
    FROM with_gap
),
with_seq_id AS (
    -- Step 4: 그룹 내 시퀀스 ID 계산
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id, sequence_group_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) - 1 AS sequence_id
    FROM with_group
),
with_terms AS (
    -- Step 5: before_transaction_term, before_membership_expire_term 계산
    SELECT
        *,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_txn_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_txn_date
            ELSE -1
        END AS before_transaction_term,
        CASE
            WHEN sequence_id > 0 THEN transaction_date - prev_expire_date
            WHEN sequence_group_id > 0 THEN transaction_date - prev_expire_date
            ELSE -1
        END AS before_membership_expire_term
    FROM with_seq_id
),
with_group_info AS (
    -- Step 6: 각 그룹의 마지막 트랜잭션 여부 및 다음 그룹 존재 여부 확인
    SELECT
        *,
        MAX(sequence_id) OVER (
            PARTITION BY user_id, sequence_group_id
        ) AS max_seq_in_group,
        MAX(sequence_group_id) OVER (
            PARTITION BY user_id
        ) AS max_group_for_user,
        LEAD(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS next_txn_date
    FROM with_terms
),
final AS (
    -- Step 7: is_churn 계산 (그룹 중간은 0, 마지막은 cutoff 기준 -1/1)
    SELECT
        user_id,
        payment_method_id,
        payment_plan_days,
        plan_list_price,
        actual_amount_paid,
        is_auto_renew,
        transaction_date,
        membership_expire_date,
        is_cancel,
        CAST(sequence_group_id AS BIGINT) AS sequence_group_id,
        CAST(sequence_id AS BIGINT) AS sequence_id,
        CAST(before_transaction_term AS BIGINT) AS before_transaction_term,
        CAST(before_membership_expire_term AS BIGINT) AS before_membership_expire_term,
        CAST(
            CASE
                WHEN sequence_id < max_seq_in_group THEN 0  -- 그룹 중간
                WHEN membership_expire_date + INTERVAL '{GAP_DAYS} days' > DATE '{data_end}'
                    THEN -1
                ELSE 1
            END AS BIGINT
        ) AS is_churn
    FROM with_group_info
)
SELECT * FROM final
ORDER BY user_id, {TRANSACTION_ORDER_BY};
"""


ADD_ACTUAL_PLAN_DAYS = f"""
CREATE OR REPLACE TABLE transactions_seq_temp AS
WITH with_prev_expire AS (
    SELECT
        *,
        LAG(membership_expire_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_expire_date
    FROM transactions_seq
)
SELECT
    *,
    CAST(
        CASE
            -- 유저의 첫 트랜잭션 (이전 만료일 없음)
            WHEN prev_expire_date IS NULL THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 후 트랜잭션 (갱신 전 이탈 기간 있음)
            WHEN transaction_date > prev_expire_date THEN
                membership_expire_date - transaction_date
            -- 멤버십 만료 전 트랜잭션 (연속 갱신)
            ELSE
                membership_expire_date - prev_expire_date
        END AS BIGINT
    ) AS actual_plan_days
FROM with_prev_expire;

CREATE OR REPLACE TABLE transactions_seq AS
SELECT
    user_id,
    payment_method_id,
    payment_plan_days,
    plan_list_price,
    actual_amount_paid,
    is_auto_renew,
    transaction_date,
    membership_expire_date,
    is_cancel,
    sequence_group_id,
    sequence_id,
    before_transaction_term,
    before_membership_expire_term,
    is_churn,
    actual_plan_days
FROM transactions_seq_temp
ORDER BY user_id, {TRANSACTION_ORDER_BY};

DROP TABLE IF EXISTS transactions_seq_temp;
"""

ADD_PLAN_DAYS_DIFF = """
ALTER TABLE transactions_seq ADD COLUMN plan_days_diff BIGINT;
UPDATE transactions_seq SET plan_days_diff = payment_plan_days - actual_plan_days;
"""


# ============================================================================
# engineeredFeature — anchor
# ============================================================================
def anchor_from_history_sql(cutoff: str) -> str:
    """Pin each member to the last transaction the label's history side can see.

    ``WSDMChurnLabeller.scala`` decides a member's membership expiry from the
    history side of the cutoff alone, then reads churn off the future side. The
    member is pinned to that last history transaction under the labeller's own
    ordering, and its expiry is taken as-is. No max-per-sequence, no cancel
    fix-up: a cancel that lands last simply carries its own shortened expiry,
    exactly as the Scala does. The WHERE is redundant against a correctly cut
    cohort database and fatal against anything else — which is the point.
    """

    return f"""
ALTER TABLE members ADD COLUMN last_expire_date DATE;
ALTER TABLE members ADD COLUMN last_seq_id BIGINT;
ALTER TABLE members ADD COLUMN p_tx_id BIGINT;
ALTER TABLE members ADD COLUMN pp_tx_id BIGINT;

CREATE OR REPLACE TABLE _anchor_temp AS
WITH history AS (
    SELECT
        user_id,
        transaction_date,
        membership_expire_date,
        is_cancel,
        sequence_group_id,
        sequence_id,
        {LABELLER_PLAN_SIG} AS plan_sig
    FROM transactions_seq
    WHERE transaction_date <= DATE '{cutoff}'
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY user_id
            ORDER BY {LABELLER_ORDER_REVERSED}
        ) AS rn
    FROM history
),
anchor AS (
    SELECT
        user_id,
        membership_expire_date AS last_expire_date,
        sequence_group_id AS last_seq_id,
        sequence_id AS p_tx_id
    FROM ranked
    WHERE rn = 1
),
prev_txn AS (
    -- 직전 트랜잭션 (같은 sequence_group 내에서 sequence_id - 1)
    SELECT a.user_id, t.sequence_id AS pp_tx_id
    FROM anchor a
    JOIN transactions_seq t
        ON a.user_id = t.user_id
        AND a.last_seq_id = t.sequence_group_id
        AND a.p_tx_id - 1 = t.sequence_id
    WHERE a.p_tx_id > 0
)
SELECT a.user_id, a.last_expire_date, a.last_seq_id, a.p_tx_id, p.pp_tx_id
FROM anchor a
LEFT JOIN prev_txn p ON a.user_id = p.user_id;

UPDATE members m
SET
    last_expire_date = a.last_expire_date,
    last_seq_id = a.last_seq_id,
    p_tx_id = a.p_tx_id,
    pp_tx_id = a.pp_tx_id
FROM _anchor_temp a
WHERE m.user_id = a.user_id;

DROP TABLE IF EXISTS _anchor_temp;
"""


ADD_TOTAL_HOURS = """
ALTER TABLE user_logs ADD COLUMN total_hours DOUBLE;
UPDATE user_logs SET total_hours = total_secs * 1.0 / 3600;
"""

# ============================================================================
# engineeredFeature — derived values inside their plausible ranges
# ============================================================================
# Every filter here reads a column the engineering stage produced. Excluding a
# member is commutative across these — each one only looks inside its own
# member's rows — so running them as one block after all derivation changes
# nothing against the legacy interleaving.
#
# Bounds are pipeline.py's, not the legacy defaults: a non-cancel transaction
# may extend the membership by 1..410 days, and a cancel may only shorten it.
EXCLUDE_OUT_OF_RANGE_PLAN_DAYS = exclude_users_sql(
    """
SELECT DISTINCT user_id
FROM transactions_seq
WHERE
    (is_cancel = 0 AND (actual_plan_days < 1 OR actual_plan_days > 410))
    OR
    (is_cancel = 1 AND (actual_plan_days < -410 OR actual_plan_days > 0))
""",
    SEQ_TABLES,
    temp_table="_out_of_range_actual_plan_users_temp",
)

# A cancel that pushes the expiry back before the previous transaction — or
# before the one two steps back — cannot be reconciled with the ledger.
EXCLUDE_CANCEL_BEFORE_PREV_TXN = exclude_users_sql(
    f"""
WITH with_prev AS (
    SELECT
        user_id,
        membership_expire_date,
        is_cancel,
        LAG(transaction_date) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_transaction_date
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev
WHERE is_cancel = 1
  AND prev_transaction_date IS NOT NULL
  AND membership_expire_date < prev_transaction_date
""",
    SEQ_TABLES,
    temp_table="_cancel_expire_anomaly_users_temp",
)

EXCLUDE_CANCEL_BEFORE_PREV_PREV_EXPIRE = exclude_users_sql(
    f"""
WITH with_prev_prev AS (
    SELECT
        user_id,
        membership_expire_date,
        is_cancel,
        LAG(membership_expire_date, 2) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_prev_expire_date
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev_prev
WHERE is_cancel = 1
  AND prev_prev_expire_date IS NOT NULL
  AND membership_expire_date < prev_prev_expire_date
""",
    SEQ_TABLES,
    temp_table="_cancel_prev_prev_anomaly_users_temp",
)

EXCLUDE_CONSECUTIVE_CANCELS = exclude_users_sql(
    f"""
WITH with_prev_cancel AS (
    SELECT
        user_id,
        is_cancel,
        LAG(is_cancel) OVER (
            PARTITION BY user_id
            ORDER BY {TRANSACTION_ORDER_BY}
        ) AS prev_is_cancel
    FROM transactions_seq
)
SELECT DISTINCT user_id
FROM with_prev_cancel
WHERE is_cancel = 1 AND prev_is_cancel = 1
""",
    SEQ_TABLES,
    temp_table="_consecutive_cancel_users_temp",
)


def exclude_outside_target_month_sql(target_start: str, target_end: str) -> str:
    """The last derived value under check is the anchor itself.

    The expiry implied by history has to land inside the target month. A member
    with no history transaction, or whose membership already ran past the target
    month by the cutoff, belongs to another cutoff's cohort and leaves here.
    """

    return exclude_users_sql(
        f"""
SELECT DISTINCT user_id
FROM members
WHERE last_expire_date IS NULL
   OR last_expire_date < DATE '{target_start}'
   OR last_expire_date > DATE '{target_end}'
""",
        SEQ_TABLES,
        temp_table="_outside_target_month_temp",
    )


def cutoff_contract_sql(cutoff: str, target_start: str, target_end: str) -> str:
    """The guard that keeps this file honest.

    Both transactions every payment feature reads — the anchor and the one
    before it — must sit on the history side, and every anchor expiry must land
    in the target month. If a future edit reintroduces the legacy full-history
    search, or a wrongly cut database is fed in, this step fails rather than
    quietly shipping a leaking feature table.
    """

    return f"""
WITH violations AS (
    SELECT 'anchor transaction after the cutoff in ' || count(*)::VARCHAR
           || ' members' AS violation
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.p_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'prior transaction after the cutoff in ' || count(*)::VARCHAR || ' members'
    FROM user_last_txn u
    JOIN transactions_seq t
        ON u.user_id = t.user_id
        AND u.last_seq_id = t.sequence_group_id
        AND u.pp_tx_id = t.sequence_id
    WHERE t.transaction_date > DATE '{cutoff}'
    HAVING count(*) > 0

    UNION ALL
    SELECT 'anchor expiry outside the target month in ' || count(*)::VARCHAR || ' members'
    FROM members
    WHERE last_expire_date < DATE '{target_start}'
       OR last_expire_date > DATE '{target_end}'
    HAVING count(*) > 0
)
SELECT error('cutoff contract failed: ' || string_agg(violation, '; '))
FROM violations
HAVING count(*) > 0
"""


# ============================================================================
# engineeredFeature — Phase 1: prerequisite tables
# ============================================================================
USER_LAST_TXN = """
CREATE OR REPLACE TABLE user_last_txn AS
SELECT
    m.user_id,
    m.last_expire_date,
    m.last_seq_id,
    m.p_tx_id,
    m.pp_tx_id,
    m.is_churn,
    t.transaction_date AS last_txn_date,
    t.payment_plan_days,
    t.is_cancel AS last_is_cancel,
    t.payment_method_id,
    t.is_auto_renew,
    -- cancel은 구독 시작 거래가 아니므로 직전 유효 거래(pp_tx)를 사용
    m.last_expire_date - CASE
        WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN pp.transaction_date
        ELSE t.transaction_date
    END AS membership_period,
    -- user_logs 조회 범위도 동일한 유효 거래일부터 시작
    CASE
        WHEN t.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN pp.transaction_date
        ELSE t.transaction_date
    END AS log_start_date,
    m.last_expire_date AS log_end_date
FROM members m
JOIN transactions_seq t
    ON m.user_id = t.user_id
    AND m.last_seq_id = t.sequence_group_id
    AND m.p_tx_id = t.sequence_id
LEFT JOIN transactions_seq pp
    ON m.user_id = pp.user_id
    AND m.last_seq_id = pp.sequence_group_id
    AND m.pp_tx_id = pp.sequence_id
WHERE m.last_expire_date IS NOT NULL
"""

USER_MEMBERSHIP_HISTORY = """
CREATE OR REPLACE TABLE user_membership_history AS
SELECT
    m.user_id,
    m.last_seq_id,

    -- tx_seq_length: p_tx_id 이전 트랜잭션 수
    (SELECT COUNT(*)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS tx_seq_length,

    -- cancel_exist: p_tx_id 이전 트랜잭션들 중 cancel 존재 여부
    (SELECT COALESCE(MAX(CASE WHEN t2.is_cancel = 1 THEN 1 ELSE 0 END), 0)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS cancel_exist,

    -- membership_duration: 시퀀스 시작 ~ p_tx_id 직전 트랜잭션의 expire까지 (days)
    (SELECT MAX(t2.membership_expire_date) - MIN(t2.transaction_date)
     FROM transactions_seq t2
     WHERE t2.user_id = m.user_id
       AND t2.sequence_group_id = m.last_seq_id
       AND t2.sequence_id < m.p_tx_id) AS membership_duration,

    -- had_churn: 이전에 churn한 적 있는지
    CASE WHEN m.last_seq_id > 0 THEN 1 ELSE 0 END AS had_churn

FROM members m
WHERE m.last_expire_date IS NOT NULL
"""

USER_LOGS_FILTERED = """
CREATE OR REPLACE TABLE user_logs_filtered AS
SELECT
    ul.user_id,
    ul.date,
    ul.num_25,
    ul.num_50,
    ul.num_75,
    ul.num_985,
    ul.num_100,
    ul.num_unq,
    ul.total_secs,
    -- total_hours 계산 (secs -> hours)
    ul.total_secs / 3600.0 AS total_hours,
    -- 멤버십 만료일 기준 역산 일수
    ult.log_end_date - ul.date AS days_before_expire,
    ult.membership_period
FROM user_logs ul
JOIN user_last_txn ult ON ul.user_id = ult.user_id
WHERE ul.date >= ult.log_start_date
  AND ul.date < ult.log_end_date
"""

# ============================================================================
# engineeredFeature — Phase 2
# ============================================================================
USER_LOGS_FEATURES = """
CREATE OR REPLACE TABLE user_logs_features AS
WITH
-- 기본 평균 피처
basic_avg AS (
    SELECT
        user_id,
        membership_period,
        SUM(num_25) * 1.0 / NULLIF(membership_period, 0) AS num_25_avg,
        SUM(num_50) * 1.0 / NULLIF(membership_period, 0) AS num_50_avg,
        SUM(num_75) * 1.0 / NULLIF(membership_period, 0) AS num_75_avg,
        SUM(num_985) * 1.0 / NULLIF(membership_period, 0) AS num_985_avg,
        SUM(num_100) * 1.0 / NULLIF(membership_period, 0) AS num_100_avg,
        SUM(num_unq) * 1.0 / NULLIF(membership_period, 0) AS num_unq_avg,
        SUM(total_secs) / 3600.0 / NULLIF(membership_period, 0) AS total_hours_avg
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),

-- 접속 텀: 양쪽 경계 텀 포함
user_log_bounds AS (
    SELECT
        user_id,
        MIN(date) AS first_log_date,
        MAX(date) AS last_log_date
    FROM user_logs_filtered
    GROUP BY user_id
),
log_gaps_inner AS (
    SELECT
        user_id,
        date - LAG(date) OVER (PARTITION BY user_id ORDER BY date) AS gap_days
    FROM user_logs_filtered
),
log_gaps_all AS (
    SELECT user_id, gap_days
    FROM log_gaps_inner
    WHERE gap_days IS NOT NULL
    UNION ALL
    -- 경계 gap: log_start_date → 첫 로그
    SELECT
        b.user_id,
        b.first_log_date - ult.log_start_date AS gap_days
    FROM user_log_bounds b
    JOIN user_last_txn ult ON b.user_id = ult.user_id
    UNION ALL
    -- 경계 gap: 마지막 로그 → log_end_date
    SELECT
        b.user_id,
        ult.log_end_date - b.last_log_date AS gap_days
    FROM user_log_bounds b
    JOIN user_last_txn ult ON b.user_id = ult.user_id
),
log_term AS (
    SELECT
        user_id,
        MIN(gap_days) / 30.0 AS log_term_min,
        MAX(gap_days) / 30.0 AS log_term_max,
        AVG(gap_days) / 30.0 AS log_term_avg,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY gap_days) / 30.0 AS log_term_median
    FROM log_gaps_all
    GROUP BY user_id
),

-- 로그가 없는 유저의 log_term: membership_period 전체
no_log_term AS (
    SELECT
        ult.user_id,
        ult.membership_period / 30.0 AS log_term_min,
        ult.membership_period / 30.0 AS log_term_max,
        ult.membership_period / 30.0 AS log_term_avg,
        ult.membership_period / 30.0 AS log_term_median
    FROM user_last_txn ult
    WHERE ult.user_id NOT IN (SELECT DISTINCT user_id FROM user_logs_filtered)
),

-- 접속 비율
log_ratio AS (
    SELECT
        user_id,
        COUNT(DISTINCT date) * 1.0 / NULLIF(membership_period, 0) AS log_days_ratio
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),

-- 주중/주말 비율
weekly_stats AS (
    SELECT
        user_id,
        DATE_TRUNC('week', date) AS week_start,
        SUM(CASE WHEN DAYOFWEEK(date) BETWEEN 1 AND 5 THEN total_hours ELSE 0 END) AS weekday_hours,
        SUM(total_hours) AS week_total_hours
    FROM user_logs_filtered
    GROUP BY user_id, DATE_TRUNC('week', date)
),
week_day AS (
    SELECT
        user_id,
        AVG(CASE WHEN week_total_hours > 0 THEN weekday_hours / week_total_hours ELSE NULL END) AS week_day_ratio
    FROM weekly_stats
    GROUP BY user_id
),

-- 청취 가속도 (분모에 1e-7 추가)
first_last AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire > membership_period - 7
                 THEN total_hours ELSE 0 END) AS first_week_hours,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7
                 THEN total_hours ELSE 0 END) AS last_week_hours
    FROM user_logs_filtered
    GROUP BY user_id, membership_period
),
log_acceleration AS (
    SELECT
        user_id,
        last_week_hours / (first_week_hours + last_week_hours + 1e-7) AS log_acc
    FROM first_last
),

-- 최대 대비 비율: 만료일에 정렬된 7일 bucket
weekly_hours AS (
    SELECT
        user_id,
        FLOOR((days_before_expire - 1) / 7.0) AS week_index,
        SUM(total_hours) AS week_hours
    FROM user_logs_filtered
    WHERE days_before_expire >= 1
    GROUP BY user_id, FLOOR((days_before_expire - 1) / 7.0)
),
max_week AS (
    SELECT
        user_id,
        MAX(week_hours) AS max_week_hours
    FROM weekly_hours
    GROUP BY user_id
),
last_week_hours_cte AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS last_week_hours
    FROM user_logs_filtered
    GROUP BY user_id
),
max_ratio_calc AS (
    SELECT
        mw.user_id,
        CASE
            WHEN mw.max_week_hours > 0
                THEN LEAST(lw.last_week_hours / mw.max_week_hours, 1.0)
            ELSE 0
        END AS max_ratio
    FROM max_week mw
    JOIN last_week_hours_cte lw ON mw.user_id = lw.user_id
),

-- 주간 표준편차
log_std_calc AS (
    SELECT
        user_id,
        COALESCE(STDDEV_SAMP(week_hours), 0) AS log_std
    FROM weekly_hours
    GROUP BY user_id
),

-- 만료 전 주별 청취량
weekly_buckets AS (
    SELECT
        user_id,
        SUM(CASE WHEN days_before_expire BETWEEN 1 AND 7 THEN total_hours ELSE 0 END) AS week_1,
        SUM(CASE WHEN days_before_expire BETWEEN 8 AND 14 THEN total_hours ELSE 0 END) AS week_2,
        SUM(CASE WHEN days_before_expire BETWEEN 15 AND 21 THEN total_hours ELSE 0 END) AS week_3,
        SUM(CASE WHEN days_before_expire BETWEEN 22 AND 28 THEN total_hours ELSE 0 END) AS week_4
    FROM user_logs_filtered
    GROUP BY user_id
),

-- 청취 비율
play_ratio AS (
    SELECT
        user_id,
        SUM(num_25) * 1.0 / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_25_ratio,
        SUM(num_100) * 1.0 / NULLIF(SUM(num_25 + num_50 + num_75 + num_985 + num_100), 0) AS num_100_ratio
    FROM user_logs_filtered
    GROUP BY user_id
)

-- 최종: user_last_txn을 base로 모든 유저 포함, 로그 없으면 0
SELECT
    ult.user_id,
    COALESCE(ba.num_25_avg, 0) AS num_25_avg,
    COALESCE(ba.num_50_avg, 0) AS num_50_avg,
    COALESCE(ba.num_75_avg, 0) AS num_75_avg,
    COALESCE(ba.num_985_avg, 0) AS num_985_avg,
    COALESCE(ba.num_100_avg, 0) AS num_100_avg,
    COALESCE(ba.num_unq_avg, 0) AS num_unq_avg,
    COALESCE(ba.total_hours_avg, 0) AS total_hours_avg,
    COALESCE(lt.log_term_min, nlt.log_term_min) AS log_term_min,
    COALESCE(lt.log_term_max, nlt.log_term_max) AS log_term_max,
    COALESCE(lt.log_term_avg, nlt.log_term_avg) AS log_term_avg,
    COALESCE(lt.log_term_median, nlt.log_term_median) AS log_term_median,
    COALESCE(lr.log_days_ratio, 0) AS log_days_ratio,
    COALESCE(wd.week_day_ratio, 0) AS week_day_ratio,
    COALESCE(la.log_acc, 0) AS log_acc,
    COALESCE(mr.max_ratio, 0) AS max_ratio,
    COALESCE(ls.log_std, 0) AS log_std,
    COALESCE(wb.week_1, 0) AS week_1,
    COALESCE(wb.week_2, 0) AS week_2,
    COALESCE(wb.week_3, 0) AS week_3,
    COALESCE(wb.week_4, 0) AS week_4,
    COALESCE(pr.num_25_ratio, 0) AS num_25_ratio,
    COALESCE(pr.num_100_ratio, 0) AS num_100_ratio
FROM user_last_txn ult
LEFT JOIN basic_avg ba ON ult.user_id = ba.user_id
LEFT JOIN log_term lt ON ult.user_id = lt.user_id
LEFT JOIN no_log_term nlt ON ult.user_id = nlt.user_id
LEFT JOIN log_ratio lr ON ult.user_id = lr.user_id
LEFT JOIN week_day wd ON ult.user_id = wd.user_id
LEFT JOIN log_acceleration la ON ult.user_id = la.user_id
LEFT JOIN max_ratio_calc mr ON ult.user_id = mr.user_id
LEFT JOIN log_std_calc ls ON ult.user_id = ls.user_id
LEFT JOIN weekly_buckets wb ON ult.user_id = wb.user_id
LEFT JOIN play_ratio pr ON ult.user_id = pr.user_id
"""

TRANSACTIONS_FEATURES = """
CREATE OR REPLACE TABLE transactions_features AS
SELECT
    ult.user_id,
    -- payment_plan_months: p_tx가 cancel이면 pp_tx의 payment_plan_days 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.payment_plan_days IS NOT NULL
        THEN pp.payment_plan_days / 30.0
        ELSE ult.payment_plan_days / 30.0
    END AS payment_plan_months,
    ult.last_is_cancel,
    -- last_is_auto_renew: p_tx가 cancel이면 pp_tx의 is_auto_renew 사용
    CASE
        WHEN ult.last_is_cancel = 1 AND pp.is_auto_renew IS NOT NULL
        THEN pp.is_auto_renew
        ELSE ult.is_auto_renew
    END AS last_is_auto_renew,
    ult.payment_method_id,
    -- membership_months: days -> months
    COALESCE(umh.membership_duration, 0) / 30.0 AS membership_months,
    COALESCE(umh.tx_seq_length, 0) AS tx_seq_length,
    COALESCE(umh.cancel_exist, 0) AS cancel_exist,
    umh.had_churn
FROM user_last_txn ult
LEFT JOIN user_membership_history umh ON ult.user_id = umh.user_id
LEFT JOIN transactions_seq pp
    ON ult.user_id = pp.user_id
    AND ult.last_seq_id = pp.sequence_group_id
    AND ult.pp_tx_id = pp.sequence_id
"""

MEMBERS_FEATURES = """
CREATE OR REPLACE TABLE members_features AS
SELECT
    m.user_id,
    -- registration_dur: last_expire_date로부터 가입일까지의 개월 수
    GREATEST((m.last_expire_date - m.registration_init_time) / 30.0, 0) AS registration_dur,
    -- actual_plan_months: p_tx cancel 여부에 따라 다르게 계산
    CASE
        WHEN p.is_cancel = 0
            THEN (p.membership_expire_date - p.transaction_date) / 30.0
        WHEN p.is_cancel = 1 AND pp.transaction_date IS NOT NULL
            THEN (p.membership_expire_date - pp.transaction_date) / 30.0
        ELSE (p.membership_expire_date - p.transaction_date) / 30.0
    END AS actual_plan_months
FROM members m
JOIN transactions_seq p
    ON m.user_id = p.user_id
    AND m.last_seq_id = p.sequence_group_id
    AND m.p_tx_id = p.sequence_id
LEFT JOIN transactions_seq pp
    ON m.user_id = pp.user_id
    AND m.last_seq_id = pp.sequence_group_id
    AND m.pp_tx_id = pp.sequence_id
WHERE m.last_expire_date IS NOT NULL
"""

# ============================================================================
# engineeredFeature — Phase 3
# ============================================================================
ML_FEATURES = """
CREATE OR REPLACE TABLE ml_features AS
SELECT
    m.user_id,
    m.is_churn,

    -- user_logs 기반 (22개)
    ul.num_25_avg,
    ul.num_50_avg,
    ul.num_75_avg,
    ul.num_985_avg,
    ul.num_100_avg,
    ul.num_unq_avg,
    ul.total_hours_avg,
    ul.log_term_min,
    ul.log_term_max,
    ul.log_term_avg,
    ul.log_term_median,
    ul.log_days_ratio,
    ul.week_day_ratio,
    ul.log_acc,
    ul.max_ratio,
    ul.log_std,
    ul.week_1,
    ul.week_2,
    ul.week_3,
    ul.week_4,
    ul.num_25_ratio,
    ul.num_100_ratio,

    -- transactions 기반 (8개)
    tx.payment_plan_months,
    tx.last_is_cancel,
    tx.last_is_auto_renew,
    tx.payment_method_id,
    tx.membership_months,
    tx.tx_seq_length,
    tx.cancel_exist,
    tx.had_churn,

    -- members 기반 (2개)
    mem.registration_dur,
    mem.actual_plan_months

FROM members m
LEFT JOIN user_logs_features ul ON m.user_id = ul.user_id
LEFT JOIN transactions_features tx ON m.user_id = tx.user_id
LEFT JOIN members_features mem ON m.user_id = mem.user_id
WHERE m.last_expire_date IS NOT NULL
"""

# ============================================================================
# engineeredFeature — the legacy validate_ml_features contract, kept intact
# ============================================================================
EXPECTED_ML_FEATURE_COLUMNS = (
    "user_id",
    "is_churn",
    "num_25_avg",
    "num_50_avg",
    "num_75_avg",
    "num_985_avg",
    "num_100_avg",
    "num_unq_avg",
    "total_hours_avg",
    "log_term_min",
    "log_term_max",
    "log_term_avg",
    "log_term_median",
    "log_days_ratio",
    "week_day_ratio",
    "log_acc",
    "max_ratio",
    "log_std",
    "week_1",
    "week_2",
    "week_3",
    "week_4",
    "num_25_ratio",
    "num_100_ratio",
    "payment_plan_months",
    "last_is_cancel",
    "last_is_auto_renew",
    "payment_method_id",
    "membership_months",
    "tx_seq_length",
    "cancel_exist",
    "had_churn",
    "registration_dur",
    "actual_plan_months",
)

RATIO_FEATURE_COLUMNS = (
    "log_days_ratio",
    "week_day_ratio",
    "log_acc",
    "max_ratio",
    "num_25_ratio",
    "num_100_ratio",
)

BINARY_FEATURE_COLUMNS = (
    "is_churn",
    "last_is_cancel",
    "last_is_auto_renew",
    "cancel_exist",
    "had_churn",
)

NONNEGATIVE_FEATURE_COLUMNS = (
    "num_25_avg",
    "num_50_avg",
    "num_75_avg",
    "num_985_avg",
    "num_100_avg",
    "num_unq_avg",
    "total_hours_avg",
    "log_term_min",
    "log_term_max",
    "log_term_avg",
    "log_term_median",
    "log_std",
    "week_1",
    "week_2",
    "week_3",
    "week_4",
    "payment_plan_months",
    "payment_method_id",
    # membership_months is checked separately: see MEMBERSHIP_MONTHS_CHECK
    "tx_seq_length",
    "registration_dur",
    "actual_plan_months",
)


# membership_months is the one feature allowed below zero. It measures
# MAX(expiry) - MIN(transaction date) over the transactions preceding the anchor
# in its subscription run, and a cancel can roll the expiry back past the first
# transaction of that run, which makes the span negative. That is a faithful
# reading of the ledger, not a corruption, so it stays — but only where such a
# cancel actually exists. Anything else going negative is a real defect and this
# check still catches it. The legacy cohort never saw the case; widening to the
# competition's cohort surfaced it in one member.
MEMBERSHIP_MONTHS_CHECK = """
        SELECT 'membership_months below 0 without a preceding cancel in '
               || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE membership_months < 0 AND cancel_exist = 0
        HAVING count(*) > 0
"""


def value_contract_sql(
    table: str = "ml_features",
    *,
    columns: tuple[str, ...] = EXPECTED_ML_FEATURE_COLUMNS,
    ratios: tuple[str, ...] = RATIO_FEATURE_COLUMNS,
    binaries: tuple[str, ...] = BINARY_FEATURE_COLUMNS,
    nonnegatives: tuple[str, ...] = NONNEGATIVE_FEATURE_COLUMNS,
    extra_checks: tuple[str, ...] = (),
) -> str:
    """Build the guard that reproduces ``validate_ml_features``.

    Row count, one-row-per-user grain and NULL freedom are asserted by
    :meth:`FeatureEngineer.expect`; this covers the three checks that need SQL
    of their own — exact column order, finite floats, and per-column value
    ranges. Each check contributes at most one row, and ``error()`` fires only
    when at least one of them did. The column tuples are parameters so the
    extended table can be held to the same contract with its own schema.
    """

    expected = ", ".join(f"'{column}'" for column in columns)
    checks = [
        f"""
        SELECT 'schema mismatch, found ' || list(column_name ORDER BY column_index)::VARCHAR
               AS violation
        FROM duckdb_columns()
        WHERE table_name = '{table}'
        HAVING list(column_name ORDER BY column_index) <> [{expected}]
        """
    ]
    checks += [
        f"""
        SELECT '{column} non-finite in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE NOT isfinite({column}) HAVING count(*) > 0
        """
        for column in columns
    ]
    checks += [
        f"""
        SELECT '{column} outside [0, 1] in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 OR {column} > 1 HAVING count(*) > 0
        """
        for column in ratios
    ]
    checks += [
        f"""
        SELECT '{column} outside {{0, 1}} in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} NOT IN (0, 1) HAVING count(*) > 0
        """
        for column in binaries
    ]
    checks += [
        f"""
        SELECT '{column} below 0 in ' || count(*)::VARCHAR || ' rows' AS violation
        FROM {table} WHERE {column} < 0 HAVING count(*) > 0
        """
        for column in nonnegatives
    ]
    checks += list(extra_checks)
    violations = "\n        UNION ALL".join(checks)
    return f"""
    WITH violations AS ({violations})
    SELECT error('{table} value contract failed: ' || string_agg(violation, '; '))
    FROM violations
    HAVING count(*) > 0
    """


# ============================================================================
# sequential — the transaction sequences and their per-member features
# ============================================================================
# A separate database for sequence analysis, rebuilt from the engineeredFeature
# cohort so the two agree member for member: the engineeredFeature database
# keeps the final cohort's raw transactions, and sequence construction is a
# pure per-member function of them, so rebuilding reproduces exactly the runs
# the feature chain derived and then dropped before export.
#
# The 13 per-member features are the arithmetic the extension used to hold
# back — plan_days_diff and the before_*_term columns. Under the legacy anchor
# those could sit on the label side of the cutoff; here every one of them is
# computed from transactions on or before the cutoff (the sequence table holds
# nothing else), so they enter — through the value contract below — instead of
# waiting on an audit the anchor correction already performed.
#
# The first transaction of a member's history carries -1 sentinels in the term
# columns. A genuine expiry term of -1 — a renewal one day before expiry — is
# common, so the aggregates exclude the sentinel row by position
# (sequence_group_id = 0 AND sequence_id = 0), never by value.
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

# The sequence table belongs to the sequential database; the feature database
# ships without it.
DROP_TRANSACTIONS_SEQ = "DROP TABLE transactions_seq;"

# Everything the sequential database does not carry. members, train and
# msno_map stay: the anchor columns and the labels are what a sequence
# analysis is read against.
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


# ============================================================================
# engineeredFeature.extended — 34 + 12 restored + 13 sequential
# ============================================================================
# The first study compressed the raw data into 34 engineered features because a
# linear model needs scaled, complete, monotone inputs. A forest does not, so
# the 12 columns it could not take come back, and the 13 sequential features
# join them from the sequential database. Everything is read from the history
# side of the cutoff only, and the anchor's own price falls back through a
# cancel exactly as the legacy payment features do.
#
#   registered_via       registration channel; churn 2.67%..10.98% across codes
#   city                 city code; churn 3.19%..6.35%
#   bd / bd_missing      age, 59% of it unusable; 15-24y 8.59% vs 45-59y 3.73%
#   gender / gender_missing   2 is the retyped "not recorded male/female" bucket
#   plan_list_price      list price of the anchored plan; a 0 price churns 71.5%
#   is_free_plan         that 0-price case as its own flag
#   actual_amount_paid   what was actually charged
#   discount_amount      list price minus charged
#   sequence_group_count subscription runs so far; 1 run 4.02% -> 5 runs 15.09%
#   total_tx_count       transactions so far, across every run
#
# (The churn rates above were measured on the February cohort's raw-based build;
# they are context, not contracts.)
#
# The sequence table here is the sequential database's: it holds only
# transactions on or before the cutoff by construction, which is why the
# legacy history WHERE is gone.
def extended_features_sql(tag: str) -> str:
    """Widen ml_features to 59 columns, reading the sequential database."""

    return reading_sequential(
        tag,
        """
CREATE OR REPLACE TABLE ml_features_extra AS
WITH tx_history AS (
    SELECT
        user_id,
        CAST(max(sequence_group_id) + 1 AS BIGINT) AS sequence_group_count,
        CAST(count(*) AS BIGINT) AS total_tx_count
    FROM seq_src.transactions_seq
    GROUP BY user_id
),
priced AS (
    SELECT
        ult.user_id,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.plan_list_price IS NOT NULL
            THEN pp.plan_list_price ELSE p.plan_list_price
        END AS plan_list_price,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.actual_amount_paid IS NOT NULL
            THEN pp.actual_amount_paid ELSE p.actual_amount_paid
        END AS actual_amount_paid
    FROM user_last_txn ult
    JOIN seq_src.transactions_seq p
        ON ult.user_id = p.user_id
        AND ult.last_seq_id = p.sequence_group_id
        AND ult.p_tx_id = p.sequence_id
    LEFT JOIN seq_src.transactions_seq pp
        ON ult.user_id = pp.user_id
        AND ult.last_seq_id = pp.sequence_group_id
        AND ult.pp_tx_id = pp.sequence_id
)
SELECT
    m.user_id,
    m.city,
    m.registered_via,
    m.gender,
    -- the retyped encoding is 0 male / 1 female / 2 else; 2 covers both a
    -- recorded NULL and a member no gender was ever recorded for
    CASE WHEN m.gender = 2 THEN 1 ELSE 0 END AS gender_missing,
    -- bd carries values from -7168 to 2016; anything outside a plausible age
    -- becomes 0 and raises its flag rather than dragging a split point with it
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE 0 END AS bd,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS bd_missing,
    COALESCE(pr.plan_list_price, 0) AS plan_list_price,
    COALESCE(pr.actual_amount_paid, 0) AS actual_amount_paid,
    COALESCE(pr.plan_list_price, 0) - COALESCE(pr.actual_amount_paid, 0) AS discount_amount,
    CASE WHEN COALESCE(pr.plan_list_price, 0) = 0 THEN 1 ELSE 0 END AS is_free_plan,
    COALESCE(th.sequence_group_count, 0) AS sequence_group_count,
    COALESCE(th.total_tx_count, 0) AS total_tx_count
FROM members m
LEFT JOIN priced pr ON m.user_id = pr.user_id
LEFT JOIN tx_history th ON m.user_id = th.user_id;

CREATE OR REPLACE TABLE ml_features_widened AS
SELECT f.*, x.* EXCLUDE (user_id), s.* EXCLUDE (user_id)
FROM ml_features f
JOIN ml_features_extra x USING (user_id)
JOIN seq_src.seq_features s USING (user_id);

DROP TABLE ml_features;
ALTER TABLE ml_features_widened RENAME TO ml_features;
DROP TABLE IF EXISTS ml_features_extra;
""",
    )


EXTENDED_ONLY_COLUMNS = (
    "city",
    "registered_via",
    "gender",
    "gender_missing",
    "bd",
    "bd_missing",
    "plan_list_price",
    "actual_amount_paid",
    "discount_amount",
    "is_free_plan",
    "sequence_group_count",
    "total_tx_count",
)
EXPECTED_EXTENDED_COLUMNS = (
    EXPECTED_ML_FEATURE_COLUMNS + EXTENDED_ONLY_COLUMNS + SEQ_FEATURE_COLUMNS
)
EXTENDED_BINARY_COLUMNS = BINARY_FEATURE_COLUMNS + ("gender_missing", "bd_missing", "is_free_plan")
# gender is 0/1/2 under the retyped encoding, so it joins the non-negative set;
# discount_amount may be negative when a member overpays, so it does not, and
# neither do the sequential term and diff columns — their ranges are held by
# SEQ_FEATURES_CONTRACT before they ever reach this table.
EXTENDED_NONNEGATIVE_COLUMNS = NONNEGATIVE_FEATURE_COLUMNS + (
    "city",
    "registered_via",
    "gender",
    "bd",
    "plan_list_price",
    "actual_amount_paid",
    "sequence_group_count",
    "total_tx_count",
    "cancel_count",
    "seq_len_mean",
    "seq_len_max",
)


# ============================================================================
# The chains
# ============================================================================
# ``preserve_order=False`` throughout: nothing downstream reads insertion order
# — every consumer groups by user_id or windows with an explicit ORDER BY — so
# it only buys memory on the hundred-million-row scans.
#
# It does not explain the last digits of the DOUBLE features either. Summing
# doubles across eight threads is not reproducible: running the legacy module
# twice, unchanged, moves those columns by ~2e-14. Compare feature parity with
# a tolerance, never bit-for-bit.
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
    .sql(
        FILTER_RETYPED_TO_USABLE,
        desc="keep members with a transaction and a log; the map keeps the whole domain",
    )
    .sql(
        RETYPED_DOMAIN_CONTRACT,
        desc="members, transactions and user_logs must now share one member set",
    )
    .expect("msno_map", key="msno", nulls=0)
    .expect("members", key="msno")
    .expect("churn", key="msno")
    .summary(desc="the decoded database against the raw tables it came from")
)

retypedDB = rawDB.export(
    db_path=RETYPED_DB,
    overwrite=True,
    desc="the decoded database, restricted to members any study can use",
)

for cohort_cutoff, cohort_column, cohort_tag in COHORTS:
    cohortDB = (
        FeatureEngineer(db_path=RETYPED_DB)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{cohort_tag}.cohort.build.duckdb",
            overwrite=True,
            baseline=False,
            threads=THREADS,
            memory_limit=MEMORY_LIMIT,
            temp_directory=SPILL_DIR,
            preserve_order=False,
            desc=f"cut the decoded database down to the {cohort_cutoff} cutoff",
        )
        .sql(
            cohort_sql(cohort_cutoff, cohort_column),
            desc=f"stop the data at {cohort_cutoff} and fold the label in",
        )
        .sql(
            cohort_contract(cohort_cutoff, cohort_column),
            desc="nothing past the cutoff survived the cut",
        )
        .table_summary(
            ("members", "transactions", "user_logs"),
            desc=f"the {cohort_cutoff} cohort",
        )
        .export(
            db_path=cohort_db(cohort_tag),
            overwrite=True,
            desc="write the cohort database",
        )
    )

for cutoff, target_start, target_end, label_column, tag in FEATURE_COHORTS:
    engineeredFeatureDB = (
        FeatureEngineer(db_path=cohort_db(tag))
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.engineeredFeature.build.duckdb",
            overwrite=True,
            baseline=False,
            threads=THREADS,
            memory_limit=MEMORY_LIMIT,
            temp_directory=SPILL_DIR,
            preserve_order=False,
            desc=f"work on a disposable copy of the {cutoff} cohort database",
        )
        # ---- featureValidated: cohort membership --------------------------
        .sql(
            FILTER_TO_LABELLED_COHORT,
            desc="keep the members this cutoff's snapshot labels",
        )
        .sql(
            BUILD_TRAIN,
            desc="every cutoff's label side by side, from the retyped database read-only",
        )
        .sql(
            train_label_contract(label_column),
            desc="the cohort label and the retyped label must be the same label",
        )
        .sql(
            RENAME_TO_LEGACY_SCHEMA,
            desc="churn to is_churn and msno to user_id, the names the legacy formulas use",
        )
        .set(desc="baseline the chain on the cohort tables, before any filter runs")
        # ---- featureValidated: observed values ----------------------------
        .sql(
            FILTER_COMMON_USERS,
            desc="drop members whose first transaction or log falls after this cutoff",
        )
        .sql(
            EXCLUDE_UNDESCRIBED_MEMBERS,
            desc="drop members members_v3 never described; registration_dur needs a date",
        )
        .sql(
            EXCLUDE_DUPLICATE_TRANSACTIONS,
            desc="drop members with two non-cancel transactions on one day",
        )
        .sql(
            NULLIFY_TOTAL_SECS,
            desc="listening totals outside [0, 86400] seconds are corrupt readings",
        )
        .sql(
            EXCLUDE_NULL_TOTAL_SECS,
            desc="drop members carrying an unusable listening total",
        )
        .sql(
            EXCLUDE_OUT_OF_RANGE_EXPIRY,
            desc="drop members whose membership expires outside 2015-2017",
        )
        .sql(
            common_users_sql(COHORT_TABLES),
            desc="the observed-value filters must have landed on all four tables together",
        )
        .export(
            db_path=stage_db("raw-feature", tag),
            overwrite=True,
            desc="checkpoint: the cohort with observed values validated, nothing derived",
        )
        # ---- featureEngineered --------------------------------------------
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
            anchor_from_history_sql(cutoff),
            desc="pin each member to the last transaction the label's history side can see",
        )
        .sql(
            ADD_TOTAL_HOURS,
            desc="listening seconds to hours",
        )
        # ---- engineeredFeature: derived-value validation ------------------
        .sql(
            EXCLUDE_OUT_OF_RANGE_PLAN_DAYS,
            desc="a renewal must extend 1-410 days and a cancel may only shorten",
        )
        .sql(
            EXCLUDE_CANCEL_BEFORE_PREV_TXN,
            desc="drop cancels that expire before the transaction preceding them",
        )
        .sql(
            EXCLUDE_CANCEL_BEFORE_PREV_PREV_EXPIRE,
            desc="drop cancels that expire before the expiry two transactions back",
        )
        .sql(
            EXCLUDE_CONSECUTIVE_CANCELS,
            desc="drop members with two cancels in a row",
        )
        .sql(
            exclude_outside_target_month_sql(target_start, target_end),
            desc=f"keep only members whose history-implied expiry lands in {target_start[:7]}",
        )
        .sql(
            common_users_sql(SEQ_TABLES),
            desc="the derived-value filters must have landed on all five tables together",
        )
        # ---- engineeredFeature: the 34 statistical features ---------------
        .sql(
            USER_LAST_TXN,
            desc="last effective transaction per member; cancels fall back to the prior paid one",
        )
        .expect("user_last_txn", key="user_id", reference_table="members")
        .sql(
            cutoff_contract_sql(cutoff, target_start, target_end),
            desc="no transaction the label depends on may reach a feature",
        )
        .sql(
            USER_MEMBERSHIP_HISTORY,
            desc="summarise the transactions preceding the last one in the same sequence",
        )
        .expect("user_membership_history", key="user_id", reference_table="members")
        .sql(
            USER_LOGS_FILTERED,
            desc="keep only listening logs inside the final membership window",
        )
        .sql(
            USER_LOGS_FEATURES,
            desc="22 listening features; members without logs fall back to zeros and the full period",
        )
        .expect("user_logs_features", columns=23, key="user_id", reference_table="members")
        .sql(
            TRANSACTIONS_FEATURES,
            desc="8 payment features, reading through a cancel to the transaction it cancelled",
        )
        .expect("transactions_features", columns=9, key="user_id", reference_table="members")
        .sql(
            MEMBERS_FEATURES,
            desc="2 tenure features in months",
        )
        .expect("members_features", columns=3, key="user_id", reference_table="members")
        .sql(
            ML_FEATURES,
            desc="join the three feature families onto the member grain",
        )
        .expect(
            "ml_features",
            columns=len(EXPECTED_ML_FEATURE_COLUMNS),
            nulls=0,
            key="user_id",
            reference_table="members",
        )
        .sql(
            value_contract_sql(extra_checks=(MEMBERSHIP_MONTHS_CHECK.format(table="ml_features"),)),
            desc="enforce the legacy schema, finiteness and value-range contract",
        )
        .summary(desc="the whole database set against the cohort tables it started from")
        .table_summary(("ml_features",), desc="the feature table, legacy's 34 columns")
        .sql(
            DROP_TRANSACTIONS_SEQ,
            desc="the sequence table ships in the sequential database instead",
        )
        .export(
            feature_parquet(tag),
            table="ml_features",
            overwrite=True,
            desc="write the feature table for training",
        )
        .export(
            db_path=stage_db("engineeredFeature", tag),
            overwrite=True,
            desc="the engineered features; the build copy goes away with the chain",
        )
    )

    # ---- sequential: a separate database for sequence analysis ------------
    # Rebuilt from the engineeredFeature cohort's raw transactions, so the run
    # ids reproduce exactly what the feature chain derived and then dropped.
    sequentialDB = (
        FeatureEngineer(db_path=stage_db("engineeredFeature", tag))
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.sequential.build.duckdb",
            overwrite=True,
            baseline=False,
            threads=THREADS,
            memory_limit=MEMORY_LIMIT,
            temp_directory=SPILL_DIR,
            preserve_order=False,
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
            desc="only the sequences, their features, the members and the labels ship here",
        )
        .table_summary(("transactions_seq", "seq_features"), desc="the sequential database")
        .export(
            db_path=stage_db("sequential", tag),
            overwrite=True,
            desc="write the sequential database",
        )
    )

    # ---- engineeredFeature.extended ----------------------------------------
    extendedDB = (
        FeatureEngineer(db_path=stage_db("engineeredFeature", tag))
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.extended.build.duckdb",
            overwrite=True,
            baseline=False,
            threads=THREADS,
            memory_limit=MEMORY_LIMIT,
            temp_directory=SPILL_DIR,
            preserve_order=False,
            desc=f"widen the {cutoff} engineered features",
        )
        .sql(
            extended_features_sql(tag),
            desc="widen to 59 columns: the 12 restored plus the 13 sequential",
        )
        .expect(
            "ml_features",
            columns=len(EXPECTED_EXTENDED_COLUMNS),
            nulls=0,
            key="user_id",
            reference_table="members",
        )
        .sql(
            value_contract_sql(
                columns=EXPECTED_EXTENDED_COLUMNS,
                binaries=EXTENDED_BINARY_COLUMNS,
                nonnegatives=EXTENDED_NONNEGATIVE_COLUMNS,
                extra_checks=(MEMBERSHIP_MONTHS_CHECK.format(table="ml_features"),),
            ),
            desc="hold the extended table to the same contract with its own schema",
        )
        .table_summary(("ml_features",), desc="the extended feature table")
        .export(
            feature_parquet(tag, extended=True),
            table="ml_features",
            overwrite=True,
            desc="write the extended feature table for training",
        )
        .export(
            db_path=stage_db("engineeredFeature.extended", tag),
            overwrite=True,
            desc="write the extended database out; the build copy goes away with the chain",
        )
    )
