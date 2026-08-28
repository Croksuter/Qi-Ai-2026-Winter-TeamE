"""retyped — the decoded raw data, restricted to members any study can use.

Integer ids (via the msnoMap database, attached read-only), ``yyyymmdd``
integers decoded to DATE, gender as 0/1/2, both snapshots of each table
concatenated, and one churn column per competition cutoff. The tables keep only
members with at least one transaction and at least one listening log — a member
missing either can never reach a feature table, and every study downstream
would drop them anyway, so they leave here once instead of being carried
through every copy. The id mapping itself stays in msnoMap, whole.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, WORK_DIR, as_date, common_users_sql

ASSERT_SUBMISSION_MARCH_IS_THE_FEBRUARY_CUTOFF = """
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
"""

# One row per msno in the domain. A member with no members_v3 record keeps NULL
# attributes and gender 2, which is the same "not one of male/female" bucket the
# recorded NULLs fall into.
BUILD_MEMBERS = f"""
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
FROM map_src.msno_map map
LEFT JOIN raw_src.members_v3 v ON map.msno_original = v.msno;
"""

# Both snapshots concatenated under the plain name. The v2 transaction snapshot
# reaches back before March, but none of those rows duplicate a v1 row, so the
# concatenation neither loses nor doubles anything.
BUILD_TRANSACTIONS = f"""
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
JOIN map_src.msno_map map ON t.msno = map.msno_original;
"""

BUILD_USER_LOGS = f"""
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
JOIN map_src.msno_map map ON u.msno = map.msno_original;
"""

# A row exists for every msno any cutoff ever names, and each column is NULL
# where that cutoff does not name it. cutoff_0131 and cutoff_0228 carry real
# labels; cutoff_0331 carries 2 everywhere it applies, because the April
# cohort's labels were never released — the column says "in scope", nothing
# more.
#
# sample_submission_zero is deliberately absent. It is the first round's test
# set, which is the *February* cutoff's cohort — the assertion above pins that
# down — so its members already appear under cutoff_0228, and filing them under
# cutoff_0331 would label a March cohort as an April one.
BUILD_CHURN = """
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
JOIN map_src.msno_map map ON c.msno = map.msno_original
LEFT JOIN raw_src.train v1 ON c.msno = v1.msno
LEFT JOIN raw_src.train_v2 v2 ON c.msno = v2.msno
LEFT JOIN raw_src.sample_submission_v2 april ON c.msno = april.msno;
"""

# A member with no transaction can never be anchored and a member with no
# listening log was dropped by every study so far, so neither can reach a
# feature table. They leave once, here, instead of being carried through the
# cohort cut and every stage copy after it.
#
# This intersection is over the *full* data. Each cutoff still re-checks
# presence inside its own truncated window, because a member whose first
# transaction or log falls after a cutoff is absent from that cohort's tables
# even though they are present here.
_FILTER = "\n".join(
    f"""
CREATE OR REPLACE TABLE {table}_kept AS
SELECT t.* FROM {table} t WHERE t.msno IN (SELECT msno FROM _common_msno_temp);
DROP TABLE {table};
ALTER TABLE {table}_kept RENAME TO {table};
"""
    for table in ("members", "transactions", "user_logs", "churn")
)
FILTER_TO_USABLE = f"""
CREATE OR REPLACE TABLE _common_msno_temp AS
SELECT msno FROM transactions
INTERSECT
SELECT msno FROM user_logs;
{_FILTER}
DROP TABLE IF EXISTS _common_msno_temp;
"""


def build(raw_db: Path, msnomap_db: Path, out_db: Path) -> None:
    # A stale build file from an earlier run would leak its leftover tables
    # into the export, so the chain always starts from an empty database.
    build_db = WORK_DIR / "retyped.build.duckdb"
    build_db.unlink(missing_ok=True)
    Path(f"{build_db}.wal").unlink(missing_ok=True)

    def sources(body: str) -> str:
        statement = body.strip()
        if not statement.endswith(";"):
            statement += ";"
        return (
            f"ATTACH '{raw_db}' AS raw_src (READ_ONLY);\n"
            f"ATTACH '{msnomap_db}' AS map_src (READ_ONLY);\n"
            f"{statement}\n"
            "DETACH raw_src;\nDETACH map_src;"
        )

    (
        FeatureEngineer(db_path=build_db)
        .set(
            create=True,
            baseline=False,
            **ENGINE,
            desc="build beside the canonical raw database, which stays read-only",
        )
        .sql(
            sources(ASSERT_SUBMISSION_MARCH_IS_THE_FEBRUARY_CUTOFF),
            desc="the first round's test set is the February cutoff's cohort, not April's",
        )
        .sql(
            sources(BUILD_MEMBERS),
            desc="one row per msno, gender as 0 male / 1 female / 2 else",
        )
        .sql(
            sources(BUILD_TRANSACTIONS),
            desc="concatenate both transaction snapshots and decode their dates",
        )
        .sql(
            sources(BUILD_USER_LOGS),
            desc="concatenate both listening-log snapshots and decode their dates",
        )
        .sql(
            sources(BUILD_CHURN),
            desc="one column per competition cutoff, NULL outside that cohort",
        )
        .sql(
            FILTER_TO_USABLE,
            desc="keep members with a transaction and a log; msnoMap keeps the whole domain",
        )
        .sql(
            common_users_sql(("members", "transactions", "user_logs"), "msno"),
            desc="members, transactions and user_logs must now share one member set",
        )
        .expect("members", key="msno")
        .expect("churn", key="msno")
        .summary(desc="the decoded database against the raw tables it came from")
        .export(
            db_path=out_db,
            overwrite=True,
            desc="the decoded database, restricted to members any study can use",
        )
    )
