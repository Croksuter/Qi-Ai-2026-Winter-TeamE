"""retyped — the decoded raw data, restricted to members any study can use.

Integer ids (via the msnoMap database, attached read-only), ``yyyymmdd``
integers decoded to DATE, gender as 0/1/2, both snapshots of each table
concatenated, and one churn column per competition cutoff. The tables keep only
members with at least one transaction and at least one listening log — a member
missing either can never reach a feature table, and every study downstream
would drop them anyway, so they leave here once instead of being carried
through every copy. The id mapping itself stays in msnoMap, whole.

SQL, each attaching raw and msnoMap read-only ($raw_db, $msnomap_db):

    retype.assert-submission-cohort.sql   the first round's test set is the
                                          February cutoff's cohort, not April's
    retype.build-members.sql              one row per msno, gender 0/1/2
    retype.build-transactions.sql         both snapshots, dates decoded
    retype.build-user-logs.sql            both snapshots, dates decoded
    retype.build-churn.sql                one label column per cutoff
    retype.filter-to-usable.sql           keep members with a transaction and a log
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR, common_users_sql


def build(raw_db: Path, msnomap_db: Path, out_db: Path) -> None:
    # A stale build file from an earlier run would leak its leftover tables
    # into the export, so the chain always starts from an empty database.
    build_db = WORK_DIR / "retyped.build.duckdb"
    build_db.unlink(missing_ok=True)
    Path(f"{build_db}.wal").unlink(missing_ok=True)

    sources = {"raw_db": raw_db, "msnomap_db": msnomap_db}
    (
        FeatureEngineer(db_path=build_db)
        .set(
            create=True,
            baseline=False,
            **ENGINE,
            desc="build beside the canonical raw database, which stays read-only",
        )
        .sql(
            SQL_DIR / "retype.assert-submission-cohort.sql",
            params=sources,
            desc="the first round's test set is the February cutoff's cohort, not April's",
        )
        .sql(
            SQL_DIR / "retype.build-members.sql",
            params=sources,
            desc="one row per msno, gender as 0 male / 1 female / 2 else",
        )
        .sql(
            SQL_DIR / "retype.build-transactions.sql",
            params=sources,
            desc="concatenate both transaction snapshots and decode their dates",
        )
        .sql(
            SQL_DIR / "retype.build-user-logs.sql",
            params=sources,
            desc="concatenate both listening-log snapshots and decode their dates",
        )
        .sql(
            SQL_DIR / "retype.build-churn.sql",
            params=sources,
            desc="one column per competition cutoff, NULL outside that cohort",
        )
        .sql(
            SQL_DIR / "retype.filter-to-usable.sql",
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
