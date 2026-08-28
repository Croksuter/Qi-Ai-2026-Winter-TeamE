"""msnoMap — the integer id domain, in its own database.

One table, ``msno_map``: every msno appearing anywhere in the raw data,
numbered in lexicographic order of the original hash so the numbering is
reproducible from the raw data alone. This is the single place the mapping
lives — no other database carries it — and it is never filtered, so any msno
in any downstream database can always be decoded back to its hash here.
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, WORK_DIR, reading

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


def build(raw_db: Path, out_db: Path) -> None:
    # A stale build file from an earlier run would leak its leftover tables
    # into the export, so the chain always starts from an empty database.
    build_db = WORK_DIR / "msnoMap.build.duckdb"
    build_db.unlink(missing_ok=True)
    Path(f"{build_db}.wal").unlink(missing_ok=True)

    msno_union = "\n    UNION ".join(
        f"SELECT DISTINCT msno FROM raw_src.{table}" for table in RAW_TABLES
    )
    build_map = reading(
        raw_db,
        "raw_src",
        f"""
CREATE OR REPLACE TABLE msno_map AS
SELECT
    row_number() OVER (ORDER BY msno) AS msno,
    msno AS msno_original
FROM (
    {msno_union}
) every_msno
WHERE msno IS NOT NULL AND msno <> '';
""",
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
            build_map,
            desc="number every msno in the dataset and keep the hash beside it",
        )
        .expect("msno_map", key="msno", nulls=0)
        .table_summary(("msno_map",), desc="the id domain")
        .export(
            db_path=out_db,
            overwrite=True,
            desc="the one place the id mapping lives",
        )
    )
