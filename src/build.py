"""Apply sql/*.sql to DuckDB and export the result.

    python src/build.py

Each step copies its source database (or starts empty), runs one .sql file
with $params substituted, and exports the result: the whole database via
COPY FROM DATABASE (a fresh layout, no free blocks left by table rebuilds),
optionally one table as a zstd Parquet. Comment out the steps you don't need.
"""

import os
import shutil
from pathlib import Path
from string import Template

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WORK = DATA / "work"
SQL = ROOT / "src" / "sql"
RAW_DB = DATA / "raw" / "kkbox.duckdb"

# 15 GiB host shared with a desktop: cap DuckDB at 4GB and spill past it.
SETTINGS = {
    "threads": 8,
    "memory_limit": "4GB",
    "temp_directory": str(WORK / "spill"),
    "preserve_insertion_order": False,
}


def run(sql: str, out_db: Path, *, source: Path | None = None,
        parquet: Path | None = None, table: str = "ml_features", **params) -> None:
    build = WORK / f"{out_db.stem}.build.duckdb"
    partial = Path(f"{out_db}.partial")
    for stale in (build, Path(f"{build}.wal"), partial, Path(f"{partial}.wal")):
        stale.unlink(missing_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if source is not None:
        shutil.copy2(source, build)

    con = duckdb.connect(str(build), config=SETTINGS)
    print(f"[build] {sql} -> {out_db.name}", flush=True)
    con.execute(Template((SQL / sql).read_text()).substitute(params))
    if parquet is not None:
        parquet.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY (SELECT * FROM {table} ORDER BY ALL) TO '{parquet}' "
                    "(FORMAT parquet, COMPRESSION zstd)")
    name = con.execute("SELECT current_database()").fetchone()[0]
    con.execute(f"ATTACH '{partial}' AS out; COPY FROM DATABASE \"{name}\" TO out; DETACH out")
    con.close()

    os.replace(partial, out_db)
    Path(f"{out_db}.wal").unlink(missing_ok=True)
    build.unlink(missing_ok=True)


MSNOMAP_DB = DATA / "msnoMap.kkbox.duckdb"
RETYPED_DB = DATA / "retyped.kkbox.duckdb"


def stage_db(tag: str, stage: str) -> Path:
    return DATA / f"cutoff-{tag}.{stage}.kkbox.duckdb"


def stage_parquet(tag: str, stage: str) -> Path:
    return DATA / "processed" / f"cutoff-{tag}.{stage}.parquet"


# (history cutoff, retyped churn column, tag). The 0331 cohort has no released
# label, so it stops at its cohort database.
COHORTS = (
    ("2017-01-31", "cutoff_0131", "0131"),
    ("2017-02-28", "cutoff_0228", "0228"),
    ("2017-03-31", "cutoff_0331", "0331"),
)
# (history cutoff, target month start, target month end, tag)
FEATURE_COHORTS = (
    ("2017-01-31", "2017-02-01", "2017-02-28", "0131"),
    ("2017-02-28", "2017-03-01", "2017-03-31", "0228"),
)

if __name__ == "__main__":
    run("01-msnomap.sql", MSNOMAP_DB, raw_db=RAW_DB)
    run("02-retype.sql", RETYPED_DB, raw_db=RAW_DB, msnomap_db=MSNOMAP_DB)

    for cutoff, label_column, tag in COHORTS:
        run("03-cohort.sql", stage_db(tag, "cohortKaggle"), source=RETYPED_DB,
            cutoff=cutoff, label_column=label_column)

    for cutoff, target_start, target_end, tag in FEATURE_COHORTS:
        run("04-rawfeature.sql", stage_db(tag, "rawfeature"),
            source=stage_db(tag, "cohortKaggle"))
        run("05-engineered_feature.sql", stage_db(tag, "engineeredFeature"),
            source=stage_db(tag, "rawfeature"), parquet=stage_parquet(tag, "engineeredFeature"),
            cutoff=cutoff, target_start=target_start, target_end=target_end)
        run("06-sequential.sql", stage_db(tag, "sequential"),
            source=stage_db(tag, "engineeredFeature"))
        run("07-extended_feature.sql", stage_db(tag, "extendedFeature"),
            source=stage_db(tag, "engineeredFeature"), parquet=stage_parquet(tag, "extendedFeature"),
            sequential_db=stage_db(tag, "sequential"))
