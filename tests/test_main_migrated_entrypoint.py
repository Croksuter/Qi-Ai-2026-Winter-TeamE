from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DERIVED_TABLES = (
    "user_last_txn",
    "user_membership_history",
    "user_logs_filtered",
    "user_logs_features",
    "transactions_features",
    "members_features",
    "ml_features",
)

# Three members covering the branches the legacy SQL treats specially: a plain
# renewal, a membership ended by a cancel (so the chain must read through to the
# transaction it cancelled), and a member with no listening logs at all.
_MEMBERS = """
SELECT * FROM (VALUES
  (1, 1, 5, 25, 7, DATE '2015-01-10', DATE '2017-03-15', 0, 1,    0, 0),
  (0, 2, 3, 31, 9, DATE '2014-06-01', DATE '2017-03-10', 1, 1,    0, 1),
  (-1,3, 1, 0,  4, DATE '2016-11-20', DATE '2017-03-12', 0, 0, NULL, 0)
) t(gender, user_id, city, bd, registered_via, registration_init_time,
     last_expire_date, last_seq_id, p_tx_id, pp_tx_id, is_churn)
"""

_TRANSACTIONS = """
SELECT * FROM (VALUES
  (1, 41, 30, 149, 149, 1, DATE '2017-01-01', DATE '2017-02-01', 0, 0, 0, 0, 0, 0, 31, 1),
  (1, 41, 30, 149, 149, 1, DATE '2017-02-01', DATE '2017-03-15', 0, 0, 1, 31, 0, 0, 42, 12),
  (2, 40, 30, 149, 149, 1, DATE '2016-12-01', DATE '2017-01-01', 0, 0, 0, 0, 0, 0, 31, 1),
  (2, 40, 90, 447, 447, 1, DATE '2017-01-01', DATE '2017-04-01', 0, 1, 0, 0, 0, 0, 90, 0),
  (2, 40, 90, 447, 447, 0, DATE '2017-03-05', DATE '2017-03-10', 1, 1, 1, 63, 0, 0, -22, -112),
  (3, 38, 30, 100, 100, 0, DATE '2017-02-10', DATE '2017-03-12', 0, 0, 0, 0, 0, 0, 30, 0)
) t(user_id, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid,
    is_auto_renew, transaction_date, membership_expire_date, is_cancel,
    sequence_group_id, sequence_id, before_transaction_term, before_membership_expire_term,
    is_churn, actual_plan_days, plan_days_diff)
"""

# The last row of each member sits outside the membership window, so a run that
# forgot to filter would show up as extra user_logs_filtered rows.
_USER_LOGS = """
SELECT user_id, date, num_25, num_50, num_75, num_985, num_100, num_unq,
       total_secs, total_secs / 3600.0 AS total_hours
FROM (VALUES
  (1, DATE '2017-02-03', 4, 1, 0, 2, 20, 21, 5400.0),
  (1, DATE '2017-02-04', 2, 0, 1, 1, 30, 30, 7200.0),
  (1, DATE '2017-02-20', 9, 3, 2, 0,  8, 15, 2400.0),
  (1, DATE '2017-03-11', 1, 0, 0, 0, 40, 38, 9000.0),
  (1, DATE '2017-03-20', 5, 5, 5, 5,  5,  5, 1000.0),
  (2, DATE '2017-01-05', 0, 0, 0, 1, 12, 12, 3600.0),
  (2, DATE '2017-02-14', 7, 2, 1, 0,  3,  9,  900.0),
  (2, DATE '2017-03-08', 3, 1, 0, 0, 25, 24, 6000.0),
  (2, DATE '2017-03-30', 1, 1, 1, 1,  1,  1,  100.0),
  (3, DATE '2016-05-05', 2, 2, 2, 2,  2,  2,  500.0)
) t(user_id, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
"""

_STAGE_SOURCES = {
    "members_merge": _MEMBERS,
    "transactions_seq": _TRANSACTIONS,
    "user_logs_merge": _USER_LOGS,
}


def _write_stage_parquet(stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    try:
        for table, query in _STAGE_SOURCES.items():
            destination = stage_dir / f"{table}.parquet"
            connection.execute(f"COPY ({query}) TO '{destination}' (FORMAT parquet)")
    finally:
        connection.close()


def _run_migrated_script(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "src" / "main_migrated.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROJECT_ROOT / "src" / "main_migrated.py", script)
    _write_stage_parquet(tmp_path / "data" / "stages" / "sequences")
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def _build_legacy_database(tmp_path: Path) -> Path:
    """Run the deprecated module against the same fixture, untouched."""

    from kkbox._legacy import feature_steps

    stage_dir = tmp_path / "data" / "stages" / "sequences"
    legacy_db = tmp_path / "data" / "work" / "kkbox.legacy.duckdb"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(legacy_db))
    try:
        for table in _STAGE_SOURCES:
            source = stage_dir / f"{table}.parquet"
            connection.execute(f"CREATE TABLE {table} AS SELECT * FROM read_parquet('{source}')")
    finally:
        connection.close()

    logging.disable(logging.INFO)
    try:
        path = str(legacy_db)
        feature_steps.create_user_last_txn(db_path=path)
        feature_steps.create_user_membership_history(db_path=path)
        feature_steps.create_user_logs_filtered(db_path=path)
        feature_steps.create_user_logs_features(db_path=path)
        feature_steps.create_transactions_features(db_path=path)
        feature_steps.create_members_features(db_path=path)
        feature_steps.create_ml_features(db_path=path)
        feature_steps.validate_ml_features(db_path=path)
    finally:
        logging.disable(logging.NOTSET)
    return legacy_db


def test_migrated_entrypoint_is_a_direct_sql_chain() -> None:
    source = (PROJECT_ROOT / "src" / "main_migrated.py").read_text(encoding="utf-8")

    assert "FeatureEngineer(db_path=" in source
    assert "feature_steps" not in source, "the transforms are inlined, not delegated"
    assert ".apply(" not in source
    assert "PipelineConfig" not in source
    assert "argparse" not in source
    # Eight transforms plus the value contract, and one contract step per
    # derived table that carries the member grain.
    assert source.count(".sql(") == 9
    assert source.count(".expect(") == 6


def test_migrated_chain_reproduces_the_deprecated_feature_tables(tmp_path: Path) -> None:
    result = _run_migrated_script(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    legacy_db = _build_legacy_database(tmp_path)
    migrated_db = tmp_path / "data" / "work" / "kkbox.features.duckdb"
    assert migrated_db.is_file()

    connection = duckdb.connect(str(legacy_db), read_only=True)
    try:
        connection.execute(f"ATTACH '{migrated_db}' AS migrated (READ_ONLY)")
        for table in DERIVED_TABLES:
            legacy_schema = connection.execute(f"DESCRIBE {table}").fetchall()
            migrated_schema = connection.execute(f"DESCRIBE migrated.{table}").fetchall()
            assert [row[:2] for row in legacy_schema] == [row[:2] for row in migrated_schema], table

            # Summing doubles across threads is not reproducible — the legacy
            # module disagrees with itself by ~2e-14 between runs — so the float
            # columns are compared at 1e-9 and everything else exactly. EXCEPT
            # ALL both ways then catches differing values and differing row
            # multiplicities alike, without needing each table's key.
            floats = [
                row[0] for row in legacy_schema if row[1].upper() in {"DOUBLE", "FLOAT", "REAL"}
            ]
            projection = "*"
            if floats:
                rounded = ", ".join(f"round({column}, 9) AS {column}" for column in floats)
                projection = f"* REPLACE ({rounded})"
            legacy_rows = f"SELECT {projection} FROM {table}"
            migrated_rows = f"SELECT {projection} FROM migrated.{table}"
            missing = connection.execute(
                f"SELECT count(*) FROM ({legacy_rows} EXCEPT ALL {migrated_rows})"
            ).fetchone()[0]
            extra = connection.execute(
                f"SELECT count(*) FROM ({migrated_rows} EXCEPT ALL {legacy_rows})"
            ).fetchone()[0]
            assert (missing, extra) == (0, 0), f"{table} differs from the deprecated result"
    finally:
        connection.close()


def test_migrated_chain_exports_the_feature_table(tmp_path: Path) -> None:
    result = _run_migrated_script(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    exported = tmp_path / "data" / "processed" / "ml_features.migrated.parquet"
    assert exported.is_file()
    assert not exported.with_suffix(".parquet.partial").exists()

    connection = duckdb.connect()
    try:
        rows, columns = connection.execute(
            f"SELECT count(*), count(*) FILTER (WHERE user_id IS NULL) "
            f"FROM read_parquet('{exported}')"
        ).fetchone()
        schema = [
            row[0]
            for row in connection.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{exported}')"
            ).fetchall()
        ]
    finally:
        connection.close()

    assert rows == 3
    assert columns == 0
    assert schema[:2] == ["user_id", "is_churn"]
    assert len(schema) == 34


def test_migrated_chain_reports_each_step_and_the_final_contract(tmp_path: Path) -> None:
    result = _run_migrated_script(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    assert "STEP 01 · set" in result.stdout
    assert "enforce the legacy schema, finiteness and value-range contract" in result.stdout
    assert "STEP 20 · export" in result.stdout
    assert "✔ elapsed in " in result.stdout
