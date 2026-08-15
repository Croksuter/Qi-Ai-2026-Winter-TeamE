from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "src" / "feature_engineer_for_ml.legacy.py"

MERGE_TABLES = ["train_merge", "transactions_merge", "user_logs_merge", "members_merge"]
SEQ_TABLES = [*MERGE_TABLES, "transactions_seq"]

# Every table the chain builds, intermediates included — a feature table can
# match by accident, four stages of intermediates cannot.
COMPARED_TABLES = (
    *MERGE_TABLES,
    "user_id_map",
    "transactions_seq",
    "user_last_txn",
    "user_membership_history",
    "user_logs_filtered",
    "user_logs_features",
    "transactions_features",
    "members_features",
    "ml_features",
)

# The logical names kkbox/pipeline.py renames the canonical raw tables to.
RAW_INPUTS = {
    "raw_members_v3": "members_v3",
    "raw_train_v1": "train",
    "raw_train_v2": "train_v2",
    "raw_transactions_v1": "transactions",
    "raw_transactions_v2": "transactions_v2",
    "raw_user_logs_v1": "user_logs",
    "raw_user_logs_v2": "user_logs_v2",
}

# Three members covering the branches the pipeline treats specially: a plain
# renewal, a membership ended by a cancel that arrives in the v2 snapshot, and a
# member whose listening logs all fall outside the final membership window.
_RAW_FIXTURE = {
    "members_v3": """
        SELECT * FROM (VALUES
          ('A', 5, 25, 'male',   7, 20150110),
          ('B', 3, 31, 'female', 9, 20140601),
          ('C', 1,  0, NULL,     4, 20161120)
        ) t(msno, city, bd, gender, registered_via, registration_init_time)
    """,
    "train": "SELECT * FROM (VALUES ('A',0),('B',0),('C',0)) t(msno, is_churn)",
    "train_v2": "SELECT * FROM (VALUES ('A',0),('B',1),('C',0)) t(msno, is_churn)",
    "transactions": """
        SELECT * FROM (VALUES
          ('A',41,30,149,149,1,20170101,20170201,0),
          ('A',41,30,149,149,1,20170201,20170315,0),
          ('B',40,30,149,149,1,20161201,20170101,0),
          ('B',40,90,447,447,1,20170101,20170401,0),
          ('C',38,30,100,100,0,20170210,20170312,0)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "transactions_v2": """
        SELECT * FROM (VALUES
          ('B',40,90,447,447,0,20170305,20170310,1)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "user_logs": """
        SELECT * FROM (VALUES
          ('A',20170203,4,1,0,2,20,21,5400.0),
          ('A',20170204,2,0,1,1,30,30,7200.0),
          ('A',20170220,9,3,2,0, 8,15,2400.0),
          ('B',20170105,0,0,0,1,12,12,3600.0),
          ('B',20170214,7,2,1,0, 3, 9, 900.0),
          ('C',20160505,2,2,2,2, 2, 2, 500.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
    "user_logs_v2": """
        SELECT * FROM (VALUES
          ('A',20170311,1,0,0,0,40,38,9000.0),
          ('B',20170308,3,1,0,0,25,24,6000.0),
          ('C',20161101,1,1,1,1, 1, 1, 300.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
}


def _write_raw_database(tmp_path: Path) -> Path:
    raw_db = tmp_path / "data" / "raw" / "kkbox.duckdb"
    raw_db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(raw_db))
    try:
        for table, query in _RAW_FIXTURE.items():
            connection.execute(f'CREATE TABLE "{table}" AS {query}')
    finally:
        connection.close()
    return raw_db


def _run_chain(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "src" / "feature_engineer_for_ml.legacy.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, script)
    _write_raw_database(tmp_path)
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def _build_legacy_database(tmp_path: Path) -> Path:
    """Run the deprecated modules in kkbox/pipeline.py's exact call order."""

    from kkbox._legacy import feature_steps as features
    from kkbox._legacy import pipeline_steps as legacy
    from kkbox.pipeline import _filter_mapped_churn_transition

    raw_db = tmp_path / "data" / "raw" / "kkbox.duckdb"
    legacy_db = tmp_path / "data" / "work" / "kkbox.legacy.duckdb"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw_db, legacy_db)

    connection = duckdb.connect(str(legacy_db))
    try:
        for logical, source in RAW_INPUTS.items():
            connection.execute(f'ALTER TABLE "{source}" RENAME TO "{logical}"')
    finally:
        connection.close()

    path = str(legacy_db)
    logging.disable(logging.INFO)
    try:
        legacy.create_merge_tables(
            db_path=path,
            base_names=["raw_train", "raw_transactions", "raw_user_logs", "raw_members"],
            drop_source_tables=False,
        )
        legacy.create_user_id_mapping(
            db_path=path, target_tables=MERGE_TABLES, mapping_table_name="user_id_map"
        )
        legacy.filter_common_msno(db_path=path, target_tables=MERGE_TABLES, id_col="msno")
        _filter_mapped_churn_transition(
            legacy_db,
            train_v1_table="raw_train_v1",
            train_v2_table="raw_train_v2",
            target_tables=tuple(MERGE_TABLES),
            v1_churn_value=0,
            v2_churn_values=(0, 1),
        )
        legacy.convert_gender_to_int(db_path=path, table_name="members_merge")
        legacy.convert_date_fields(db_path=path, target_tables=MERGE_TABLES)
        legacy.rename_msno_to_user_id(db_path=path, target_tables=MERGE_TABLES)

        legacy.exclude_duplicate_transaction_users(
            db_path=path,
            transactions_table="transactions_merge",
            target_tables=MERGE_TABLES,
            date_col="transaction_date",
            min_txn_count=2,
            dry_run=False,
        )
        legacy.nullify_out_of_range(
            db_path=path,
            table_name="user_logs_merge",
            column_name="total_secs",
            min_val=0,
            max_val=86400,
        )
        legacy.exclude_null_total_secs_users(
            db_path=path,
            logs_table="user_logs_merge",
            target_tables=MERGE_TABLES,
            dry_run=False,
        )
        legacy.exclude_out_of_range_expire_date_users(
            db_path=path,
            transactions_table="transactions_merge",
            target_tables=MERGE_TABLES,
            min_year=2015,
            max_year=2017,
            dry_run=False,
        )

        legacy.create_transactions_seq(
            db_path=path,
            source_table="transactions_merge",
            target_table="transactions_seq",
            gap_days=30,
            cutoff_date="2017-03-31",
        )
        legacy.add_actual_plan_days(db_path=path, seq_table="transactions_seq")
        legacy.exclude_out_of_range_actual_plan_days_users(
            db_path=path,
            seq_table="transactions_seq",
            target_tables=SEQ_TABLES,
            non_cancel_min=1,
            non_cancel_max=410,
            cancel_min=-410,
            cancel_max=0,
            dry_run=False,
        )
        legacy.add_plan_days_diff(db_path=path, seq_table="transactions_seq")
        legacy.exclude_cancel_expire_before_prev_transaction_users(
            db_path=path, seq_table="transactions_seq", target_tables=SEQ_TABLES, dry_run=False
        )
        legacy.exclude_cancel_expire_before_prev_prev_expire_users(
            db_path=path, seq_table="transactions_seq", target_tables=SEQ_TABLES, dry_run=False
        )
        legacy.exclude_consecutive_cancel_users(
            db_path=path, seq_table="transactions_seq", target_tables=SEQ_TABLES, dry_run=False
        )
        legacy.add_march_2017_last_txn_info(
            db_path=path,
            members_table="members_merge",
            seq_table="transactions_seq",
            dry_run=False,
        )
        legacy.add_is_churn_to_members(
            db_path=path, members_table="members_merge", train_table="train_merge", dry_run=False
        )
        legacy.add_converted_column(
            db_path=path,
            table_name="user_logs_merge",
            source_col="total_secs",
            target_col="total_hours",
            divisor=3600,
            force_overwrite=True,
        )

        features.create_user_last_txn(db_path=path)
        features.create_user_membership_history(db_path=path)
        features.create_user_logs_filtered(db_path=path)
        features.create_user_logs_features(db_path=path)
        features.create_transactions_features(db_path=path)
        features.create_members_features(db_path=path)
        features.create_ml_features(db_path=path)
        features.validate_ml_features(db_path=path)
    finally:
        logging.disable(logging.NOTSET)
    return legacy_db


def test_entrypoint_is_one_chain_covering_every_stage() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "FeatureEngineer(db_path=" in source
    # The transforms are inlined, not delegated. The docstring names the modules
    # this file replaces, so assert on imports and calls rather than mentions.
    imports = sorted(
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    )
    assert imports == ["from kkbox import FeatureEngineer", "from pathlib import Path"]
    assert "run_pipeline(" not in source
    assert ".apply(" not in source
    assert "argparse" not in source
    # One chain: a single FeatureEngineer, opened once.
    assert source.count("FeatureEngineer(") == 1
    # Raw in, Parquet out.
    assert 'RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"' in source
    assert "ATTACH" in source
    assert ".export(" in source


def test_chain_reproduces_the_deprecated_pipeline_end_to_end(tmp_path: Path) -> None:
    result = _run_chain(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    legacy_db = _build_legacy_database(tmp_path)
    chain_db = tmp_path / "data" / "work" / "kkbox.ml.duckdb"
    assert chain_db.is_file()

    connection = duckdb.connect(str(legacy_db), read_only=True)
    try:
        connection.execute(f"ATTACH '{chain_db}' AS chain (READ_ONLY)")
        for table in COMPARED_TABLES:
            legacy_schema = connection.execute(f"DESCRIBE {table}").fetchall()
            chain_schema = connection.execute(f"DESCRIBE chain.{table}").fetchall()
            assert [row[:2] for row in legacy_schema] == [row[:2] for row in chain_schema], table

            # Summing doubles across threads is not reproducible — the legacy
            # code disagrees with itself by ~2e-14 between runs — so float
            # columns compare at 1e-9 and everything else exactly.
            floats = [
                row[0] for row in legacy_schema if row[1].upper() in {"DOUBLE", "FLOAT", "REAL"}
            ]
            projection = "*"
            if floats:
                rounded = ", ".join(f"round({column}, 9) AS {column}" for column in floats)
                projection = f"* REPLACE ({rounded})"
            legacy_rows = f"SELECT {projection} FROM {table}"
            chain_rows = f"SELECT {projection} FROM chain.{table}"
            missing = connection.execute(
                f"SELECT count(*) FROM ({legacy_rows} EXCEPT ALL {chain_rows})"
            ).fetchone()[0]
            extra = connection.execute(
                f"SELECT count(*) FROM ({chain_rows} EXCEPT ALL {legacy_rows})"
            ).fetchone()[0]
            assert (missing, extra) == (0, 0), f"{table} differs from the deprecated pipeline"
    finally:
        connection.close()


def test_chain_exports_the_feature_table_and_leaves_raw_untouched(tmp_path: Path) -> None:
    raw_db = tmp_path / "data" / "raw" / "kkbox.duckdb"
    result = _run_chain(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    connection = duckdb.connect(str(raw_db), read_only=True)
    try:
        raw_tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    finally:
        connection.close()
    assert raw_tables == set(_RAW_FIXTURE), "the canonical raw database must not be rewritten"

    exported = tmp_path / "data" / "processed" / "ml_features.parquet"
    assert exported.is_file()
    connection = duckdb.connect()
    try:
        rows, nulls = connection.execute(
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
    assert nulls == 0
    assert len(schema) == 34
    assert schema[:2] == ["user_id", "is_churn"]
