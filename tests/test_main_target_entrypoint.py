from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import duckdb
import pytest

from kkbox.feature_engineering import FeatureEngineeringError


def _target_module() -> ModuleType:
    project_root = Path(__file__).resolve().parents[1]
    path = project_root / "src" / "main_target.py"
    spec = importlib.util.spec_from_file_location("_kkbox_main_target_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_raw_table(db_path: Path, table: str, query: str) -> None:
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(f'CREATE TABLE "{table}" AS {query}')
    finally:
        connection.close()


def test_target_chain_starts_from_canonical_duckdb_and_exports_database(tmp_path) -> None:
    module = _target_module()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sources = {
        "raw_train_v1": (
            "train",
            "SELECT * FROM (VALUES ('a', 0), ('b', 0)) rows(msno, is_churn)",
        ),
        "raw_train_v2": (
            "train_v2",
            "SELECT * FROM (VALUES ('a', 1), ('c', 0)) rows(msno, is_churn)",
        ),
        "raw_transactions_v1": (
            "transactions",
            (
                "SELECT * FROM (VALUES ('a', 20170101, 20170201), "
                "('b', 20170102, 20170202)) "
                "rows(msno, transaction_date, membership_expire_date)"
            ),
        ),
        "raw_transactions_v2": (
            "transactions_v2",
            (
                "SELECT * FROM (VALUES ('a', 20170301, 20170401), "
                "('c', 20170302, 20170402)) "
                "rows(msno, transaction_date, membership_expire_date)"
            ),
        ),
        "raw_user_logs_v1": (
            "user_logs",
            "SELECT * FROM (VALUES ('a', 20170101), ('b', 20170102)) rows(msno, date)",
        ),
        "raw_user_logs_v2": (
            "user_logs_v2",
            "SELECT * FROM (VALUES ('a', 20170301), ('c', 20170302)) rows(msno, date)",
        ),
        "raw_members_v3": (
            "members_v3",
            (
                "SELECT * FROM (VALUES ('a', 'male', 20160101), "
                "('b', 'female', 20160102), ('c', NULL, 20160103)) "
                "rows(msno, gender, registration_init_time)"
            ),
        ),
    }
    raw_db = raw_dir / "kkbox.duckdb"
    for table, query in sources.values():
        _write_raw_table(raw_db, table, query)
    _write_raw_table(
        raw_db,
        "sample_submission_zero",
        "SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn",
    )
    _write_raw_table(
        raw_db,
        "sample_submission_v2",
        "SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn",
    )

    config = SimpleNamespace(
        raw_dir=raw_dir,
        raw_db=raw_db,
        inputs={name: table for name, (table, _) in sources.items()},
        version_pairs={
            "train": ("raw_train_v1", "raw_train_v2"),
            "transactions": ("raw_transactions_v1", "raw_transactions_v2"),
            "user_logs": ("raw_user_logs_v1", "raw_user_logs_v2"),
        },
    )
    work_db = tmp_path / "work" / "target.duckdb"
    output_db = tmp_path / "work" / "merged.duckdb"

    engineer = module.build_merged_database(
        config,
        work_db=work_db,
        output_db=output_db,
        emit_summary=False,
    )

    assert engineer.db_path == work_db
    assert output_db.is_file()
    connection = duckdb.connect(str(output_db), read_only=True)
    try:
        assert {row[0] for row in connection.execute("SHOW TABLES").fetchall()} == {
            *module.MERGED_TABLES,
            "user_id_map",
        }
        assert connection.execute(
            "SELECT source_id, user_id FROM user_id_map ORDER BY source_id"
        ).fetchall() == [("a", 0), ("b", 1), ("c", 2)]
        assert connection.execute(
            "SELECT user_id, is_churn FROM train_merge ORDER BY user_id"
        ).fetchall() == [(0, 1), (1, 0), (2, 0)]
        assert connection.execute(
            "SELECT user_id, gender, CAST(registration_init_time AS VARCHAR) "
            "FROM members_merge ORDER BY user_id"
        ).fetchall() == [
            (0, 0, "2016-01-01"),
            (1, 1, "2016-01-02"),
            (2, -1, "2016-01-03"),
        ]
    finally:
        connection.close()

    assert engineer.completed_steps[-3:] == (
        "summary",
        "table_summary",
        "export_database",
    )


def test_target_chain_rejects_unsafe_paths_before_reading_sources(tmp_path) -> None:
    module = _target_module()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    config = SimpleNamespace(raw_dir=raw_dir)
    output_db = tmp_path / "existing.duckdb"
    output_db.touch()

    with pytest.raises(FeatureEngineeringError, match="already exists"):
        module.build_merged_database(
            config,
            work_db=tmp_path / "work.duckdb",
            output_db=output_db,
        )
    with pytest.raises(FeatureEngineeringError, match="canonical raw_dir"):
        module.build_merged_database(
            config,
            work_db=raw_dir / "forbidden.duckdb",
            output_db=tmp_path / "safe.duckdb",
        )
    with pytest.raises(FeatureEngineeringError, match="different paths"):
        module.build_merged_database(
            config,
            work_db=tmp_path / "same.duckdb",
            output_db=tmp_path / "same.duckdb",
        )
