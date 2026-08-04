from pathlib import Path

import duckdb
import pytest

from kkbox.config import PipelineConfig
from kkbox.pipeline import (
    PipelineError,
    _assert_common_users,
    _filter_mapped_churn_transition,
    _final_statistics,
    _require_tables,
    _table_metadata,
    run_pipeline,
)


def _config(tmp_path: Path, **verification: int) -> PipelineConfig:
    return PipelineConfig(
        project_root=tmp_path,
        raw_dir=tmp_path / "data" / "raw",
        stages_dir=tmp_path / "data" / "stages",
        processed_dir=tmp_path / "data" / "processed",
        work_db=tmp_path / "data" / "work" / "kkbox.duckdb",
        stage_manifest_dir=tmp_path / "manifests" / "stages",
        threads=2,
        inputs={},
        version_pairs={},
        expected_rows=verification.get("expected_rows", 2),
        expected_columns=verification.get("expected_columns", 2),
        expected_unique_users=verification.get("expected_unique_users", 2),
        expected_nulls=verification.get("expected_nulls", 0),
    )


def test_content_fingerprint_is_independent_of_row_order() -> None:
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            "CREATE TABLE first AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) t(id, v)"
        )
        connection.execute(
            "CREATE TABLE second AS SELECT * FROM (VALUES (2, 'b'), (1, 'a')) t(id, v)"
        )

        first = _table_metadata(connection, "first")
        second = _table_metadata(connection, "second")
    finally:
        connection.close()

    assert first["content_fingerprint"] == second["content_fingerprint"]


def test_final_contract_is_enforced(tmp_path: Path) -> None:
    config = _config(tmp_path)
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            "CREATE TABLE ml_features AS SELECT * FROM (VALUES (1, 0), (2, 1)) t(user_id, feature)"
        )

        stats = _final_statistics(connection, "ml_features", config)

        assert stats["row_count"] == 2
        with pytest.raises(PipelineError, match="final feature contract mismatch"):
            _final_statistics(connection, "ml_features", _config(tmp_path, expected_rows=3))
    finally:
        connection.close()


def test_missing_or_empty_stage_table_is_fatal(tmp_path: Path) -> None:
    db_path = tmp_path / "work.duckdb"
    connection = duckdb.connect(str(db_path))
    connection.execute("CREATE TABLE empty_table(value BIGINT)")
    connection.close()

    with pytest.raises(PipelineError, match="missing required"):
        _require_tables(db_path, ("missing_table",))
    with pytest.raises(PipelineError, match="are empty"):
        _require_tables(db_path, ("empty_table",))


def test_common_user_invariant_compares_sets_not_only_counts(tmp_path: Path) -> None:
    db_path = tmp_path / "work.duckdb"
    connection = duckdb.connect(str(db_path))
    connection.execute("CREATE TABLE first AS SELECT * FROM (VALUES (1), (2)) t(user_id)")
    connection.execute("CREATE TABLE second AS SELECT * FROM (VALUES (1), (3)) t(user_id)")
    connection.close()

    with pytest.raises(PipelineError, match=r"set_mismatches=\['second'\]"):
        _assert_common_users(db_path, ("first", "second"), "user_id")


def test_mapped_churn_transition_preserves_full_mapping_domain(tmp_path: Path) -> None:
    db_path = tmp_path / "work.duckdb"
    connection = duckdb.connect(str(db_path))
    connection.execute(
        "CREATE TABLE raw_train_v1 AS SELECT * FROM "
        "(VALUES ('a', 0), ('b', 1), ('c', 0)) t(msno, is_churn)"
    )
    connection.execute(
        "CREATE TABLE raw_train_v2 AS SELECT * FROM "
        "(VALUES ('a', 1), ('b', 0), ('c', 2)) t(msno, is_churn)"
    )
    connection.execute(
        "CREATE TABLE user_id_map AS SELECT * FROM "
        "(VALUES ('a', 10), ('b', 20), ('c', 30)) t(msno, user_id)"
    )
    for table in ("train_merge", "transactions_merge", "user_logs_merge", "members_merge"):
        connection.execute(
            f"CREATE TABLE {table} AS SELECT * FROM (VALUES (10), (20), (30)) t(msno)"
        )
    connection.close()

    _filter_mapped_churn_transition(
        db_path,
        train_v1_table="raw_train_v1",
        train_v2_table="raw_train_v2",
        target_tables=("train_merge", "transactions_merge", "user_logs_merge", "members_merge"),
        v1_churn_value=0,
        v2_churn_values=(0, 1),
    )

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        assert connection.execute("SELECT count(*) FROM user_id_map").fetchone()[0] == 3
        for table in ("train_merge", "transactions_merge", "user_logs_merge", "members_merge"):
            assert connection.execute(f"SELECT list(msno) FROM {table}").fetchone()[0] == [10]
    finally:
        connection.close()


def test_mapped_churn_transition_reports_missing_tables(tmp_path: Path) -> None:
    db_path = tmp_path / "work.duckdb"
    connection = duckdb.connect(str(db_path))
    connection.execute("CREATE TABLE raw_train_v1(msno VARCHAR, is_churn BIGINT)")
    connection.close()

    with pytest.raises(PipelineError, match="missing mapped churn-transition tables"):
        _filter_mapped_churn_transition(
            db_path,
            train_v1_table="raw_train_v1",
            train_v2_table="raw_train_v2",
            target_tables=("train_merge",),
            v1_churn_value=0,
            v2_churn_values=(0, 1),
        )


def test_reversed_stage_range_fails_before_execution(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="comes after"):
        run_pipeline(_config(tmp_path), from_stage="features", to_stage="merge")
