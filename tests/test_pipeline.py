import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

import kkbox.pipeline as pipeline_module
from kkbox.config import PipelineConfig
from kkbox.pipeline import (
    PipelineError,
    _assert_common_users,
    _export_table,
    _filter_mapped_churn_transition,
    _final_statistics,
    _initialize_raw_tables,
    _load_legacy_module,
    _require_tables,
    _table_metadata,
    run_pipeline,
)


def _config(tmp_path: Path, **verification: int) -> PipelineConfig:
    return PipelineConfig(
        project_root=tmp_path,
        raw_dir=tmp_path / "data" / "raw",
        raw_db=tmp_path / "data" / "raw" / "kkbox.duckdb",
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


def test_checkpoint_file_is_independent_of_source_row_order(tmp_path: Path) -> None:
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            "CREATE TABLE first AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) t(id, v)"
        )
        connection.execute(
            "CREATE TABLE second AS SELECT * FROM (VALUES (2, 'b'), (1, 'a')) t(id, v)"
        )

        first = _export_table(connection, "first", tmp_path / "stages" / "first.parquet")
        second = _export_table(connection, "second", tmp_path / "stages" / "second.parquet")
    finally:
        connection.close()

    assert first["content_fingerprint"] == second["content_fingerprint"]
    assert first["file_sha256"] == second["file_sha256"]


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


def test_initialize_raw_tables_copies_database_and_renames_work_tables(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.raw_db.parent.mkdir(parents=True)
    inputs = {
        "raw_members_v3": "members_v3",
        "raw_train_v1": "train",
        "raw_train_v2": "train_v2",
        "raw_transactions_v1": "transactions",
        "raw_transactions_v2": "transactions_v2",
        "raw_user_logs_v1": "user_logs",
        "raw_user_logs_v2": "user_logs_v2",
    }
    connection = duckdb.connect(str(config.raw_db))
    try:
        for source_table in inputs.values():
            connection.execute(
                f'CREATE TABLE "{source_table}" AS SELECT 1::BIGINT AS value'
            )
    finally:
        connection.close()
    config = replace(
        config,
        inputs=inputs,
        version_pairs={
            "train": ("raw_train_v1", "raw_train_v2"),
            "transactions": ("raw_transactions_v1", "raw_transactions_v2"),
            "user_logs": ("raw_user_logs_v1", "raw_user_logs_v2"),
        },
    )

    _initialize_raw_tables(config, {"database": {"tables": {}}}, write_manifest=False)

    raw_connection = duckdb.connect(str(config.raw_db), read_only=True)
    work_connection = duckdb.connect(str(config.work_db), read_only=True)
    try:
        assert {row[0] for row in raw_connection.execute("SHOW TABLES").fetchall()} == set(
            inputs.values()
        )
        assert {row[0] for row in work_connection.execute("SHOW TABLES").fetchall()} == set(
            inputs
        )
    finally:
        raw_connection.close()
        work_connection.close()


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


def test_transaction_windows_are_independent_of_physical_row_order(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    legacy = _load_legacy_module(
        _config(project_root),
        "main.py",
        "_kkbox_legacy_pipeline_transaction_order_test",
    )
    transactions = [
        (1, 2, 30, 100, 100, 1, "2017-01-01", "2017-01-31", 1),
        (1, 1, 30, 100, 100, 1, "2017-01-01", "2017-01-31", 0),
        (1, 3, 30, 100, 100, 1, "2017-02-01", "2017-03-03", 1),
        (2, 1, 30, 100, 100, 1, "2017-01-01", "2017-01-31", 0),
    ]

    results = []
    for index, rows in enumerate((transactions, list(reversed(transactions)))):
        db_path = tmp_path / f"order-{index}.duckdb"
        connection = duckdb.connect(str(db_path))
        connection.execute("""
            CREATE TABLE transactions_merge (
                user_id BIGINT,
                payment_method_id BIGINT,
                payment_plan_days BIGINT,
                plan_list_price BIGINT,
                actual_amount_paid BIGINT,
                is_auto_renew BIGINT,
                transaction_date DATE,
                membership_expire_date DATE,
                is_cancel BIGINT
            )
        """)
        connection.executemany(
            "INSERT INTO transactions_merge VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
        )
        connection.execute("CREATE TABLE cohort AS SELECT * FROM (VALUES (1), (2)) t(user_id)")
        connection.close()

        legacy.create_transactions_seq(str(db_path))
        legacy.add_actual_plan_days(str(db_path))
        legacy.analyze_consecutive_cancel_transactions(
            str(db_path), num_samples=None, output_dir=str(tmp_path / f"plots-{index}")
        )
        legacy.exclude_consecutive_cancel_users(
            str(db_path), target_tables=["cohort"], num_samples=None
        )

        connection = duckdb.connect(str(db_path), read_only=True)
        try:
            sequence_rows = connection.execute("""
                SELECT * FROM transactions_seq
                ORDER BY user_id, sequence_group_id, sequence_id
            """).fetchall()
            remaining_users = connection.execute(
                "SELECT list(user_id ORDER BY user_id) FROM cohort"
            ).fetchone()[0]
        finally:
            connection.close()
        results.append((sequence_rows, remaining_users))

    assert results[0] == results[1]
    assert results[0][1] == [2]


def test_reversed_stage_range_fails_before_execution(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="comes after"):
        run_pipeline(_config(tmp_path), from_stage="features", to_stage="merge")


def test_feature_stage_uses_the_generic_apply_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    class FakeFeatureEngineer:
        def __init__(self, db_path: Path) -> None:
            calls.append(("init", (db_path,), {}))

        def apply(self, *args: object, **kwargs: object) -> "FakeFeatureEngineer":
            calls.append(("apply", args, kwargs))
            return self

    class FakeConnection:
        def close(self) -> None:
            pass

    monkeypatch.setattr(pipeline_module, "FeatureEngineer", FakeFeatureEngineer)
    monkeypatch.setattr(pipeline_module, "_require_tables", lambda *args: None)
    monkeypatch.setattr(pipeline_module.duckdb, "connect", lambda *args: FakeConnection())
    monkeypatch.setattr(pipeline_module, "_final_statistics", lambda *args: {})
    monkeypatch.setattr(pipeline_module, "_export_table", lambda *args: {})
    monkeypatch.setattr(pipeline_module, "_write_stage_manifest", lambda *args: None)

    config = _config(tmp_path)
    pipeline_module._run_features(config)

    assert calls[0] == ("init", (config.work_db,), {})
    apply_calls = calls[1:]
    assert [call[1][0] for call in apply_calls] == [
        pipeline_module.legacy_feature_steps.create_user_last_txn,
        pipeline_module.legacy_feature_steps.create_user_membership_history,
        pipeline_module.legacy_feature_steps.create_user_logs_filtered,
        pipeline_module.legacy_feature_steps.create_user_logs_features,
        pipeline_module.legacy_feature_steps.create_transactions_features,
        pipeline_module.legacy_feature_steps.create_members_features,
        pipeline_module.legacy_feature_steps.create_ml_features,
        pipeline_module.legacy_feature_steps.validate_ml_features,
    ]
    assert [call[2] for call in apply_calls] == [
        {
            "requires": ("members_merge", "transactions_seq"),
            "produces": "user_last_txn",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {
            "requires": ("members_merge", "transactions_seq"),
            "produces": "user_membership_history",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {
            "requires": ("user_logs_merge", "user_last_txn"),
            "produces": "user_logs_filtered",
        },
        {
            "requires": ("user_last_txn", "user_logs_filtered"),
            "produces": "user_logs_features",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {
            "requires": (
                "user_last_txn",
                "user_membership_history",
                "transactions_seq",
            ),
            "produces": "transactions_features",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {
            "requires": ("members_merge", "transactions_seq"),
            "produces": "members_features",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {
            "requires": (
                "members_merge",
                "user_logs_features",
                "transactions_features",
                "members_features",
            ),
            "produces": "ml_features",
            "key": "user_id",
            "reference_table": "members_merge",
        },
        {"requires": "ml_features"},
    ]
    assert all(call[0] == "apply" for call in apply_calls)


@pytest.mark.parametrize(
    ("script", "expected_message"),
    (
        ("main.py", "Direct execution of src/main.py is disabled"),
        (
            "feature-engineer-for-ml.py",
            "Direct execution of src/feature-engineer-for-ml.py is disabled",
        ),
    ),
)
def test_legacy_script_direct_execution_is_blocked(
    tmp_path: Path, script: str, expected_message: str
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    legacy_root = project_root / ".deprecated" / "src-legacy-2026-08-06"
    result = subprocess.run(
        [sys.executable, "-S", str(legacy_root / script)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert expected_message in result.stderr
    if script == "main.py":
        assert (project_root / "src" / script).is_file()
    else:
        assert not (project_root / "src" / script).exists()
    assert not (tmp_path / "data").exists()
