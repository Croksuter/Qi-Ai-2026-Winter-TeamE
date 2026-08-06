from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from kkbox import FeatureEngineer
from kkbox.feature_engineering import FeatureEngineeringError

BASE_TABLES = (
    "members_merge",
    "transactions_seq",
    "user_logs_merge",
)


def _create_base_database(db_path: Path) -> None:
    connection = duckdb.connect(str(db_path))
    try:
        for table in BASE_TABLES:
            connection.execute(f"CREATE TABLE {table} AS SELECT 1::BIGINT AS user_id")
    finally:
        connection.close()


def _create_transform_database(db_path: Path) -> None:
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(
            "CREATE TABLE ml_features AS SELECT * FROM "
            "(VALUES (1, 1, NULL), (2, 2, 5), (3, 3, 7)) "
            "rows(user_id, score, optional_score)"
        )
    finally:
        connection.close()


def test_complete_feature_chain_returns_same_instance(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    calls: list[str] = []

    def step(output_table: str):
        def create(*, db_path: str, dry_run: bool) -> None:
            assert dry_run is False
            calls.append(output_table)
            connection = duckdb.connect(db_path)
            try:
                connection.execute(
                    f"CREATE TABLE {output_table} AS SELECT 1::BIGINT AS user_id"
                )
            finally:
                connection.close()

        return create

    from kkbox import feature_engineering

    for output_table, function_name in (
        ("user_last_txn", "create_user_last_txn"),
        ("user_membership_history", "create_user_membership_history"),
        ("user_logs_filtered", "create_user_logs_filtered"),
        ("user_logs_features", "create_user_logs_features"),
        ("transactions_features", "create_transactions_features"),
        ("members_features", "create_members_features"),
        ("ml_features", "create_ml_features"),
    ):
        monkeypatch.setattr(feature_engineering.feature_steps, function_name, step(output_table))
    monkeypatch.setattr(
        feature_engineering.feature_steps,
        "validate_ml_features",
        lambda *, db_path: calls.append("validate"),
    )

    engineer = FeatureEngineer(db_path)
    result = engineer.run()

    assert result is engineer
    assert calls == [
        "user_last_txn",
        "user_membership_history",
        "user_logs_filtered",
        "user_logs_features",
        "transactions_features",
        "members_features",
        "ml_features",
        "validate",
    ]
    assert engineer.completed_steps == tuple(calls)


def test_chain_fails_before_running_when_dependency_is_missing(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)

    with pytest.raises(FeatureEngineeringError, match="user_last_txn"):
        FeatureEngineer(db_path).build_log_features()


def test_user_grain_failure_stops_before_downstream_step(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    calls: list[str] = []

    def create_duplicate_last_transaction(*, db_path: str, dry_run: bool) -> None:
        calls.append("user_last_txn")
        connection = duckdb.connect(db_path)
        try:
            connection.execute(
                "CREATE TABLE user_last_txn AS "
                "SELECT * FROM (VALUES (1), (1)) rows(user_id)"
            )
        finally:
            connection.close()

    def create_history(*, db_path: str, dry_run: bool) -> None:
        calls.append("user_membership_history")

    from kkbox import feature_engineering

    monkeypatch.setattr(
        feature_engineering.feature_steps,
        "create_user_last_txn",
        create_duplicate_last_transaction,
    )
    monkeypatch.setattr(
        feature_engineering.feature_steps,
        "create_user_membership_history",
        create_history,
    )

    with pytest.raises(FeatureEngineeringError, match="feature user grain failed"):
        FeatureEngineer(db_path).build_user_context()

    assert calls == ["user_last_txn"]


def test_chain_rejects_missing_database(tmp_path) -> None:
    with pytest.raises(FeatureEngineeringError, match="does not exist"):
        FeatureEngineer(tmp_path / "missing.duckdb").build_user_context()


def test_export_is_chainable_and_writes_parquet(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    output_path = tmp_path / "processed" / "ml_features.parquet"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(
            "CREATE TABLE ml_features AS SELECT * FROM (VALUES (2), (1)) rows(user_id)"
        )
    finally:
        connection.close()

    engineer = FeatureEngineer(db_path)

    assert engineer.export(output_path) is engineer
    assert output_path.is_file()
    assert duckdb.sql(f"SELECT list(user_id) FROM read_parquet('{output_path}')").fetchone()[0] == [
        1,
        2,
    ]
    assert engineer.completed_steps == ("export",)


def test_sql_and_callable_filters_are_chainable(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_transform_database(db_path)
    received: list[int | None] = []

    def is_five(optional_score: int | None) -> bool:
        received.append(optional_score)
        return optional_score == 5

    engineer = (
        FeatureEngineer(db_path)
        .filter("score >= 1")
        .filter(
            is_five,
            inputs="optional_score",
            null_handling="special",
        )
    )

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = connection.execute("SELECT * FROM ml_features ORDER BY user_id").fetchall()
    finally:
        connection.close()

    assert rows == [(2, 2, 5)]
    assert None in received
    assert engineer.completed_steps == ("filter:ml_features", "filter:ml_features")


def test_empty_filter_rolls_back_unless_explicitly_allowed(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_transform_database(db_path)
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="empty table"):
        engineer.filter("FALSE")

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        assert connection.execute("SELECT count(*) FROM ml_features").fetchone()[0] == 3
    finally:
        connection.close()

    assert engineer.filter("FALSE", allow_empty=True) is engineer
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        assert connection.execute("SELECT count(*) FROM ml_features").fetchone()[0] == 0
    finally:
        connection.close()


def test_map_adds_and_explicitly_overwrites_features(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_transform_database(db_path)
    engineer = FeatureEngineer(db_path)

    assert (
        engineer.map(
            "double_score",
            lambda score: score * 2,
            inputs="score",
            return_type="BIGINT",
        )
        is engineer
    )
    with pytest.raises(FeatureEngineeringError, match="pass overwrite=True"):
        engineer.map("score", lambda score: score + 10, inputs="score", return_type="BIGINT")
    with pytest.raises(FeatureEngineeringError, match="user_id key"):
        engineer.map(
            "user_id",
            lambda user_id: user_id + 10,
            inputs="user_id",
            return_type="BIGINT",
            overwrite=True,
        )

    engineer.map(
        "score",
        lambda score: score + 10,
        inputs="score",
        return_type="BIGINT",
        overwrite=True,
    )

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        columns = [row[0] for row in connection.execute("DESCRIBE ml_features").fetchall()]
        rows = connection.execute(
            "SELECT user_id, score, double_score FROM ml_features ORDER BY user_id"
        ).fetchall()
    finally:
        connection.close()

    assert columns == ["user_id", "score", "optional_score", "double_score"]
    assert rows == [(1, 11, 2), (2, 12, 4), (3, 13, 6)]
    assert engineer.completed_steps == (
        "map:ml_features.double_score",
        "map:ml_features.score",
    )


def test_map_exception_preserves_original_table(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_transform_database(db_path)

    def fail_on_second_row(score: int) -> int:
        if score == 2:
            raise ValueError("broken mapper")
        return score

    with pytest.raises(FeatureEngineeringError, match="broken mapper"):
        FeatureEngineer(db_path).map(
            "mapped_score",
            fail_on_second_row,
            inputs="score",
            return_type="BIGINT",
        )

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = connection.execute("SELECT * FROM ml_features ORDER BY user_id").fetchall()
        tables = [row[0] for row in connection.execute("SHOW TABLES").fetchall()]
    finally:
        connection.close()

    assert rows == [(1, 1, None), (2, 2, 5), (3, 3, 7)]
    assert tables == ["ml_features"]


def test_transform_contract_errors_preserve_original_table(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_transform_database(db_path)
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="invalid SQL identifier"):
        engineer.map(
            "bad-name",
            lambda score: score,
            inputs="score",
            return_type="BIGINT",
        )
    with pytest.raises(FeatureEngineeringError, match="missing input columns"):
        engineer.map(
            "mapped_score",
            lambda score: score,
            inputs="missing_score",
            return_type="BIGINT",
        )
    with pytest.raises(FeatureEngineeringError, match="filter failed"):
        engineer.filter("score >")

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = connection.execute("SELECT * FROM ml_features ORDER BY user_id").fetchall()
        tables = [row[0] for row in connection.execute("SHOW TABLES").fetchall()]
    finally:
        connection.close()

    assert rows == [(1, 1, None), (2, 2, 5), (3, 3, 7)]
    assert tables == ["ml_features"]
