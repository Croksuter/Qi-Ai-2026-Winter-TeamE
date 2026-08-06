from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from kkbox import FeatureEngineer
from kkbox.feature_engineering import FeatureEngineeringError


def _execute(db_path: Path, sql: str) -> None:
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(sql)
    finally:
        connection.close()


def _rows(db_path: Path, sql: str) -> list[tuple[object, ...]]:
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def test_set_continues_on_an_atomic_database_copy(tmp_path) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work" / "copy.duckdb"
    _execute(source, "CREATE TABLE values_table AS SELECT 1 AS value")

    engineer = (
        FeatureEngineer(source)
        .set(temp_db_path=working, preserve_order=True)
        .sql("INSERT INTO values_table VALUES (2)")
    )

    assert engineer.db_path == working
    assert _rows(source, "SELECT * FROM values_table") == [(1,)]
    assert _rows(working, "SELECT * FROM values_table ORDER BY value") == [(1,), (2,)]
    assert engineer.completed_steps == ("set", "sql")


def test_load_parquet_and_concat_versions_with_deterministic_precedence(tmp_path) -> None:
    parquet = tmp_path / "source.parquet"
    writer = duckdb.connect(":memory:")
    try:
        writer.execute(
            f"COPY (SELECT * FROM (VALUES (1, 'a'), (2, 'b')) rows(id, value)) "
            f"TO '{parquet}' (FORMAT parquet)"
        )
    finally:
        writer.close()

    db_path = tmp_path / "work.duckdb"
    engineer = FeatureEngineer(db_path).set(create=True).load_parquet({"loaded": parquet})
    _execute(
        db_path,
        "CREATE TABLE version_2 AS SELECT * FROM "
        "(VALUES (1, 'new'), (3, 'c')) rows(id, value)",
    )

    result = engineer.concat_tables(
        ("loaded", "version_2"),
        "merged",
        key="id",
        prefer="last",
        remove_src=True,
    )

    assert result is engineer
    assert _rows(db_path, "SELECT * FROM merged ORDER BY id") == [
        (1, "new"),
        (2, "b"),
        (3, "c"),
    ]
    assert _rows(db_path, "SHOW TABLES") == [("merged",)]


def test_merge_table_rejects_ambiguous_version_columns(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1(id BIGINT, value VARCHAR); "
        "CREATE TABLE v2(id BIGINT, value VARCHAR)",
    )

    with pytest.raises(FeatureEngineeringError, match="ambiguous non-key columns"):
        FeatureEngineer(db_path).merge_table(
            ("v1", "v2"),
            "merged",
            on="id",
            how="left",
        )

    assert _rows(db_path, "SHOW TABLES") == [("v1",), ("v2",)]


def test_concat_precedence_rejects_duplicate_or_null_keys(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1 AS SELECT * FROM "
        "(VALUES (1, 'a'), (1, 'duplicate')) rows(id, value); "
        "CREATE TABLE v2 AS SELECT * FROM (VALUES (2, 'b')) rows(id, value)",
    )

    with pytest.raises(FeatureEngineeringError, match="unique and non-NULL"):
        FeatureEngineer(db_path).concat_tables(
            ("v1", "v2"),
            "merged",
            key="id",
        )

    assert _rows(db_path, "SHOW TABLES") == [("v1",), ("v2",)]


def test_unique_id_and_intersection_share_one_stable_domain(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE train AS SELECT * FROM (VALUES ('x'), ('y')) rows(msno); "
        "CREATE TABLE logs AS SELECT * FROM (VALUES ('x'), ('z')) rows(msno)",
    )

    engineer = (
        FeatureEngineer(db_path)
        .create_unique_id(
            [("train", "msno"), ("logs", "msno")],
            id_map="user_id_map",
            id_col="user_id",
            remove_src_col=True,
            id_type=int,
        )
        .intersect_tables(("train", "logs"), on="user_id")
    )

    assert _rows(db_path, "SELECT * FROM user_id_map ORDER BY source_id") == [
        ("x", 0),
        ("y", 1),
        ("z", 2),
    ]
    assert _rows(db_path, "SELECT * FROM train") == [(0,)]
    assert _rows(db_path, "SELECT * FROM logs") == [(0,)]
    assert engineer.completed_steps == (
        "create_unique_id:user_id_map",
        "intersect_tables",
    )


def test_column_transforms_support_target_style_batch_map(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE members AS SELECT * FROM "
        "(VALUES (1, 'male', 10, 20), (2, NULL, 11, 30)) "
        "rows(user_id, gender, city, bd)",
    )

    engineer = (
        FeatureEngineer(db_path)
        .rename_col(("members",), map=[("bd", "age")])
        .remove_col(("members",), cols=("age",))
        .duplicate_col(("members",), cols=("city",), suffix="_dup")
        .map(
            tables=("members",),
            cols=("gender", "city"),
            func=lambda gender, city: (
                -1 if gender is None else (0 if gender == "male" else 1),
                city + 1,
            ),
            return_types=("BIGINT", "BIGINT"),
        )
    )

    assert _rows(
        db_path,
        "SELECT user_id, gender, city, city_dup FROM members ORDER BY user_id",
    ) == [(1, 0, 11, 10), (2, -1, 12, 11)]
    assert engineer.completed_steps == (
        "rename_col",
        "remove_col",
        "duplicate_col",
        "map_columns",
    )


def test_rename_rejects_duplicate_sources_without_changing_table(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE values_table AS SELECT 1 AS a, 2 AS b")

    with pytest.raises(FeatureEngineeringError, match="rename sources must be unique"):
        FeatureEngineer(db_path).rename_col(
            ("values_table",),
            map=(("a", "x"), ("a", "y")),
        )

    assert _rows(db_path, "SELECT * FROM values_table") == [(1, 2)]


def test_datetime_summary_and_database_export_are_chainable(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    exported = tmp_path / "exported.duckdb"
    _execute(
        db_path,
        "CREATE TABLE events AS SELECT * FROM "
        "(VALUES (20200102, 1), (20211231, 2)) rows(event_date, value)",
    )

    engineer = (
        FeatureEngineer(db_path)
        .format_datetime(tables=("events",), cols=("event_date",), format="%Y%m%d")
        .sql("UPDATE events SET value = value * 10")
        .table_summary(("events",))
        .export(db_path=exported)
    )

    assert "events: rows=2, columns=2" in capsys.readouterr().out
    assert engineer.last_summary["events"]["row_count"] == 2
    assert _rows(
        exported,
        "SELECT CAST(event_date AS VARCHAR), value FROM events ORDER BY event_date",
    ) == [("2020-01-02", 10), ("2021-12-31", 20)]
    assert engineer.completed_steps == (
        "format_datetime",
        "sql",
        "table_summary",
        "export_database",
    )


def test_all_table_selection_skips_missing_columns_but_explicit_selection_fails(
    tmp_path,
) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE with_score(id BIGINT, score BIGINT); "
        "INSERT INTO with_score VALUES (1, 2); "
        "CREATE TABLE without_score(id BIGINT, value BIGINT); "
        "INSERT INTO without_score VALUES (1, 3)",
    )

    engineer = FeatureEngineer(db_path).remove_col(cols=("score",))

    assert _rows(db_path, "DESCRIBE with_score") == [
        ("id", "BIGINT", "YES", None, None, None)
    ]
    assert [row[0] for row in _rows(db_path, "DESCRIBE without_score")] == ["id", "value"]
    with pytest.raises(FeatureEngineeringError, match="missing columns"):
        engineer.remove_col(("without_score",), cols=("score",))


def test_batch_map_rolls_back_every_table_when_callable_contract_fails(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE first_table(id BIGINT, score BIGINT); "
        "INSERT INTO first_table VALUES (1, 10); "
        "CREATE TABLE second_table(id BIGINT, score BIGINT); "
        "INSERT INTO second_table VALUES (2, 20)",
    )

    def invalid_for_second(score: int) -> tuple[int, ...]:
        return (score,) if score == 10 else (score, score)

    with pytest.raises(FeatureEngineeringError, match="mapped result length"):
        FeatureEngineer(db_path).map(
            tables=("first_table", "second_table"),
            cols=("score",),
            func=invalid_for_second,
            return_types=("BIGINT",),
        )

    assert _rows(db_path, "SELECT * FROM first_table") == [(1, 10)]
    assert _rows(db_path, "SELECT * FROM second_table") == [(2, 20)]


@pytest.mark.parametrize("method_name", ["map", "map_columns"])
def test_batch_map_cannot_overwrite_user_key(tmp_path, method_name) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS user_id")

    with pytest.raises(FeatureEngineeringError, match="protected columns"):
        method = getattr(FeatureEngineer(db_path), method_name)
        method(
            tables=("features",),
            cols=("user_id",),
            func=lambda user_id: user_id + 1,
            return_types=("BIGINT",),
        )

    assert _rows(db_path, "SELECT * FROM features") == [(1,)]


def test_method_log_profiles_target_column_and_compares_result(
    tmp_path,
    capsys,
) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE members AS SELECT * FROM "
        "(VALUES (1, 'male'), (2, NULL)) rows(user_id, gender)",
    )
    engineer = FeatureEngineer(db_path, progress_interval=0.01)

    engineer.map(
        tables=("members",),
        cols=("gender",),
        func=lambda gender: -1 if gender is None else 0,
        return_types=("BIGINT",),
    )

    output = capsys.readouterr().out
    assert "[map] START" in output
    assert "tables=members columns=gender" in output
    assert "[map] BEFORE table=members rows=2 columns=2" in output
    assert "[map] BEFORE table=members column=gender type=VARCHAR" in output
    assert "[map] PROGRESS transform running" in output
    assert "[map] AFTER table=members column=gender type=BIGINT" in output
    assert "[map] COMPARE table=members rows=2->2 delta=+0" in output
    assert "[map] COMPARE table=members column=gender" in output
    assert "content_changed=true" in output
    assert "[map] DONE elapsed=" in output

    record = engineer.operation_history[-1]
    comparison = record["comparison"]["tables"]["members"]
    assert record["operation"] == "map"
    assert record["status"] == "completed"
    assert record["targets"] == {
        "tables": ("members",),
        "columns": ("gender",),
        "destination": None,
    }
    assert comparison["row_count_delta"] == 0
    assert comparison["type_changes"]["gender"] == {
        "before": "VARCHAR",
        "after": "BIGINT",
    }
    assert comparison["target_columns"]["gender"]["content_changed"] is True


def test_failed_method_log_records_unchanged_result(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="SQL step failed"):
        engineer.sql("UPDATE missing_table SET score = 2")

    output = capsys.readouterr().out
    assert "[sql] START" in output
    assert "[sql] AFTER table=features rows=1 columns=1" in output
    assert "[sql] COMPARE table=features rows=1->1 delta=+0" in output
    assert "[sql] ERROR elapsed=" in output
    record = engineer.operation_history[-1]
    assert record["status"] == "failed"
    assert record["comparison"]["tables"]["features"]["row_count_delta"] == 0
    assert "FeatureEngineeringError" in record["error"]


def test_method_logging_can_be_disabled(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path, log_steps=False)

    engineer.sql("UPDATE features SET score = 2")

    assert capsys.readouterr().out == ""
    assert engineer.operation_history == ()


def test_console_failure_does_not_abort_or_mask_transform(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    def fail_console(*args, **kwargs) -> None:
        del args, kwargs
        raise BrokenPipeError("closed consumer")

    with monkeypatch.context() as patch:
        patch.setattr("builtins.print", fail_console)
        engineer.summary()
        engineer.sql("UPDATE features SET score = 2")
        with pytest.raises(FeatureEngineeringError, match="SQL step failed"):
            engineer.sql("UPDATE missing_table SET score = 3")

    assert _rows(db_path, "SELECT score FROM features") == [(2,)]
    assert [record["status"] for record in engineer.operation_history] == [
        "completed",
        "completed",
        "failed",
    ]
    assert "FeatureEngineeringError" in engineer.operation_history[-1]["error"]
