"""Chain operations: relational, reshaping, contract, and escape-hatch steps."""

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


def _columns(db_path: Path, table: str) -> list[str]:
    return [row[0] for row in _rows(db_path, f'DESCRIBE "{table}"')]


def _create_base_database(db_path: Path) -> None:
    for table in BASE_TABLES:
        _execute(db_path, f"CREATE TABLE {table} AS SELECT 1::BIGINT AS user_id")


# ============================================================================
# concat_tables
# ============================================================================


def test_concat_prefers_the_later_version_per_key(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1 AS SELECT * FROM (VALUES (1, 'a'), (2, 'b')) rows(id, value); "
        "CREATE TABLE v2 AS SELECT * FROM (VALUES (1, 'new'), (3, 'c')) rows(id, value)",
    )
    engineer = FeatureEngineer(db_path)

    result = engineer.concat_tables(("v1", "v2"), "merged", key="id", remove_src=True)

    assert result is engineer
    assert _rows(db_path, "SELECT * FROM merged ORDER BY id") == [
        (1, "new"),
        (2, "b"),
        (3, "c"),
    ]
    assert _rows(db_path, "SHOW TABLES") == [("merged",)]
    assert engineer.completed_steps == ("concat:merged",)


def test_concat_rejects_duplicate_or_null_precedence_keys(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1 AS SELECT * FROM "
        "(VALUES (1, 'a'), (1, 'duplicate')) rows(id, value); "
        "CREATE TABLE v2 AS SELECT * FROM (VALUES (2, 'b')) rows(id, value)",
    )

    with pytest.raises(FeatureEngineeringError, match="unique and non-NULL"):
        FeatureEngineer(db_path).concat_tables(("v1", "v2"), "merged", key="id")

    assert _rows(db_path, "SHOW TABLES") == [("v1",), ("v2",)]


def test_concat_rejects_mismatched_schemas(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1 AS SELECT 1 AS id, 'a' AS value; CREATE TABLE v2 AS SELECT 2 AS id",
    )

    with pytest.raises(FeatureEngineeringError, match="schema mismatch"):
        FeatureEngineer(db_path).concat_tables(("v1", "v2"), "merged")


# ============================================================================
# merge_table
# ============================================================================


def test_merge_rejects_ambiguous_non_key_columns(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1(id BIGINT, value VARCHAR); CREATE TABLE v2(id BIGINT, value VARCHAR)",
    )

    with pytest.raises(FeatureEngineeringError, match="ambiguous non-key columns"):
        FeatureEngineer(db_path).merge_table(("v1", "v2"), "merged", on="id", how="left")

    assert _rows(db_path, "SHOW TABLES") == [("v1",), ("v2",)]


def test_left_merge_rejects_a_fan_out_that_would_change_the_grain(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE base AS SELECT * FROM (VALUES (1), (2)) rows(user_id); "
        "CREATE TABLE events AS SELECT * FROM "
        "(VALUES (1, 10), (1, 20), (2, 30)) rows(user_id, amount)",
    )

    with pytest.raises(FeatureEngineeringError, match="changed the grain"):
        FeatureEngineer(db_path).merge_table(("base", "events"), "joined", on="user_id", how="left")

    assert _rows(db_path, "SHOW TABLES") == [("base",), ("events",)]

    engineer = FeatureEngineer(db_path).merge_table(
        ("base", "events"),
        "joined",
        on="user_id",
        how="left",
        preserve_grain=False,
    )

    assert _rows(db_path, "SELECT count(*) FROM joined") == [(3,)]
    assert engineer.completed_steps == ("merge:joined",)


def test_left_merge_keeps_the_grain_for_a_unique_right_side(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE base AS SELECT * FROM (VALUES (1), (2)) rows(user_id); "
        "CREATE TABLE features AS SELECT * FROM (VALUES (1, 10)) rows(user_id, amount)",
    )

    FeatureEngineer(db_path).merge_table(("base", "features"), "joined", on="user_id", how="left")

    assert _rows(db_path, "SELECT * FROM joined ORDER BY user_id") == [(1, 10), (2, None)]


# ============================================================================
# intersect_tables and create_unique_id
# ============================================================================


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


def test_empty_intersection_leaves_every_table_untouched(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE a AS SELECT 1 AS user_id; CREATE TABLE b AS SELECT 2 AS user_id",
    )

    with pytest.raises(FeatureEngineeringError, match="empty table"):
        FeatureEngineer(db_path).intersect_tables(("a", "b"), on="user_id")

    assert _rows(db_path, "SELECT * FROM a") == [(1,)]
    assert _rows(db_path, "SELECT * FROM b") == [(2,)]


# ============================================================================
# columns
# ============================================================================


def test_columns_renames_across_every_table_that_has_the_column(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE train AS SELECT 'x' AS msno, 1 AS is_churn; "
        "CREATE TABLE logs AS SELECT 'x' AS msno, 5 AS secs; "
        "CREATE TABLE lookup AS SELECT 1 AS code",
    )

    engineer = FeatureEngineer(db_path).columns("all", cols=("msno",), rename="user_id")

    assert _columns(db_path, "train") == ["user_id", "is_churn"]
    assert _columns(db_path, "logs") == ["user_id", "secs"]
    assert _columns(db_path, "lookup") == ["code"]
    assert engineer.completed_steps == ("columns",)


def test_columns_applies_one_expression_template_to_many_columns(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE events AS SELECT * FROM "
        "(VALUES (20200102, 20211231), (0, 20170301)) rows(start_date, end_date)",
    )

    FeatureEngineer(db_path).columns(
        ("events",),
        cols=("start_date", "end_date"),
        expr="CASE WHEN {col} = 0 THEN NULL ELSE strptime({col}::VARCHAR, '%Y%m%d')::DATE END",
    )

    assert _rows(db_path, "SELECT * FROM events ORDER BY end_date") == [
        (None, "2017-03-01"),
        ("2020-01-02", "2021-12-31"),
    ] or _rows(db_path, "SELECT CAST(start_date AS VARCHAR), CAST(end_date AS VARCHAR) FROM events "
               "ORDER BY end_date") == [(None, "2017-03-01"), ("2020-01-02", "2021-12-31")]


def test_columns_drops_and_copies(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE members AS SELECT 1 AS user_id, 20 AS bd, 3 AS city")

    FeatureEngineer(db_path).columns(("members",), cols=("city",), copy_to="city_copy").columns(
        ("members",), cols=("bd",), drop=True
    )

    assert _columns(db_path, "members") == ["user_id", "city", "city_copy"]
    assert _rows(db_path, "SELECT * FROM members") == [(1, 3, 3)]


def test_columns_requires_exactly_one_mode(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE members AS SELECT 1 AS user_id, 2 AS bd")
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="exactly one of"):
        engineer.columns(("members",), cols=("bd",))
    with pytest.raises(FeatureEngineeringError, match="exactly one of"):
        engineer.columns(("members",), cols=("bd",), rename="age", drop=True)
    with pytest.raises(FeatureEngineeringError, match="protected columns cannot be dropped"):
        engineer.columns(("members",), cols=("user_id",), drop=True)
    with pytest.raises(FeatureEngineeringError, match="protected columns cannot be rewritten"):
        engineer.columns(("members",), cols=("user_id",), expr="{col} + 1")

    assert _rows(db_path, "SELECT * FROM members") == [(1, 2)]


def test_explicit_table_selection_fails_on_a_missing_column(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE with_score AS SELECT 1 AS id, 2 AS score; "
        "CREATE TABLE without_score AS SELECT 1 AS id, 3 AS value",
    )
    engineer = FeatureEngineer(db_path)

    engineer.columns("all", cols=("score",), drop=True)

    assert _columns(db_path, "with_score") == ["id"]
    assert _columns(db_path, "without_score") == ["id", "value"]
    with pytest.raises(FeatureEngineeringError, match="missing columns"):
        engineer.columns(("without_score",), cols=("score",), drop=True, skip_missing=False)


# ============================================================================
# aggregate and latest
# ============================================================================


def test_aggregate_rolls_events_up_to_one_row_per_key(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE user_logs AS SELECT * FROM "
        "(VALUES (1, 5.0), (1, 7.0), (2, 3.0)) rows(user_id, total_hours)",
    )

    engineer = FeatureEngineer(db_path).aggregate(
        "user_logs",
        "log_features",
        by="user_id",
        aggs={"log_days": "count(*)", "hours_avg": "avg(total_hours)"},
        where="total_hours > 0",
    )

    assert _rows(db_path, "SELECT * FROM log_features ORDER BY user_id") == [
        (1, 2, 6.0),
        (2, 1, 3.0),
    ]
    assert engineer.completed_steps == ("aggregate:log_features",)


def test_aggregate_requires_output_columns(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE events AS SELECT 1 AS user_id")

    with pytest.raises(FeatureEngineeringError, match="at least one output column"):
        FeatureEngineer(db_path).aggregate("events", "out", by="user_id", aggs={})


def test_latest_keeps_one_deterministic_row_per_key(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE transactions AS SELECT * FROM "
        "(VALUES (1, 20170101, 10), (1, 20170301, 30), (2, 20170201, 20)) "
        "rows(user_id, transaction_date, amount)",
    )

    FeatureEngineer(db_path).latest(
        "transactions",
        "last_txn",
        by="user_id",
        order=("transaction_date", "amount"),
        keep="last",
    )

    assert _rows(db_path, "SELECT * FROM last_txn ORDER BY user_id") == [
        (1, 20170301, 30),
        (2, 20170201, 20),
    ]


def test_latest_can_keep_the_first_row(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE transactions AS SELECT * FROM "
        "(VALUES (1, 20170101), (1, 20170301)) rows(user_id, transaction_date)",
    )

    FeatureEngineer(db_path).latest(
        "transactions",
        "first_txn",
        by="user_id",
        order="transaction_date",
        keep="first",
    )

    assert _rows(db_path, "SELECT * FROM first_txn") == [(1, 20170101)]


# ============================================================================
# expect
# ============================================================================


def test_expect_passes_on_a_satisfied_contract(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE ml_features AS SELECT * FROM (VALUES (1, 10), (2, 20)) rows(user_id, score)",
    )

    engineer = FeatureEngineer(db_path).expect(
        "ml_features",
        key="user_id",
        rows=2,
        columns=2,
        nulls=0,
    )

    assert engineer.completed_steps == ("expect:ml_features",)


@pytest.mark.parametrize(
    ("contract", "message"),
    [
        ({"rows": 99}, "rows expected=99"),
        ({"columns": 5}, "columns expected=5"),
        ({"nulls": 4}, "nulls expected=4"),
    ],
)
def test_expect_reports_the_violated_clause(tmp_path, contract, message) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE ml_features AS SELECT * FROM (VALUES (1, 10), (2, 20)) rows(user_id, score)",
    )

    with pytest.raises(FeatureEngineeringError, match=message):
        FeatureEngineer(db_path).expect("ml_features", **contract)


def test_expect_detects_a_broken_key_grain(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE ml_features AS SELECT * FROM (VALUES (1), (1)) rows(user_id); "
        "CREATE TABLE members_merge AS SELECT * FROM (VALUES (1), (2)) rows(user_id)",
    )

    with pytest.raises(FeatureEngineeringError, match="unique keys"):
        FeatureEngineer(db_path).expect("ml_features", key="user_id")
    with pytest.raises(FeatureEngineeringError, match="key set differs from members_merge"):
        FeatureEngineer(db_path).expect(
            "ml_features",
            key="user_id",
            reference_table="members_merge",
        )


# ============================================================================
# sql and apply
# ============================================================================


def test_sql_row_guard_rolls_back_a_statement_that_loses_rows(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE features AS SELECT * FROM (VALUES (1), (2), (3)) rows(user_id)",
    )
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="changed row count for features"):
        engineer.sql("DELETE FROM features WHERE user_id > 1", expect_rows="features")

    assert _rows(db_path, "SELECT count(*) FROM features") == [(3,)]
    assert engineer.sql("DELETE FROM features WHERE user_id > 1") is engineer
    assert _rows(db_path, "SELECT count(*) FROM features") == [(1,)]


def test_failed_sql_leaves_the_database_untouched(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    with pytest.raises(FeatureEngineeringError, match="SQL step failed"):
        FeatureEngineer(db_path).sql("UPDATE missing_table SET score = 2")

    assert _rows(db_path, "SELECT * FROM features") == [(1,)]


def test_apply_runs_callable_with_explicit_table_and_key_contracts(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    calls: list[str] = []

    def create(*, db_path: str, dry_run: bool) -> None:
        assert dry_run is False
        calls.append("create")
        _execute(Path(db_path), "CREATE TABLE derived AS SELECT user_id FROM members_merge")

    def validate(*, db_path: str, table_name: str) -> None:
        calls.append("validate")
        assert _rows(Path(db_path), f'SELECT count(*) FROM "{table_name}"') == [(1,)]

    engineer = FeatureEngineer(db_path)
    result = engineer.apply(
        create,
        requires="members_merge",
        produces="derived",
        kwargs={"dry_run": False},
        key="user_id",
        reference_table="members_merge",
    ).apply(validate, requires="derived", kwargs={"table_name": "derived"})

    assert result is engineer
    assert calls == ["create", "validate"]
    assert engineer.completed_steps == ("create", "validate")
    assert engineer.operation_history[0]["targets"] == {
        "tables": ("members_merge", "derived"),
        "columns": ("user_id",),
        "destination": "derived",
    }
    assert engineer.operation_history[1]["targets"] == {
        "tables": ("derived",),
        "columns": (),
        "destination": "validate",
    }


def test_chain_fails_before_running_when_dependency_is_missing(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    calls: list[str] = []

    with pytest.raises(FeatureEngineeringError, match="missing_input"):
        FeatureEngineer(db_path).apply(
            lambda *, db_path: calls.append(db_path),
            requires="missing_input",
            produces="unused_output",
        )

    assert calls == []


def test_key_grain_failure_stops_after_callable(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    calls: list[str] = []

    def create_duplicate_keys(*, db_path: str) -> None:
        calls.append("create_duplicate_keys")
        _execute(
            Path(db_path),
            "CREATE TABLE duplicate_keys AS SELECT * FROM (VALUES (1), (1)) rows(user_id)",
        )

    with pytest.raises(FeatureEngineeringError, match="key grain failed"):
        FeatureEngineer(db_path).apply(
            create_duplicate_keys,
            requires="members_merge",
            produces="duplicate_keys",
            key="user_id",
            reference_table="members_merge",
        )

    assert calls == ["create_duplicate_keys"]


def test_chain_rejects_missing_database(tmp_path) -> None:
    with pytest.raises(FeatureEngineeringError, match="does not exist"):
        FeatureEngineer(tmp_path / "missing.duckdb").apply(lambda *, db_path: None)


def test_apply_rejects_ambiguous_database_and_key_contracts(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _create_base_database(db_path)
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="cannot override db_path"):
        engineer.apply(lambda **kwargs: None, kwargs={"db_path": "other.duckdb"})
    with pytest.raises(FeatureEngineeringError, match="reference_table requires a key"):
        engineer.apply(lambda **kwargs: None, reference_table="members_merge")
    with pytest.raises(FeatureEngineeringError, match="requires produced tables"):
        engineer.apply(lambda **kwargs: None, key="user_id")


# ============================================================================
# export
# ============================================================================


def test_export_is_chainable_and_writes_parquet(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    output_path = tmp_path / "processed" / "ml_features.parquet"
    _execute(
        db_path,
        "CREATE TABLE ml_features AS SELECT * FROM (VALUES (2), (1)) rows(user_id)",
    )
    engineer = FeatureEngineer(db_path)

    assert engineer.export(output_path) is engineer
    assert output_path.is_file()
    assert duckdb.sql(f"SELECT list(user_id) FROM read_parquet('{output_path}')").fetchone()[0] == [
        1,
        2,
    ]
    assert engineer.completed_steps == ("export",)


def test_export_rejects_two_destinations(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _execute(db_path, "CREATE TABLE ml_features AS SELECT 1 AS user_id")

    with pytest.raises(FeatureEngineeringError, match="either a Parquet output_path"):
        FeatureEngineer(db_path).export(tmp_path / "out.parquet", db_path=tmp_path / "out.duckdb")


def test_domain_specific_feature_methods_are_not_exposed(tmp_path) -> None:
    engineer = FeatureEngineer(tmp_path / "missing.duckdb")

    for name in (
        "last_transaction",
        "membership_history",
        "filter_logs",
        "log_features",
        "transaction_features",
        "member_features",
        "assemble",
        "run",
        "map",
        "map_columns",
        "filter",
        "rename_col",
        "remove_col",
        "duplicate_col",
        "format_datetime",
        "load_parquet",
    ):
        assert not hasattr(engineer, name)


def test_invalid_identifiers_are_rejected_before_touching_the_database(tmp_path) -> None:
    db_path = tmp_path / "features.duckdb"
    _execute(db_path, "CREATE TABLE ml_features AS SELECT 1 AS user_id")
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="invalid SQL identifier"):
        engineer.columns(("ml_features",), cols=("user_id",), rename="bad-name")
    with pytest.raises(FeatureEngineeringError, match="invalid SQL identifier"):
        engineer.aggregate("ml_features", "out", by="user_id", aggs={"bad-name": "count(*)"})

    assert _rows(db_path, "SELECT * FROM ml_features") == [(1,)]
