"""Chain lifecycle: settings, temporary databases, and step observation."""

from __future__ import annotations

import gc
import io
import re
import time
from pathlib import Path

import duckdb
import pytest
from rich.console import Console

from kkbox import FeatureEngineer, observability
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


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _plain(output: str) -> str:
    """Captured console text without the colour codes the palette adds."""

    return _ANSI.sub("", output)


# ============================================================================
# Temporary database ownership
# ============================================================================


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
    Path(f"{working}.wal").touch()

    engineer.close()
    engineer.close()

    assert source.is_file()
    assert not working.exists()
    assert not Path(f"{working}.wal").exists()


def test_owned_temp_database_is_removed_when_engineer_lifetime_ends(tmp_path) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    _execute(source, "CREATE TABLE values_table AS SELECT 1 AS value")

    def create_temporary_chain() -> None:
        engineer = FeatureEngineer(source).set(temp_db_path=working)
        assert engineer.db_path == working
        assert working.is_file()

    create_temporary_chain()
    gc.collect()

    assert source.is_file()
    assert not working.exists()


def test_context_manager_removes_temp_database_after_failure(tmp_path) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    _execute(source, "CREATE TABLE values_table AS SELECT 1 AS value")

    with (
        pytest.raises(RuntimeError, match="research step failed"),
        FeatureEngineer(source) as engineer,
    ):
        engineer.set(temp_db_path=working)
        assert working.is_file()
        raise RuntimeError("research step failed")

    assert source.is_file()
    assert not working.exists()


def test_failed_database_copy_removes_partial_file(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    partial = working.with_suffix(working.suffix + ".partial")
    _execute(source, "CREATE TABLE values_table AS SELECT 1 AS value")
    working.write_bytes(b"stale temporary database")

    def fail_after_partial_copy(source_path: Path, destination_path: Path) -> None:
        del source_path
        Path(destination_path).write_bytes(b"incomplete")
        raise OSError("disk full")

    monkeypatch.setattr("kkbox.feature_engineering.shutil.copy2", fail_after_partial_copy)

    with pytest.raises(OSError, match="disk full"):
        FeatureEngineer(source).set(temp_db_path=working, overwrite=True)

    assert source.is_file()
    assert not working.exists()
    assert not partial.exists()


def test_failed_database_export_preserves_previous_destination(tmp_path, monkeypatch) -> None:
    source = tmp_path / "source.duckdb"
    exported = tmp_path / "exported.duckdb"
    partial = exported.with_suffix(exported.suffix + ".partial")
    _execute(source, "CREATE TABLE values_table AS SELECT 'new' AS value")
    _execute(exported, "CREATE TABLE values_table AS SELECT 'old' AS value")

    # The export rewrites the whole database beside the destination and only
    # then swaps it in. Failing the swap is the moment that matters: the
    # destination must still hold the previous export, and the database written
    # beside it has to go.
    def fail_the_swap(source_path: object, destination_path: object) -> None:
        del source_path, destination_path
        raise OSError("disk full")

    monkeypatch.setattr("kkbox.feature_engineering.os.replace", fail_the_swap)

    with pytest.raises(OSError, match="disk full"):
        FeatureEngineer(source).export(db_path=exported, overwrite=True)

    assert _rows(exported, "SELECT value FROM values_table") == [("old",)]
    assert not partial.exists()


# ============================================================================
# Settings
# ============================================================================


def test_settings_are_applied_to_every_connection(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    spill = tmp_path / "spill"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    engineer = FeatureEngineer(db_path).set(
        threads=3,
        memory_limit="512MB",
        temp_directory=spill,
        preserve_order=False,
    )

    connection = engineer._connect(read_only=True)
    try:
        current = dict(
            connection.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN "
                "('threads', 'memory_limit', 'temp_directory', 'preserve_insertion_order')"
            ).fetchall()
        )
    finally:
        connection.close()

    assert current["threads"] == "3"
    assert current["preserve_insertion_order"] == "false"
    assert current["temp_directory"] == str(spill)
    assert spill.is_dir()
    assert "MiB" in current["memory_limit"] or "MB" in current["memory_limit"]


def test_repeated_set_only_changes_what_is_passed(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    engineer = FeatureEngineer(db_path).set(preserve_order=False, threads=2)
    engineer.set(memory_limit="1GB")

    assert engineer.settings["preserve_order"] is False
    assert engineer.settings["threads"] == 2
    assert engineer.settings["memory_limit"] == "1GB"


def test_invalid_settings_are_rejected(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="threads must be a positive integer"):
        engineer.set(threads=0)
    with pytest.raises(FeatureEngineeringError, match="memory_limit must look like"):
        engineer.set(memory_limit="lots")
    with pytest.raises(FeatureEngineeringError, match="progress_interval"):
        engineer.set(progress_interval=0)


def test_default_progress_interval_animates_the_spinner(tmp_path) -> None:
    engineer = FeatureEngineer(tmp_path / "missing.duckdb")

    assert engineer.settings["progress_interval"] == 0.1


# ============================================================================
# Chain baseline
# ============================================================================


def test_set_establishes_chain_baseline_for_later_summaries(tmp_path, capsys) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    _execute(
        source,
        "CREATE TABLE features AS SELECT * FROM (VALUES (1, 10), (2, 20)) rows(user_id, score)",
    )

    engineer = FeatureEngineer(source).set(temp_db_path=working)

    assert engineer.operation_history[-1]["baseline_established"] is True

    engineer.sql("UPDATE features SET score = score * 10")
    capsys.readouterr()
    engineer.summary()

    output = _plain(capsys.readouterr().out)
    assert "STEP 03 · summary · BASELINE (S01) ↔ CURRENT · TABLES" in output
    assert "SUMMARY · CHAIN BASELINE" not in output
    record = engineer.operation_history[-1]
    assert record["baseline_established"] is False
    score = record["comparison"]["tables"]["features"]["target_columns"]["score"]
    assert score["min_before"] == 10
    assert score["max_after"] == 200
    assert score["content_changed"] is True
    engineer.close()


def test_set_without_baseline_defers_to_first_summary(tmp_path) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    _execute(source, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    engineer = FeatureEngineer(source).set(temp_db_path=working, baseline=False)

    assert "baseline_established" not in engineer.operation_history[-1]

    engineer.summary(emit=False)

    assert engineer.operation_history[-1]["baseline_established"] is True
    engineer.close()


def test_summary_compares_chain_baseline_to_current_column_quality(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE features AS SELECT * FROM "
        "(VALUES (1, 10), (2, NULL), (3, 2)) rows(user_id, score)",
    )
    engineer = FeatureEngineer(db_path)

    engineer.summary()

    baseline_output = _plain(capsys.readouterr().out)
    assert "STEP 01 · summary · SUMMARY · CHAIN BASELINE" in baseline_output
    assert "BEFORE ↔ AFTER" not in baseline_output
    assert "INTEGER" in baseline_output
    assert "Nulls" in baseline_output
    assert "33.33%" in baseline_output
    assert "[2, 10]" in baseline_output
    assert engineer.operation_history[-1]["baseline_established"] is True

    engineer.sql("UPDATE features SET score = score * 10")
    capsys.readouterr()
    engineer.summary()

    current_output = _plain(capsys.readouterr().out)
    assert "STEP 03 · summary · BASELINE (S01) ↔ CURRENT · TABLES" in current_output
    assert "STEP 03 · summary · BASELINE (S01) ↔ CURRENT · COLUMNS · QUALITY" in current_output
    assert "STEP 03 · summary · BASELINE (S01) ↔ CURRENT · COLUMNS · DISTRIBUTION" in current_output

    record = engineer.operation_history[-1]
    score = record["comparison"]["tables"]["features"]["target_columns"]["score"]
    assert record["comparison_basis"] == "chain_summary_baseline"
    assert record["baseline_established"] is False
    assert score["min_before"] == 2
    assert score["max_before"] == 10
    assert score["min_after"] == 20
    assert score["max_after"] == 100
    assert score["null_percentage_before"] == pytest.approx(100 / 3)
    assert score["null_percentage_after"] == pytest.approx(100 / 3)
    assert score["content_changed"] is True

    detached = engineer.last_summary
    detached["features"]["target_columns"]["score"]["min"] = "corrupted"
    assert engineer.last_summary["features"]["target_columns"]["score"]["min"] == 20


def test_selected_table_summary_establishes_complete_chain_baseline(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE first_table AS SELECT 1::BIGINT AS value; "
        "CREATE TABLE second_table AS SELECT 2::BIGINT AS value",
    )
    engineer = FeatureEngineer(db_path)

    engineer.table_summary(("first_table",), emit=False)
    engineer.summary(emit=False)

    comparison = engineer.operation_history[-1]["comparison"]["tables"]
    assert comparison["first_table"]["state"] == "retained"
    assert comparison["second_table"]["state"] == "retained"


# ============================================================================
# Step observation
# ============================================================================


def test_chain_logs_increment_top_level_step_numbers(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    engineer.sql("UPDATE features SET score = 2").table_summary(("features",))

    output = _plain(capsys.readouterr().out)
    assert "═" in output, "each step opens with a full-width banner"
    assert "STEP 01 · sql" in output
    assert "STEP 02 · table_summary" in output
    assert output.count("✔ elapsed in ") == 2, "each step settles its own timing line"
    assert "STEP 02 · table_summary · SUMMARY · CHAIN BASELINE" in output
    assert [record["step_number"] for record in engineer.operation_history] == [1, 2]


def test_step_description_reaches_the_report_and_the_history(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    engineer.sql("UPDATE features SET score = 2", desc="scale the pilot cohort")

    output = _plain(capsys.readouterr().out)
    blank, banner, header, description, scope = output.splitlines()[:5]
    assert blank == "", "a blank line separates the previous step"
    assert set(banner) == {"═"}
    assert header == "STEP 01 · sql"
    assert description == '  "scale the pilot cohort"'
    assert scope == "  tables: all"
    record = engineer.operation_history[-1]
    assert record["description"] == "scale the pilot cohort"


def test_only_set_names_the_databases_it_chooses(tmp_path, capsys) -> None:
    source = tmp_path / "source.duckdb"
    working = tmp_path / "work.duckdb"
    _execute(source, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    engineer = FeatureEngineer(source).set(temp_db_path=working)

    scope = _plain(capsys.readouterr().out).splitlines()
    assert any(line.startswith(f"  src: {source}"[:60]) for line in scope)
    assert any(line.startswith(f"  tmp: {working}"[:60]) for line in scope)

    engineer.sql("UPDATE features SET score = 2")

    # Later steps inherit that database, so they do not repeat it.
    later = _plain(capsys.readouterr().out).splitlines()
    assert not [line for line in later if line.startswith(("  src:", "  tmp:", "  db:"))]
    assert "  tables: all" in later
    engineer.close()


def test_set_in_place_names_one_database(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")

    FeatureEngineer(db_path).set()

    lines = _plain(capsys.readouterr().out).splitlines()
    assert any(line.startswith(f"  db: {db_path}"[:60]) for line in lines)


def test_scope_fields_are_one_key_value_per_line(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE v1 AS SELECT * FROM (VALUES (1)) rows(id); "
        "CREATE TABLE v2 AS SELECT * FROM (VALUES (2)) rows(id)",
    )
    engineer = FeatureEngineer(db_path).set()
    capsys.readouterr()

    engineer.concat_tables(("v1", "v2"), "merged", key="id")

    scope = [
        line
        for line in _plain(capsys.readouterr().out).splitlines()
        if line.startswith("  ") and ":" in line
    ]
    assert scope[:3] == ["  tables: v1, v2, merged", "  cols:   id", "  dest:   merged"]
    assert not any("·" in line for line in scope), "fields no longer share one line"
    engineer.close()


def test_step_without_description_records_none(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    engineer.sql("UPDATE features SET score = 2")

    assert engineer.operation_history[-1]["description"] is None


def test_failed_step_records_description_and_unchanged_result(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    with pytest.raises(FeatureEngineeringError, match="SQL step failed"):
        engineer.sql("UPDATE missing_table SET score = 2", desc="typo on purpose")

    output = _plain(capsys.readouterr().out)
    assert output.lstrip("\n").startswith("═")
    assert "STEP 01 · sql" in output
    assert "✖ elapsed in " in output, "a failed step settles with the failure mark"
    assert '"typo on purpose"' in output
    assert "STEP 01 · sql · BEFORE ↔ AFTER · TABLES" in output
    assert "retained" in output
    assert "STEP 01 · sql · ERROR" in output
    assert "FeatureEngineeringError" in output
    record = engineer.operation_history[-1]
    assert record["step_number"] == 1
    assert record["status"] == "failed"
    assert record["description"] == "typo on purpose"
    assert record["comparison"]["tables"]["features"]["row_count_delta"] == 0
    assert "FeatureEngineeringError" in record["error"]


def test_elapsed_progress_refreshes_one_terminal_line(tmp_path) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    output = io.StringIO()
    engineer = FeatureEngineer(db_path, progress_interval=0.01)
    engineer._reporter._console = Console(
        file=output,
        force_terminal=True,
        force_interactive=True,
        color_system=None,
        width=100,
    )

    engineer._reporter.start_progress()
    time.sleep(0.25)
    engineer._reporter.finish_progress(ok=True)

    progress_output = output.getvalue()
    assert "\r" in progress_output
    assert progress_output.rstrip().endswith("✔ elapsed in 00:00")
    frames = {frame for frame in observability.SPINNER if frame in progress_output}
    assert len(frames) > 1, "the spinner animates while the step runs"
    assert "STEP" not in progress_output, "the timing line carries no step annotation"


def test_step_logging_can_be_disabled(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path, log_steps=False)

    engineer.sql("UPDATE features SET score = 2")

    assert _plain(capsys.readouterr().out) == ""
    assert engineer.operation_history == ()


def test_console_failure_does_not_abort_or_mask_transform(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(db_path, "CREATE TABLE features AS SELECT 1::BIGINT AS score")
    engineer = FeatureEngineer(db_path)

    def fail_console(*args, **kwargs) -> None:
        del args, kwargs
        raise BrokenPipeError("closed consumer")

    with monkeypatch.context() as patch:
        patch.setattr(engineer._reporter._console, "print", fail_console)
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


# ============================================================================
# Report formatting
# ============================================================================


def test_each_relation_state_reports_only_what_it_can(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE keep AS SELECT * FROM (VALUES (1), (2)) rows(user_id); "
        "CREATE TABLE gone AS SELECT * FROM (VALUES (1, 10), (2, 20)) rows(user_id, score)",
    )
    engineer = FeatureEngineer(db_path).set()

    engineer.sql("DROP TABLE gone")
    engineer.sql("CREATE TABLE fresh AS SELECT * FROM (VALUES (1), (2), (3)) rows(user_id)")
    capsys.readouterr()
    engineer.summary()

    lines = _plain(capsys.readouterr().out).splitlines()

    removed = [line for line in lines if "gone" in line and "removed" in line]
    assert removed, "expected the dropped table and its columns to be reported"
    for line in removed:
        cells = [cell.strip() for cell in line.strip("│ ").split("│")]
        # Only Table, Column, and State carry text; every metric collapses to an em dash.
        assert all(cell in {"gone", "removed", "user_id", "score", "—"} for cell in cells), line
        assert "—" in cells

    created = [line for line in lines if "fresh" in line and "created" in line]
    assert created, "expected the new table and its column to be reported"
    for line in created:
        assert "→" not in line, line
    assert any("created" in line and "3" in line for line in created)

    assert any("keep" in line and "retained" in line for line in lines)
    engineer.close()


def test_colour_marks_state_and_can_be_switched_off(tmp_path, capsys) -> None:
    db_path = tmp_path / "work.duckdb"
    _execute(
        db_path,
        "CREATE TABLE keep AS SELECT 1::BIGINT AS user_id; "
        "CREATE TABLE gone AS SELECT 1::BIGINT AS user_id",
    )
    engineer = FeatureEngineer(db_path).set(color=True)

    engineer.sql("DROP TABLE gone")
    capsys.readouterr()
    engineer.summary()

    coloured = capsys.readouterr().out.splitlines()

    removed_line = next(line for line in coloured if "removed" in line)
    assert "\x1b[31m" in removed_line, "a removed relation should be red"
    retained_line = next(line for line in coloured if "retained" in line)
    assert "\x1b[37m" in retained_line, "an untouched relation should be white"

    engineer.set(color=True)
    engineer.sql("CREATE TABLE fresh AS SELECT 1::BIGINT AS user_id")
    engineer.sql("ALTER TABLE keep ALTER user_id TYPE INTEGER")
    capsys.readouterr()
    engineer.summary()

    coloured = capsys.readouterr().out.splitlines()
    assert any("\x1b[32m" in line and "created" in line for line in coloured), "new is green"
    assert any("\x1b[34m" in line for line in coloured), "a changed value is blue"

    engineer.set(color=False)
    capsys.readouterr()
    engineer.summary()

    assert "\x1b[" not in capsys.readouterr().out
    engineer.close()


def test_cells_are_immune_to_console_markup() -> None:
    # Cells are Text, not markup strings, so a value shaped like a Rich tag
    # renders literally instead of being parsed away.
    output = io.StringIO()
    console = Console(file=output, width=80, color_system=None)

    console.print(observability.pair_cell("[bold]", "[dim]"))
    console.print(observability.numeric_cell(None, "[red]"))

    rendered = output.getvalue()
    assert "[bold]" in rendered
    assert "[dim]" in rendered
    assert "[red]" in rendered


def test_state_decides_how_a_metric_cell_renders() -> None:
    assert observability.is_gone("removed") is True
    assert observability.is_gone("missing") is True
    assert observability.is_gone("created") is False
    assert observability.is_new("created") is True
    assert observability.is_new("retained") is False

    assert observability.transition_cell("removed", 10, None).plain == "—"
    assert observability.transition_cell("removed", 10, None).style == observability.REMOVED
    assert observability.transition_cell("created", None, 3).style == observability.CREATED
    assert observability.numeric_cell(10, 13).style == observability.CHANGED
    assert observability.numeric_cell(10, 10).style == observability.NEUTRAL
    assert observability.transition_cell("created", None, 650_419).plain == "650,419"
    assert observability.transition_cell("retained", 10, 13).plain == "10 ――(Δ +3)――→ 13"
    assert (
        observability.transition_cell("created", None, "BIGINT", pair=observability.pair_cell).plain
        == "BIGINT"
    )


def test_cell_formatters_reserve_delta_for_numeric_changes() -> None:
    assert observability.numeric_cell(10, 13).plain == "10 ――(Δ +3)――→ 13"
    assert observability.numeric_cell(5, 5).plain == "5"
    assert observability.numeric_cell(None, None).plain == "—"
    assert observability.numeric_cell(None, 7).plain == "— → 7"
    assert observability.pair_cell("VARCHAR", "BIGINT").plain == "VARCHAR → BIGINT"
    assert observability.pair_cell("BIGINT", "BIGINT").plain == "BIGINT"
    assert observability.content_cell(True).plain == "changed"
    assert observability.content_cell(None).plain == "—"
    assert (
        observability.format_profile_range(
            {"exists": True, "type": "VARCHAR", "min": "alpha", "max": "omega"}
        )
        is None
    )
    assert (
        observability.format_profile_range({"exists": True, "type": "INTEGER", "min": 2, "max": 10})
        == "[2, 10]"
    )
    assert (
        observability.nullity_cell(
            {"null_count": 1, "null_percentage": 50.0},
            {"null_count": 0, "null_percentage": 0.0},
        ).plain
        == "1 (50.00%) ――(Δ -1; -50.00 pp)――→ 0 (0.00%)"
    )
    assert (
        observability.nullity_cell(
            {"null_count": 1, "null_percentage": 50.0},
            {"null_count": 1, "null_percentage": 50.0},
        ).plain
        == "1 (50.00%)"
    )
