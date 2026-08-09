"""Strict, restartable orchestration for the legacy KKBox research transforms."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import duckdb

from kkbox._legacy import feature_steps as legacy_feature_steps
from kkbox._legacy import pipeline_steps as legacy_pipeline_steps
from kkbox.config import PipelineConfig, RawConfig
from kkbox.feature_engineering import (
    FeatureEngineer,
    FeatureEngineeringError,
    FeatureValidationError,
)
from kkbox.manifest import load_json, sha256_file, write_json_atomic
from kkbox.raw import verify as verify_raw


class PipelineError(RuntimeError):
    """Raised when a pipeline contract or reproducibility check fails."""


STAGES = ("ingest", "merge", "filters", "sequences", "features")
MERGE_TABLES = ("train_merge", "transactions_merge", "user_logs_merge", "members_merge")
CHECKPOINT_TABLES = {
    "merge": (*MERGE_TABLES, "user_id_map"),
    "filters": MERGE_TABLES,
    "sequences": (*MERGE_TABLES, "transactions_seq"),
}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(name: str) -> str:
    if not _IDENTIFIER.fullmatch(name):
        raise PipelineError(f"unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def _sql_string(value: str | Path) -> str:
    return str(value).replace("'", "''")


def _load_legacy_module(config: PipelineConfig, filename: str, module_name: str) -> ModuleType:
    del config, module_name
    modules = {
        "main.py": legacy_pipeline_steps,
        "feature-engineer-for-ml.py": legacy_feature_steps,
    }
    try:
        return modules[filename]
    except KeyError as error:
        raise PipelineError(f"unknown legacy transform module: {filename}") from error


def _raw_config(config: PipelineConfig) -> RawConfig:
    return RawConfig.load(config.project_root / "configs" / "raw_sources.toml")


def _raw_manifest_hash(config: PipelineConfig) -> str:
    return sha256_file(_raw_config(config).lock_manifest)


def _validate_version_pairs(config: PipelineConfig) -> None:
    expected = {"train", "transactions", "user_logs"}
    if set(config.version_pairs) != expected:
        raise PipelineError(
            f"version pair contract mismatch; expected {sorted(expected)}, "
            f"found {sorted(config.version_pairs)}"
        )
    for family, pair in config.version_pairs.items():
        if len(pair) != 2 or any(name not in config.inputs for name in pair):
            raise PipelineError(f"invalid {family} version pair: {pair!r}")


def _reset_work_database(config: PipelineConfig) -> None:
    config.work_db.parent.mkdir(parents=True, exist_ok=True)
    config.work_db.unlink(missing_ok=True)
    Path(f"{config.work_db}.wal").unlink(missing_ok=True)


def _remove_generated_outputs(config: PipelineConfig) -> None:
    data_root = (config.project_root / "data").resolve()
    for directory in (config.stages_dir, config.processed_dir):
        resolved = directory.resolve()
        if not resolved.is_relative_to(data_root) or resolved == data_root:
            raise PipelineError(f"refusing to clean unsafe data path: {resolved}")
        if directory.exists():
            shutil.rmtree(directory)

    manifest_root = (config.project_root / "manifests").resolve()
    resolved_manifest_dir = config.stage_manifest_dir.resolve()
    if not resolved_manifest_dir.is_relative_to(manifest_root):
        raise PipelineError(f"refusing to clean unsafe manifest path: {resolved_manifest_dir}")
    if config.stage_manifest_dir.exists():
        shutil.rmtree(config.stage_manifest_dir)


def _database_objects(connection: duckdb.DuckDBPyConnection) -> set[str]:
    return {row[0] for row in connection.execute("SHOW TABLES").fetchall()}


def _require_tables(db_path: Path, tables: tuple[str, ...] | list[str]) -> None:
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        existing = _database_objects(connection)
        missing = sorted(set(tables) - existing)
        if missing:
            raise PipelineError("missing required DuckDB tables: " + ", ".join(missing))
        empty = [
            table
            for table in tables
            if connection.execute(f"SELECT count(*) FROM {_ident(table)}").fetchone()[0] == 0
        ]
        if empty:
            raise PipelineError("required DuckDB tables are empty: " + ", ".join(empty))
    finally:
        connection.close()


def _require_columns(db_path: Path, contracts: dict[str, tuple[str, ...]]) -> None:
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        for table, required in contracts.items():
            columns = {row[0] for row in connection.execute(f"DESCRIBE {_ident(table)}").fetchall()}
            missing = sorted(set(required) - columns)
            if missing:
                raise PipelineError(f"{table} is missing columns: {', '.join(missing)}")
    finally:
        connection.close()


def _assert_common_users(db_path: Path, tables: tuple[str, ...], column: str) -> None:
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        reference = tables[0]
        counts = {
            table: connection.execute(
                f"SELECT count(DISTINCT {_ident(column)}) FROM {_ident(table)}"
            ).fetchone()[0]
            for table in tables
        }
        mismatched = []
        for table in tables[1:]:
            has_difference = connection.execute(
                "SELECT EXISTS ("
                "SELECT * FROM ("
                f"(SELECT DISTINCT {_ident(column)} FROM {_ident(reference)} "
                f"EXCEPT SELECT DISTINCT {_ident(column)} FROM {_ident(table)}) "
                "UNION ALL "
                f"(SELECT DISTINCT {_ident(column)} FROM {_ident(table)} "
                f"EXCEPT SELECT DISTINCT {_ident(column)} FROM {_ident(reference)})"
                ") AS differences)"
            ).fetchone()[0]
            if has_difference:
                mismatched.append(table)
    finally:
        connection.close()
    if len(set(counts.values())) != 1 or mismatched:
        raise PipelineError(
            f"common-user invariant failed for {column}: counts={counts}, "
            f"set_mismatches={mismatched}"
        )


def _assert_feature_user_grain(
    db_path: Path, table: str, reference_table: str = "members_merge"
) -> None:
    """Require one feature row for every reference user and no extra users."""
    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        row_count, unique_users, null_users = connection.execute(
            f"SELECT count(*), count(DISTINCT user_id), "
            f"count(*) FILTER (WHERE user_id IS NULL) FROM {_ident(table)}"
        ).fetchone()
        reference_users = connection.execute(
            f"SELECT count(DISTINCT user_id) FROM {_ident(reference_table)}"
        ).fetchone()[0]
        has_set_difference = connection.execute(
            "SELECT EXISTS ("
            "SELECT * FROM ("
            f"(SELECT DISTINCT user_id FROM {_ident(reference_table)} "
            f"EXCEPT SELECT DISTINCT user_id FROM {_ident(table)}) "
            "UNION ALL "
            f"(SELECT DISTINCT user_id FROM {_ident(table)} "
            f"EXCEPT SELECT DISTINCT user_id FROM {_ident(reference_table)})"
            ") AS differences)"
        ).fetchone()[0]
    finally:
        connection.close()

    if (
        null_users
        or row_count != unique_users
        or unique_users != reference_users
        or has_set_difference
    ):
        raise PipelineError(
            f"feature user grain failed for {table}: rows={row_count}, "
            f"unique_users={unique_users}, null_users={null_users}, "
            f"reference_users={reference_users}, set_difference={has_set_difference}"
        )


def _filter_mapped_churn_transition(
    db_path: Path,
    *,
    train_v1_table: str,
    train_v2_table: str,
    target_tables: tuple[str, ...],
    v1_churn_value: int,
    v2_churn_values: tuple[int, ...],
) -> None:
    """Filter integer-mapped merge tables using the canonical string train pair."""
    if not v2_churn_values:
        raise PipelineError("v2 churn transition values cannot be empty")
    allowed_v2 = ", ".join(str(int(value)) for value in v2_churn_values)
    connection = duckdb.connect(str(db_path))
    transaction_started = False
    try:
        existing = _database_objects(connection)
        required = {train_v1_table, train_v2_table, "user_id_map", *target_tables}
        missing = sorted(required - existing)
        if missing:
            raise PipelineError("missing mapped churn-transition tables: " + ", ".join(missing))

        connection.execute("BEGIN TRANSACTION")
        transaction_started = True
        connection.execute(
            "CREATE OR REPLACE TEMP TABLE eligible_transition_user_ids AS "
            "SELECT DISTINCT mapping.user_id "
            f"FROM {_ident(train_v1_table)} AS v1 "
            f"JOIN {_ident(train_v2_table)} AS v2 USING (msno) "
            "JOIN user_id_map AS mapping USING (msno) "
            f"WHERE v1.is_churn = {int(v1_churn_value)} "
            f"AND v2.is_churn IN ({allowed_v2})"
        )
        eligible_count = connection.execute(
            "SELECT count(*) FROM eligible_transition_user_ids"
        ).fetchone()[0]
        if eligible_count == 0:
            raise PipelineError("mapped churn transition produced no eligible users")

        for table in target_tables:
            replacement = f"{table}_transition_filtered"
            connection.execute(
                f"CREATE OR REPLACE TABLE {_ident(replacement)} AS "
                f"SELECT target.* FROM {_ident(table)} AS target "
                "JOIN eligible_transition_user_ids AS eligible "
                "ON target.msno = eligible.user_id"
            )
            connection.execute(f"DROP TABLE {_ident(table)}")
            connection.execute(f"ALTER TABLE {_ident(replacement)} RENAME TO {_ident(table)}")
        connection.execute("COMMIT")
        transaction_started = False
    except Exception:
        if transaction_started:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


def _table_metadata(connection: duckdb.DuckDBPyConnection, table: str) -> dict[str, Any]:
    description = connection.execute(f"DESCRIBE {_ident(table)}").fetchall()
    schema = [{"name": row[0], "type": row[1]} for row in description]
    hash_args = ", ".join(_ident(item["name"]) for item in schema)
    row_count, xor_hash, sum_hash = connection.execute(
        f"SELECT count(*), bit_xor(hash({hash_args})), "
        f"sum(hash({hash_args})::HUGEINT) FROM {_ident(table)}"
    ).fetchone()
    fingerprint_payload = json.dumps(
        {
            "row_count": row_count,
            "schema": schema,
            "xor_hash": str(xor_hash),
            "sum_hash": str(sum_hash),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "row_count": row_count,
        "schema": schema,
        "content_fingerprint": hashlib.sha256(fingerprint_payload).hexdigest(),
        "fingerprint_components": {
            "xor_hash": str(xor_hash),
            "sum_hash": str(sum_hash),
        },
    }


def _export_table(
    connection: duckdb.DuckDBPyConnection, table: str, output: Path
) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.parquet")
    partial.unlink(missing_ok=True)
    metadata = _table_metadata(connection, table)
    connection.execute(
        f"COPY (SELECT * FROM {_ident(table)} ORDER BY ALL) TO '{_sql_string(partial)}' "
        "(FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 122880)"
    )
    os.replace(partial, output)
    metadata["path"] = str(output.relative_to(output.parents[2]))
    metadata["bytes"] = output.stat().st_size
    metadata["file_sha256"] = sha256_file(output)
    return metadata


def _write_stage_manifest(
    config: PipelineConfig, stage: str, tables: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    payload = {
        "schema_version": 1,
        "stage": stage,
        "input_manifest_sha256": _raw_manifest_hash(config),
        "tables": tables,
    }
    write_json_atomic(config.stage_manifest_dir / f"{stage}.json", payload)
    return payload


def _checkpoint(config: PipelineConfig, stage: str, tables: tuple[str, ...]) -> None:
    _require_tables(config.work_db, tables)
    stage_dir = config.stages_dir / stage
    connection = duckdb.connect(str(config.work_db))
    try:
        connection.execute(f"PRAGMA threads={config.threads}")
        metadata = {
            table: _export_table(connection, table, stage_dir / f"{table}.parquet")
            for table in tables
        }
    finally:
        connection.close()
    _write_stage_manifest(config, stage, metadata)


def _verify_checkpoint(config: PipelineConfig, stage: str) -> dict[str, Any]:
    manifest_path = config.stage_manifest_dir / f"{stage}.json"
    manifest = load_json(manifest_path)
    if not manifest:
        raise PipelineError(f"missing stage manifest: {manifest_path}")
    if manifest.get("input_manifest_sha256") != _raw_manifest_hash(config):
        raise PipelineError(f"{stage}: raw input manifest hash changed")

    for table, expected in manifest.get("tables", {}).items():
        path = config.stages_dir / stage / f"{table}.parquet"
        if not path.exists():
            raise PipelineError(f"{stage}: missing checkpoint {path}")
        actual_file_sha = sha256_file(path)
        if actual_file_sha != expected.get("file_sha256"):
            raise PipelineError(f"{stage}.{table}: checkpoint SHA-256 mismatch")
        connection = duckdb.connect(":memory:")
        try:
            connection.execute(
                f"CREATE VIEW {_ident(table)} AS SELECT * FROM read_parquet('{_sql_string(path)}')"
            )
            actual = _table_metadata(connection, table)
        finally:
            connection.close()
        for field in ("row_count", "schema", "content_fingerprint"):
            if actual[field] != expected.get(field):
                raise PipelineError(f"{stage}.{table}: {field} mismatch")
    return manifest


def _restore_checkpoint(config: PipelineConfig, stage: str) -> None:
    manifest = _verify_checkpoint(config, stage)
    connection = duckdb.connect(str(config.work_db))
    try:
        connection.execute(f"PRAGMA threads={config.threads}")
        for table in manifest["tables"]:
            path = config.stages_dir / stage / f"{table}.parquet"
            connection.execute(
                f"CREATE TABLE {_ident(table)} AS SELECT * FROM read_parquet('{_sql_string(path)}')"
            )
    finally:
        connection.close()


def _initialize_raw_tables(
    config: PipelineConfig, raw_manifest: dict[str, Any], write_manifest: bool
) -> None:
    _validate_version_pairs(config)
    if not config.raw_db.is_file():
        raise PipelineError(f"missing canonical raw DuckDB: {config.raw_db}")
    config.work_db.parent.mkdir(parents=True, exist_ok=True)
    partial = config.work_db.with_suffix(".partial.duckdb")
    partial.unlink(missing_ok=True)
    try:
        shutil.copy2(config.raw_db, partial)
        os.replace(partial, config.work_db)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    connection = duckdb.connect(str(config.work_db))
    try:
        connection.execute(f"PRAGMA threads={config.threads}")
        existing = _database_objects(connection)
        missing = sorted(set(config.inputs.values()) - existing)
        if missing:
            raise PipelineError(
                "missing canonical raw DuckDB tables: " + ", ".join(missing)
            )
        for logical_table, source_table in config.inputs.items():
            if logical_table != source_table:
                connection.execute(
                    f"ALTER TABLE {_ident(source_table)} RENAME TO {_ident(logical_table)}"
                )
    finally:
        connection.close()
    _require_tables(config.work_db, tuple(config.inputs))

    if write_manifest:
        raw_tables = raw_manifest.get("database", {}).get("tables", {})
        tables: dict[str, dict[str, Any]] = {}
        for logical_table, source_table in config.inputs.items():
            record = raw_tables.get(source_table)
            if record is None:
                raise PipelineError(
                    f"raw manifest has no canonical DuckDB table record for {source_table}"
                )
            tables[logical_table] = {
                "source_database": config.raw_db.name,
                "source_table": source_table,
                "row_count": record["row_count"],
                "schema": record["schema"],
                "content_fingerprint": record["content_fingerprint"],
            }
        _write_stage_manifest(config, "ingest", tables)


def _run_merge(config: PipelineConfig) -> None:
    legacy = _load_legacy_module(config, "main.py", "_kkbox_legacy_pipeline")
    raw_tables = tuple(config.inputs)
    _require_tables(config.work_db, raw_tables)
    legacy.create_merge_tables(
        db_path=str(config.work_db),
        base_names=["raw_train", "raw_transactions", "raw_user_logs", "raw_members"],
        drop_source_tables=False,
    )
    _require_tables(config.work_db, MERGE_TABLES)

    # Build the stable ID domain from the full unfiltered raw union. The legacy
    # research artifacts use this 7.3M-user domain, so filtering first would
    # silently renumber the retained cohort and break fingerprint comparison.
    legacy.create_user_id_mapping(
        db_path=str(config.work_db),
        target_tables=list(MERGE_TABLES),
        mapping_table_name="user_id_map",
    )
    legacy.filter_common_msno(
        db_path=str(config.work_db), target_tables=list(MERGE_TABLES), id_col="msno"
    )
    train_v1, train_v2 = config.version_pairs["train"]
    _filter_mapped_churn_transition(
        config.work_db,
        train_v1_table=train_v1,
        train_v2_table=train_v2,
        target_tables=MERGE_TABLES,
        v1_churn_value=0,
        v2_churn_values=(0, 1),
    )
    _require_tables(config.work_db, MERGE_TABLES)
    _require_columns(config.work_db, {table: ("msno",) for table in MERGE_TABLES})
    _assert_common_users(config.work_db, MERGE_TABLES, "msno")

    legacy.convert_gender_to_int(db_path=str(config.work_db), table_name="members_merge")
    legacy.convert_date_fields(db_path=str(config.work_db), target_tables=list(MERGE_TABLES))
    legacy.rename_msno_to_user_id(db_path=str(config.work_db), target_tables=list(MERGE_TABLES))
    _require_tables(config.work_db, (*MERGE_TABLES, "user_id_map"))
    _require_columns(config.work_db, {table: ("user_id",) for table in MERGE_TABLES})
    _assert_common_users(config.work_db, MERGE_TABLES, "user_id")
    _checkpoint(config, "merge", CHECKPOINT_TABLES["merge"])


def _run_filters(config: PipelineConfig) -> None:
    legacy = _load_legacy_module(config, "main.py", "_kkbox_legacy_pipeline")
    targets = list(MERGE_TABLES)
    _require_tables(config.work_db, MERGE_TABLES)
    legacy.exclude_duplicate_transaction_users(
        db_path=str(config.work_db),
        transactions_table="transactions_merge",
        target_tables=targets,
        date_col="transaction_date",
        min_txn_count=2,
        dry_run=False,
    )
    legacy.nullify_out_of_range(
        db_path=str(config.work_db),
        table_name="user_logs_merge",
        column_name="total_secs",
        min_val=0,
        max_val=86400,
    )
    legacy.exclude_null_total_secs_users(
        db_path=str(config.work_db),
        logs_table="user_logs_merge",
        target_tables=targets,
        dry_run=False,
    )
    legacy.exclude_out_of_range_expire_date_users(
        db_path=str(config.work_db),
        transactions_table="transactions_merge",
        target_tables=targets,
        min_year=2015,
        max_year=2017,
        dry_run=False,
    )
    _require_tables(config.work_db, MERGE_TABLES)
    _assert_common_users(config.work_db, MERGE_TABLES, "user_id")
    _checkpoint(config, "filters", CHECKPOINT_TABLES["filters"])


def _run_sequences(config: PipelineConfig) -> None:
    legacy = _load_legacy_module(config, "main.py", "_kkbox_legacy_pipeline")
    targets = [*MERGE_TABLES, "transactions_seq"]
    _require_tables(config.work_db, MERGE_TABLES)
    legacy.create_transactions_seq(
        db_path=str(config.work_db),
        source_table="transactions_merge",
        target_table="transactions_seq",
        gap_days=30,
        cutoff_date="2017-03-31",
    )
    legacy.add_actual_plan_days(db_path=str(config.work_db), seq_table="transactions_seq")
    legacy.exclude_out_of_range_actual_plan_days_users(
        db_path=str(config.work_db),
        seq_table="transactions_seq",
        target_tables=targets,
        non_cancel_min=1,
        non_cancel_max=410,
        cancel_min=-410,
        cancel_max=0,
        dry_run=False,
    )
    legacy.add_plan_days_diff(db_path=str(config.work_db), seq_table="transactions_seq")
    legacy.exclude_cancel_expire_before_prev_transaction_users(
        db_path=str(config.work_db),
        seq_table="transactions_seq",
        target_tables=targets,
        dry_run=False,
    )
    legacy.exclude_cancel_expire_before_prev_prev_expire_users(
        db_path=str(config.work_db),
        seq_table="transactions_seq",
        target_tables=targets,
        dry_run=False,
    )
    legacy.exclude_consecutive_cancel_users(
        db_path=str(config.work_db),
        seq_table="transactions_seq",
        target_tables=targets,
        dry_run=False,
    )
    legacy.add_march_2017_last_txn_info(
        db_path=str(config.work_db),
        members_table="members_merge",
        seq_table="transactions_seq",
        dry_run=False,
    )
    legacy.add_is_churn_to_members(
        db_path=str(config.work_db),
        members_table="members_merge",
        train_table="train_merge",
        dry_run=False,
    )
    legacy.add_converted_column(
        db_path=str(config.work_db),
        table_name="user_logs_merge",
        source_col="total_secs",
        target_col="total_hours",
        divisor=3600,
        force_overwrite=True,
    )
    _require_tables(config.work_db, (*MERGE_TABLES, "transactions_seq"))
    _require_columns(
        config.work_db,
        {
            "transactions_seq": ("actual_plan_days", "plan_days_diff"),
            "members_merge": ("last_expire_date", "is_churn"),
            "user_logs_merge": ("total_hours",),
        },
    )
    _assert_common_users(config.work_db, (*MERGE_TABLES, "transactions_seq"), "user_id")
    _checkpoint(config, "sequences", CHECKPOINT_TABLES["sequences"])


def _final_statistics(
    connection: duckdb.DuckDBPyConnection, table: str, config: PipelineConfig
) -> dict[str, Any]:
    description = connection.execute(f"DESCRIBE {_ident(table)}").fetchall()
    columns = [row[0] for row in description]
    row_count = connection.execute(f"SELECT count(*) FROM {_ident(table)}").fetchone()[0]
    unique_users = connection.execute(
        f"SELECT count(DISTINCT user_id) FROM {_ident(table)}"
    ).fetchone()[0]
    null_counts = connection.execute(
        "SELECT "
        + ", ".join(f"count(*) FILTER (WHERE {_ident(column)} IS NULL)" for column in columns)
        + f" FROM {_ident(table)}"
    ).fetchone()
    total_nulls = sum(null_counts)
    actual = (row_count, len(columns), unique_users, total_nulls)
    expected = (
        config.expected_rows,
        config.expected_columns,
        config.expected_unique_users,
        config.expected_nulls,
    )
    if actual != expected:
        raise PipelineError(
            "final feature contract mismatch; "
            f"expected rows/columns/users/nulls={expected}, found {actual}"
        )
    return {
        "row_count": row_count,
        "column_count": len(columns),
        "unique_users": unique_users,
        "null_count": total_nulls,
        "schema": [{"name": row[0], "type": row[1]} for row in description],
    }


def _run_features(config: PipelineConfig) -> None:
    _require_tables(config.work_db, (*MERGE_TABLES, "transactions_seq"))
    try:
        (
            FeatureEngineer(config.work_db)
            .apply(
                legacy_feature_steps.create_user_last_txn,
                requires=("members_merge", "transactions_seq"),
                produces="user_last_txn",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.create_user_membership_history,
                requires=("members_merge", "transactions_seq"),
                produces="user_membership_history",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.create_user_logs_filtered,
                requires=("user_logs_merge", "user_last_txn"),
                produces="user_logs_filtered",
            )
            .apply(
                legacy_feature_steps.create_user_logs_features,
                requires=("user_last_txn", "user_logs_filtered"),
                produces="user_logs_features",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.create_transactions_features,
                requires=(
                    "user_last_txn",
                    "user_membership_history",
                    "transactions_seq",
                ),
                produces="transactions_features",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.create_members_features,
                requires=("members_merge", "transactions_seq"),
                produces="members_features",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.create_ml_features,
                requires=(
                    "members_merge",
                    "user_logs_features",
                    "transactions_features",
                    "members_features",
                ),
                produces="ml_features",
                key="user_id",
                reference_table="members_merge",
            )
            .apply(
                legacy_feature_steps.validate_ml_features,
                requires="ml_features",
            )
        )
    except (FeatureEngineeringError, FeatureValidationError) as error:
        raise PipelineError(str(error)) from error

    connection = duckdb.connect(str(config.work_db))
    try:
        final_stats = _final_statistics(connection, "ml_features", config)
        output = config.processed_dir / "ml_features.parquet"
        metadata = _export_table(connection, "ml_features", output)
    finally:
        connection.close()
    metadata.update(final_stats)
    _write_stage_manifest(config, "features", {"ml_features": metadata})


def run_pipeline(
    config: PipelineConfig,
    from_stage: str = "ingest",
    to_stage: str = "features",
    clean: bool = False,
) -> list[str]:
    if from_stage not in STAGES or to_stage not in STAGES:
        raise PipelineError(f"stages must be chosen from {STAGES}")
    start = STAGES.index(from_stage)
    end = STAGES.index(to_stage)
    if start > end:
        raise PipelineError(f"--from {from_stage} comes after --to {to_stage}")
    if clean and from_stage != "ingest":
        raise PipelineError("--clean requires --from ingest because it removes checkpoints")

    raw_manifest = verify_raw(_raw_config(config))
    if clean:
        _remove_generated_outputs(config)
    _reset_work_database(config)

    if start == 0:
        _initialize_raw_tables(config, raw_manifest, write_manifest=True)
    elif start == 1:
        _initialize_raw_tables(config, raw_manifest, write_manifest=False)
    else:
        _restore_checkpoint(config, STAGES[start - 1])

    runners = {
        "merge": _run_merge,
        "filters": _run_filters,
        "sequences": _run_sequences,
        "features": _run_features,
    }
    completed: list[str] = []
    for stage in STAGES[start : end + 1]:
        if stage != "ingest":
            runners[stage](config)
        completed.append(stage)
    return completed


def verify_pipeline(config: PipelineConfig) -> dict[str, Any]:
    verify_raw(_raw_config(config))
    for stage in STAGES:
        manifest_path = config.stage_manifest_dir / f"{stage}.json"
        manifest = load_json(manifest_path)
        if not manifest:
            raise PipelineError(f"missing stage manifest: {manifest_path}")
        if manifest.get("input_manifest_sha256") != _raw_manifest_hash(config):
            raise PipelineError(f"{stage}: raw input manifest hash changed")
        if stage in CHECKPOINT_TABLES:
            _verify_checkpoint(config, stage)

    feature_manifest = load_json(config.stage_manifest_dir / "features.json")
    expected = feature_manifest.get("tables", {}).get("ml_features")
    output = config.processed_dir / "ml_features.parquet"
    if expected is None or not output.exists():
        raise PipelineError("missing final ml_features Parquet or manifest record")
    if sha256_file(output) != expected.get("file_sha256"):
        raise PipelineError("final ml_features file SHA-256 mismatch")
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            f"CREATE VIEW ml_features AS SELECT * FROM read_parquet('{_sql_string(output)}')"
        )
        final_stats = _final_statistics(connection, "ml_features", config)
        actual = _table_metadata(connection, "ml_features")
    finally:
        connection.close()
    if actual["content_fingerprint"] != expected.get("content_fingerprint"):
        raise PipelineError("final ml_features content fingerprint mismatch")
    return {
        "status": "verified",
        "input_manifest_sha256": _raw_manifest_hash(config),
        "final": final_stats,
    }
