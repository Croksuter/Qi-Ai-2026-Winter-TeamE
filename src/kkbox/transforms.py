"""Reusable fluent DuckDB transformations used by feature engineering."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Literal, Self
from uuid import uuid4

import duckdb
from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.table import Table
from rich.text import Text


def _database_artifacts(db_path: Path) -> tuple[Path, ...]:
    partial = db_path.with_suffix(db_path.suffix + ".partial")
    return (
        Path(f"{db_path}.wal"),
        Path(f"{partial}.wal"),
        partial,
        db_path,
    )


def _cleanup_database_paths(paths: set[Path], *, strict: bool = False) -> None:
    errors: list[tuple[Path, OSError]] = []
    for db_path in tuple(paths):
        path_failed = False
        for artifact in _database_artifacts(db_path):
            try:
                artifact.unlink(missing_ok=True)
            except OSError as error:
                path_failed = True
                errors.append((artifact, error))
        if not path_failed:
            paths.discard(db_path)
    if strict and errors:
        details = "; ".join(f"{path}: {error}" for path, error in errors)
        raise OSError(details)


class DuckDBTransformError(RuntimeError):
    """Raised when a fluent database transform cannot satisfy its contract."""


def _observed(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap one public chain method with structured before/after reporting."""

    signature = inspect.signature(method)

    @wraps(method)
    def wrapper(self: DuckDBTransformer, *args: Any, **kwargs: Any) -> Any:
        if not self._log_steps or self._observation_depth:
            return method(self, *args, **kwargs)
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = {name: value for name, value in bound.arguments.items() if name != "self"}
        return self._execute_observed(
            method.__name__,
            arguments,
            lambda: method(self, *args, **kwargs),
        )

    return wrapper


class DuckDBTransformer:
    """Stateful, fail-closed DuckDB transformation chain.

    Subclasses can replace :attr:`error_type` so generic operations expose a
    domain-specific exception without duplicating the relational machinery.
    """

    error_type: type[DuckDBTransformError] = DuckDBTransformError
    protected_columns: frozenset[str] = frozenset()

    def __init__(
        self,
        db_path: str | Path,
        *,
        log_steps: bool = True,
        profile_columns: bool = True,
        progress_interval: float = 1.0,
    ) -> None:
        self.db_path = Path(db_path)
        self._completed_steps: list[str] = []
        self._preserve_order = True
        self._last_summary: dict[str, dict[str, Any]] = {}
        self._chain_summary_baseline: dict[str, dict[str, Any]] | None = None
        self._chain_summary_baseline_database: str | None = None
        self._chain_summary_baseline_step: int | None = None
        self._log_steps = log_steps
        self._profile_columns = profile_columns
        self._progress_interval = float(progress_interval)
        if self._progress_interval <= 0:
            raise self._error("progress_interval must be greater than zero")
        self._console_logging_enabled = True
        self._observation_depth = 0
        self._operation_history: list[dict[str, Any]] = []
        self._step_number = 0
        self._active_step_number: int | None = None
        self._console = Console()
        self._progress_lock = threading.RLock()
        self._progress_stop: threading.Event | None = None
        self._progress_thread: threading.Thread | None = None
        self._progress_started: float | None = None
        self._progress_step_number: int | None = None
        self._progress_operation: str | None = None
        self._progress_status: str | None = None
        self._progress_line_width = 0
        self._owned_temp_paths: set[Path] = set()
        self._temp_finalizer = weakref.finalize(
            self,
            _cleanup_database_paths,
            self._owned_temp_paths,
        )

    @property
    def completed_steps(self) -> tuple[str, ...]:
        """Return successfully completed operations in execution order."""

        return tuple(self._completed_steps)

    @property
    def last_summary(self) -> dict[str, dict[str, Any]]:
        """Return the most recent summary snapshot."""

        return deepcopy(self._last_summary)

    @property
    def operation_history(self) -> tuple[dict[str, Any], ...]:
        """Return detached copies of per-method before/after reports."""

        return tuple(deepcopy(record) for record in self._operation_history)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, traceback
        try:
            self.close()
        except Exception as cleanup_error:
            if exc_value is None:
                raise
            exc_value.add_note(f"temporary database cleanup also failed: {cleanup_error}")

    def close(self) -> None:
        """Stop console activity and delete every temporary database owned by this chain."""

        self._stop_operation_progress()
        if not self._owned_temp_paths:
            if self._temp_finalizer.alive:
                self._temp_finalizer.detach()
            return
        try:
            _cleanup_database_paths(self._owned_temp_paths, strict=True)
        except OSError as error:
            raise self._error(f"temporary database cleanup failed: {error}") from error
        if self._temp_finalizer.alive:
            self._temp_finalizer.detach()

    @_observed
    def set(
        self,
        *,
        temp_db_path: str | Path | None = None,
        preserve_order: bool = True,
        overwrite: bool = False,
        create: bool = False,
    ) -> Self:
        """Configure the chain and optionally continue against a database copy."""

        self._preserve_order = preserve_order
        if temp_db_path is None:
            if not self.db_path.exists() and not create:
                raise self._error(
                    f"database does not exist: {self.db_path}; pass create=True to initialize it"
                )
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = duckdb.connect(str(self.db_path))
            try:
                self._apply_settings(connection)
            finally:
                connection.close()
        else:
            if not self.db_path.is_file():
                raise self._error(f"source database does not exist: {self.db_path}")
            destination = Path(temp_db_path)
            if destination.resolve() == self.db_path.resolve():
                raise self._error("temp_db_path must differ from the source database")
            if destination.exists() and not overwrite:
                raise self._error(
                    f"temporary database already exists: {destination}; pass overwrite=True"
                )
            self._copy_database(
                self.db_path,
                destination,
                overwrite=overwrite,
                discard_existing=True,
            )
            self._own_temp_database(destination)
            self.db_path = destination
            connection = self._connect()
            connection.close()

        self._completed_steps.append("set")
        return self

    @_observed
    def load_parquet(
        self,
        sources: Mapping[str, str | Path],
        *,
        materialize: bool = False,
        overwrite: bool = False,
    ) -> Self:
        """Register named Parquet sources as views or materialized tables."""

        if not sources:
            raise self._error("load_parquet requires at least one named source")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            existing = set(self._relation_names(connection))
            collisions = sorted(set(sources) & existing)
            if collisions and not overwrite:
                raise self._error(
                    f"destination relations already exist: {collisions}; pass overwrite=True"
                )
            connection.execute("BEGIN TRANSACTION")
            try:
                for table, source in sources.items():
                    table_sql = self._quote_identifier(table)
                    path = Path(source)
                    if not path.is_file():
                        raise self._error(f"Parquet source does not exist: {path}")
                    if table in existing:
                        self._drop_relation(connection, table)
                    kind = "TABLE" if materialize else "VIEW"
                    connection.execute(
                        f"CREATE {kind} {table_sql} AS SELECT * FROM "
                        f"read_parquet('{self._sql_string(path.resolve())}')"
                    )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"load_parquet failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("load_parquet")
        return self

    @_observed
    def summary(self, *, emit: bool = True) -> Self:
        """Collect an exact row/column summary for every relation."""

        return self.table_summary(tables="all", emit=emit, step_name="summary")

    @_observed
    def table_summary(
        self,
        tables: str | Sequence[str] = "all",
        *,
        emit: bool = True,
        step_name: str = "table_summary",
    ) -> Self:
        """Collect exact row counts and schemas for selected relations."""

        self._require_database()
        connection = self._connect(read_only=True)
        try:
            selected, selected_all = self._resolve_tables(connection, tables)
            if self._chain_summary_baseline is None:
                baseline: dict[str, dict[str, Any]] = {}
                for table in self._relation_names(connection):
                    schema = self._table_schema(connection, table)
                    baseline[table] = self._capture_table_snapshot(
                        connection,
                        table,
                        tuple(schema),
                    )
                self._chain_summary_baseline = baseline
                self._chain_summary_baseline_database = str(self.db_path)
                self._chain_summary_baseline_step = self._active_step_number
                summary = (
                    deepcopy(baseline)
                    if selected_all
                    else {table: deepcopy(baseline[table]) for table in selected}
                )
            else:
                summary = {}
                for table in selected:
                    schema = self._table_schema(connection, table)
                    summary[table] = self._capture_table_snapshot(
                        connection,
                        table,
                        tuple(schema),
                    )
        finally:
            connection.close()
        self._last_summary = summary
        self._completed_steps.append(step_name)
        return self

    @_observed
    def concat_tables(
        self,
        src: str | Sequence[str],
        dst: str,
        *,
        key: str | None = None,
        prefer: Literal["first", "last"] = "last",
        remove_src: bool = False,
        overwrite: bool = False,
    ) -> Self:
        """Vertically combine compatible tables, optionally preferring one version by key."""

        sources = self._normalize_names(src, argument="src")
        self._require_tables(sources)
        dst_sql = self._quote_identifier(dst)
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, sources, overwrite)
            schemas = {table: self._table_schema(connection, table) for table in sources}
            first_schema = schemas[sources[0]]
            mismatches = [table for table, schema in schemas.items() if schema != first_schema]
            if mismatches:
                raise self._error(f"concat schema mismatch against {sources[0]}: {mismatches}")
            if key is not None:
                self._quote_identifier(key)
                self._require_columns(first_schema, (key,), sources[0])
                key_sql = self._quote_identifier(key)
                for table in sources:
                    table_sql = self._quote_identifier(table)
                    row_count, unique_keys, null_keys = connection.execute(
                        f"SELECT count(*), count(DISTINCT {key_sql}), "
                        f"count(*) FILTER (WHERE {key_sql} IS NULL) FROM {table_sql}"
                    ).fetchone()
                    if null_keys or row_count != unique_keys:
                        raise self._error(
                            f"precedence key must be unique and non-NULL in {table}: "
                            f"rows={row_count}, unique={unique_keys}, nulls={null_keys}"
                        )
            if prefer not in {"first", "last"}:
                raise self._error("prefer must be either 'first' or 'last'")

            union_parts = []
            for priority, table in enumerate(sources):
                table_sql = self._quote_identifier(table)
                union_parts.append(
                    f"SELECT *, {priority}::INTEGER AS __kkbox_source_priority FROM {table_sql}"
                )
            union_sql = " UNION ALL BY NAME ".join(union_parts)
            if key is None:
                query = f"SELECT * EXCLUDE (__kkbox_source_priority) FROM ({union_sql})"
            else:
                direction = "ASC" if prefer == "first" else "DESC"
                key_sql = self._quote_identifier(key)
                query = (
                    "SELECT * EXCLUDE (__kkbox_source_priority, __kkbox_row_number) FROM ("
                    "SELECT *, row_number() OVER ("
                    f"PARTITION BY {key_sql} ORDER BY __kkbox_source_priority {direction}"
                    ") AS __kkbox_row_number FROM ("
                    f"{union_sql})) WHERE __kkbox_row_number = 1"
                )
            self._replace_destination(
                connection,
                dst,
                query,
                sources=sources if remove_src else (),
            )
            connection.execute(f"SELECT 1 FROM {dst_sql} LIMIT 1")
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"concat failed for {dst}: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"concat:{dst}")
        return self

    @_observed
    def merge_table(
        self,
        src: Sequence[str],
        dst: str,
        *,
        on: str,
        how: Literal["inner", "left", "right", "full"] = "inner",
        remove_src: bool = False,
        overwrite: bool = False,
    ) -> Self:
        """Join exactly two tables; use :meth:`concat_tables` for v1/v2 rows."""

        sources = self._normalize_names(src, argument="src")
        if len(sources) != 2:
            raise self._error("merge_table requires exactly two source tables")
        if how not in {"inner", "left", "right", "full"}:
            raise self._error("how must be inner, left, right, or full")
        self._require_tables(sources)
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, sources, overwrite)
            left_schema = self._table_schema(connection, sources[0])
            right_schema = self._table_schema(connection, sources[1])
            self._require_columns(left_schema, (on,), sources[0])
            self._require_columns(right_schema, (on,), sources[1])
            collisions = sorted((left_schema.keys() & right_schema.keys()) - {on})
            if collisions:
                raise self._error(
                    f"join has ambiguous non-key columns: {collisions}; rename them first"
                )
            left_sql = self._quote_identifier(sources[0])
            right_sql = self._quote_identifier(sources[1])
            on_sql = self._quote_identifier(on)
            query = (
                f"SELECT left_src.*, right_src.* EXCLUDE ({on_sql}) "
                f"FROM {left_sql} AS left_src {how.upper()} JOIN {right_sql} AS right_src "
                f"ON left_src.{on_sql} = right_src.{on_sql}"
            )
            self._replace_destination(
                connection,
                dst,
                query,
                sources=sources if remove_src else (),
            )
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"merge failed for {dst}: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"merge:{dst}")
        return self

    @_observed
    def create_unique_id(
        self,
        base_ids: Sequence[tuple[str, str]],
        *,
        id_map: str = "unique_id_map",
        overwrite_id_map: bool = False,
        id_col: str = "unique_id",
        remove_src_col: bool = False,
        overwrite_id_col: bool = False,
        id_type: type[int | str] = int,
    ) -> Self:
        """Create a deterministic shared ID domain and map it into each table."""

        if not base_ids:
            raise self._error("base_ids must not be empty")
        pairs = tuple(base_ids)
        tables = tuple(table for table, _ in pairs)
        if len(set(tables)) != len(tables):
            raise self._error("base_ids must contain each table at most once")
        if id_map in tables:
            raise self._error("id_map must not reuse a source table name")
        self._require_tables(tables)
        self._quote_identifier(id_map)
        self._quote_identifier(id_col)
        if id_type not in {int, str}:
            raise self._error("id_type must be exactly int or str")

        connection = self._connect()
        try:
            relations = set(self._relation_names(connection))
            if id_map in relations and not overwrite_id_map:
                raise self._error(f"ID map already exists: {id_map}; pass overwrite_id_map=True")
            schemas = {table: self._table_schema(connection, table) for table in tables}
            for table, source_col in pairs:
                self._require_columns(schemas[table], (source_col,), table)
                if source_col == id_col:
                    raise self._error(f"source and destination ID columns are identical: {id_col}")
                if id_col in schemas[table] and not overwrite_id_col:
                    raise self._error(
                        f"ID column already exists in {table}: {id_col}; pass overwrite_id_col=True"
                    )

            union_sql = " UNION ".join(
                f"SELECT CAST({self._quote_identifier(source_col)} AS VARCHAR) AS source_id "
                f"FROM {self._quote_identifier(table)}"
                for table, source_col in pairs
            )
            id_expression = (
                "row_number() OVER (ORDER BY source_id) - 1" if id_type is int else "md5(source_id)"
            )
            map_query = (
                f"SELECT source_id, {id_expression} AS {self._quote_identifier(id_col)} "
                f"FROM ({union_sql}) ids WHERE source_id IS NOT NULL"
            )

            connection.execute("BEGIN TRANSACTION")
            try:
                map_staging = self._create_staging(connection, map_query, allow_empty=False)
                replacements: list[tuple[str, str]] = []
                for table, source_col in pairs:
                    table_sql = self._quote_identifier(table)
                    source_sql = self._quote_identifier(source_col)
                    id_sql = self._quote_identifier(id_col)
                    select_columns = []
                    for column in schemas[table]:
                        if column == source_col and remove_src_col:
                            continue
                        if column == id_col:
                            continue
                        select_columns.append(f"source.{self._quote_identifier(column)}")
                    select_columns.append(f"mapping.{id_sql} AS {id_sql}")
                    query = (
                        f"SELECT {', '.join(select_columns)} FROM {table_sql} AS source "
                        f"JOIN {self._quote_identifier(map_staging)} AS mapping "
                        f"ON CAST(source.{source_sql} AS VARCHAR) = mapping.source_id"
                    )
                    expected_rows = connection.execute(
                        f"SELECT count(*) FROM {table_sql}"
                    ).fetchone()[0]
                    staging = self._create_staging(
                        connection,
                        query,
                        expected_rows=expected_rows,
                    )
                    replacements.append((table, staging))

                for table, staging in replacements:
                    self._drop_relation(connection, table)
                    connection.execute(
                        f"ALTER TABLE {self._quote_identifier(staging)} "
                        f"RENAME TO {self._quote_identifier(table)}"
                    )
                if id_map in relations:
                    self._drop_relation(connection, id_map)
                connection.execute(
                    f"ALTER TABLE {self._quote_identifier(map_staging)} "
                    f"RENAME TO {self._quote_identifier(id_map)}"
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"create_unique_id failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"create_unique_id:{id_map}")
        return self

    @_observed
    def intersect_tables(
        self,
        tables: Sequence[str],
        *,
        on: str,
        remove_non_intersected: bool = True,
    ) -> Self:
        """Restrict every table to the exact intersection of a shared key."""

        selected = self._normalize_names(tables, argument="tables")
        self._require_tables(selected)
        on_sql = self._quote_identifier(on)
        connection = self._connect()
        try:
            for table in selected:
                self._require_columns(self._table_schema(connection, table), (on,), table)
            intersection_query = " INTERSECT ".join(
                f"SELECT {on_sql} FROM {self._quote_identifier(table)}" for table in selected
            )
            if remove_non_intersected:
                connection.execute("BEGIN TRANSACTION")
                try:
                    common = self._create_staging(
                        connection,
                        f"SELECT DISTINCT {on_sql} FROM ({intersection_query})",
                        allow_empty=False,
                    )
                    replacements: list[tuple[str, str]] = []
                    for table in selected:
                        table_sql = self._quote_identifier(table)
                        expected_query = (
                            f"SELECT source.* FROM {table_sql} AS source WHERE EXISTS ("
                            f"SELECT 1 FROM {self._quote_identifier(common)} AS common "
                            f"WHERE common.{on_sql} = source.{on_sql})"
                        )
                        staging = self._create_staging(
                            connection,
                            expected_query,
                            allow_empty=False,
                        )
                        replacements.append((table, staging))
                    for table, staging in replacements:
                        self._drop_relation(connection, table)
                        connection.execute(
                            f"ALTER TABLE {self._quote_identifier(staging)} "
                            f"RENAME TO {self._quote_identifier(table)}"
                        )
                    connection.execute(f"DROP TABLE {self._quote_identifier(common)}")
                    connection.execute("COMMIT")
                except Exception:
                    connection.execute("ROLLBACK")
                    raise
            else:
                count = connection.execute(
                    f"SELECT count(*) FROM ({intersection_query})"
                ).fetchone()[0]
                self._last_summary = {"intersection": {"row_count": count}}
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"intersect_tables failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("intersect_tables")
        return self

    @_observed
    def rename_col(
        self,
        tables: str | Sequence[str] = "all",
        *,
        map: Sequence[tuple[str, str]],
        overwrite: bool = False,
    ) -> Self:
        """Rename columns in selected tables, requiring explicit overwrite on collision."""

        mappings = tuple(map)
        if not mappings:
            raise self._error("rename map must not be empty")
        for source, destination in mappings:
            self._quote_identifier(source)
            self._quote_identifier(destination)
        destinations = [destination for _, destination in mappings]
        sources = [source for source, _ in mappings]
        if len(sources) != len(set(sources)):
            raise self._error("rename sources must be unique")
        if len(destinations) != len(set(destinations)):
            raise self._error("rename destinations must be unique")

        connection = self._connect()
        try:
            selected, implicit_all = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    missing = [source for source, _ in mappings if source not in schema]
                    if missing:
                        if implicit_all:
                            continue
                        raise self._error(f"missing columns in {table}: {missing}")
                    for source, destination in mappings:
                        if destination in schema and destination != source and not overwrite:
                            raise self._error(
                                f"column already exists in {table}: {destination}; "
                                "pass overwrite=True"
                            )
                    rename_by_source = dict(mappings)
                    overwritten = {
                        destination
                        for source, destination in mappings
                        if destination in schema and destination != source
                    }
                    expressions = []
                    for column in schema:
                        if column in overwritten and column not in rename_by_source:
                            continue
                        column_sql = self._quote_identifier(column)
                        destination = rename_by_source.get(column)
                        if destination is None or destination == column:
                            expressions.append(column_sql)
                        else:
                            expressions.append(
                                f"{column_sql} AS {self._quote_identifier(destination)}"
                            )
                    table_sql = self._quote_identifier(table)
                    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[
                        0
                    ]
                    staging = self._create_staging(
                        connection,
                        f"SELECT {', '.join(expressions)} FROM {table_sql}",
                        expected_rows=row_count,
                        allow_empty=True,
                    )
                    replacements.append((table, staging))
                self._swap_replacements(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()
        self._completed_steps.append("rename_col")
        return self

    @_observed
    def remove_col(
        self,
        tables: str | Sequence[str] = "all",
        *,
        cols: str | Sequence[str],
    ) -> Self:
        """Remove columns from selected tables."""

        columns = self._normalize_names(cols, argument="cols")
        connection = self._connect()
        try:
            selected, implicit_all = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    present = tuple(column for column in columns if column in schema)
                    missing = sorted(set(columns) - set(present))
                    if missing and not implicit_all:
                        raise self._error(f"missing columns in {table}: {missing}")
                    if not present:
                        continue
                    if len(present) == len(schema):
                        raise self._error(f"cannot remove every column from {table}")
                    exclusions = ", ".join(self._quote_identifier(col) for col in present)
                    table_sql = self._quote_identifier(table)
                    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[
                        0
                    ]
                    staging = self._create_staging(
                        connection,
                        f"SELECT * EXCLUDE ({exclusions}) FROM {table_sql}",
                        expected_rows=row_count,
                        allow_empty=True,
                    )
                    replacements.append((table, staging))
                self._swap_replacements(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()
        self._completed_steps.append("remove_col")
        return self

    @_observed
    def duplicate_col(
        self,
        tables: str | Sequence[str] = "all",
        *,
        cols: str | Sequence[str],
        suffix: str = "_copy",
        overwrite: bool = False,
    ) -> Self:
        """Duplicate columns with a suffix."""

        columns = self._normalize_names(cols, argument="cols")
        if not suffix:
            raise self._error("duplicate suffix must not be empty")
        connection = self._connect()
        try:
            selected, implicit_all = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    present = tuple(column for column in columns if column in schema)
                    missing = sorted(set(columns) - set(present))
                    if missing and not implicit_all:
                        raise self._error(f"missing columns in {table}: {missing}")
                    if not present:
                        continue
                    additions = []
                    overwritten = []
                    for column in present:
                        destination = f"{column}{suffix}"
                        self._quote_identifier(destination)
                        if destination in schema:
                            if not overwrite:
                                raise self._error(
                                    f"column already exists in {table}: {destination}; "
                                    "pass overwrite=True"
                                )
                            overwritten.append(destination)
                        additions.append(
                            f"{self._quote_identifier(column)} AS "
                            f"{self._quote_identifier(destination)}"
                        )
                    base = "*"
                    if overwritten:
                        excluded = ", ".join(
                            self._quote_identifier(column) for column in overwritten
                        )
                        base = f"* EXCLUDE ({excluded})"
                    table_sql = self._quote_identifier(table)
                    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[
                        0
                    ]
                    staging = self._create_staging(
                        connection,
                        f"SELECT {base}, {', '.join(additions)} FROM {table_sql}",
                        expected_rows=row_count,
                        allow_empty=True,
                    )
                    replacements.append((table, staging))
                self._swap_replacements(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()
        self._completed_steps.append("duplicate_col")
        return self

    @_observed
    def map_columns(
        self,
        *,
        tables: str | Sequence[str] = "all",
        cols: str | Sequence[str],
        func: Callable[..., object],
        inputs: str | Sequence[str] | None = None,
        return_types: Sequence[str] | None = None,
        overwrite: bool = True,
        null_handling: Literal["default", "special"] = "special",
    ) -> Self:
        """Map one callable to one or more output columns in each selected table."""

        outputs = self._normalize_names(cols, argument="cols")
        input_columns = self._normalize_names(inputs or outputs, argument="inputs")
        protected = sorted(set(outputs) & self.protected_columns)
        if protected:
            raise self._error(f"protected columns cannot be mapped: {protected}")
        self._validate_null_handling(null_handling)
        connection = self._connect()
        try:
            selected, _ = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    self._require_columns(schema, input_columns, table)
                    existing_outputs = tuple(column for column in outputs if column in schema)
                    if existing_outputs and not overwrite:
                        raise self._error(
                            f"mapped columns already exist in {table}: {list(existing_outputs)}; "
                            "pass overwrite=True"
                        )
                    if return_types is None:
                        missing_types = tuple(column for column in outputs if column not in schema)
                        if missing_types:
                            raise self._error(
                                f"return_types required for new columns in {table}: "
                                f"{list(missing_types)}"
                            )
                        output_types = tuple(schema[column] for column in outputs)
                    else:
                        output_types = tuple(return_types)
                        if len(output_types) != len(outputs):
                            raise self._error("return_types must match cols length")

                    def mapped(values: Mapping[str, object]) -> dict[str, object]:
                        result = func(*(values[column] for column in input_columns))
                        if isinstance(result, Mapping):
                            missing = set(outputs) - result.keys()
                            if missing:
                                raise ValueError(
                                    f"mapped result missing outputs: {sorted(missing)}"
                                )
                            return {column: result[column] for column in outputs}
                        if len(outputs) == 1 and not isinstance(result, (tuple, list)):
                            values_out = (result,)
                        elif isinstance(result, (tuple, list)):
                            values_out = tuple(result)
                        else:
                            raise ValueError("mapped result must be a sequence or mapping")
                        if len(values_out) != len(outputs):
                            raise ValueError(
                                f"mapped result length {len(values_out)} != {len(outputs)}"
                            )
                        return dict(zip(outputs, values_out, strict=True))

                    function_name = f"__kkbox_map_columns_{uuid4().hex}"
                    connection.create_function(
                        function_name,
                        mapped,
                        [duckdb.struct_type({column: schema[column] for column in input_columns})],
                        duckdb.struct_type(dict(zip(outputs, output_types, strict=True))),
                        null_handling=null_handling,
                        side_effects=False,
                    )
                    arguments = (
                        "struct_pack("
                        + ", ".join(
                            f"{self._quote_identifier(column)} := {self._quote_identifier(column)}"
                            for column in input_columns
                        )
                        + ")"
                    )
                    function_sql = self._quote_identifier(function_name)
                    replacements_sql = ", ".join(
                        f"({function_sql}({arguments})).{self._quote_identifier(column)} "
                        f"AS {self._quote_identifier(column)}"
                        for column in existing_outputs
                    )
                    additions_sql = ", ".join(
                        f"({function_sql}({arguments})).{self._quote_identifier(column)} "
                        f"AS {self._quote_identifier(column)}"
                        for column in outputs
                        if column not in schema
                    )
                    select_parts = ["*"]
                    if replacements_sql:
                        select_parts[0] = f"* REPLACE ({replacements_sql})"
                    if additions_sql:
                        select_parts.append(additions_sql)
                    table_sql = self._quote_identifier(table)
                    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[
                        0
                    ]
                    staging = self._create_staging(
                        connection,
                        f"SELECT {', '.join(select_parts)} FROM {table_sql}",
                        expected_rows=row_count,
                        allow_empty=True,
                    )
                    replacements.append((table, staging))
                self._swap_replacements(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"map_columns failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("map_columns")
        return self

    @_observed
    def format_datetime(
        self,
        *,
        tables: str | Sequence[str] = "all",
        cols: str | Sequence[str],
        format: str | None = "%Y%m%d",
        baseline: datetime | None = None,
        delta: timedelta | None = None,
        skip_missing: bool = False,
    ) -> Self:
        """Convert encoded dates or numeric offsets to DuckDB DATE/TIMESTAMP values."""

        columns = self._normalize_names(cols, argument="cols")
        if format is not None and (baseline is not None or delta is not None):
            raise self._error("format and baseline/delta modes are mutually exclusive")
        if format is None and (baseline is None or delta is None):
            raise self._error("offset mode requires both baseline and delta")
        connection = self._connect()
        try:
            selected, implicit_all = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    present = tuple(column for column in columns if column in schema)
                    missing = sorted(set(columns) - set(present))
                    if missing and not (skip_missing or implicit_all):
                        raise self._error(f"missing columns in {table}: {missing}")
                    if not present:
                        continue
                    expressions = []
                    for column in present:
                        column_sql = self._quote_identifier(column)
                        if format is not None:
                            expression = (
                                f"CASE WHEN {column_sql} IS NULL OR "
                                f"CAST({column_sql} AS VARCHAR) IN ('', '0') THEN NULL "
                                f"ELSE strptime(CAST({column_sql} AS VARCHAR), "
                                f"'{self._sql_string(format)}')::DATE END"
                            )
                        else:
                            assert baseline is not None and delta is not None
                            microseconds = int(delta.total_seconds() * 1_000_000)
                            expression = (
                                f"TIMESTAMP '{self._sql_string(baseline.isoformat(sep=' '))}' + "
                                f"CAST({column_sql} AS DOUBLE) * "
                                f"INTERVAL '{microseconds} microseconds'"
                            )
                        expressions.append(f"{expression} AS {self._quote_identifier(column)}")
                    table_sql = self._quote_identifier(table)
                    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[
                        0
                    ]
                    staging = self._create_staging(
                        connection,
                        f"SELECT * REPLACE ({', '.join(expressions)}) FROM {table_sql}",
                        expected_rows=row_count,
                        allow_empty=True,
                    )
                    replacements.append((table, staging))
                self._swap_replacements(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"format_datetime failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("format_datetime")
        return self

    @_observed
    def sql(self, query: str) -> Self:
        """Execute trusted DuckDB SQL as one transactional chain step."""

        if not query.strip():
            raise self._error("SQL step must not be empty")
        connection = self._connect()
        try:
            connection.execute("BEGIN TRANSACTION")
            try:
                connection.execute(query)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except Exception as error:
            raise self._error(f"SQL step failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("sql")
        return self

    @_observed
    def export_database(self, db_path: str | Path, *, overwrite: bool = False) -> Self:
        """Atomically copy the complete current DuckDB database."""

        self._require_database()
        destination = Path(db_path)
        if destination.resolve() == self.db_path.resolve():
            raise self._error("database export destination must differ from the working database")
        self._copy_database(self.db_path, destination, overwrite=overwrite)
        self._completed_steps.append("export_database")
        return self

    def _execute_observed(
        self,
        operation: str,
        arguments: Mapping[str, Any],
        invoke: Callable[[], Any],
    ) -> Any:
        scope = self._operation_scope(operation, arguments)
        is_summary = operation in {"summary", "table_summary"}
        establishes_summary_baseline = is_summary and self._chain_summary_baseline is None
        self._step_number += 1
        step_number = self._step_number
        self._active_step_number = step_number
        started_at = datetime.now().astimezone().isoformat()
        started = perf_counter()
        self._emit_scope(operation, scope)
        self._start_operation_progress(operation, "profiling input", step_number)
        try:
            if is_summary and self._chain_summary_baseline is not None:
                before = self._summary_baseline_snapshot(scope)
            else:
                before = self._capture_operation_snapshot(scope)
            self._update_operation_progress("transform running")
            self._observation_depth += 1
            try:
                try:
                    result = invoke()
                except Exception as error:
                    self._update_operation_progress("profiling failed result")
                    after = self._capture_operation_snapshot(scope)
                    comparison = self._compare_operation_snapshots(before, after)
                    elapsed = perf_counter() - started
                    record = {
                        "step_number": step_number,
                        "operation": operation,
                        "status": "failed",
                        "started_at": started_at,
                        "duration_seconds": elapsed,
                        "targets": deepcopy(scope),
                        "before": before,
                        "after": after,
                        "comparison": comparison,
                        "comparison_basis": (
                            "chain_summary_baseline" if is_summary else "operation_input"
                        ),
                        "error": f"{type(error).__name__}: {error}",
                    }
                    self._operation_history.append(record)
                    self._emit_comparison(
                        operation,
                        before,
                        after,
                        comparison,
                    )
                    self._emit_error(operation, error)
                    self._finish_operation_progress("ERROR")
                    raise
            finally:
                self._observation_depth -= 1

            self._update_operation_progress("profiling final result")
            if is_summary:
                before = self._summary_baseline_snapshot(scope)
                after = self._summary_current_snapshot()
            else:
                after = self._capture_operation_snapshot(scope)
            comparison = self._compare_operation_snapshots(before, after)
            elapsed = perf_counter() - started
            record = {
                "step_number": step_number,
                "operation": operation,
                "status": "completed",
                "started_at": started_at,
                "duration_seconds": elapsed,
                "targets": deepcopy(scope),
                "before": before,
                "after": after,
                "comparison": comparison,
                "comparison_basis": (
                    "chain_summary_baseline" if is_summary else "operation_input"
                ),
            }
            if is_summary:
                record["baseline_established"] = establishes_summary_baseline
            self._operation_history.append(record)
            if is_summary:
                if arguments.get("emit", True):
                    if establishes_summary_baseline:
                        self._emit_summary(
                            operation,
                            after,
                            phase="SUMMARY · CHAIN BASELINE",
                        )
                    else:
                        self._emit_comparison(
                            operation,
                            before,
                            after,
                            comparison,
                            phase=f"{self._summary_baseline_label()} ↔ CURRENT",
                        )
            else:
                self._emit_comparison(
                    operation,
                    before,
                    after,
                    comparison,
                )
            self._finish_operation_progress("DONE")
            return result
        finally:
            self._stop_operation_progress()
            self._active_step_number = None

    def _operation_scope(
        self,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        tables: str | tuple[str, ...] = "all"
        columns: tuple[str, ...] = ()
        destination: str | None = None

        if operation == "load_parquet":
            sources = arguments.get("sources")
            tables = tuple(sources) if isinstance(sources, Mapping) else ()
        elif operation == "table_summary":
            tables = self._scope_names(arguments.get("tables", "all"))
        elif operation in {"concat_tables", "merge_table"}:
            tables = self._scope_names(arguments.get("src"))
            destination = str(arguments.get("dst"))
            tables = self._merge_scope_names(tables, (destination,))
            key_name = arguments.get("key") if operation == "concat_tables" else arguments.get("on")
            columns = self._scope_names(key_name, allow_all=False)
        elif operation == "create_unique_id":
            pairs = tuple(arguments.get("base_ids") or ())
            tables = tuple(str(table) for table, _ in pairs)
            id_map = str(arguments.get("id_map"))
            tables = self._merge_scope_names(tables, (id_map,))
            columns = self._deduplicate_names(
                *(str(column) for _, column in pairs),
                str(arguments.get("id_col")),
            )
        elif operation == "intersect_tables":
            tables = self._scope_names(arguments.get("tables"))
            columns = self._scope_names(arguments.get("on"), allow_all=False)
        elif operation == "rename_col":
            tables = self._scope_names(arguments.get("tables", "all"))
            mappings = tuple(arguments.get("map") or ())
            columns = self._deduplicate_names(*(str(name) for pair in mappings for name in pair))
        elif operation in {"remove_col", "format_datetime"}:
            tables = self._scope_names(arguments.get("tables", "all"))
            columns = self._scope_names(arguments.get("cols"), allow_all=False)
        elif operation == "duplicate_col":
            tables = self._scope_names(arguments.get("tables", "all"))
            sources = self._scope_names(arguments.get("cols"), allow_all=False)
            suffix = str(arguments.get("suffix", "_copy"))
            columns = self._deduplicate_names(
                *sources,
                *(f"{column}{suffix}" for column in sources),
            )
        elif operation == "map_columns":
            tables = self._scope_names(arguments.get("tables", "all"))
            outputs = self._scope_names(arguments.get("cols"), allow_all=False)
            inputs = self._scope_names(
                arguments.get("inputs") or outputs,
                allow_all=False,
            )
            columns = self._deduplicate_names(*inputs, *outputs)
        elif operation == "export_database":
            destination = str(arguments.get("db_path"))

        if operation == "set" and arguments.get("temp_db_path") is not None:
            destination = str(arguments["temp_db_path"])

        return {
            "tables": tables,
            "columns": columns,
            "destination": destination,
        }

    def _capture_operation_snapshot(self, scope: Mapping[str, Any]) -> dict[str, Any]:
        snapshot: dict[str, Any] = {
            "database": str(self.db_path),
            "database_exists": self.db_path.is_file(),
            "tables": {},
        }
        if not self.db_path.is_file():
            return snapshot

        try:
            connection = self._connect(read_only=True)
            try:
                available = self._relation_names(connection)
                requested = scope.get("tables", "all")
                selected = available if requested == "all" else tuple(requested)
                columns = tuple(scope.get("columns") or ())
                table_snapshots: dict[str, dict[str, Any]] = {}
                for table in selected:
                    if table not in available:
                        table_snapshots[table] = {"exists": False}
                        continue
                    table_snapshots[table] = self._capture_table_snapshot(
                        connection,
                        table,
                        columns,
                    )
                snapshot["tables"] = table_snapshots
            finally:
                connection.close()
        # Observability must never turn a successful transform into a failure.
        # A snapshot can fail for any driver, filesystem, or concurrent-lock error.
        except Exception as error:  # noqa: BLE001
            snapshot["error"] = f"{type(error).__name__}: {error}"
        return snapshot

    def _capture_table_snapshot(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        target_columns: tuple[str, ...],
    ) -> dict[str, Any]:
        schema = self._table_schema(connection, table)
        table_sql = self._quote_identifier(table)
        existing_targets = tuple(column for column in target_columns if column in schema)
        expressions = ["count(*)"]
        if self._profile_columns:
            for column in existing_targets:
                column_sql = self._quote_identifier(column)
                column_type = schema[column]
                if self._is_string_type(column_type):
                    minimum = "NULL::VARCHAR"
                    maximum = "NULL::VARCHAR"
                else:
                    minimum = f"CAST(min({column_sql}) AS VARCHAR)"
                    maximum = f"CAST(max({column_sql}) AS VARCHAR)"
                expressions.extend(
                    (
                        f"count(*) FILTER (WHERE {column_sql} IS NULL)",
                        f"approx_count_distinct({column_sql})",
                        minimum,
                        maximum,
                        f"bit_xor(hash({column_sql}))",
                        f"sum(hash({column_sql})::HUGEINT)",
                    )
                )
        values = connection.execute(f"SELECT {', '.join(expressions)} FROM {table_sql}").fetchone()
        row_count = values[0]
        profiles: dict[str, dict[str, Any]] = {}
        offset = 1
        for column in target_columns:
            if column not in schema:
                profiles[column] = {"exists": False}
                continue
            profile: dict[str, Any] = {
                "exists": True,
                "type": schema[column],
            }
            if self._profile_columns:
                null_count, approx_unique, minimum, maximum, xor_hash, sum_hash = values[
                    offset : offset + 6
                ]
                offset += 6
                payload = json.dumps(
                    {
                        "rows": row_count,
                        "type": schema[column],
                        "nulls": null_count,
                        "xor": str(xor_hash),
                        "sum": str(sum_hash),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                profile.update(
                    {
                        "null_count": null_count,
                        "null_percentage": (
                            (null_count * 100.0 / row_count) if row_count else 0.0
                        ),
                        "approx_unique": approx_unique,
                        "min": minimum,
                        "max": maximum,
                        "value_fingerprint": hashlib.sha256(payload).hexdigest(),
                    }
                )
            profiles[column] = profile
        return {
            "exists": True,
            "row_count": row_count,
            "column_count": len(schema),
            "schema": tuple(schema.items()),
            "target_columns": profiles,
        }

    def _summary_baseline_snapshot(self, scope: Mapping[str, Any]) -> dict[str, Any]:
        baseline = self._chain_summary_baseline or {}
        requested = scope.get("tables", "all")
        if requested == "all":
            tables = baseline
        else:
            tables = {table: baseline[table] for table in requested if table in baseline}
        return {
            "database": self._chain_summary_baseline_database or str(self.db_path),
            "database_exists": True,
            "tables": deepcopy(tables),
        }

    def _summary_current_snapshot(self) -> dict[str, Any]:
        return {
            "database": str(self.db_path),
            "database_exists": self.db_path.is_file(),
            "tables": deepcopy(self._last_summary),
        }

    def _summary_baseline_label(self) -> str:
        if self._chain_summary_baseline_step is None:
            return "BASELINE"
        return f"BASELINE (S{self._chain_summary_baseline_step:02d})"

    @staticmethod
    def _compare_operation_snapshots(
        before: Mapping[str, Any],
        after: Mapping[str, Any],
    ) -> dict[str, Any]:
        before_tables = before.get("tables", {})
        after_tables = after.get("tables", {})
        comparison: dict[str, Any] = {"tables": {}}
        for table in dict.fromkeys((*before_tables, *after_tables)):
            old = before_tables.get(table, {"exists": False})
            new = after_tables.get(table, {"exists": False})
            if not old.get("exists") or not new.get("exists"):
                state = (
                    "created"
                    if new.get("exists")
                    else "removed"
                    if old.get("exists")
                    else "missing"
                )
                comparison["tables"][table] = {"state": state}
                continue
            old_schema = dict(old.get("schema", ()))
            new_schema = dict(new.get("schema", ()))
            columns_added = tuple(column for column in new_schema if column not in old_schema)
            columns_removed = tuple(column for column in old_schema if column not in new_schema)
            type_changes = {
                column: {"before": old_schema[column], "after": new_schema[column]}
                for column in old_schema.keys() & new_schema.keys()
                if old_schema[column] != new_schema[column]
            }
            column_comparison: dict[str, Any] = {}
            old_profiles = old.get("target_columns", {})
            new_profiles = new.get("target_columns", {})
            for column in dict.fromkeys((*old_profiles, *new_profiles)):
                old_profile = old_profiles.get(column, {"exists": False})
                new_profile = new_profiles.get(column, {"exists": False})
                if not old_profile.get("exists") or not new_profile.get("exists"):
                    state = (
                        "created"
                        if new_profile.get("exists")
                        else "removed"
                        if old_profile.get("exists")
                        else "missing"
                    )
                    column_comparison[column] = {"state": state}
                    continue
                column_comparison[column] = {
                    "state": "retained",
                    "type_before": old_profile.get("type"),
                    "type_after": new_profile.get("type"),
                    "null_count_before": old_profile.get("null_count"),
                    "null_count_after": new_profile.get("null_count"),
                    "null_percentage_before": old_profile.get("null_percentage"),
                    "null_percentage_after": new_profile.get("null_percentage"),
                    "approx_unique_before": old_profile.get("approx_unique"),
                    "approx_unique_after": new_profile.get("approx_unique"),
                    "min_before": old_profile.get("min"),
                    "min_after": new_profile.get("min"),
                    "max_before": old_profile.get("max"),
                    "max_after": new_profile.get("max"),
                    "content_changed": (
                        old_profile.get("value_fingerprint") != new_profile.get("value_fingerprint")
                        if "value_fingerprint" in old_profile and "value_fingerprint" in new_profile
                        else None
                    ),
                }
            old_rows = old.get("row_count")
            new_rows = new.get("row_count")
            comparison["tables"][table] = {
                "state": "retained",
                "row_count_before": old_rows,
                "row_count_after": new_rows,
                "row_count_delta": (
                    new_rows - old_rows
                    if isinstance(old_rows, int) and isinstance(new_rows, int)
                    else None
                ),
                "column_count_before": old.get("column_count"),
                "column_count_after": new.get("column_count"),
                "columns_added": columns_added,
                "columns_removed": columns_removed,
                "type_changes": type_changes,
                "target_columns": column_comparison,
            }
        return comparison

    def _emit_comparison(
        self,
        operation: str,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        comparison: Mapping[str, Any],
        *,
        phase: str = "BEFORE ↔ AFTER",
    ) -> None:
        title = self._step_title(operation, f"{phase} · TABLES")
        table_report = Table(
            title=Text(title, style="bold cyan"),
            box=box.ROUNDED,
            header_style="bold",
            min_width=min(self._console.width, cell_len(title) + 4),
        )
        table_report.add_column("Table", overflow="fold")
        table_report.add_column("State", overflow="fold")
        table_report.add_column("Rows", overflow="fold")
        table_report.add_column("Columns", overflow="fold")
        table_report.add_column("Schema", overflow="fold")

        before_tables = before.get("tables", {})
        after_tables = after.get("tables", {})
        column_rows: list[tuple[str, str, str, str, str, str, str, str]] = []
        if not comparison.get("tables"):
            table_report.add_row(
                "database",
                self._format_metric_transition(
                    self._format_snapshot_status(before),
                    self._format_snapshot_status(after),
                    "unavailable",
                ),
                "—",
                "—",
                "—",
            )
        for table, values in comparison.get("tables", {}).items():
            old_table = before_tables.get(table, {"exists": False})
            new_table = after_tables.get(table, {"exists": False})
            state = str(values["state"])
            row_delta = values.get("row_count_delta") if state == "retained" else None
            column_delta = (
                values.get("column_count_after") - values.get("column_count_before")
                if state == "retained"
                and isinstance(values.get("column_count_before"), int)
                and isinstance(values.get("column_count_after"), int)
                else None
            )
            schema_delta = self._format_schema_changes(values) if state == "retained" else state
            if schema_delta == "—":
                schema_delta = "none"
            table_report.add_row(
                table,
                self._format_metric_transition(
                    self._profile_state(old_table),
                    self._profile_state(new_table),
                    state,
                ),
                self._format_numeric_transition(
                    old_table.get("row_count"),
                    new_table.get("row_count"),
                    row_delta,
                    fallback_delta=state,
                ),
                self._format_numeric_transition(
                    old_table.get("column_count"),
                    new_table.get("column_count"),
                    column_delta,
                    fallback_delta=state,
                ),
                self._format_metric_transition(
                    self._schema_state(old_table),
                    self._schema_state(new_table),
                    schema_delta,
                ),
            )

            old_profiles = old_table.get("target_columns", {})
            new_profiles = new_table.get("target_columns", {})
            for column in dict.fromkeys((*old_profiles, *new_profiles)):
                column_values = values.get("target_columns", {}).get(
                    column,
                    {
                        "state": (
                            values["state"] if values["state"] != "retained" else "unknown"
                        )
                    },
                )
                column_state = str(column_values["state"])
                old_profile = old_profiles.get(column)
                new_profile = new_profiles.get(column)
                column_rows.append(
                    (
                        table,
                        column,
                        self._format_metric_transition(
                            self._profile_state(old_profile),
                            self._profile_state(new_profile),
                            column_state,
                        ),
                        self._format_type_transition(old_profile, new_profile, column_state),
                        self._format_nullity_transition(old_profile, new_profile, column_state),
                        self._format_unique_transition(old_profile, new_profile, column_state),
                        self._format_range_transition(old_profile, new_profile, column_state),
                        self._format_content_transition(column_values, column_state),
                    )
                )
        self._emit_renderable(table_report)
        if not column_rows:
            return
        quality_title = self._step_title(operation, f"{phase} · COLUMNS · QUALITY")
        quality_report = Table(
            title=Text(quality_title, style="bold cyan"),
            box=box.ROUNDED,
            header_style="bold",
            min_width=min(self._console.width, cell_len(quality_title) + 4),
        )
        for heading in (
            "Table",
            "Column",
            "State",
            "Type",
            "Nullity",
        ):
            quality_report.add_column(heading, overflow="fold")
        for row in column_rows:
            quality_report.add_row(*row[:5])
        self._emit_renderable(quality_report)

        distribution_title = self._step_title(
            operation,
            f"{phase} · COLUMNS · DISTRIBUTION",
        )
        distribution_report = Table(
            title=Text(distribution_title, style="bold cyan"),
            box=box.ROUNDED,
            header_style="bold",
            min_width=min(self._console.width, cell_len(distribution_title) + 4),
        )
        for heading in (
            "Table",
            "Column",
            "Approx unique",
            "Range",
            "Content",
        ):
            distribution_report.add_column(heading, overflow="fold")
        for row in column_rows:
            distribution_report.add_row(row[0], row[1], *row[5:])
        self._emit_renderable(distribution_report)

    def _emit_scope(self, operation: str, scope: Mapping[str, Any]) -> None:
        report = Table(
            title=Text(self._step_title(operation, "START"), style="bold green"),
            box=box.ROUNDED,
            show_header=False,
        )
        report.add_column("Field", style="bold")
        report.add_column("Value", overflow="fold")
        report.add_row("Database", str(self.db_path))
        report.add_row("Tables", self._format_scope_value(scope.get("tables", "all")))
        report.add_row("Columns", self._format_scope_value(scope.get("columns", ())))
        destination = scope.get("destination")
        if destination:
            report.add_row("Destination", str(destination))
        self._emit_renderable(report)

    def _emit_summary(
        self,
        operation: str,
        snapshot: Mapping[str, Any],
        *,
        phase: str,
    ) -> None:
        title = self._step_title(operation, phase)
        report = Table(
            title=Text(title, style="bold cyan"),
            box=box.ROUNDED,
            header_style="bold",
            min_width=min(self._console.width, cell_len(title) + 4),
        )
        report.add_column("Table", overflow="fold")
        report.add_column("Column", overflow="fold")
        report.add_column("Type", overflow="fold")
        report.add_column("Rows", justify="right")
        report.add_column("Nulls", justify="right")
        report.add_column("Null %", justify="right")
        report.add_column("Approx unique", justify="right")
        report.add_column("Range", overflow="fold")
        for table, values in snapshot.get("tables", {}).items():
            profiles = values.get("target_columns", {})
            if not profiles:
                report.add_row(
                    table,
                    "—",
                    "—",
                    self._format_log_value(values.get("row_count")),
                    "—",
                    "—",
                    "—",
                    "—",
                )
                continue
            for column, profile in profiles.items():
                report.add_row(
                    table,
                    column,
                    self._format_log_value(profile.get("type")),
                    self._format_log_value(values.get("row_count")),
                    self._format_log_value(profile.get("null_count")),
                    self._format_percentage(profile.get("null_percentage")),
                    self._format_log_value(profile.get("approx_unique")),
                    self._format_profile_range(profile) or "—",
                )
        self._emit_renderable(report)

    def _emit_error(self, operation: str, error: Exception) -> None:
        report = Table(
            title=Text(self._step_title(operation, "ERROR"), style="bold red"),
            box=box.ROUNDED,
            show_header=False,
        )
        report.add_column("Field", style="bold")
        report.add_column("Value", overflow="fold")
        report.add_row("Exception", type(error).__name__)
        report.add_row("Message", self._first_line(error))
        self._emit_renderable(report)

    def _start_operation_progress(
        self,
        operation: str,
        status: str,
        step_number: int,
    ) -> None:
        if not self._log_steps or not self._console_logging_enabled:
            return
        stop = threading.Event()
        self._progress_stop = stop
        self._progress_started = perf_counter()
        self._progress_step_number = step_number
        self._progress_operation = operation
        self._progress_status = status

        def refresh_progress() -> None:
            while not stop.wait(self._progress_interval):
                self._write_progress_line()

        progress_thread = threading.Thread(
            target=refresh_progress,
            name=f"kkbox-step-{step_number}-{operation}-progress",
            daemon=True,
        )
        self._progress_thread = progress_thread
        try:
            self._write_progress_line()
            progress_thread.start()
        except Exception:  # noqa: BLE001
            self._disable_console_logging()

    def _update_operation_progress(self, status: str) -> None:
        if self._progress_thread is None:
            return
        self._progress_status = status
        self._write_progress_line()

    def _finish_operation_progress(self, status: str) -> None:
        stop = self._progress_stop
        progress_thread = self._progress_thread
        if stop is None or progress_thread is None:
            return
        stop.set()
        if progress_thread.is_alive():
            progress_thread.join()
        self._progress_status = status
        try:
            self._write_progress_line(final=True)
        except Exception:  # noqa: BLE001
            self._console_logging_enabled = False
        finally:
            self._clear_progress_state()

    def _stop_operation_progress(self) -> None:
        stop = self._progress_stop
        progress_thread = self._progress_thread
        if stop is None or progress_thread is None:
            return
        stop.set()
        if progress_thread.is_alive() and progress_thread is not threading.current_thread():
            progress_thread.join()
        try:
            with self._progress_lock:
                self._clear_progress_line()
                self._console.file.write("\n")
                self._console.file.flush()
        except Exception:  # noqa: BLE001
            self._console_logging_enabled = False
        finally:
            self._clear_progress_state()

    def _emit_renderable(self, renderable: Any) -> None:
        if not self._log_steps or not self._console_logging_enabled:
            return
        try:
            with self._progress_lock:
                progress_active = self._progress_thread is not None
                if progress_active:
                    self._clear_progress_line()
                self._console.print(renderable)
                if progress_active:
                    self._write_progress_line_locked()
        # Console observability is best-effort and must not change DB behavior.
        except Exception:  # noqa: BLE001
            self._disable_console_logging()

    def _disable_console_logging(self) -> None:
        self._console_logging_enabled = False
        self._stop_operation_progress()

    def _step_title(self, operation: str, phase: str) -> str:
        prefix = self._step_prefix(self._active_step_number)
        if phase in {"START", "END"}:
            return f"{prefix} {phase} · {operation}"
        return f"{prefix} · {operation} · {phase}"

    @staticmethod
    def _step_prefix(step_number: int | None) -> str:
        return "STEP --" if step_number is None else f"STEP {step_number:02d}"

    def _own_temp_database(self, db_path: Path) -> None:
        self._owned_temp_paths.add(db_path)
        if not self._temp_finalizer.alive:
            self._temp_finalizer = weakref.finalize(
                self,
                _cleanup_database_paths,
                self._owned_temp_paths,
            )

    def _write_progress_line(self, *, final: bool = False) -> None:
        if not self._console_logging_enabled:
            return
        try:
            with self._progress_lock:
                self._write_progress_line_locked(final=final)
        except Exception:  # noqa: BLE001
            self._disable_console_logging()

    def _write_progress_line_locked(self, *, final: bool = False) -> None:
        if self._progress_started is None:
            return
        elapsed = perf_counter() - self._progress_started
        step_prefix = self._step_prefix(self._progress_step_number)
        if final:
            step_prefix = f"{step_prefix} END"
        line = (
            f"{step_prefix} · {self._progress_operation} │ {self._progress_status} "
            f"│ elapsed {self._format_elapsed(elapsed)}"
        )
        width = cell_len(line)
        padding = " " * max(0, self._progress_line_width - width)
        self._console.file.write(f"\r{line}{padding}")
        if final:
            self._console.file.write("\n")
        self._console.file.flush()
        self._progress_line_width = width

    def _clear_progress_line(self) -> None:
        self._console.file.write(f"\r{' ' * self._progress_line_width}\r")
        self._console.file.flush()

    def _clear_progress_state(self) -> None:
        self._progress_stop = None
        self._progress_thread = None
        self._progress_started = None
        self._progress_step_number = None
        self._progress_operation = None
        self._progress_status = None
        self._progress_line_width = 0

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        elapsed = max(0, int(seconds))
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    @staticmethod
    def _format_scope_value(value: Any) -> str:
        if value == "all":
            return "all"
        if not value:
            return "—"
        if isinstance(value, str):
            return value
        return ", ".join(str(item) for item in value)

    @staticmethod
    def _format_log_value(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)

    @classmethod
    def _format_log_pair(cls, before: Any, after: Any) -> str:
        return f"{cls._format_log_value(before)} → {cls._format_log_value(after)}"

    @staticmethod
    def _format_log_delta(value: Any) -> str:
        return "—" if value is None else f"{value:+,}"

    @staticmethod
    def _format_percentage(value: Any) -> str:
        if value is None:
            return "—"
        return f"{float(value):.2f}%"

    @staticmethod
    def _is_string_type(type_name: Any) -> bool:
        normalized = str(type_name or "").strip().upper()
        return normalized.startswith(("VARCHAR", "CHAR", "TEXT", "STRING"))

    @staticmethod
    def _profile_state(values: Mapping[str, Any] | None) -> str:
        return "ready" if values and values.get("exists") else "missing"

    @classmethod
    def _schema_state(cls, values: Mapping[str, Any] | None) -> str:
        return "profiled" if cls._profile_state(values) == "ready" else "missing"

    @classmethod
    def _format_metric_transition(cls, before: Any, after: Any, delta: Any) -> str:
        return (
            f"{cls._format_log_value(before)} "
            f"――(Δ {cls._format_log_value(delta)})――→ "
            f"{cls._format_log_value(after)}"
        )

    @classmethod
    def _format_numeric_transition(
        cls,
        before: Any,
        after: Any,
        delta: Any,
        *,
        fallback_delta: str,
    ) -> str:
        if before is None and after is None:
            return "—"
        delta_text = cls._format_log_delta(delta) if delta is not None else fallback_delta
        return cls._format_metric_transition(before, after, delta_text)

    @classmethod
    def _format_type_transition(
        cls,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
        state: str,
    ) -> str:
        old_type = before.get("type") if before else None
        new_type = after.get("type") if after else None
        delta = state if state != "retained" else "same" if old_type == new_type else "changed"
        return cls._format_metric_transition(old_type, new_type, delta)

    @classmethod
    def _format_nullity_transition(
        cls,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
        state: str,
    ) -> str:
        old_count = before.get("null_count") if before else None
        new_count = after.get("null_count") if after else None
        old_percentage = before.get("null_percentage") if before else None
        new_percentage = after.get("null_percentage") if after else None
        if old_count is None and new_count is None:
            return "—"
        old_value = cls._format_nullity_value(old_count, old_percentage)
        new_value = cls._format_nullity_value(new_count, new_percentage)
        if state == "retained" and isinstance(old_count, int) and isinstance(new_count, int):
            count_delta = cls._format_log_delta(new_count - old_count)
            percentage_delta = (
                f"{float(new_percentage) - float(old_percentage):+.2f} pp"
                if old_percentage is not None and new_percentage is not None
                else "—"
            )
            delta = f"{count_delta}; {percentage_delta}"
        else:
            delta = state
        return cls._format_metric_transition(old_value, new_value, delta)

    @classmethod
    def _format_unique_transition(
        cls,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
        state: str,
    ) -> str:
        old_value = before.get("approx_unique") if before else None
        new_value = after.get("approx_unique") if after else None
        delta = (
            new_value - old_value
            if state == "retained" and isinstance(old_value, int) and isinstance(new_value, int)
            else None
        )
        return cls._format_numeric_transition(
            old_value,
            new_value,
            delta,
            fallback_delta=state,
        )

    @classmethod
    def _format_range_transition(
        cls,
        before: Mapping[str, Any] | None,
        after: Mapping[str, Any] | None,
        state: str,
    ) -> str:
        old_value = cls._format_profile_range(before)
        new_value = cls._format_profile_range(after)
        if old_value is None and new_value is None:
            return "—"
        delta = state if state != "retained" else "same" if old_value == new_value else "changed"
        return cls._format_metric_transition(old_value, new_value, delta)

    @classmethod
    def _format_content_transition(cls, values: Mapping[str, Any], state: str) -> str:
        changed = values.get("content_changed")
        if state != "retained" or changed is None:
            return "—"
        delta = "changed" if changed else "same"
        return cls._format_metric_transition("profiled", "profiled", delta)

    @classmethod
    def _format_nullity_value(cls, count: Any, percentage: Any) -> str:
        if count is None:
            return "—"
        return f"{cls._format_log_value(count)} ({cls._format_percentage(percentage)})"

    @classmethod
    def _format_profile_range(cls, profile: Mapping[str, Any] | None) -> str | None:
        if (
            not profile
            or not profile.get("exists")
            or cls._is_string_type(profile.get("type"))
            or (profile.get("min") is None and profile.get("max") is None)
        ):
            return None
        return cls._format_log_pair(profile.get("min"), profile.get("max"))

    @classmethod
    def _format_snapshot_status(cls, snapshot: Mapping[str, Any]) -> str:
        if snapshot.get("error"):
            return f"Error: {snapshot['error']}"
        if not snapshot.get("database_exists"):
            return f"Missing: {snapshot.get('database', 'database')}"
        return "ready"

    @staticmethod
    def _first_line(value: Any) -> str:
        return str(value).splitlines()[0]

    @classmethod
    def _format_schema_changes(cls, values: Mapping[str, Any]) -> str:
        changes = [f"+ {name}" for name in values.get("columns_added", ())]
        changes.extend(f"- {name}" for name in values.get("columns_removed", ()))
        changes.extend(
            f"{name}: {cls._format_log_pair(change['before'], change['after'])}"
            for name, change in values.get("type_changes", {}).items()
        )
        return "; ".join(changes) or "—"

    @staticmethod
    def _scope_names(
        value: Any,
        *,
        allow_all: bool = True,
    ) -> str | tuple[str, ...]:
        if value == "all" and allow_all:
            return "all"
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        return DuckDBTransformer._deduplicate_names(*(str(item) for item in value))

    @staticmethod
    def _deduplicate_names(*names: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for name in names if name and name != "None"))

    @staticmethod
    def _merge_scope_names(
        first: str | tuple[str, ...],
        second: tuple[str, ...],
    ) -> str | tuple[str, ...]:
        if first == "all":
            return "all"
        return DuckDBTransformer._deduplicate_names(*first, *second)

    @staticmethod
    def _format_scope(scope: Mapping[str, Any]) -> str:
        tables = scope.get("tables", "all")
        table_text = "all" if tables == "all" else ",".join(tables) or "none"
        columns = tuple(scope.get("columns") or ())
        column_text = ",".join(columns) or "table-level"
        detail = f"tables={table_text} columns={column_text}"
        if scope.get("destination"):
            detail += f" destination={scope['destination']}"
        return detail

    def _connect(self, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(str(self.db_path), read_only=read_only)
        self._apply_settings(connection)
        return connection

    def _apply_settings(self, connection: duckdb.DuckDBPyConnection) -> None:
        value = "true" if self._preserve_order else "false"
        connection.execute(f"SET preserve_insertion_order = {value}")

    def _copy_database(
        self,
        source: Path,
        destination: Path,
        *,
        overwrite: bool,
        discard_existing: bool = False,
    ) -> None:
        if destination.exists() and not overwrite:
            raise self._error(f"database destination exists: {destination}; pass overwrite=True")
        connection = duckdb.connect(str(source))
        try:
            connection.execute("CHECKPOINT")
        finally:
            connection.close()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if discard_existing:
            stale_destination = {destination}
            _cleanup_database_paths(stale_destination, strict=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.unlink(missing_ok=True)
        Path(f"{partial}.wal").unlink(missing_ok=True)
        try:
            shutil.copy2(source, partial)
            os.replace(partial, destination)
            Path(f"{destination}.wal").unlink(missing_ok=True)
        finally:
            partial.unlink(missing_ok=True)
            Path(f"{partial}.wal").unlink(missing_ok=True)

    def _replace_table(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        select_sql: str,
        *,
        expected_rows: int | None = None,
        allow_empty: bool = False,
    ) -> int:
        connection.execute("BEGIN TRANSACTION")
        try:
            staging = self._create_staging(
                connection,
                select_sql,
                expected_rows=expected_rows,
                allow_empty=allow_empty,
            )
            self._drop_relation(connection, table)
            connection.execute(
                f"ALTER TABLE {self._quote_identifier(staging)} "
                f"RENAME TO {self._quote_identifier(table)}"
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return expected_rows if expected_rows is not None else -1

    def _replace_destination(
        self,
        connection: duckdb.DuckDBPyConnection,
        destination: str,
        query: str,
        *,
        sources: Sequence[str] = (),
    ) -> None:
        connection.execute("BEGIN TRANSACTION")
        try:
            staging = self._create_staging(connection, query, allow_empty=False)
            relations = set(self._relation_names(connection))
            for relation in dict.fromkeys((*sources, destination)):
                if relation in relations:
                    self._drop_relation(connection, relation)
            connection.execute(
                f"ALTER TABLE {self._quote_identifier(staging)} "
                f"RENAME TO {self._quote_identifier(destination)}"
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise

    def _create_staging(
        self,
        connection: duckdb.DuckDBPyConnection,
        query: str,
        *,
        expected_rows: int | None = None,
        allow_empty: bool = False,
    ) -> str:
        staging = f"__kkbox_transform_{uuid4().hex}"
        staging_sql = self._quote_identifier(staging)
        connection.execute(f"CREATE TABLE {staging_sql} AS {query}")
        row_count = connection.execute(f"SELECT count(*) FROM {staging_sql}").fetchone()[0]
        if not allow_empty and row_count == 0:
            raise self._error("transform produced an empty result")
        if expected_rows is not None and row_count != expected_rows:
            raise self._error(
                f"transform changed row count: expected={expected_rows}, actual={row_count}"
            )
        return staging

    def _swap_replacements(
        self,
        connection: duckdb.DuckDBPyConnection,
        replacements: Sequence[tuple[str, str]],
    ) -> None:
        for table, staging in replacements:
            self._drop_relation(connection, table)
            connection.execute(
                f"ALTER TABLE {self._quote_identifier(staging)} "
                f"RENAME TO {self._quote_identifier(table)}"
            )

    def _ensure_destination(
        self,
        connection: duckdb.DuckDBPyConnection,
        destination: str,
        sources: Sequence[str],
        overwrite: bool,
    ) -> None:
        self._quote_identifier(destination)
        if destination in self._relation_names(connection) and not overwrite:
            detail = " (also a source)" if destination in sources else ""
            raise self._error(
                f"destination already exists{detail}: {destination}; pass overwrite=True"
            )

    def _resolve_tables(
        self,
        connection: duckdb.DuckDBPyConnection,
        tables: str | Sequence[str],
    ) -> tuple[tuple[str, ...], bool]:
        if tables == "all":
            return self._relation_names(connection), True
        selected = self._normalize_names(tables, argument="tables")
        existing = set(self._relation_names(connection))
        missing = sorted(set(selected) - existing)
        if missing:
            raise self._error(f"missing required tables: {missing}")
        return selected, False

    def _normalize_names(
        self,
        value: str | Sequence[str],
        *,
        argument: str,
    ) -> tuple[str, ...]:
        names = (value,) if isinstance(value, str) else tuple(value)
        if not names:
            raise self._error(f"{argument} must not be empty")
        for name in names:
            self._quote_identifier(name)
        if len(set(names)) != len(names):
            raise self._error(f"{argument} contains duplicates")
        return names

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        if not identifier or "\x00" in identifier:
            raise DuckDBTransformError(f"invalid SQL identifier: {identifier!r}")
        return '"' + identifier.replace('"', '""') + '"'

    @staticmethod
    def _sql_string(value: str | Path) -> str:
        return str(value).replace("'", "''")

    @staticmethod
    def _relation_names(connection: duckdb.DuckDBPyConnection) -> tuple[str, ...]:
        return tuple(row[0] for row in connection.execute("SHOW TABLES").fetchall())

    @staticmethod
    def _table_schema(
        connection: duckdb.DuckDBPyConnection,
        table: str,
    ) -> dict[str, str]:
        table_sql = DuckDBTransformer._quote_identifier(table)
        return {row[0]: row[1] for row in connection.execute(f"DESCRIBE {table_sql}").fetchall()}

    def _require_columns(
        self,
        schema: Mapping[str, str],
        columns: Sequence[str],
        table: str,
    ) -> None:
        missing = sorted(set(columns) - schema.keys())
        if missing:
            raise self._error(f"missing input columns in {table}: {missing}")

    def _require_database(self) -> None:
        if not self.db_path.is_file():
            raise self._error(f"database does not exist: {self.db_path}")

    def _require_tables(self, tables: Sequence[str], *, require_rows: bool = False) -> None:
        self._require_database()
        connection = self._connect(read_only=True)
        try:
            existing = set(self._relation_names(connection))
            missing = sorted(set(tables) - existing)
            if missing:
                raise self._error(f"missing required tables: {missing}")
            if require_rows:
                empty = [
                    table
                    for table in tables
                    if connection.execute(
                        f"SELECT count(*) FROM {self._quote_identifier(table)}"
                    ).fetchone()[0]
                    == 0
                ]
                if empty:
                    raise self._error(f"transform produced empty tables: {empty}")
        finally:
            connection.close()

    @staticmethod
    def _validate_null_handling(value: str) -> None:
        if value not in {"default", "special"}:
            raise DuckDBTransformError("null_handling must be either 'default' or 'special'")

    @staticmethod
    def _drop_relation(connection: duckdb.DuckDBPyConnection, relation: str) -> None:
        relation_sql = DuckDBTransformer._quote_identifier(relation)
        is_view = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM duckdb_views() WHERE view_name = ?)",
            [relation],
        ).fetchone()[0]
        kind = "VIEW" if is_view else "TABLE"
        connection.execute(f"DROP {kind} {relation_sql}")

    def _error(self, message: str) -> DuckDBTransformError:
        return self.error_type(message)


__all__ = ["DuckDBTransformError", "DuckDBTransformer"]
