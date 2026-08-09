"""Reusable fluent DuckDB transformations used by feature engineering."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import weakref
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from functools import wraps
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Literal, Self
from uuid import uuid4

import duckdb

from kkbox.observability import ChainReporter, compare_snapshots, is_string_type

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
        self._observation_depth = 0
        self._operation_history: list[dict[str, Any]] = []
        self._step_number = 0
        self._active_step_number: int | None = None
        self._reporter = ChainReporter(progress_interval=self._progress_interval)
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

        self._reporter.stop_progress()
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
        baseline: bool = True,
    ) -> Self:
        """Configure the chain and optionally continue against a database copy.

        Unless ``baseline=False``, the state of every relation at the end of
        ``set`` becomes the chain baseline that later :meth:`summary` and
        :meth:`table_summary` calls compare against.
        """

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

        if baseline:
            self._capture_chain_baseline()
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
        """Collect exact row counts and schemas for selected relations.

        When no chain baseline exists yet (no prior :meth:`set` with
        ``baseline=True`` and no earlier summary), the first call establishes
        it; afterwards every summary is compared against that baseline.
        """

        self._require_database()
        connection = self._connect(read_only=True)
        try:
            selected, selected_all = self._resolve_tables(connection, tables)
            if self._chain_summary_baseline is None:
                baseline = self._profile_all_relations(connection)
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

    # ------------------------------------------------------------------
    # Chain baseline
    # ------------------------------------------------------------------

    def _capture_chain_baseline(self) -> None:
        """Profile every relation and store it as the chain comparison baseline."""

        if not self.db_path.is_file():
            self._chain_summary_baseline = {}
        else:
            connection = self._connect(read_only=True)
            try:
                self._chain_summary_baseline = self._profile_all_relations(connection)
            finally:
                connection.close()
        self._chain_summary_baseline_database = str(self.db_path)
        self._chain_summary_baseline_step = self._active_step_number

    def _profile_all_relations(
        self,
        connection: duckdb.DuckDBPyConnection,
    ) -> dict[str, dict[str, Any]]:
        profiled: dict[str, dict[str, Any]] = {}
        for table in self._relation_names(connection):
            schema = self._table_schema(connection, table)
            profiled[table] = self._capture_table_snapshot(connection, table, tuple(schema))
        return profiled

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _execute_observed(
        self,
        operation: str,
        arguments: Mapping[str, Any],
        invoke: Callable[[], Any],
    ) -> Any:
        scope = self._operation_scope(operation, arguments)
        is_summary = operation in {"summary", "table_summary"}
        had_baseline = self._chain_summary_baseline is not None
        self._step_number += 1
        step_number = self._step_number
        self._active_step_number = step_number
        started_at = datetime.now().astimezone().isoformat()
        started = perf_counter()
        self._reporter.emit_scope(
            self._step_title(operation, "START"),
            str(self.db_path),
            scope,
        )
        self._reporter.start_progress(
            self._step_prefix(step_number),
            operation,
            "profiling input",
        )
        try:
            if is_summary and had_baseline:
                before = self._summary_baseline_snapshot(scope)
            else:
                before = self._capture_operation_snapshot(scope)
            self._reporter.update_progress("transform running")
            self._observation_depth += 1
            try:
                try:
                    result = invoke()
                except Exception as error:
                    self._reporter.update_progress("profiling failed result")
                    after = self._capture_operation_snapshot(scope)
                    comparison = compare_snapshots(before, after)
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
                    self._reporter.emit_comparison(
                        self._step_title(operation, "BEFORE ↔ AFTER"),
                        before,
                        after,
                        comparison,
                    )
                    self._reporter.emit_error(self._step_title(operation, "ERROR"), error)
                    self._reporter.finish_progress("ERROR")
                    raise
            finally:
                self._observation_depth -= 1

            self._reporter.update_progress("profiling final result")
            if is_summary:
                before = self._summary_baseline_snapshot(scope)
                after = self._summary_current_snapshot()
            else:
                after = self._capture_operation_snapshot(scope)
            comparison = compare_snapshots(before, after)
            established = not had_baseline and self._chain_summary_baseline is not None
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
            if is_summary or established:
                record["baseline_established"] = established
            self._operation_history.append(record)
            if is_summary:
                if arguments.get("emit", True):
                    if established:
                        self._reporter.emit_summary(
                            self._step_title(operation, "SUMMARY · CHAIN BASELINE"),
                            after,
                        )
                    else:
                        self._reporter.emit_comparison(
                            self._step_title(
                                operation,
                                f"{self._summary_baseline_label()} ↔ CURRENT",
                            ),
                            before,
                            after,
                            comparison,
                        )
            else:
                self._reporter.emit_comparison(
                    self._step_title(operation, "BEFORE ↔ AFTER"),
                    before,
                    after,
                    comparison,
                )
            self._reporter.finish_progress("DONE")
            return result
        finally:
            self._reporter.stop_progress()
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
        elif operation == "rename_col":
            tables = self._scope_names(arguments.get("tables", "all"))
            mappings = tuple(arguments.get("map") or ())
            columns = self._deduplicate_names(*(str(name) for pair in mappings for name in pair))
        elif operation == "remove_col":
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
                if is_string_type(column_type):
                    minimum = "NULL"
                    maximum = "NULL"
                else:
                    minimum = f"min({column_sql})"
                    maximum = f"max({column_sql})"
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

    def _step_title(self, operation: str, phase: str) -> str:
        return f"{self._step_prefix(self._active_step_number)} · {operation} · {phase}"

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

    # ------------------------------------------------------------------
    # Database plumbing
    # ------------------------------------------------------------------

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
        """Atomically replace one table with the result of ``select_sql``."""

        table_sql = self._quote_identifier(table)
        staging = f"__kkbox_transform_{uuid4().hex}"
        staging_sql = self._quote_identifier(staging)
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(f"CREATE TABLE {staging_sql} AS {select_sql}")
            row_count = connection.execute(f"SELECT count(*) FROM {staging_sql}").fetchone()[0]
            if not allow_empty and row_count == 0:
                raise self._error(f"transform produced an empty table: {table}")
            if expected_rows is not None and row_count != expected_rows:
                raise self._error(
                    f"transform changed row count for {table}: "
                    f"expected={expected_rows}, actual={row_count}"
                )
            connection.execute(f"DROP TABLE {table_sql}")
            connection.execute(f"ALTER TABLE {staging_sql} RENAME TO {table_sql}")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return row_count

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

    @classmethod
    def _quote_identifier(cls, identifier: str) -> str:
        if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
            raise cls.error_type(f"invalid SQL identifier: {identifier!r}")
        return f'"{identifier}"'

    @staticmethod
    def _sql_string(value: str | Path) -> str:
        return str(value).replace("'", "''")

    @staticmethod
    def _relation_names(connection: duckdb.DuckDBPyConnection) -> tuple[str, ...]:
        return tuple(row[0] for row in connection.execute("SHOW TABLES").fetchall())

    @classmethod
    def _table_schema(
        cls,
        connection: duckdb.DuckDBPyConnection,
        table: str,
    ) -> dict[str, str]:
        table_sql = cls._quote_identifier(table)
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

    @classmethod
    def _validate_null_handling(cls, value: str) -> None:
        if value not in {"default", "special"}:
            raise cls.error_type("null_handling must be either 'default' or 'special'")

    @classmethod
    def _drop_relation(cls, connection: duckdb.DuckDBPyConnection, relation: str) -> None:
        relation_sql = cls._quote_identifier(relation)
        is_view = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM duckdb_views() WHERE view_name = ?)",
            [relation],
        ).fetchone()[0]
        kind = "VIEW" if is_view else "TABLE"
        connection.execute(f"DROP {kind} {relation_sql}")

    def _error(self, message: str) -> DuckDBTransformError:
        return self.error_type(message)


__all__ = ["DuckDBTransformError", "DuckDBTransformer"]
