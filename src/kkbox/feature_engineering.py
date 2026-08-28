"""One fluent, fail-closed DuckDB chain for KKBox feature engineering.

The chain owns a single database and applies every step through staged,
transactional replacement so a failed step leaves the database untouched.
Presentation lives in :mod:`kkbox.observability`; this module only produces
snapshots and hands them over.

Method groups:

- lifecycle: :meth:`FeatureEngineer.set`, :meth:`close`, :meth:`export`
- observation: :meth:`summary`, :meth:`table_summary`
- relational: :meth:`concat_tables`, :meth:`merge_table`,
  :meth:`intersect_tables`, :meth:`create_unique_id`
- reshaping: :meth:`columns`, :meth:`aggregate`, :meth:`latest`
- contracts: :meth:`expect`
- escape hatches: :meth:`sql`, :meth:`apply`

Every transforming method accepts ``desc`` — free text recorded in the step
report and in :attr:`operation_history` to explain why the step exists.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import string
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

from kkbox._legacy.feature_steps import FeatureValidationError
from kkbox.observability import (
    ChainReporter,
    compare_snapshots,
    format_scope_value,
    is_string_type,
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MEMORY_LIMIT = re.compile(r"^\d+(\.\d+)?\s*(B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)$", re.IGNORECASE)

#: Sentinel meaning "leave this setting unchanged" in :meth:`FeatureEngineer.set`.
KEEP = None


class FeatureEngineeringError(RuntimeError):
    """Raised when a chain step cannot satisfy its contract."""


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


def _observed(method: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap one public chain method with structured before/after reporting."""

    signature = inspect.signature(method)

    @wraps(method)
    def wrapper(self: FeatureEngineer, *args: Any, **kwargs: Any) -> Any:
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


class FeatureEngineer:
    """Stateful, fail-closed DuckDB transformation chain."""

    protected_columns: frozenset[str] = frozenset({"user_id"})

    def __init__(self, db_path: str | Path, **settings: Any) -> None:
        self.db_path = Path(db_path)
        self._completed_steps: list[str] = []
        self._last_summary: dict[str, dict[str, Any]] = {}
        self._chain_summary_baseline: dict[str, dict[str, Any]] | None = None
        self._chain_summary_baseline_database: str | None = None
        self._chain_summary_baseline_step: int | None = None

        self._preserve_order = True
        self._threads: int | None = None
        self._memory_limit: str | None = None
        self._temp_directory: str | None = None
        self._log_steps = True
        self._profile_columns = True
        self._progress_interval = 0.1
        self._color: bool | None = None
        self._strict_rows = True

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
        if settings:
            self._configure(**settings)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def completed_steps(self) -> tuple[str, ...]:
        """Successfully completed operations, in execution order."""

        return tuple(self._completed_steps)

    @property
    def last_summary(self) -> dict[str, dict[str, Any]]:
        """Detached copy of the most recent summary snapshot."""

        return deepcopy(self._last_summary)

    @property
    def operation_history(self) -> tuple[dict[str, Any], ...]:
        """Detached copies of per-step before/after reports."""

        return tuple(deepcopy(record) for record in self._operation_history)

    @property
    def settings(self) -> dict[str, Any]:
        """Current chain settings, as :meth:`set` would accept them."""

        return {
            "preserve_order": self._preserve_order,
            "threads": self._threads,
            "memory_limit": self._memory_limit,
            "temp_directory": self._temp_directory,
            "log_steps": self._log_steps,
            "profile_columns": self._profile_columns,
            "progress_interval": self._progress_interval,
            "color": self._color,
            "strict_rows": self._strict_rows,
        }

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
        """Stop console activity and delete every temporary database this chain owns."""

        self._reporter.stop_progress()
        if not self._owned_temp_paths:
            if self._temp_finalizer.alive:
                self._temp_finalizer.detach()
            return
        try:
            _cleanup_database_paths(self._owned_temp_paths, strict=True)
        except OSError as error:
            raise FeatureEngineeringError(f"temporary database cleanup failed: {error}") from error
        if self._temp_finalizer.alive:
            self._temp_finalizer.detach()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @_observed
    def set(
        self,
        *,
        temp_db_path: str | Path | None = None,
        overwrite: bool = False,
        create: bool = False,
        baseline: bool = True,
        preserve_order: bool | None = KEEP,
        threads: int | None = KEEP,
        memory_limit: str | None = KEEP,
        temp_directory: str | Path | None = KEEP,
        log_steps: bool | None = KEEP,
        profile_columns: bool | None = KEEP,
        progress_interval: float | None = KEEP,
        color: bool | None = KEEP,
        strict_rows: bool | None = KEEP,
        desc: str | None = None,
    ) -> Self:
        """Configure the chain, optionally continuing against a database copy.

        ``color`` forces the report palette on or off; left unset it follows
        Rich's detection, which honours ``FORCE_COLOR`` and ``NO_COLOR``.

        Every setting defaults to ``None`` meaning "leave unchanged", so
        calling :meth:`set` again mid-chain adjusts only what is passed —
        useful to relax profiling or raise ``memory_limit`` before one heavy
        step. Engine settings (``threads``, ``memory_limit``,
        ``temp_directory``, ``preserve_order``) apply to every connection the
        chain opens from here on.

        With ``temp_db_path`` the source database is atomically copied and the
        chain continues on the copy, which :meth:`close` deletes. Unless
        ``baseline=False``, the state of every relation at the end of this step
        becomes the baseline that later summaries compare against.
        """

        self._configure(
            preserve_order=preserve_order,
            threads=threads,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
            log_steps=log_steps,
            profile_columns=profile_columns,
            progress_interval=progress_interval,
            color=color,
            strict_rows=strict_rows,
        )

        if temp_db_path is None:
            if not self.db_path.exists() and not create:
                raise FeatureEngineeringError(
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
                raise FeatureEngineeringError(f"source database does not exist: {self.db_path}")
            destination = Path(temp_db_path)
            if destination.resolve() == self.db_path.resolve():
                raise FeatureEngineeringError("temp_db_path must differ from the source database")
            if destination.exists() and not overwrite:
                raise FeatureEngineeringError(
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
            self._connect().close()

        if baseline:
            self._capture_chain_baseline()
        self._completed_steps.append("set")
        return self

    def _configure(
        self,
        *,
        preserve_order: bool | None = KEEP,
        threads: int | None = KEEP,
        memory_limit: str | None = KEEP,
        temp_directory: str | Path | None = KEEP,
        log_steps: bool | None = KEEP,
        profile_columns: bool | None = KEEP,
        progress_interval: float | None = KEEP,
        color: bool | None = KEEP,
        strict_rows: bool | None = KEEP,
    ) -> None:
        if preserve_order is not None:
            self._preserve_order = bool(preserve_order)
        if threads is not None:
            if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
                raise FeatureEngineeringError("threads must be a positive integer")
            self._threads = threads
        if memory_limit is not None:
            if not _MEMORY_LIMIT.fullmatch(str(memory_limit).strip()):
                raise FeatureEngineeringError(
                    f"memory_limit must look like '8GB' or '512MB': {memory_limit!r}"
                )
            self._memory_limit = str(memory_limit).strip()
        if temp_directory is not None:
            spill = Path(temp_directory)
            spill.mkdir(parents=True, exist_ok=True)
            self._temp_directory = str(spill)
        if log_steps is not None:
            self._log_steps = bool(log_steps)
        if profile_columns is not None:
            self._profile_columns = bool(profile_columns)
        if progress_interval is not None:
            interval = float(progress_interval)
            if interval <= 0:
                raise FeatureEngineeringError("progress_interval must be greater than zero")
            self._progress_interval = interval
        if color is not None:
            self._color = bool(color)
        if progress_interval is not None or color is not None:
            self._reporter = ChainReporter(
                progress_interval=self._progress_interval,
                color=self._color,
            )
        if strict_rows is not None:
            self._strict_rows = bool(strict_rows)

    @_observed
    def export(
        self,
        output_path: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        table: str = "ml_features",
        overwrite: bool = False,
        desc: str | None = None,
    ) -> Self:
        """Export one table to Parquet, or the whole database via ``db_path``."""

        if db_path is not None:
            if output_path is not None:
                raise FeatureEngineeringError(
                    "choose either a Parquet output_path or database db_path"
                )
            self._require_database()
            destination = Path(db_path)
            if destination.resolve() == self.db_path.resolve():
                raise FeatureEngineeringError(
                    "database export destination must differ from the working database"
                )
            self._clone_database(self.db_path, destination, overwrite=overwrite)
            self._completed_steps.append("export_database")
            return self

        if output_path is None:
            raise FeatureEngineeringError("Parquet export requires output_path")

        self._require_tables((table,))
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.unlink(missing_ok=True)
        connection = self._connect(read_only=True)
        try:
            connection.execute(
                f"COPY (SELECT * FROM {self._quote(table)} ORDER BY ALL) "
                f"TO '{self._sql_string(partial)}' "
                "(FORMAT parquet, COMPRESSION zstd, OVERWRITE_OR_IGNORE true)"
            )
        finally:
            connection.close()
        os.replace(partial, destination)
        self._completed_steps.append("export")
        return self

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    @_observed
    def summary(self, *, emit: bool = True, desc: str | None = None) -> Self:
        """Profile every relation and compare it against the chain baseline."""

        return self.table_summary(tables="all", emit=emit, step_name="summary")

    @_observed
    def table_summary(
        self,
        tables: str | Sequence[str] = "all",
        *,
        emit: bool = True,
        step_name: str = "table_summary",
        desc: str | None = None,
    ) -> Self:
        """Profile selected relations and compare them against the chain baseline.

        When no baseline exists yet — no prior :meth:`set` with ``baseline=True``
        and no earlier summary — this call establishes one from every relation.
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
                summary = {
                    table: self._capture_table_snapshot(
                        connection,
                        table,
                        tuple(self._table_schema(connection, table)),
                    )
                    for table in selected
                }
        finally:
            connection.close()
        self._last_summary = summary
        self._completed_steps.append(step_name)
        return self

    # ------------------------------------------------------------------
    # Relational operations
    # ------------------------------------------------------------------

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
        desc: str | None = None,
    ) -> Self:
        """Stack compatible tables, optionally keeping one row per ``key``.

        Sources must share an identical schema. With ``key``, each source must
        be unique and non-NULL on it, and ``prefer`` decides which source wins
        for keys present in more than one.
        """

        sources = self._names(src, argument="src")
        self._require_tables(sources)
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, sources, overwrite)
            schemas = {table: self._table_schema(connection, table) for table in sources}
            reference = schemas[sources[0]]
            mismatched = [table for table, schema in schemas.items() if schema != reference]
            if mismatched:
                raise FeatureEngineeringError(
                    f"concat schema mismatch against {sources[0]}: {mismatched}"
                )
            if prefer not in {"first", "last"}:
                raise FeatureEngineeringError("prefer must be either 'first' or 'last'")
            if key is not None:
                self._require_columns(reference, (key,), sources[0])
                for table in sources:
                    self._assert_unique_key(connection, table, key)

            parts = [
                f"SELECT *, {priority}::INTEGER AS __kkbox_priority FROM {self._quote(table)}"
                for priority, table in enumerate(sources)
            ]
            union_sql = " UNION ALL BY NAME ".join(parts)
            if key is None:
                query = f"SELECT * EXCLUDE (__kkbox_priority) FROM ({union_sql})"
            else:
                direction = "ASC" if prefer == "first" else "DESC"
                query = (
                    "SELECT * EXCLUDE (__kkbox_priority, __kkbox_rank) FROM ("
                    "SELECT *, row_number() OVER ("
                    f"PARTITION BY {self._quote(key)} ORDER BY __kkbox_priority {direction}"
                    f") AS __kkbox_rank FROM ({union_sql})) WHERE __kkbox_rank = 1"
                )
            self._replace_destination(
                connection,
                dst,
                query,
                sources=sources if remove_src else (),
            )
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"concat failed for {dst}: {error}") from error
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
        preserve_grain: bool | None = None,
        desc: str | None = None,
    ) -> Self:
        """Join exactly two tables on a shared key.

        Non-key column names must not collide, so the joined table never
        silently duplicates a column. ``preserve_grain`` guards the classic
        feature-engineering fan-out bug: it requires the joined row count to
        equal the grain-defining side, so a non-unique right-hand key cannot
        quietly multiply rows. It defaults to on for ``inner``/``left``.
        """

        sources = self._names(src, argument="src")
        if len(sources) != 2:
            raise FeatureEngineeringError("merge_table requires exactly two source tables")
        if how not in {"inner", "left", "right", "full"}:
            raise FeatureEngineeringError("how must be inner, left, right, or full")
        if preserve_grain is None:
            preserve_grain = how in {"inner", "left"}
        self._require_tables(sources)
        left, right = sources
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, sources, overwrite)
            left_schema = self._table_schema(connection, left)
            right_schema = self._table_schema(connection, right)
            self._require_columns(left_schema, (on,), left)
            self._require_columns(right_schema, (on,), right)
            collisions = sorted((left_schema.keys() & right_schema.keys()) - {on})
            if collisions:
                raise FeatureEngineeringError(
                    f"join has ambiguous non-key columns: {collisions}; rename them first"
                )
            expected_rows = None
            if preserve_grain:
                grain_table = right if how == "right" else left
                expected_rows = connection.execute(
                    f"SELECT count(*) FROM {self._quote(grain_table)}"
                ).fetchone()[0]
            key_sql = self._quote(on)
            query = (
                f"SELECT left_src.*, right_src.* EXCLUDE ({key_sql}) "
                f"FROM {self._quote(left)} AS left_src {how.upper()} JOIN "
                f"{self._quote(right)} AS right_src "
                f"ON left_src.{key_sql} = right_src.{key_sql}"
            )
            self._replace_destination(
                connection,
                dst,
                query,
                sources=sources if remove_src else (),
                expected_rows=expected_rows,
                row_error=(
                    f"{how} join changed the grain of {dst}; the {on} key is not unique in "
                    f"{right if how != 'right' else left}"
                ),
            )
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"merge failed for {dst}: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"merge:{dst}")
        return self

    @_observed
    def intersect_tables(
        self,
        tables: Sequence[str],
        *,
        on: str,
        desc: str | None = None,
    ) -> Self:
        """Restrict every listed table to the keys present in all of them."""

        selected = self._names(tables, argument="tables")
        self._require_tables(selected)
        key_sql = self._quote(on)
        connection = self._connect()
        try:
            for table in selected:
                self._require_columns(self._table_schema(connection, table), (on,), table)
            intersection = " INTERSECT ".join(
                f"SELECT {key_sql} FROM {self._quote(table)}" for table in selected
            )
            connection.execute("BEGIN TRANSACTION")
            try:
                common = self._stage(
                    connection,
                    f"SELECT DISTINCT {key_sql} FROM ({intersection})",
                )
                replacements = [
                    (
                        table,
                        self._stage(
                            connection,
                            f"SELECT source.* FROM {self._quote(table)} AS source "
                            f"SEMI JOIN {self._quote(common)} AS common USING ({key_sql})",
                        ),
                    )
                    for table in selected
                ]
                self._swap(connection, replacements)
                connection.execute(f"DROP TABLE {self._quote(common)}")
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"intersect_tables failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("intersect_tables")
        return self

    @_observed
    def create_unique_id(
        self,
        base_ids: Sequence[tuple[str, str]],
        *,
        id_map: str = "unique_id_map",
        id_col: str = "unique_id",
        overwrite_id_map: bool = False,
        overwrite_id_col: bool = False,
        remove_src_col: bool = False,
        id_type: type[int | str] = int,
        desc: str | None = None,
    ) -> Self:
        """Build one shared surrogate-key domain and map it into every table.

        ``base_ids`` pairs each table with the column holding its natural key.
        The generated map is deterministic: integer IDs follow the sorted key
        order, so a rerun on the same inputs reproduces the same IDs.
        """

        if not base_ids:
            raise FeatureEngineeringError("base_ids must not be empty")
        pairs = tuple(base_ids)
        tables = tuple(table for table, _ in pairs)
        if len(set(tables)) != len(tables):
            raise FeatureEngineeringError("base_ids must contain each table at most once")
        if id_map in tables:
            raise FeatureEngineeringError("id_map must not reuse a source table name")
        if id_type not in {int, str}:
            raise FeatureEngineeringError("id_type must be exactly int or str")
        self._require_tables(tables)
        self._quote(id_map)
        id_sql = self._quote(id_col)

        connection = self._connect()
        try:
            relations = set(self._relation_names(connection))
            if id_map in relations and not overwrite_id_map:
                raise FeatureEngineeringError(
                    f"ID map already exists: {id_map}; pass overwrite_id_map=True"
                )
            schemas = {table: self._table_schema(connection, table) for table in tables}
            for table, source_col in pairs:
                self._require_columns(schemas[table], (source_col,), table)
                if source_col == id_col:
                    raise FeatureEngineeringError(
                        f"source and destination ID columns are identical: {id_col}"
                    )
                if id_col in schemas[table] and not overwrite_id_col:
                    raise FeatureEngineeringError(
                        f"ID column already exists in {table}: {id_col}; pass overwrite_id_col=True"
                    )

            domain = " UNION ".join(
                f"SELECT CAST({self._quote(col)} AS VARCHAR) AS source_id FROM {self._quote(table)}"
                for table, col in pairs
            )
            generator = (
                "row_number() OVER (ORDER BY source_id) - 1" if id_type is int else "md5(source_id)"
            )
            connection.execute("BEGIN TRANSACTION")
            try:
                mapping = self._stage(
                    connection,
                    f"SELECT source_id, {generator} AS {id_sql} "
                    f"FROM ({domain}) ids WHERE source_id IS NOT NULL",
                )
                replacements = []
                for table, source_col in pairs:
                    carried = [
                        f"source.{self._quote(column)}"
                        for column in schemas[table]
                        if column != id_col and not (column == source_col and remove_src_col)
                    ]
                    carried.append(f"mapping.{id_sql} AS {id_sql}")
                    expected = connection.execute(
                        f"SELECT count(*) FROM {self._quote(table)}"
                    ).fetchone()[0]
                    replacements.append(
                        (
                            table,
                            self._stage(
                                connection,
                                f"SELECT {', '.join(carried)} FROM {self._quote(table)} AS source "
                                f"JOIN {self._quote(mapping)} AS mapping "
                                f"ON CAST(source.{self._quote(source_col)} AS VARCHAR) "
                                "= mapping.source_id",
                                expected_rows=expected,
                            ),
                        )
                    )
                self._swap(connection, replacements)
                if id_map in relations:
                    self._drop_relation(connection, id_map)
                connection.execute(
                    f"ALTER TABLE {self._quote(mapping)} RENAME TO {self._quote(id_map)}"
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"create_unique_id failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"create_unique_id:{id_map}")
        return self

    # ------------------------------------------------------------------
    # Reshaping
    # ------------------------------------------------------------------

    @_observed
    def columns(
        self,
        tables: str | Sequence[str] = "all",
        *,
        cols: str | Sequence[str],
        rename: str | Sequence[str] | None = None,
        expr: str | None = None,
        copy_to: str | Sequence[str] | None = None,
        drop: bool = False,
        skip_missing: bool = True,
        overwrite: bool = False,
        desc: str | None = None,
    ) -> Self:
        """Apply one column operation across many tables in a single transaction.

        Exactly one of ``rename``, ``expr``, ``copy_to``, or ``drop=True``
        applies to every column in ``cols``. ``expr`` is a SQL template where
        ``{col}`` expands to the quoted column, so one expression can retype or
        clean the same column in several tables at once. Row counts must be
        preserved, and with ``skip_missing`` a table lacking the column is left
        untouched rather than failing the chain.
        """

        targets = self._names(cols, argument="cols")
        modes = [rename is not None, expr is not None, copy_to is not None, drop]
        if sum(modes) != 1:
            raise FeatureEngineeringError(
                "columns requires exactly one of rename, expr, copy_to, or drop"
            )
        destinations: tuple[str, ...] = ()
        if rename is not None or copy_to is not None:
            destinations = self._names(rename or copy_to, argument="rename")
            if len(destinations) != len(targets):
                raise FeatureEngineeringError("rename/copy_to must match cols length")
        # Renaming *into* a protected column is how the key is established, so
        # only value-changing and destructive modes are guarded.
        protected = sorted(set(targets) & self.protected_columns)
        if protected and drop:
            raise FeatureEngineeringError(f"protected columns cannot be dropped: {protected}")
        if protected and expr is not None and not overwrite:
            raise FeatureEngineeringError(
                f"protected columns cannot be rewritten: {protected}; pass overwrite=True"
            )

        connection = self._connect()
        try:
            selected, implicit_all = self._resolve_tables(connection, tables)
            connection.execute("BEGIN TRANSACTION")
            try:
                replacements: list[tuple[str, str]] = []
                for table in selected:
                    schema = self._table_schema(connection, table)
                    missing = [column for column in targets if column not in schema]
                    if missing and not (skip_missing or implicit_all):
                        raise FeatureEngineeringError(f"missing columns in {table}: {missing}")
                    present = tuple(column for column in targets if column in schema)
                    if not present:
                        continue
                    select_sql = self._column_select(
                        table,
                        schema,
                        present,
                        targets,
                        destinations,
                        rename=rename is not None,
                        expr=expr,
                        drop=drop,
                        overwrite=overwrite,
                    )
                    rows = connection.execute(
                        f"SELECT count(*) FROM {self._quote(table)}"
                    ).fetchone()[0]
                    replacements.append(
                        (
                            table,
                            self._stage(
                                connection, select_sql, expected_rows=rows, allow_empty=True
                            ),
                        )
                    )
                self._swap(connection, replacements)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"columns failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("columns")
        return self

    def _column_select(
        self,
        table: str,
        schema: Mapping[str, str],
        present: tuple[str, ...],
        targets: tuple[str, ...],
        destinations: tuple[str, ...],
        *,
        rename: bool,
        expr: str | None,
        drop: bool,
        overwrite: bool,
    ) -> str:
        table_sql = self._quote(table)
        if drop:
            if len(present) == len(schema):
                raise FeatureEngineeringError(f"cannot remove every column from {table}")
            excluded = ", ".join(self._quote(column) for column in present)
            return f"SELECT * EXCLUDE ({excluded}) FROM {table_sql}"

        if expr is not None:
            replaced = ", ".join(
                f"{expr.format(col=self._quote(column))} AS {self._quote(column)}"
                for column in present
            )
            return f"SELECT * REPLACE ({replaced}) FROM {table_sql}"

        pairs = [(source, destinations[targets.index(source)]) for source in present]
        for _, destination in pairs:
            self._quote(destination)
        clashes = sorted(
            destination
            for source, destination in pairs
            if destination in schema and destination != source
        )
        if clashes and not overwrite:
            raise FeatureEngineeringError(
                f"columns already exist in {table}: {clashes}; pass overwrite=True"
            )
        shadowed = ", ".join(self._quote(name) for name in clashes)
        base = f"* EXCLUDE ({shadowed})" if clashes else "*"
        if rename:
            renames = ", ".join(
                f"{self._quote(source)} AS {self._quote(destination)}"
                for source, destination in pairs
                if source != destination
            )
            if not renames:
                return f"SELECT * FROM {table_sql}"
            return f"SELECT {base} RENAME ({renames}) FROM {table_sql}"

        copies = ", ".join(
            f"{self._quote(source)} AS {self._quote(destination)}" for source, destination in pairs
        )
        return f"SELECT {base}, {copies} FROM {table_sql}"

    @_observed
    def aggregate(
        self,
        src: str,
        dst: str,
        *,
        by: str | Sequence[str],
        aggs: Mapping[str, str],
        where: str | None = None,
        having: str | None = None,
        overwrite: bool = False,
        desc: str | None = None,
    ) -> Self:
        """Roll an event table up to one row per key.

        ``aggs`` maps each output column to its SQL aggregate expression. The
        result is asserted to hold exactly one row per ``by`` combination, so a
        grouping mistake fails here rather than corrupting a later join.
        """

        keys = self._names(by, argument="by")
        if not aggs:
            raise FeatureEngineeringError("aggregate requires at least one output column")
        self._require_tables((src,))
        for column in aggs:
            self._quote(column)
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, (src,), overwrite)
            self._require_columns(self._table_schema(connection, src), keys, src)
            key_sql = ", ".join(self._quote(key) for key in keys)
            agg_sql = ", ".join(
                f"{expression} AS {self._quote(column)}" for column, expression in aggs.items()
            )
            query = (
                f"SELECT {key_sql}, {agg_sql} FROM {self._quote(src)}"
                + (f" WHERE ({where})" if where else "")
                + f" GROUP BY {key_sql}"
                + (f" HAVING ({having})" if having else "")
            )
            self._replace_destination(connection, dst, query, sources=())
            if len(keys) == 1:
                self._assert_unique_key(connection, dst, keys[0])
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"aggregate failed for {dst}: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"aggregate:{dst}")
        return self

    @_observed
    def latest(
        self,
        src: str,
        dst: str,
        *,
        by: str | Sequence[str],
        order: str | Sequence[str],
        keep: Literal["first", "last"] = "last",
        overwrite: bool = False,
        desc: str | None = None,
    ) -> Self:
        """Keep one row per key — the first or last by an explicit ordering.

        ``order`` must fully determine the winner; every ordering column is
        also used as its own tie-break so the result is deterministic across
        reruns.
        """

        keys = self._names(by, argument="by")
        ordering = self._names(order, argument="order")
        if keep not in {"first", "last"}:
            raise FeatureEngineeringError("keep must be either 'first' or 'last'")
        self._require_tables((src,))
        connection = self._connect()
        try:
            self._ensure_destination(connection, dst, (src,), overwrite)
            schema = self._table_schema(connection, src)
            self._require_columns(schema, keys, src)
            self._require_columns(schema, ordering, src)
            direction = "ASC" if keep == "first" else "DESC"
            partition = ", ".join(self._quote(key) for key in keys)
            sort = ", ".join(f"{self._quote(column)} {direction}" for column in ordering)
            query = (
                "SELECT * EXCLUDE (__kkbox_rank) FROM (SELECT *, row_number() OVER ("
                f"PARTITION BY {partition} ORDER BY {sort}"
                f") AS __kkbox_rank FROM {self._quote(src)}) WHERE __kkbox_rank = 1"
            )
            self._replace_destination(connection, dst, query, sources=())
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"latest failed for {dst}: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append(f"latest:{dst}")
        return self

    # ------------------------------------------------------------------
    # Contracts
    # ------------------------------------------------------------------

    @_observed
    def expect(
        self,
        table: str,
        *,
        key: str | None = None,
        rows: int | None = None,
        columns: int | None = None,
        nulls: int | None = None,
        reference_table: str | None = None,
        desc: str | None = None,
    ) -> Self:
        """Assert a table's shape as an explicit, logged chain step.

        With ``key`` the table must hold exactly one non-NULL row per key, and
        with ``reference_table`` the two key sets must match exactly.
        """

        self._require_tables((table,))
        if reference_table is not None:
            if key is None:
                raise FeatureEngineeringError("reference_table requires a key")
            self._require_tables((reference_table,))
        failures: list[str] = []
        connection = self._connect(read_only=True)
        try:
            schema = self._table_schema(connection, table)
            actual_rows = connection.execute(
                f"SELECT count(*) FROM {self._quote(table)}"
            ).fetchone()[0]
            if rows is not None and actual_rows != rows:
                failures.append(f"rows expected={rows}, actual={actual_rows}")
            if columns is not None and len(schema) != columns:
                failures.append(f"columns expected={columns}, actual={len(schema)}")
            if nulls is not None:
                checks = " + ".join(
                    f"count(*) FILTER (WHERE {self._quote(column)} IS NULL)" for column in schema
                )
                actual_nulls = connection.execute(
                    f"SELECT {checks} FROM {self._quote(table)}"
                ).fetchone()[0]
                if actual_nulls != nulls:
                    failures.append(f"nulls expected={nulls}, actual={actual_nulls}")
            if key is not None:
                failures.extend(self._key_grain_failures(connection, table, key, reference_table))
        finally:
            connection.close()
        if failures:
            raise FeatureEngineeringError(f"contract failed for {table}: " + "; ".join(failures))
        self._completed_steps.append(f"expect:{table}")
        return self

    # ------------------------------------------------------------------
    # Escape hatches
    # ------------------------------------------------------------------

    @_observed
    def sql(
        self,
        query: str | Path,
        *,
        params: Mapping[str, object] | None = None,
        expect_rows: str | None = None,
        desc: str | None = None,
    ) -> Self:
        """Run trusted DuckDB SQL as one transactional chain step.

        ``query`` is either the SQL text itself or a ``Path`` to a ``.sql``
        file. A file may carry ``$name`` placeholders (``string.Template``
        syntax), filled from ``params``; a missing name raises rather than
        shipping a template fragment, and ``params`` without a file path is
        an error — inline SQL is expected to be complete.

        ``expect_rows`` names a table whose row count must survive the
        statement unchanged — the guard the typed methods apply automatically.
        """

        if isinstance(query, Path):
            text = query.read_text(encoding="utf-8")
            if params is not None:
                try:
                    text = string.Template(text).substitute(
                        {key: str(value) for key, value in params.items()}
                    )
                except (KeyError, ValueError) as error:
                    raise FeatureEngineeringError(
                        f"SQL template {query.name}: {error}"
                    ) from error
            query = text
        elif params is not None:
            raise FeatureEngineeringError("params require a SQL file path")
        if not query.strip():
            raise FeatureEngineeringError("SQL step must not be empty")
        connection = self._connect()
        try:
            before = None
            if expect_rows is not None:
                before = connection.execute(
                    f"SELECT count(*) FROM {self._quote(expect_rows)}"
                ).fetchone()[0]
            connection.execute("BEGIN TRANSACTION")
            try:
                connection.execute(query)
                if expect_rows is not None:
                    after = connection.execute(
                        f"SELECT count(*) FROM {self._quote(expect_rows)}"
                    ).fetchone()[0]
                    if after != before:
                        raise FeatureEngineeringError(
                            f"SQL step changed row count for {expect_rows}: "
                            f"expected={before}, actual={after}"
                        )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"SQL step failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("sql")
        return self

    @_observed
    def apply(
        self,
        function: Callable[..., object],
        *,
        requires: str | Sequence[str] = (),
        produces: str | Sequence[str] = (),
        kwargs: Mapping[str, Any] | None = None,
        key: str | None = None,
        reference_table: str | None = None,
        require_rows: bool = True,
        name: str | None = None,
        desc: str | None = None,
    ) -> Self:
        """Run a Python callable against the database under table contracts.

        The callable receives the active database path as ``db_path`` plus
        ``kwargs``. Required tables are checked before it runs and produced
        tables after, optionally including one-row-per-``key`` grain and key-set
        parity with ``reference_table``.
        """

        if not callable(function):
            raise FeatureEngineeringError("apply requires a callable function")
        required = self._table_contract(requires)
        produced = self._table_contract(produces)
        if reference_table is not None:
            self._quote(reference_table)
            required = self._deduplicate(*required, reference_table)
        if reference_table is not None and key is None:
            raise FeatureEngineeringError("reference_table requires a key")
        if key is not None and not produced:
            raise FeatureEngineeringError("key validation requires produced tables")
        if key is not None:
            self._quote(key)

        arguments = dict(kwargs or {})
        if "db_path" in arguments:
            raise FeatureEngineeringError("apply kwargs cannot override db_path")
        self._require_tables(required)
        function(db_path=str(self.db_path), **arguments)
        self._require_tables(produced, require_rows=require_rows)
        if key is not None:
            connection = self._connect(read_only=True)
            try:
                for table in produced:
                    failures = self._key_grain_failures(connection, table, key, reference_table)
                    if failures:
                        raise FeatureEngineeringError(
                            f"key grain failed for {table}.{key}: " + "; ".join(failures)
                        )
            finally:
                connection.close()

        step_name = name or getattr(function, "__name__", type(function).__name__)
        self._completed_steps.append(step_name)
        return self

    # ------------------------------------------------------------------
    # Chain baseline and observation
    # ------------------------------------------------------------------

    def _capture_chain_baseline(self) -> None:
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
        return {
            table: self._capture_table_snapshot(
                connection,
                table,
                tuple(self._table_schema(connection, table)),
            )
            for table in self._relation_names(connection)
        }

    def _execute_observed(
        self,
        operation: str,
        arguments: Mapping[str, Any],
        invoke: Callable[[], Any],
    ) -> Any:
        scope = self._operation_scope(operation, arguments)
        desc = arguments.get("desc")
        is_summary = operation in {"summary", "table_summary"}
        had_baseline = self._chain_summary_baseline is not None
        self._step_number += 1
        step_number = self._step_number
        self._active_step_number = step_number
        started_at = datetime.now().astimezone().isoformat()
        started = perf_counter()
        self._reporter.emit_scope(
            f"{self._step_prefix(step_number)} · {operation}",
            self._scope_fields(operation, scope),
            desc=desc,
        )
        self._reporter.start_progress()
        try:
            before = (
                self._summary_baseline_snapshot(scope)
                if is_summary and had_baseline
                else self._capture_operation_snapshot(scope)
            )
            self._observation_depth += 1
            try:
                try:
                    result = invoke()
                except Exception as error:
                    after = self._capture_operation_snapshot(scope)
                    comparison = compare_snapshots(before, after)
                    self._operation_history.append(
                        self._record(
                            step_number,
                            operation,
                            "failed",
                            started_at,
                            perf_counter() - started,
                            scope,
                            desc,
                            before,
                            after,
                            comparison,
                            is_summary,
                            error=error,
                        )
                    )
                    self._reporter.emit_comparison(
                        self._step_title(operation, "BEFORE ↔ AFTER"),
                        before,
                        after,
                        comparison,
                    )
                    self._reporter.emit_error(self._step_title(operation, "ERROR"), error)
                    self._reporter.finish_progress(ok=False)
                    raise
            finally:
                self._observation_depth -= 1

            if is_summary:
                before = self._summary_baseline_snapshot(scope)
                after = self._summary_current_snapshot()
            else:
                after = self._capture_operation_snapshot(scope)
            comparison = compare_snapshots(before, after)
            established = not had_baseline and self._chain_summary_baseline is not None
            record = self._record(
                step_number,
                operation,
                "completed",
                started_at,
                perf_counter() - started,
                scope,
                desc,
                before,
                after,
                comparison,
                is_summary,
            )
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
            self._reporter.finish_progress(ok=True)
            return result
        finally:
            self._reporter.stop_progress()
            self._active_step_number = None

    @staticmethod
    def _record(
        step_number: int,
        operation: str,
        status: str,
        started_at: str,
        elapsed: float,
        scope: Mapping[str, Any],
        desc: str | None,
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        comparison: Mapping[str, Any],
        is_summary: bool,
        *,
        error: Exception | None = None,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "step_number": step_number,
            "operation": operation,
            "status": status,
            "description": desc,
            "started_at": started_at,
            "duration_seconds": elapsed,
            "targets": deepcopy(dict(scope)),
            "before": before,
            "after": after,
            "comparison": comparison,
            "comparison_basis": "chain_summary_baseline" if is_summary else "operation_input",
        }
        if error is not None:
            record["error"] = f"{type(error).__name__}: {error}"
        return record

    def _scope_fields(
        self,
        operation: str,
        scope: Mapping[str, Any],
    ) -> list[tuple[str, str]]:
        """Name the scope of one step as ordered ``key, value`` pairs.

        Only :meth:`set` names databases, because that is the step that
        chooses them; every later step works on whatever ``set`` left behind.
        """

        destination = scope.get("destination")
        if operation == "set":
            fields = [("src" if destination else "db", str(self.db_path))]
            if destination:
                fields.append(("tmp", str(destination)))
            return fields

        fields = [("tables", format_scope_value(scope.get("tables", "all")))]
        columns = format_scope_value(scope.get("columns", ()))
        if columns != "—":
            fields.append(("cols", columns))
        if destination:
            label = "out" if {"/", "\\", "."} & set(str(destination)) else "dest"
            fields.append((label, str(destination)))
        return fields

    def _operation_scope(
        self,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        tables: str | tuple[str, ...] = "all"
        columns: tuple[str, ...] = ()
        destination: str | None = None

        if operation == "set":
            destination = (
                str(arguments["temp_db_path"])
                if arguments.get("temp_db_path") is not None
                else None
            )
        elif operation == "table_summary":
            tables = self._scope_names(arguments.get("tables", "all"))
        elif operation in {"concat_tables", "merge_table"}:
            destination = str(arguments.get("dst"))
            tables = self._merge_scope(self._scope_names(arguments.get("src")), (destination,))
            key = arguments.get("key") if operation == "concat_tables" else arguments.get("on")
            columns = self._scope_names(key, allow_all=False)
        elif operation == "intersect_tables":
            tables = self._scope_names(arguments.get("tables"))
            columns = self._scope_names(arguments.get("on"), allow_all=False)
        elif operation == "create_unique_id":
            pairs = tuple(arguments.get("base_ids") or ())
            tables = self._merge_scope(
                tuple(str(table) for table, _ in pairs),
                (str(arguments.get("id_map")),),
            )
            columns = self._deduplicate(
                *(str(column) for _, column in pairs),
                str(arguments.get("id_col")),
            )
        elif operation == "columns":
            tables = self._scope_names(arguments.get("tables", "all"))
            sources = self._scope_names(arguments.get("cols"), allow_all=False)
            written = self._scope_names(
                arguments.get("rename") or arguments.get("copy_to"),
                allow_all=False,
            )
            columns = self._deduplicate(*sources, *written)
        elif operation in {"aggregate", "latest"}:
            destination = str(arguments.get("dst"))
            tables = self._merge_scope(self._scope_names(arguments.get("src")), (destination,))
            written = (
                tuple(arguments.get("aggs") or ())
                if operation == "aggregate"
                else self._scope_names(arguments.get("order"), allow_all=False)
            )
            columns = self._deduplicate(
                *self._scope_names(arguments.get("by"), allow_all=False),
                *written,
            )
        elif operation == "expect":
            tables = self._merge_scope(
                (str(arguments["table"]),),
                (str(arguments.get("reference_table") or ""),),
            )
            columns = self._scope_names(arguments.get("key"), allow_all=False)
        elif operation == "sql":
            expect_rows = arguments.get("expect_rows")
            tables = "all" if expect_rows is None else (str(expect_rows),)
        elif operation == "apply":
            required = self._table_contract(arguments.get("requires", ()))
            produced = self._table_contract(arguments.get("produces", ()))
            reference = arguments.get("reference_table")
            tables = self._deduplicate(
                *required,
                *produced,
                "" if reference is None else str(reference),
            )
            key = arguments.get("key")
            function = arguments.get("function")
            step_name = arguments.get("name") or getattr(
                function,
                "__name__",
                type(function).__name__,
            )
            columns = () if key is None else (str(key),)
            destination = ",".join(produced) or str(step_name)
        elif operation == "export":
            database_output = arguments.get("db_path")
            tables = "all" if database_output is not None else (str(arguments["table"]),)
            destination = str(database_output or arguments.get("output_path"))

        return {"tables": tables, "columns": columns, "destination": destination}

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
                snapshot["tables"] = {
                    table: (
                        self._capture_table_snapshot(connection, table, columns)
                        if table in available
                        else {"exists": False}
                    )
                    for table in selected
                }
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
        existing = tuple(column for column in target_columns if column in schema)
        expressions = ["count(*)"]
        if self._profile_columns:
            for column in existing:
                column_sql = self._quote(column)
                textual = is_string_type(schema[column])
                expressions.extend(
                    (
                        f"count(*) FILTER (WHERE {column_sql} IS NULL)",
                        f"approx_count_distinct({column_sql})",
                        "NULL" if textual else f"min({column_sql})",
                        "NULL" if textual else f"max({column_sql})",
                        f"bit_xor(hash({column_sql}))",
                        f"sum(hash({column_sql})::HUGEINT)",
                    )
                )
        values = connection.execute(
            f"SELECT {', '.join(expressions)} FROM {self._quote(table)}"
        ).fetchone()
        row_count = values[0]

        profiles: dict[str, dict[str, Any]] = {}
        offset = 1
        for column in target_columns:
            if column not in schema:
                profiles[column] = {"exists": False}
                continue
            profile: dict[str, Any] = {"exists": True, "type": schema[column]}
            if self._profile_columns:
                nulls, approx_unique, minimum, maximum, xor_hash, sum_hash = values[
                    offset : offset + 6
                ]
                offset += 6
                payload = json.dumps(
                    {
                        "rows": row_count,
                        "type": schema[column],
                        "nulls": nulls,
                        "xor": str(xor_hash),
                        "sum": str(sum_hash),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode()
                profile.update(
                    {
                        "null_count": nulls,
                        "null_percentage": (nulls * 100.0 / row_count) if row_count else 0.0,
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
        tables = (
            baseline
            if requested == "all"
            else {table: baseline[table] for table in requested if table in baseline}
        )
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

    # ------------------------------------------------------------------
    # Database plumbing
    # ------------------------------------------------------------------

    def _connect(self, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
        connection = duckdb.connect(str(self.db_path), read_only=read_only)
        self._apply_settings(connection)
        return connection

    def _apply_settings(self, connection: duckdb.DuckDBPyConnection) -> None:
        connection.execute(
            f"SET preserve_insertion_order = {'true' if self._preserve_order else 'false'}"
        )
        if self._threads is not None:
            connection.execute(f"SET threads = {self._threads}")
        if self._memory_limit is not None:
            connection.execute(f"SET memory_limit = '{self._sql_string(self._memory_limit)}'")
        if self._temp_directory is not None:
            connection.execute(f"SET temp_directory = '{self._sql_string(self._temp_directory)}'")

    def _own_temp_database(self, db_path: Path) -> None:
        self._owned_temp_paths.add(db_path)
        if not self._temp_finalizer.alive:
            self._temp_finalizer = weakref.finalize(
                self,
                _cleanup_database_paths,
                self._owned_temp_paths,
            )

    def _copy_database(
        self,
        source: Path,
        destination: Path,
        *,
        overwrite: bool,
        discard_existing: bool = False,
    ) -> None:
        if destination.exists() and not overwrite:
            raise FeatureEngineeringError(
                f"database destination exists: {destination}; pass overwrite=True"
            )
        connection = duckdb.connect(str(source))
        try:
            connection.execute("CHECKPOINT")
        finally:
            connection.close()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if discard_existing:
            _cleanup_database_paths({destination}, strict=True)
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

    def _clone_database(self, source: Path, destination: Path, *, overwrite: bool) -> None:
        """Write a fresh database holding what ``source`` holds.

        A file copy carries the source's free space with it. A chain that
        rebuilds a table — stage it, drop the original, rename — leaves the old
        blocks behind, and DuckDB reuses them rather than shrinking the file, so
        a copied export can be twice the size of the data in it. Rewriting
        through ``COPY FROM DATABASE`` lays the data out fresh instead, and it
        reads the source read-only, so nothing here can disturb the working
        database or be blocked by something else reading it.
        """

        if destination.exists() and not overwrite:
            raise FeatureEngineeringError(
                f"database destination exists: {destination}; pass overwrite=True"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        _cleanup_database_paths({partial}, strict=True)
        connection = duckdb.connect()
        try:
            self._apply_settings(connection)
            connection.execute(f"ATTACH '{self._sql_string(source)}' AS clone_src (READ_ONLY)")
            connection.execute(f"ATTACH '{self._sql_string(partial)}' AS clone_dst")
            connection.execute("COPY FROM DATABASE clone_src TO clone_dst")
            connection.execute("DETACH clone_dst")
            connection.execute("DETACH clone_src")
        finally:
            connection.close()
        try:
            os.replace(partial, destination)
            Path(f"{destination}.wal").unlink(missing_ok=True)
        finally:
            _cleanup_database_paths({partial}, strict=False)

    def _stage(
        self,
        connection: duckdb.DuckDBPyConnection,
        query: str,
        *,
        expected_rows: int | None = None,
        allow_empty: bool = False,
        row_error: str | None = None,
    ) -> str:
        staging = f"__kkbox_stage_{uuid4().hex}"
        staging_sql = self._quote(staging)
        connection.execute(f"CREATE TABLE {staging_sql} AS {query}")
        row_count = connection.execute(f"SELECT count(*) FROM {staging_sql}").fetchone()[0]
        if not allow_empty and row_count == 0:
            raise FeatureEngineeringError("transform produced an empty table")
        if expected_rows is not None and row_count != expected_rows and self._strict_rows:
            detail = f"expected={expected_rows}, actual={row_count}"
            raise FeatureEngineeringError(
                f"{row_error}: {detail}" if row_error else f"transform changed row count: {detail}"
            )
        return staging

    def _swap(
        self,
        connection: duckdb.DuckDBPyConnection,
        replacements: Sequence[tuple[str, str]],
    ) -> None:
        for table, staging in replacements:
            self._drop_relation(connection, table)
            connection.execute(f"ALTER TABLE {self._quote(staging)} RENAME TO {self._quote(table)}")

    def _replace_destination(
        self,
        connection: duckdb.DuckDBPyConnection,
        destination: str,
        query: str,
        *,
        sources: Sequence[str] = (),
        expected_rows: int | None = None,
        row_error: str | None = None,
    ) -> None:
        connection.execute("BEGIN TRANSACTION")
        try:
            staging = self._stage(
                connection,
                query,
                expected_rows=expected_rows,
                row_error=row_error,
            )
            relations = set(self._relation_names(connection))
            for relation in dict.fromkeys((*sources, destination)):
                if relation in relations:
                    self._drop_relation(connection, relation)
            connection.execute(
                f"ALTER TABLE {self._quote(staging)} RENAME TO {self._quote(destination)}"
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise

    def _ensure_destination(
        self,
        connection: duckdb.DuckDBPyConnection,
        destination: str,
        sources: Sequence[str],
        overwrite: bool,
    ) -> None:
        self._quote(destination)
        if destination in self._relation_names(connection) and not overwrite:
            detail = " (also a source)" if destination in sources else ""
            raise FeatureEngineeringError(
                f"destination already exists{detail}: {destination}; pass overwrite=True"
            )

    @staticmethod
    def _drop_relation(connection: duckdb.DuckDBPyConnection, relation: str) -> None:
        is_view = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM duckdb_views() WHERE view_name = ?)",
            [relation],
        ).fetchone()[0]
        kind = "VIEW" if is_view else "TABLE"
        connection.execute(f"DROP {kind} {FeatureEngineer._quote(relation)}")

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def _assert_unique_key(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        key: str,
    ) -> None:
        key_sql = self._quote(key)
        rows, unique, nulls = connection.execute(
            f"SELECT count(*), count(DISTINCT {key_sql}), "
            f"count(*) FILTER (WHERE {key_sql} IS NULL) FROM {self._quote(table)}"
        ).fetchone()
        if nulls or rows != unique:
            raise FeatureEngineeringError(
                f"key must be unique and non-NULL in {table}.{key}: "
                f"rows={rows}, unique={unique}, nulls={nulls}"
            )

    def _key_grain_failures(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        key: str,
        reference_table: str | None,
    ) -> list[str]:
        table_sql = self._quote(table)
        key_sql = self._quote(key)
        rows, unique, nulls = connection.execute(
            f"SELECT count(*), count(DISTINCT {key_sql}), "
            f"count(*) FILTER (WHERE {key_sql} IS NULL) FROM {table_sql}"
        ).fetchone()
        failures: list[str] = []
        if nulls:
            failures.append(f"null keys={nulls}")
        if rows != unique:
            failures.append(f"rows={rows} but unique keys={unique}")
        if reference_table is not None:
            reference_sql = self._quote(reference_table)
            reference_keys = connection.execute(
                f"SELECT count(DISTINCT {key_sql}) FROM {reference_sql}"
            ).fetchone()[0]
            differs = connection.execute(
                "SELECT EXISTS (SELECT * FROM ("
                f"(SELECT DISTINCT {key_sql} FROM {reference_sql} "
                f"EXCEPT SELECT DISTINCT {key_sql} FROM {table_sql}) UNION ALL "
                f"(SELECT DISTINCT {key_sql} FROM {table_sql} "
                f"EXCEPT SELECT DISTINCT {key_sql} FROM {reference_sql})) AS differences)"
            ).fetchone()[0]
            if unique != reference_keys or differs:
                failures.append(
                    f"key set differs from {reference_table} "
                    f"(unique={unique}, reference={reference_keys})"
                )
        return failures

    def _require_database(self) -> None:
        if not self.db_path.is_file():
            raise FeatureEngineeringError(f"database does not exist: {self.db_path}")

    def _require_tables(self, tables: Sequence[str], *, require_rows: bool = False) -> None:
        self._require_database()
        connection = self._connect(read_only=True)
        try:
            existing = set(self._relation_names(connection))
            missing = sorted(set(tables) - existing)
            if missing:
                raise FeatureEngineeringError(f"missing required tables: {missing}")
            if require_rows:
                empty = [
                    table
                    for table in tables
                    if connection.execute(f"SELECT count(*) FROM {self._quote(table)}").fetchone()[
                        0
                    ]
                    == 0
                ]
                if empty:
                    raise FeatureEngineeringError(f"step produced empty tables: {empty}")
        finally:
            connection.close()

    @classmethod
    def _require_columns(
        cls,
        schema: Mapping[str, str],
        columns: Sequence[str],
        table: str,
    ) -> None:
        missing = sorted(set(columns) - schema.keys())
        if missing:
            raise FeatureEngineeringError(f"missing input columns in {table}: {missing}")

    def _resolve_tables(
        self,
        connection: duckdb.DuckDBPyConnection,
        tables: str | Sequence[str],
    ) -> tuple[tuple[str, ...], bool]:
        if tables == "all":
            return self._relation_names(connection), True
        selected = self._names(tables, argument="tables")
        missing = sorted(set(selected) - set(self._relation_names(connection)))
        if missing:
            raise FeatureEngineeringError(f"missing required tables: {missing}")
        return selected, False

    # ------------------------------------------------------------------
    # Name handling
    # ------------------------------------------------------------------

    @classmethod
    def _names(cls, value: str | Sequence[str], *, argument: str) -> tuple[str, ...]:
        names = (value,) if isinstance(value, str) else tuple(value)
        if not names:
            raise FeatureEngineeringError(f"{argument} must not be empty")
        for name in names:
            cls._quote(name)
        if len(set(names)) != len(names):
            raise FeatureEngineeringError(f"{argument} contains duplicates")
        return names

    @classmethod
    def _table_contract(cls, tables: str | Sequence[str] | object) -> tuple[str, ...]:
        if isinstance(tables, str):
            normalized: tuple[str, ...] = (tables,)
        elif isinstance(tables, Sequence):
            normalized = tuple(str(table) for table in tables)
        else:
            raise FeatureEngineeringError("table contract must be a name or sequence")
        normalized = cls._deduplicate(*normalized)
        for table in normalized:
            cls._quote(table)
        return normalized

    @classmethod
    def _quote(cls, identifier: str) -> str:
        if not isinstance(identifier, str) or not _IDENTIFIER.fullmatch(identifier):
            raise FeatureEngineeringError(f"invalid SQL identifier: {identifier!r}")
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
        return {
            row[0]: row[1] for row in connection.execute(f"DESCRIBE {cls._quote(table)}").fetchall()
        }

    @staticmethod
    def _scope_names(value: Any, *, allow_all: bool = True) -> str | tuple[str, ...]:
        if value == "all" and allow_all:
            return "all"
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        return FeatureEngineer._deduplicate(*(str(item) for item in value))

    @staticmethod
    def _deduplicate(*names: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for name in names if name and name != "None"))

    @staticmethod
    def _merge_scope(
        first: str | tuple[str, ...],
        second: tuple[str, ...],
    ) -> str | tuple[str, ...]:
        if first == "all":
            return "all"
        return FeatureEngineer._deduplicate(*first, *second)


__all__ = ["FeatureEngineer", "FeatureEngineeringError", "FeatureValidationError"]
