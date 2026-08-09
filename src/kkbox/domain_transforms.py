"""KKBox-specific table operations layered on the generic transformer.

These operations encode dataset knowledge — the msno-to-integer ID domain,
the shared-user intersection filter, and the raw ``YYYYMMDD``/``'0'`` date
encoding — so :class:`~kkbox.transforms.DuckDBTransformer` stays free of
KKBox assumptions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Self

from kkbox.transforms import DuckDBTransformer, DuckDBTransformError, _observed


class KKBoxTransformer(DuckDBTransformer):
    """Fluent chain with KKBox domain operations."""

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
            key_type: str | None = None
            for table in selected:
                schema = self._table_schema(connection, table)
                self._require_columns(schema, (on,), table)
                if key_type is None:
                    key_type = schema[on]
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
                self._last_summary = {
                    "intersection": {
                        "exists": True,
                        "row_count": count,
                        "column_count": 1,
                        "schema": ((on, str(key_type)),),
                        "target_columns": {},
                    }
                }
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"intersect_tables failed: {error}") from error
        finally:
            connection.close()
        self._completed_steps.append("intersect_tables")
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
        null_tokens: Sequence[str] = ("", "0"),
        skip_missing: bool = False,
    ) -> Self:
        """Convert encoded dates or numeric offsets to DuckDB DATE/TIMESTAMP values.

        ``null_tokens`` lists encoded values treated as NULL; the default
        covers the KKBox raw convention where ``0`` marks a missing date.
        """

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
                            null_check = f"{column_sql} IS NULL"
                            if null_tokens:
                                token_list = ", ".join(
                                    f"'{self._sql_string(token)}'" for token in null_tokens
                                )
                                null_check += (
                                    f" OR CAST({column_sql} AS VARCHAR) IN ({token_list})"
                                )
                            expression = (
                                f"CASE WHEN {null_check} THEN NULL "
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

    def _operation_scope(
        self,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        if operation == "create_unique_id":
            pairs = tuple(arguments.get("base_ids") or ())
            tables: tuple[str, ...] = tuple(str(table) for table, _ in pairs)
            id_map = str(arguments.get("id_map"))
            merged = self._merge_scope_names(tables, (id_map,))
            columns = self._deduplicate_names(
                *(str(column) for _, column in pairs),
                str(arguments.get("id_col")),
            )
            return {"tables": merged, "columns": columns, "destination": None}
        if operation == "intersect_tables":
            return {
                "tables": self._scope_names(arguments.get("tables")),
                "columns": self._scope_names(arguments.get("on"), allow_all=False),
                "destination": None,
            }
        if operation == "format_datetime":
            return {
                "tables": self._scope_names(arguments.get("tables", "all")),
                "columns": self._scope_names(arguments.get("cols"), allow_all=False),
                "destination": None,
            }
        return super()._operation_scope(operation, arguments)


__all__ = ["KKBoxTransformer"]
