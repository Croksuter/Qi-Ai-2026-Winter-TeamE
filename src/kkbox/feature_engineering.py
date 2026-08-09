"""Chainable orchestration for the tabular KKBox feature pipeline."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from kkbox._legacy.feature_steps import FeatureValidationError
from kkbox.domain_transforms import KKBoxTransformer
from kkbox.transforms import DuckDBTransformError, _observed


class FeatureEngineeringError(DuckDBTransformError):
    """Raised when a feature step cannot satisfy its table contract."""


class FeatureEngineer(KKBoxTransformer):
    """Compose reusable table, callable, filter, map, and export operations."""

    error_type = FeatureEngineeringError
    protected_columns = frozenset({"user_id"})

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
    ) -> Self:
        """Run a database callable under explicit input and output contracts.

        The callable receives the active database path as ``db_path`` plus
        ``kwargs``. Produced tables can optionally be checked for one non-NULL
        row per ``key`` and exact key-set equality with ``reference_table``.
        """

        if not callable(function):
            raise self._error("apply requires a callable function")
        required_tables = self._normalize_table_contract(requires)
        produced_tables = self._normalize_table_contract(produces)
        if reference_table is not None:
            self._quote_identifier(reference_table)
            required_tables = self._deduplicate_names(
                *required_tables,
                reference_table,
            )
        if reference_table is not None and key is None:
            raise self._error("reference_table requires a key")
        if key is not None and not produced_tables:
            raise self._error("key validation requires produced tables")
        if key is not None:
            self._quote_identifier(key)

        arguments = dict(kwargs or {})
        if "db_path" in arguments:
            raise self._error("apply kwargs cannot override db_path")
        self._require_tables(required_tables)
        function(db_path=str(self.db_path), **arguments)
        self._require_tables(produced_tables, require_rows=require_rows)
        if key is not None:
            for table in produced_tables:
                self._assert_key_grain(table, key, reference_table)

        step_name = name or getattr(function, "__name__", type(function).__name__)
        self._completed_steps.append(step_name)
        return self

    @_observed
    def filter(
        self,
        predicate: str | Callable[..., bool | None],
        *,
        inputs: str | tuple[str, ...] | list[str] | None = None,
        table: str = "ml_features",
        null_handling: Literal["default", "special"] = "default",
        allow_empty: bool = False,
    ) -> Self:
        """Filter table rows with trusted SQL or a Python predicate.

        Callable predicates receive the columns named by ``inputs``.  The
        default NULL policy is NULL-in/NULL-out; use ``special`` when the
        callable must receive or return ``None``.
        """

        table_sql = self._quote_identifier(table)
        self._require_tables((table,))
        connection = self._connect()
        try:
            if isinstance(predicate, str):
                if not predicate.strip():
                    raise self._error("filter predicate must not be empty")
                if inputs is not None:
                    raise self._error("SQL filters do not accept callable inputs")
                expression = predicate
            elif callable(predicate):
                columns = self._normalize_columns(inputs)
                schema = self._table_schema(connection, table)
                self._require_columns(schema, columns, table)
                self._validate_null_handling(null_handling)
                function_name = f"__kkbox_filter_{uuid4().hex}"
                connection.create_function(
                    function_name,
                    predicate,
                    [schema[column] for column in columns],
                    "BOOLEAN",
                    null_handling=null_handling,
                    side_effects=False,
                )
                arguments = ", ".join(self._quote_identifier(column) for column in columns)
                expression = f"{self._quote_identifier(function_name)}({arguments})"
            else:
                raise self._error("filter predicate must be SQL or a callable")

            select_sql = f"SELECT * FROM {table_sql} WHERE ({expression})"
            self._replace_table(connection, table, select_sql, allow_empty=allow_empty)
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"filter failed for {table}: {error}") from error
        finally:
            connection.close()

        self._completed_steps.append(f"filter:{table}")
        return self

    @_observed
    def map(
        self,
        feature: str | None = None,
        mapper: Callable[..., object] | None = None,
        *,
        inputs: str | Sequence[str] | None = None,
        return_type: str | None = None,
        table: str = "ml_features",
        overwrite: bool | None = None,
        null_handling: Literal["default", "special"] | None = None,
        tables: str | Sequence[str] | None = None,
        cols: str | Sequence[str] | None = None,
        func: Callable[..., object] | None = None,
        return_types: Sequence[str] | None = None,
    ) -> Self:
        """Map one feature, or dispatch a batch mapping in ``tables/cols`` form."""

        if tables is not None or cols is not None or func is not None:
            if feature is not None or mapper is not None or return_type is not None:
                raise self._error(
                    "single-feature and tables/cols map arguments cannot be mixed"
                )
            if cols is None or func is None:
                raise self._error("batch map requires cols and func")
            return self.map_columns(
                tables="all" if tables is None else tables,
                cols=cols,
                func=func,
                inputs=inputs,
                return_types=return_types,
                overwrite=True if overwrite is None else overwrite,
                null_handling="special" if null_handling is None else null_handling,
            )

        if feature is None or mapper is None or inputs is None or return_type is None:
            raise self._error(
                "single-feature map requires feature, mapper, inputs, and return_type"
            )
        overwrite = False if overwrite is None else overwrite
        null_handling = "default" if null_handling is None else null_handling

        table_sql = self._quote_identifier(table)
        feature_sql = self._quote_identifier(feature)
        columns = self._normalize_columns(inputs)
        self._require_tables((table,))
        connection = self._connect()
        try:
            schema = self._table_schema(connection, table)
            self._require_columns(schema, columns, table)
            if feature == "user_id":
                raise self._error("the user_id key cannot be mapped or overwritten")
            if feature in schema and not overwrite:
                raise self._error(
                    f"feature already exists in {table}: {feature}; pass overwrite=True"
                )
            self._validate_null_handling(null_handling)
            function_name = f"__kkbox_map_{uuid4().hex}"
            connection.create_function(
                function_name,
                mapper,
                [schema[column] for column in columns],
                return_type,
                null_handling=null_handling,
                side_effects=False,
            )
            arguments = ", ".join(self._quote_identifier(column) for column in columns)
            expression = f"{self._quote_identifier(function_name)}({arguments})"
            if feature in schema:
                select_list = f"* REPLACE ({expression} AS {feature_sql})"
            else:
                select_list = f"*, {expression} AS {feature_sql}"
            source_rows = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[0]
            self._replace_table(
                connection,
                table,
                f"SELECT {select_list} FROM {table_sql}",
                expected_rows=source_rows,
            )
        except DuckDBTransformError:
            raise
        except Exception as error:
            raise self._error(f"map failed for {table}.{feature}: {error}") from error
        finally:
            connection.close()

        self._completed_steps.append(f"map:{table}.{feature}")
        return self

    @_observed
    def export(
        self,
        output_path: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        table: str = "ml_features",
        overwrite: bool = False,
    ) -> Self:
        """Export one table to Parquet or the complete database via ``db_path``."""

        if db_path is not None:
            if output_path is not None:
                raise self._error(
                    "choose either a Parquet output_path or database db_path"
                )
            return self.export_database(db_path, overwrite=overwrite)
        if output_path is None:
            raise self._error("Parquet export requires output_path")

        self._require_tables((table,))
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.unlink(missing_ok=True)
        connection = self._connect(read_only=True)
        try:
            escaped = str(partial).replace("'", "''")
            table_sql = self._quote_identifier(table)
            connection.execute(
                f"COPY (SELECT * FROM {table_sql} ORDER BY ALL) TO '{escaped}' "
                "(FORMAT parquet, COMPRESSION zstd, OVERWRITE_OR_IGNORE true)"
            )
        finally:
            connection.close()
        os.replace(partial, destination)
        self._completed_steps.append("export")
        return self

    def _operation_scope(
        self,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        if operation == "apply":
            required = self._normalize_table_contract(arguments.get("requires", ()))
            produced = self._normalize_table_contract(arguments.get("produces", ()))
            reference_table = arguments.get("reference_table")
            tables = self._deduplicate_names(
                *required,
                *produced,
                "" if reference_table is None else str(reference_table),
            )
            key = arguments.get("key")
            function = arguments.get("function")
            step_name = arguments.get("name") or getattr(
                function,
                "__name__",
                type(function).__name__,
            )
            return {
                "tables": tables,
                "columns": () if key is None else (str(key),),
                "destination": ",".join(produced) or str(step_name),
            }
        if operation == "filter":
            return {
                "tables": (str(arguments.get("table", "ml_features")),),
                "columns": self._scope_names(
                    arguments.get("inputs"),
                    allow_all=False,
                ),
                "destination": None,
            }
        if operation == "map":
            batch = any(arguments.get(name) is not None for name in ("tables", "cols", "func"))
            if batch:
                tables = self._scope_names(arguments.get("tables") or "all")
                outputs = self._scope_names(arguments.get("cols"), allow_all=False)
                inputs = self._scope_names(
                    arguments.get("inputs") or outputs,
                    allow_all=False,
                )
                columns = self._deduplicate_names(*inputs, *outputs)
            else:
                tables = (str(arguments.get("table", "ml_features")),)
                inputs = self._scope_names(arguments.get("inputs"), allow_all=False)
                feature = arguments.get("feature")
                columns = self._deduplicate_names(
                    *inputs,
                    "" if feature is None else str(feature),
                )
            return {"tables": tables, "columns": columns, "destination": None}
        if operation == "export":
            database_output = arguments.get("db_path")
            return {
                "tables": "all" if database_output is not None else (str(arguments["table"]),),
                "columns": (),
                "destination": str(database_output or arguments.get("output_path")),
            }
        return super()._operation_scope(operation, arguments)

    @classmethod
    def _normalize_table_contract(
        cls,
        tables: str | Sequence[str] | object,
    ) -> tuple[str, ...]:
        if isinstance(tables, str):
            normalized = (tables,)
        elif isinstance(tables, Sequence):
            normalized = tuple(str(table) for table in tables)
        else:
            raise cls.error_type("table contract must be a name or sequence")
        normalized = cls._deduplicate_names(*normalized)
        for table in normalized:
            cls._quote_identifier(table)
        return normalized

    @classmethod
    def _normalize_columns(
        cls,
        columns: str | tuple[str, ...] | list[str] | None,
    ) -> tuple[str, ...]:
        if isinstance(columns, str):
            normalized = (columns,)
        elif columns is None:
            normalized = ()
        else:
            normalized = tuple(columns)
        if not normalized:
            raise cls.error_type("callable transform requires at least one input column")
        for column in normalized:
            cls._quote_identifier(column)
        return normalized

    def _assert_key_grain(
        self,
        table: str,
        key: str,
        reference_table: str | None,
    ) -> None:
        """Require one row per non-NULL key and optional reference-key parity."""

        table_sql = self._quote_identifier(table)
        key_sql = self._quote_identifier(key)
        connection = self._connect(read_only=True)
        try:
            row_count, unique_keys, null_keys = connection.execute(
                f"SELECT count(*), count(DISTINCT {key_sql}), "
                f"count(*) FILTER (WHERE {key_sql} IS NULL) FROM {table_sql}"
            ).fetchone()
            reference_keys = unique_keys
            has_set_difference = False
            if reference_table is not None:
                reference_sql = self._quote_identifier(reference_table)
                reference_keys = connection.execute(
                    f"SELECT count(DISTINCT {key_sql}) FROM {reference_sql}"
                ).fetchone()[0]
                has_set_difference = connection.execute(
                    "SELECT EXISTS (SELECT * FROM ("
                    f"(SELECT DISTINCT {key_sql} FROM {reference_sql} "
                    f"EXCEPT SELECT DISTINCT {key_sql} FROM {table_sql}) "
                    "UNION ALL "
                    f"(SELECT DISTINCT {key_sql} FROM {table_sql} "
                    f"EXCEPT SELECT DISTINCT {key_sql} FROM {reference_sql})"
                    ") AS differences)"
                ).fetchone()[0]
        finally:
            connection.close()

        if (
            null_keys
            or row_count != unique_keys
            or unique_keys != reference_keys
            or has_set_difference
        ):
            raise self._error(
                f"key grain failed for {table}.{key}: rows={row_count}, "
                f"unique_keys={unique_keys}, null_keys={null_keys}, "
                f"reference_keys={reference_keys}, "
                f"set_difference={has_set_difference}"
            )


__all__ = ["FeatureEngineer", "FeatureEngineeringError", "FeatureValidationError"]
