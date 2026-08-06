"""Chainable orchestration for the tabular KKBox feature pipeline."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

import duckdb

from kkbox._legacy import feature_steps
from kkbox.transforms import DuckDBTransformer, DuckDBTransformError, _observed

FeatureValidationError = feature_steps.FeatureValidationError
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class FeatureEngineeringError(DuckDBTransformError):
    """Raised when a feature step cannot satisfy its table contract."""


class FeatureEngineer(DuckDBTransformer):
    """Build ML features through explicit, chainable stages.

    The object stores orchestration state only.  Every calculation remains in
    DuckDB, and every public stage returns ``self`` so callers can compose only
    the stages they need.
    """

    USER_GRAIN_TABLES = (
        "user_last_txn",
        "user_membership_history",
        "user_logs_features",
        "transactions_features",
        "members_features",
        "ml_features",
    )
    error_type = FeatureEngineeringError
    protected_columns = frozenset({"user_id"})

    def __init__(
        self,
        db_path: str | Path,
        *,
        log_steps: bool = True,
        profile_columns: bool = True,
        progress_interval: float = 5.0,
    ) -> None:
        super().__init__(
            db_path,
            log_steps=log_steps,
            profile_columns=profile_columns,
            progress_interval=progress_interval,
        )

    def build_user_context(self) -> Self:
        """Build the last-transaction and membership-history tables."""

        return self.last_transaction().membership_history()

    def build_log_features(self) -> Self:
        """Restrict activity logs to membership windows and aggregate them."""

        return self.filter_logs().log_features()

    @_observed
    def last_transaction(self) -> Self:
        """Build only the per-user last-transaction table."""

        return self._run_step(
            "user_last_txn",
            feature_steps.create_user_last_txn,
            ("members_merge", "transactions_seq"),
        )

    @_observed
    def membership_history(self) -> Self:
        """Build only the per-user membership-history table."""

        return self._run_step(
            "user_membership_history",
            feature_steps.create_user_membership_history,
            ("members_merge", "transactions_seq"),
        )

    @_observed
    def filter_logs(self) -> Self:
        """Restrict raw user logs to each user's observation window."""

        return self._run_step(
            "user_logs_filtered",
            feature_steps.create_user_logs_filtered,
            ("user_logs_merge", "user_last_txn"),
        )

    @_observed
    def log_features(self) -> Self:
        """Aggregate only the user-log feature table."""

        return self._run_step(
            "user_logs_features",
            feature_steps.create_user_logs_features,
            ("user_last_txn", "user_logs_filtered"),
        )

    def build_transaction_features(self) -> Self:
        """Aggregate deterministic transaction-sequence features."""

        return self.transaction_features()

    @_observed
    def transaction_features(self) -> Self:
        """Build only the transaction feature table."""

        return self._run_step(
            "transactions_features",
            feature_steps.create_transactions_features,
            ("user_last_txn", "user_membership_history", "transactions_seq"),
        )

    def build_member_features(self) -> Self:
        """Build member registration and plan-duration features."""

        return self.member_features()

    @_observed
    def member_features(self) -> Self:
        """Build only the member feature table."""

        return self._run_step(
            "members_features",
            feature_steps.create_members_features,
            ("members_merge", "transactions_seq"),
        )

    @_observed
    def assemble(self) -> Self:
        """Join component features into the canonical ``ml_features`` table."""

        return self._run_step(
            "ml_features",
            feature_steps.create_ml_features,
            (
                "members_merge",
                "user_logs_features",
                "transactions_features",
                "members_features",
            ),
        )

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
                    raise FeatureEngineeringError("filter predicate must not be empty")
                if inputs is not None:
                    raise FeatureEngineeringError("SQL filters do not accept callable inputs")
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
                raise FeatureEngineeringError("filter predicate must be SQL or a callable")

            select_sql = f"SELECT * FROM {table_sql} WHERE ({expression})"
            self._replace_table(connection, table, select_sql, allow_empty=allow_empty)
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"filter failed for {table}: {error}") from error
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
                raise FeatureEngineeringError(
                    "single-feature and tables/cols map arguments cannot be mixed"
                )
            if cols is None or func is None:
                raise FeatureEngineeringError(
                    "batch map requires cols and func"
                )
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
            raise FeatureEngineeringError(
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
                raise FeatureEngineeringError("the user_id key cannot be mapped or overwritten")
            if feature in schema and not overwrite:
                raise FeatureEngineeringError(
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
        except FeatureEngineeringError:
            raise
        except Exception as error:
            raise FeatureEngineeringError(f"map failed for {table}.{feature}: {error}") from error
        finally:
            connection.close()

        self._completed_steps.append(f"map:{table}.{feature}")
        return self

    @_observed
    def validate(self) -> Self:
        """Validate schema, null, range, and finite-value contracts."""

        self._require_tables(("ml_features",))
        feature_steps.validate_ml_features(db_path=str(self.db_path))
        self._completed_steps.append("validate")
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
                raise FeatureEngineeringError(
                    "choose either a Parquet output_path or database db_path"
                )
            return self.export_database(db_path, overwrite=overwrite)
        if output_path is None:
            raise FeatureEngineeringError("Parquet export requires output_path")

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

    def run(self) -> Self:
        """Run and validate the complete feature-engineering chain."""

        return (
            self.last_transaction()
            .membership_history()
            .filter_logs()
            .log_features()
            .transaction_features()
            .member_features()
            .assemble()
            .validate()
        )

    def _operation_scope(
        self,
        operation: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        stages: dict[str, tuple[str, tuple[str, ...]]] = {
            "last_transaction": (
                "user_last_txn",
                ("members_merge", "transactions_seq"),
            ),
            "membership_history": (
                "user_membership_history",
                ("members_merge", "transactions_seq"),
            ),
            "filter_logs": (
                "user_logs_filtered",
                ("user_logs_merge", "user_last_txn"),
            ),
            "log_features": (
                "user_logs_features",
                ("user_last_txn", "user_logs_filtered"),
            ),
            "transaction_features": (
                "transactions_features",
                ("user_last_txn", "user_membership_history", "transactions_seq"),
            ),
            "member_features": (
                "members_features",
                ("members_merge", "transactions_seq"),
            ),
            "assemble": (
                "ml_features",
                (
                    "members_merge",
                    "user_logs_features",
                    "transactions_features",
                    "members_features",
                ),
            ),
        }
        if operation in stages:
            output, required = stages[operation]
            return {
                "tables": self._deduplicate_names(*required, output),
                "columns": (),
                "destination": output,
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
        if operation == "validate":
            return {"tables": ("ml_features",), "columns": (), "destination": None}
        if operation == "export":
            database_output = arguments.get("db_path")
            return {
                "tables": "all" if database_output is not None else (str(arguments["table"]),),
                "columns": (),
                "destination": str(database_output or arguments.get("output_path")),
            }
        return super()._operation_scope(operation, arguments)

    def _run_step(
        self,
        output_table: str,
        function: Callable[..., None],
        required_tables: tuple[str, ...],
    ) -> Self:
        self._require_tables(required_tables)
        function(db_path=str(self.db_path), dry_run=False)
        self._require_tables((output_table,), require_rows=True)
        if output_table in self.USER_GRAIN_TABLES:
            self._assert_user_grain(output_table)
        self._completed_steps.append(output_table)
        return self

    def _replace_table(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        select_sql: str,
        *,
        expected_rows: int | None = None,
        allow_empty: bool = False,
    ) -> int:
        table_sql = self._quote_identifier(table)
        staging = f"__kkbox_transform_{uuid4().hex}"
        staging_sql = self._quote_identifier(staging)
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.execute(f"CREATE TABLE {staging_sql} AS {select_sql}")
            row_count = connection.execute(f"SELECT count(*) FROM {staging_sql}").fetchone()[0]
            if not allow_empty and row_count == 0:
                raise FeatureEngineeringError(f"transform produced an empty table: {table}")
            if expected_rows is not None and row_count != expected_rows:
                raise FeatureEngineeringError(
                    f"map changed row count for {table}: expected={expected_rows}, actual={row_count}"
                )
            connection.execute(f"DROP TABLE {table_sql}")
            connection.execute(f"ALTER TABLE {staging_sql} RENAME TO {table_sql}")
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        return row_count

    @staticmethod
    def _normalize_columns(
        columns: str | tuple[str, ...] | list[str] | None,
    ) -> tuple[str, ...]:
        if isinstance(columns, str):
            normalized = (columns,)
        elif columns is None:
            normalized = ()
        else:
            normalized = tuple(columns)
        if not normalized:
            raise FeatureEngineeringError("callable transform requires at least one input column")
        for column in normalized:
            FeatureEngineer._quote_identifier(column)
        return normalized

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        if not _IDENTIFIER.fullmatch(identifier):
            raise FeatureEngineeringError(f"invalid SQL identifier: {identifier!r}")
        return f'"{identifier}"'

    @staticmethod
    def _table_schema(
        connection: duckdb.DuckDBPyConnection,
        table: str,
    ) -> dict[str, str]:
        table_sql = FeatureEngineer._quote_identifier(table)
        return {
            row[0]: row[1]
            for row in connection.execute(f"DESCRIBE {table_sql}").fetchall()
        }

    @staticmethod
    def _require_columns(
        schema: dict[str, str],
        columns: tuple[str, ...],
        table: str,
    ) -> None:
        missing = sorted(set(columns) - schema.keys())
        if missing:
            raise FeatureEngineeringError(f"missing input columns in {table}: {missing}")

    @staticmethod
    def _validate_null_handling(value: str) -> None:
        if value not in {"default", "special"}:
            raise FeatureEngineeringError(
                "null_handling must be either 'default' or 'special'"
            )

    def _require_tables(self, tables: tuple[str, ...], *, require_rows: bool = False) -> None:
        if not self.db_path.is_file():
            raise FeatureEngineeringError(f"feature database does not exist: {self.db_path}")

        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            existing = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
            missing = sorted(set(tables) - existing)
            if missing:
                raise FeatureEngineeringError(f"missing required feature tables: {missing}")
            if require_rows:
                empty = [
                    table
                    for table in tables
                    if connection.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] == 0
                ]
                if empty:
                    raise FeatureEngineeringError(f"feature step produced empty tables: {empty}")
        finally:
            connection.close()

    def _assert_user_grain(self, table: str, reference_table: str = "members_merge") -> None:
        """Require one feature row for every reference user and no extra users."""

        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            row_count, unique_users, null_users = connection.execute(
                f'SELECT count(*), count(DISTINCT user_id), '
                f'count(*) FILTER (WHERE user_id IS NULL) FROM "{table}"'
            ).fetchone()
            reference_users = connection.execute(
                f'SELECT count(DISTINCT user_id) FROM "{reference_table}"'
            ).fetchone()[0]
            has_set_difference = connection.execute(
                "SELECT EXISTS ("
                "SELECT * FROM ("
                f'(SELECT DISTINCT user_id FROM "{reference_table}" '
                f'EXCEPT SELECT DISTINCT user_id FROM "{table}") '
                "UNION ALL "
                f'(SELECT DISTINCT user_id FROM "{table}" '
                f'EXCEPT SELECT DISTINCT user_id FROM "{reference_table}")'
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
            raise FeatureEngineeringError(
                f"feature user grain failed for {table}: rows={row_count}, "
                f"unique_users={unique_users}, null_users={null_users}, "
                f"reference_users={reference_users}, set_difference={has_set_difference}"
            )


__all__ = ["FeatureEngineer", "FeatureEngineeringError", "FeatureValidationError"]
