"""Chainable orchestration for the tabular KKBox feature pipeline."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Self

import duckdb

from kkbox._legacy import feature_steps

FeatureValidationError = feature_steps.FeatureValidationError


class FeatureEngineeringError(RuntimeError):
    """Raised when a feature step cannot satisfy its table contract."""


class FeatureEngineer:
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

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._completed_steps: list[str] = []

    @property
    def completed_steps(self) -> tuple[str, ...]:
        """Return successfully completed atomic steps in execution order."""

        return tuple(self._completed_steps)

    def build_user_context(self) -> Self:
        """Build the last-transaction and membership-history tables."""

        return self._run_steps(
            (
                (
                    "user_last_txn",
                    feature_steps.create_user_last_txn,
                    ("members_merge", "transactions_seq"),
                ),
                (
                    "user_membership_history",
                    feature_steps.create_user_membership_history,
                    ("members_merge", "transactions_seq"),
                ),
            )
        )

    def build_log_features(self) -> Self:
        """Restrict activity logs to membership windows and aggregate them."""

        return self._run_steps(
            (
                (
                    "user_logs_filtered",
                    feature_steps.create_user_logs_filtered,
                    ("user_logs_merge", "user_last_txn"),
                ),
                (
                    "user_logs_features",
                    feature_steps.create_user_logs_features,
                    ("user_last_txn", "user_logs_filtered"),
                ),
            )
        )

    def build_transaction_features(self) -> Self:
        """Aggregate deterministic transaction-sequence features."""

        return self._run_step(
            "transactions_features",
            feature_steps.create_transactions_features,
            ("user_last_txn", "user_membership_history", "transactions_seq"),
        )

    def build_member_features(self) -> Self:
        """Build member registration and plan-duration features."""

        return self._run_step(
            "members_features",
            feature_steps.create_members_features,
            ("members_merge", "transactions_seq"),
        )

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

    def validate(self) -> Self:
        """Validate schema, null, range, and finite-value contracts."""

        self._require_tables(("ml_features",))
        feature_steps.validate_ml_features(db_path=str(self.db_path))
        self._completed_steps.append("validate")
        return self

    def export(self, output_path: str | Path) -> Self:
        """Atomically export ``ml_features`` as Zstd-compressed Parquet."""

        self._require_tables(("ml_features",))
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(destination.suffix + ".partial")
        partial.unlink(missing_ok=True)
        connection = duckdb.connect(str(self.db_path), read_only=True)
        try:
            escaped = str(partial).replace("'", "''")
            connection.execute(
                f"COPY ml_features TO '{escaped}' "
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
            self.build_user_context()
            .build_log_features()
            .build_transaction_features()
            .build_member_features()
            .assemble()
            .validate()
        )

    def _run_steps(
        self,
        steps: tuple[
            tuple[str, Callable[..., None], tuple[str, ...]],
            ...,
        ],
    ) -> Self:
        for output_table, function, required_tables in steps:
            self._run_step(output_table, function, required_tables)
        return self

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
