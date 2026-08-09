"""Composition root for KKBox ML feature engineering.

Import and call :func:`build_ml_features`; there is no command-line wrapper.

    from main import build_ml_features_from_config

    engineer = build_ml_features_from_config(emit_summary=True)
    print(engineer.completed_steps)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kkbox import FeatureEngineer
from kkbox._legacy import feature_steps
from kkbox.config import PipelineConfig


def build_ml_features(
    db_path: str | Path,
    *,
    temp_db_path: str | Path | None = None,
    preserve_order: bool = True,
    overwrite_temp: bool = False,
    emit_summary: bool = False,
    output_path: str | Path | None = None,
) -> FeatureEngineer:
    """Run the canonical tabular steps as one configurable fluent chain."""

    engineer = (
        FeatureEngineer(db_path=db_path)
        .set(
            temp_db_path=temp_db_path,
            preserve_order=preserve_order,
            overwrite=overwrite_temp,
        )
        .summary(emit=emit_summary)
        .apply(
            feature_steps.create_user_last_txn,
            requires=("members_merge", "transactions_seq"),
            produces="user_last_txn",
            key="user_id",
            reference_table="members_merge",
        )
        .apply(
            feature_steps.create_user_membership_history,
            requires=("members_merge", "transactions_seq"),
            produces="user_membership_history",
            key="user_id",
            reference_table="members_merge",
        )
        .apply(
            feature_steps.create_user_logs_filtered,
            requires=("user_logs_merge", "user_last_txn"),
            produces="user_logs_filtered",
        )
        .apply(
            feature_steps.create_user_logs_features,
            requires=("user_last_txn", "user_logs_filtered"),
            produces="user_logs_features",
            key="user_id",
            reference_table="members_merge",
        )
        .apply(
            feature_steps.create_transactions_features,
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
            feature_steps.create_members_features,
            requires=("members_merge", "transactions_seq"),
            produces="members_features",
            key="user_id",
            reference_table="members_merge",
        )
        .apply(
            feature_steps.create_ml_features,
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
            feature_steps.validate_ml_features,
            requires="ml_features",
        )
        .table_summary(("ml_features",), emit=emit_summary)
    )
    if output_path is not None:
        engineer.export(output_path)
    return engineer


def build_ml_features_from_config(
    config_path: str | Path | None = None,
    **options: Any,
) -> FeatureEngineer:
    """Build features against the work database named by a pipeline TOML."""

    config = PipelineConfig.load(None if config_path is None else Path(config_path))
    return build_ml_features(config.work_db, **options)
