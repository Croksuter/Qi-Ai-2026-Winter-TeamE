"""Executable composition root for KKBox ML feature engineering."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="pipeline TOML path")
    parser.add_argument(
        "--temp-db",
        type=Path,
        help="copy the configured work DB and continue the chain on that copy",
    )
    parser.add_argument(
        "--overwrite-temp",
        action="store_true",
        help="replace an existing --temp-db destination",
    )
    parser.add_argument(
        "--no-preserve-order",
        action="store_true",
        help="disable DuckDB's preserve_insertion_order setting",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="suppress relation summaries before and after feature construction",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "optional Parquet output path; this direct export does not update "
            "pipeline stage manifests"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.overwrite_temp and args.temp_db is None:
        parser.error("--overwrite-temp requires --temp-db")
    config = PipelineConfig.load(args.config)
    engineer = build_ml_features(
        config.work_db,
        temp_db_path=args.temp_db,
        preserve_order=not args.no_preserve_order,
        overwrite_temp=args.overwrite_temp,
        emit_summary=not args.no_summary,
        output_path=args.output,
    )
    print("feature steps completed: " + ", ".join(engineer.completed_steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
