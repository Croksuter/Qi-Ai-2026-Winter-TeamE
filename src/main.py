"""Executable composition root for KKBox ML feature engineering."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kkbox import FeatureEngineer
from kkbox.config import PipelineConfig


def build_ml_features(
    db_path: str | Path,
    *,
    output_path: str | Path | None = None,
) -> FeatureEngineer:
    """Run the canonical tabular feature steps against an existing work DB."""

    engineer = (
        FeatureEngineer(db_path=db_path)
        .last_transaction()
        .membership_history()
        .filter_logs()
        .log_features()
        .transaction_features()
        .member_features()
        .assemble()
        .validate()
    )
    if output_path is not None:
        engineer.export(output_path)
    return engineer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="pipeline TOML path")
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
    args = _parser().parse_args(argv)
    config = PipelineConfig.load(args.config)
    engineer = build_ml_features(config.work_db, output_path=args.output)
    print("feature steps completed: " + ", ".join(engineer.completed_steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
