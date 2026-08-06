"""Target-style fluent preparation from the canonical KKBox raw DuckDB."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from kkbox import FeatureEngineer
from kkbox.config import PipelineConfig
from kkbox.feature_engineering import FeatureEngineeringError

MERGED_TABLES = (
    "train_merge",
    "transactions_merge",
    "user_logs_merge",
    "members_merge",
)


def build_merged_database(
    config: PipelineConfig,
    *,
    work_db: str | Path,
    output_db: str | Path,
    overwrite_output: bool = False,
    emit_summary: bool = True,
) -> FeatureEngineer:
    """Build a reusable merged DuckDB from the canonical raw database."""

    work_path = Path(work_db)
    output_path = Path(output_db)
    raw_root = config.raw_dir.resolve()
    if work_path.resolve() == output_path.resolve():
        raise FeatureEngineeringError("work_db and output_db must be different paths")
    for label, path in (("work_db", work_path), ("output_db", output_path)):
        if path.resolve().is_relative_to(raw_root):
            raise FeatureEngineeringError(f"{label} must not be inside canonical raw_dir")
    if output_path.exists() and not overwrite_output:
        raise FeatureEngineeringError(
            f"output database already exists: {output_path}; pass --force to replace it"
        )

    train_v1, train_v2 = (
        config.inputs[table] for table in config.version_pairs["train"]
    )
    transactions_v1, transactions_v2 = (
        config.inputs[table] for table in config.version_pairs["transactions"]
    )
    logs_v1, logs_v2 = (
        config.inputs[table] for table in config.version_pairs["user_logs"]
    )
    members = config.inputs["raw_members_v3"]

    engineer = (
        FeatureEngineer(db_path=config.raw_db)
        .set(
            temp_db_path=work_path,
            preserve_order=True,
            overwrite=True,
        )
        .summary(emit=emit_summary)
        .concat_tables(
            (train_v1, train_v2),
            "train_merge",
            key="msno",
            prefer="last",
            remove_src=True,
            overwrite=True,
        )
        .concat_tables(
            (transactions_v1, transactions_v2),
            "transactions_merge",
            remove_src=True,
            overwrite=True,
        )
        .concat_tables(
            (logs_v1, logs_v2),
            "user_logs_merge",
            remove_src=True,
            overwrite=True,
        )
        .concat_tables(
            (members,),
            "members_merge",
            remove_src=True,
            overwrite=True,
        )
        .create_unique_id(
            [(table, "msno") for table in MERGED_TABLES],
            id_map="user_id_map",
            overwrite_id_map=True,
            id_col="user_id",
            remove_src_col=True,
            overwrite_id_col=True,
            id_type=int,
        )
        .intersect_tables(
            MERGED_TABLES,
            on="user_id",
            remove_non_intersected=True,
        )
        .map(
            tables=("members_merge",),
            cols=("gender",),
            func=lambda gender: (
                -1 if gender is None else (0 if gender == "male" else 1)
            ),
            return_types=("BIGINT",),
        )
        .format_datetime(
            tables=("transactions_merge",),
            cols=("transaction_date", "membership_expire_date"),
            format="%Y%m%d",
        )
        .format_datetime(
            tables=("user_logs_merge",),
            cols=("date",),
            format="%Y%m%d",
        )
        .format_datetime(
            tables=("members_merge",),
            cols=("registration_init_time",),
            format="%Y%m%d",
        )
        .sql("DROP TABLE IF EXISTS sample_submission_zero")
        .sql("DROP TABLE IF EXISTS sample_submission_v2")
        .summary(emit=emit_summary)
        .table_summary(("members_merge",), emit=emit_summary)
        .export(db_path=output_path, overwrite=overwrite_output)
    )
    return engineer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="pipeline TOML path")
    parser.add_argument(
        "--work-db",
        type=Path,
        help="mutable work database; defaults to data/work/main-target.duckdb",
    )
    parser.add_argument(
        "--output-db",
        type=Path,
        help="merged database output; defaults to data/work/kkbox.merged.duckdb",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="atomically replace an existing output database",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="suppress exact table summaries",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = PipelineConfig.load(args.config)
    work_db = args.work_db or config.project_root / "data/work/main-target.duckdb"
    output_db = args.output_db or config.project_root / "data/work/kkbox.merged.duckdb"
    engineer = build_merged_database(
        config,
        work_db=work_db,
        output_db=output_db,
        overwrite_output=args.force,
        emit_summary=not args.no_summary,
    )
    print("target steps completed: " + ", ".join(engineer.completed_steps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
