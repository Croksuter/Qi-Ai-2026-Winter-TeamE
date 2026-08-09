"""Command-line interface for reproducible data operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kkbox.config import PipelineConfig, RawConfig
from kkbox.pipeline import STAGES, PipelineError, run_pipeline, verify_pipeline
from kkbox.raw import RawDataError, convert_many, inventory, pack_database, verify


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kkbox")
    commands = parser.add_subparsers(dest="command", required=True)

    raw = commands.add_parser("raw", help="manage canonical raw DuckDB inputs")
    raw_commands = raw.add_subparsers(dest="raw_command", required=True)
    for name in ("inventory", "verify"):
        command = raw_commands.add_parser(name)
        command.add_argument("--config", type=Path)

    convert = raw_commands.add_parser("convert")
    convert.add_argument("--config", type=Path)
    convert.add_argument("--dataset")
    convert.add_argument("--force", action="store_true")

    pack = raw_commands.add_parser("pack")
    pack.add_argument("--config", type=Path)
    pack.add_argument("--force", action="store_true")

    pipeline = commands.add_parser("pipeline", help="run reproducible DuckDB processing stages")
    pipeline_commands = pipeline.add_subparsers(dest="pipeline_command", required=True)
    run = pipeline_commands.add_parser("run")
    run.add_argument("--config", type=Path)
    run.add_argument("--from", dest="from_stage", choices=STAGES, default="ingest")
    run.add_argument("--to", dest="to_stage", choices=STAGES, default="features")
    run.add_argument("--clean", action="store_true")
    pipeline_verify = pipeline_commands.add_parser("verify")
    pipeline_verify.add_argument("--config", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        if args.command == "raw":
            config = RawConfig.load(args.config)
            if args.raw_command == "inventory":
                print(json.dumps(inventory(config), ensure_ascii=False, indent=2, sort_keys=True))
            elif args.raw_command == "convert":
                convert_many(config, args.dataset, force=args.force)
            elif args.raw_command == "verify":
                verify(config)
                print("raw verification passed")
            elif args.raw_command == "pack":
                result = pack_database(config, force=args.force)
                print(json.dumps(result["database"], ensure_ascii=False, indent=2, sort_keys=True))
        elif args.command == "pipeline":
            config = PipelineConfig.load(args.config)
            if args.pipeline_command == "run":
                completed = run_pipeline(
                    config,
                    from_stage=args.from_stage,
                    to_stage=args.to_stage,
                    clean=args.clean,
                )
                print("pipeline stages completed: " + ", ".join(completed))
            elif args.pipeline_command == "verify":
                result = verify_pipeline(config)
                print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    except (PipelineError, RawDataError, KeyError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
