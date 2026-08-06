"""Internal stdin CSV to Parquet worker used by :mod:`kkbox.raw`."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from kkbox.config import RawConfig


def _quote(value: str) -> str:
    return value.replace("'", "''")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = RawConfig.load(args.config)
    source = config.source(args.dataset)
    columns = ", ".join(f"'{_quote(name)}': '{_quote(dtype)}'" for name, dtype in source.columns)
    output = _quote(str(args.output))
    connection = duckdb.connect(":memory:")
    try:
        connection.execute(
            f"""
            COPY (
                SELECT *
                FROM read_csv(
                    '/dev/stdin',
                    header = true,
                    delim = ',',
                    quote = '"',
                    escape = '"',
                    columns = {{{columns}}},
                    ignore_errors = false
                )
            ) TO '{output}' (
                FORMAT parquet,
                COMPRESSION zstd,
                ROW_GROUP_SIZE 122880
            )
            """
        )
    finally:
        connection.close()


if __name__ == "__main__":
    main()
