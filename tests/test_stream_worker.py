from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import duckdb


def test_stream_worker_never_materializes_csv(tmp_path: Path) -> None:
    config = tmp_path / "raw.toml"
    output = tmp_path / "tiny.partial.parquet"
    config.write_text(
        """
[raw]
directory = "data/raw"
lock_manifest = "manifest.json"

[[raw.sources]]
name = "tiny"
archive = "tiny.csv.7z"
member = "tiny.csv"
output = "tiny.parquet"
expected_rows = 2
compressed_bytes = 0
uncompressed_bytes = 0
key_columns = ["msno"]
unique_key = true
columns = { msno = "VARCHAR", is_churn = "BIGINT" }
""".strip(),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kkbox.stream_csv_to_parquet",
            "--config",
            str(config),
            "--dataset",
            "tiny",
            "--output",
            str(output),
        ],
        input=b"msno,is_churn\na,0\nb,1\n",
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr.decode()
    assert duckdb.sql(f"SELECT count(*) FROM read_parquet('{output}')").fetchone()[0] == 2
    assert not list(tmp_path.glob("*.csv"))
