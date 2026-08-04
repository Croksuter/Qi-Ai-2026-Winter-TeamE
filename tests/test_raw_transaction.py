from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pytest

from kkbox.config import RawConfig, RawSource
from kkbox.raw import RawDataError, convert, inventory


def _config(tmp_path: Path) -> tuple[RawConfig, RawSource]:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    source = RawSource(
        name="tiny",
        archive="tiny.csv.7z",
        member="tiny.csv",
        output="tiny.parquet",
        expected_rows=1,
        compressed_bytes=1,
        uncompressed_bytes=12,
        columns=(("msno", "VARCHAR"), ("is_churn", "BIGINT")),
        key_columns=("msno",),
        unique_key=True,
    )
    config = RawConfig(
        project_root=tmp_path,
        raw_dir=raw_dir,
        lock_manifest=tmp_path / "manifests" / "raw.lock.json",
        sources=(source,),
    )
    return config, source


def test_conversion_resumes_after_parquet_rename(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    archive = config.raw_dir / source.archive
    output = config.raw_dir / source.output
    archive.write_bytes(b"x")
    duckdb.sql(
        f"COPY (SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )
    config.lock_manifest.parent.mkdir(parents=True)
    config.lock_manifest.write_text(
        json.dumps({"sources": {source.name: {"status": "validated_partial"}}}),
        encoding="utf-8",
    )

    metadata = convert(config, source)

    assert metadata["row_count"] == 1
    assert output.exists()
    assert not archive.exists()
    manifest = json.loads(config.lock_manifest.read_text(encoding="utf-8"))
    assert manifest["sources"][source.name]["status"] == "canonical"


def test_inventory_enforces_locked_archive_checksum(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    archive = config.raw_dir / source.archive
    archive.write_bytes(b"a")
    config.lock_manifest.parent.mkdir(parents=True)
    config.lock_manifest.write_text(
        json.dumps(
            {
                "sources": {
                    source.name: {
                        "archive_sha256": hashlib.sha256(b"a").hexdigest(),
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    inventory(config)
    archive.write_bytes(b"b")

    with pytest.raises(RawDataError, match="SHA-256 mismatch"):
        inventory(config)


def test_inventory_rejects_missing_archive_checksum_lock(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    (config.raw_dir / source.archive).write_bytes(b"a")

    with pytest.raises(RawDataError, match="is not locked"):
        inventory(config)


def test_inventory_is_idempotent_when_nothing_changes(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    archive = config.raw_dir / source.archive
    archive.write_bytes(b"a")
    config.lock_manifest.parent.mkdir(parents=True)
    config.lock_manifest.write_text(
        json.dumps(
            {"sources": {source.name: {"archive_sha256": hashlib.sha256(b"a").hexdigest()}}}
        ),
        encoding="utf-8",
    )

    inventory(config)
    first = config.lock_manifest.read_bytes()
    inventory(config)

    assert config.lock_manifest.read_bytes() == first


def test_force_failure_preserves_existing_canonical_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, source = _config(tmp_path)
    archive = config.raw_dir / source.archive
    output = config.raw_dir / source.output
    archive.write_bytes(b"x")
    duckdb.sql(
        f"COPY (SELECT 'old'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )
    original = output.read_bytes()
    monkeypatch.setattr(
        "kkbox.raw._archive_command",
        lambda _source, _archive: [sys.executable, "-c", "raise SystemExit(7)"],
    )

    with pytest.raises(RawDataError, match="conversion failed"):
        convert(config, source, force=True)

    assert output.read_bytes() == original
