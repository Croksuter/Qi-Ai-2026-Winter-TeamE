from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import duckdb
import pytest

from kkbox.config import RawConfig, RawSource
from kkbox.raw import RawDataError, convert, inventory, pack_database, verify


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
        database_path=raw_dir / "kkbox.duckdb",
        database_sources=("tiny",),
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


def test_pack_database_verifies_table_and_removes_source_parquet(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    output = config.raw_dir / source.output
    duckdb.sql(
        f"COPY (SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )

    manifest = pack_database(config)

    assert config.database_path.is_file()
    assert not list(config.raw_dir.glob("*.parquet"))
    assert manifest["database"]["status"] == "canonical"
    assert manifest["database"]["parquet_removed"] == ["tiny.parquet"]
    assert manifest["sources"]["tiny"]["status"] == "packed_into_database"
    assert manifest["sources"]["tiny"]["parquet_present"] is False
    assert verify(config)["database"]["tables"]["tiny"]["row_count"] == 1
    connection = duckdb.connect(str(config.database_path), read_only=True)
    try:
        assert connection.execute("SELECT * FROM tiny").fetchall() == [("member", 1)]
    finally:
        connection.close()


def test_pack_database_rejects_unconfigured_parquet(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    output = config.raw_dir / source.output
    excluded = config.raw_dir / "excluded.parquet"
    duckdb.sql(
        f"COPY (SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )
    duckdb.sql("COPY (SELECT 1 AS ignored) TO ? (FORMAT parquet)", params=[str(excluded)])

    with pytest.raises(RawDataError, match="unexpected=.*excluded.parquet"):
        pack_database(config)

    assert output.exists()
    assert excluded.exists()
    assert not config.database_path.exists()


def test_pending_removal_rejects_unconfigured_parquet(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    output = config.raw_dir / source.output
    excluded = config.raw_dir / "excluded.parquet"
    query = "SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn"
    duckdb.sql(f"COPY ({query}) TO '{output}' (FORMAT parquet)")
    pack_database(config)
    manifest = json.loads(config.lock_manifest.read_text(encoding="utf-8"))
    manifest["database"]["status"] = "canonical_parquet_pending_removal"
    config.lock_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    duckdb.sql(f"COPY ({query}) TO '{output}' (FORMAT parquet)")
    duckdb.sql("COPY (SELECT 1 AS ignored) TO ? (FORMAT parquet)", params=[str(excluded)])

    with pytest.raises(RawDataError, match="unexpected=.*excluded.parquet"):
        pack_database(config)

    assert output.exists()
    assert excluded.exists()


def test_verify_and_force_pack_reject_canonical_wal(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    output = config.raw_dir / source.output
    duckdb.sql(
        f"COPY (SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )
    pack_database(config)
    wal = Path(f"{config.database_path}.wal")
    wal.write_bytes(b"stale")

    with pytest.raises(RawDataError, match="obsolete raw artifact"):
        verify(config)
    with pytest.raises(RawDataError, match="WAL must be recovered"):
        pack_database(config, force=True)


def test_verify_rejects_modified_raw_database(tmp_path: Path) -> None:
    config, source = _config(tmp_path)
    output = config.raw_dir / source.output
    duckdb.sql(
        f"COPY (SELECT 'member'::VARCHAR AS msno, 1::BIGINT AS is_churn) "
        f"TO '{output}' (FORMAT parquet)"
    )
    pack_database(config)
    connection = duckdb.connect(str(config.database_path))
    try:
        connection.execute("UPDATE tiny SET is_churn = 0")
    finally:
        connection.close()

    with pytest.raises(RawDataError, match="mismatch"):
        verify(config)
