"""Transactional raw conversion and canonical DuckDB packing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import duckdb

from kkbox.config import RawConfig, RawSource
from kkbox.manifest import load_json, sha256_file, utc_now, write_json_atomic


class RawDataError(RuntimeError):
    """Raised when raw input integrity or conversion fails."""


_CSV_MENTION = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9_]+\.csv)(?![A-Za-z0-9_])")
_DOCUMENTED_REPLACEMENTS = {
    "member.csv": "members_v3.csv",
    "members.csv": "members_v3.csv",
}


def _ident(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise RawDataError(f"unsafe raw table identifier: {name!r}")
    return f'"{name}"'


def _sql_string(value: str | Path) -> str:
    return str(value).replace("'", "''")


def validate_raw_documentation(config: RawConfig) -> dict[str, Any]:
    """Cross-check source documentation against the configured archive members."""
    markdown_files = sorted(config.raw_dir.glob("*.md"))
    if not markdown_files:
        return {
            "status": "not_present",
            "documents": [],
            "expected_csv_members": sorted(Path(source.member).name for source in config.sources),
            "documented_legacy_replacements": _DOCUMENTED_REPLACEMENTS,
        }

    required_documents = (config.raw_dir / "DATA.md", config.raw_dir / "OVERVIEW.md")
    missing_documents = [path.name for path in required_documents if not path.exists()]
    if missing_documents:
        raise RawDataError("missing raw documentation: " + ", ".join(sorted(missing_documents)))

    mentioned: set[str] = set()
    for path in markdown_files:
        mentioned.update(_CSV_MENTION.findall(path.read_text(encoding="utf-8")))

    expected = {Path(source.member).name for source in config.sources}
    missing_mentions = expected - mentioned
    unknown_mentions = mentioned - expected - set(_DOCUMENTED_REPLACEMENTS)
    replacement_errors = {
        old: new
        for old, new in _DOCUMENTED_REPLACEMENTS.items()
        if old in mentioned and new not in mentioned
    }
    if missing_mentions or unknown_mentions or replacement_errors:
        details = {
            "missing_configured_members": sorted(missing_mentions),
            "unknown_documented_csv": sorted(unknown_mentions),
            "invalid_replacements": replacement_errors,
        }
        raise RawDataError(
            "raw documentation does not match source config; add an AUDIT.md finding: "
            + json.dumps(details, sort_keys=True)
        )

    return {
        "status": "matched",
        "documents": [path.name for path in markdown_files],
        "expected_csv_members": sorted(expected),
        "documented_legacy_replacements": _DOCUMENTED_REPLACEMENTS,
    }


def _archive_command(source: RawSource, archive_path: Path) -> list[str]:
    for executable in ("7zz", "7z"):
        if shutil.which(executable):
            return [executable, "x", "-so", str(archive_path), source.member]

    for executable in ("bsdtar", "tar"):
        resolved = shutil.which(executable)
        if not resolved:
            continue
        probe = subprocess.run(
            [resolved, "-tf", str(archive_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0 and source.member in probe.stdout.splitlines():
            return [resolved, "-xOf", str(archive_path), source.member]

    raise RawDataError(
        "no compatible 7z extractor found; install sevenzip or provide bsdtar-compatible archives"
    )


def _schema_dict(source: RawSource) -> dict[str, str]:
    return dict(source.columns)


def _parquet_metadata(path: Path) -> dict[str, Any]:
    quoted = str(path).replace("'", "''")
    connection = duckdb.connect(":memory:")
    try:
        row_count = connection.execute(f"SELECT count(*) FROM read_parquet('{quoted}')").fetchone()[
            0
        ]
        description = connection.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{quoted}')"
        ).fetchall()
        return {
            "row_count": row_count,
            "schema": [{"name": row[0], "type": row[1]} for row in description],
        }
    finally:
        connection.close()


def _validate_parquet(path: Path, source: RawSource) -> dict[str, Any]:
    metadata = _parquet_metadata(path)
    if metadata["row_count"] != source.expected_rows:
        raise RawDataError(
            f"{source.name}: expected {source.expected_rows} rows, found {metadata['row_count']}"
        )

    actual_schema = [(item["name"], item["type"]) for item in metadata["schema"]]
    if actual_schema != list(source.columns):
        raise RawDataError(
            f"{source.name}: schema mismatch; expected {list(source.columns)!r}, "
            f"found {actual_schema!r}"
        )

    quoted = str(path).replace("'", "''")
    connection = duckdb.connect(":memory:")
    try:
        for column in source.key_columns:
            missing = connection.execute(
                f"SELECT count(*) FROM read_parquet('{quoted}') WHERE \"{column}\" IS NULL"
            ).fetchone()[0]
            if missing:
                raise RawDataError(f"{source.name}: {missing} NULL values in key {column}")

        if source.unique_key and source.key_columns:
            columns = ", ".join(f'"{column}"' for column in source.key_columns)
            distinct = connection.execute(
                f"SELECT count(*) FROM (SELECT DISTINCT {columns} FROM read_parquet('{quoted}'))"
            ).fetchone()[0]
            if distinct != source.expected_rows:
                raise RawDataError(
                    f"{source.name}: expected unique key for {source.expected_rows} rows, "
                    f"found {distinct} distinct keys"
                )
    finally:
        connection.close()

    metadata["bytes"] = path.stat().st_size
    metadata["sha256"] = sha256_file(path)
    return metadata


def _relation_fingerprint(
    connection: duckdb.DuckDBPyConnection,
    relation: str,
    columns: tuple[tuple[str, str], ...],
) -> dict[str, str]:
    hash_args = ", ".join(_ident(name) for name, _ in columns)
    row_count, xor_hash, sum_hash = connection.execute(
        f"SELECT count(*), bit_xor(hash({hash_args})), "
        f"sum(hash({hash_args})::HUGEINT) FROM {relation}"
    ).fetchone()
    payload = json.dumps(
        {
            "row_count": row_count,
            "schema": [{"name": name, "type": dtype} for name, dtype in columns],
            "xor_hash": str(xor_hash),
            "sum_hash": str(sum_hash),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "content_fingerprint": hashlib.sha256(payload).hexdigest(),
        "xor_hash": str(xor_hash),
        "sum_hash": str(sum_hash),
    }


def _validate_database_table(
    connection: duckdb.DuckDBPyConnection,
    source: RawSource,
) -> dict[str, Any]:
    table_sql = _ident(source.name)
    description = connection.execute(f"DESCRIBE {table_sql}").fetchall()
    schema = [(row[0], row[1]) for row in description]
    if schema != list(source.columns):
        raise RawDataError(
            f"{source.name}: database schema mismatch; expected {list(source.columns)!r}, "
            f"found {schema!r}"
        )
    row_count = connection.execute(f"SELECT count(*) FROM {table_sql}").fetchone()[0]
    if row_count != source.expected_rows:
        raise RawDataError(
            f"{source.name}: expected {source.expected_rows} database rows, found {row_count}"
        )
    for column in source.key_columns:
        missing = connection.execute(
            f"SELECT count(*) FROM {table_sql} WHERE {_ident(column)} IS NULL"
        ).fetchone()[0]
        if missing:
            raise RawDataError(f"{source.name}: {missing} NULL database keys in {column}")
    if source.unique_key and source.key_columns:
        columns = ", ".join(_ident(column) for column in source.key_columns)
        distinct = connection.execute(
            f"SELECT count(*) FROM (SELECT DISTINCT {columns} FROM {table_sql})"
        ).fetchone()[0]
        if distinct != source.expected_rows:
            raise RawDataError(
                f"{source.name}: expected {source.expected_rows} unique database keys, "
                f"found {distinct}"
            )
    return {
        "row_count": row_count,
        "schema": [{"name": name, "type": dtype} for name, dtype in schema],
        **_relation_fingerprint(connection, table_sql, source.columns),
    }


def _validate_raw_database(
    config: RawConfig,
    *,
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not config.database_path.is_file():
        raise RawDataError(f"missing canonical raw database: {config.database_path}")
    configured = set(config.database_sources)
    declared = {source.name for source in config.sources}
    if len(config.database_sources) != len(configured):
        raise RawDataError("raw database sources contain duplicate table names")
    if configured != declared:
        raise RawDataError(
            "raw database must contain every configured source; "
            f"missing={sorted(declared - configured)}, "
            f"unknown={sorted(configured - declared)}"
        )

    connection = duckdb.connect(str(config.database_path), read_only=True)
    try:
        actual_tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
        if actual_tables != configured:
            raise RawDataError(
                "raw database table contract mismatch; "
                f"expected={sorted(configured)}, found={sorted(actual_tables)}"
            )
        tables = {
            name: _validate_database_table(connection, config.source(name))
            for name in config.database_sources
        }
    finally:
        connection.close()

    metadata = {
        "path": config.database_path.name,
        "bytes": config.database_path.stat().st_size,
        "sha256": sha256_file(config.database_path),
        "tables": tables,
    }
    if expected:
        if metadata["sha256"] != expected.get("sha256"):
            raise RawDataError("raw database sha256 mismatch")
        expected_tables = expected.get("tables", {})
        if set(expected_tables) != set(tables):
            raise RawDataError("raw database locked table set mismatch")
        for table, actual in tables.items():
            locked = expected_tables[table]
            for field in (
                "row_count",
                "schema",
                "content_fingerprint",
                "xor_hash",
                "sum_hash",
            ):
                if actual[field] != locked.get(field):
                    raise RawDataError(f"raw database {table}.{field} mismatch")
    return metadata


def _database_inventory(config: RawConfig) -> dict[str, Any]:
    manifest = load_json(config.lock_manifest)
    expected = manifest.get("database")
    if not expected:
        raise RawDataError(f"raw database is not locked in {config.lock_manifest}")
    actual = _validate_raw_database(config, expected=expected)
    manifest["documentation_validation"] = validate_raw_documentation(config)
    manifest["database"]["bytes"] = actual["bytes"]
    return manifest


def _finalize_parquet_removal(
    config: RawConfig,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    removed = [source.output for source in config.sources]
    for source in config.sources:
        path = config.raw_dir / source.output
        path.unlink(missing_ok=True)
    remaining = [name for name in removed if (config.raw_dir / name).exists()]
    if remaining:
        raise RawDataError(f"failed to remove packed Parquet files: {remaining}")
    removed_at = utc_now()
    database = manifest["database"]
    database["status"] = "canonical"
    database["parquet_removed"] = removed
    database["parquet_removed_at"] = removed_at
    for source in config.sources:
        record = manifest.setdefault("sources", {}).setdefault(source.name, {})
        record["status"] = "packed_into_database"
        record["parquet_present"] = False
        record["parquet_removed_at"] = removed_at
        record["database_table"] = source.name
    manifest["updated_at"] = removed_at
    write_json_atomic(config.lock_manifest, manifest)
    return manifest


def _validate_pack_parquet_set(config: RawConfig, *, require_all: bool) -> None:
    expected = {config.source(name).output for name in config.database_sources}
    actual = {path.name for path in config.raw_dir.glob("*.parquet")}
    missing = expected - actual
    unexpected = actual - expected
    if unexpected or (require_all and missing):
        raise RawDataError(
            "raw Parquet set does not match the database contract; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )


def pack_database(config: RawConfig, *, force: bool = False) -> dict[str, Any]:
    """Pack every configured Parquet source into one verified raw DuckDB."""

    canonical_wal = Path(f"{config.database_path}.wal")
    if canonical_wal.exists():
        raise RawDataError(
            f"canonical raw database WAL must be recovered or removed first: {canonical_wal}"
        )

    if config.database_path.exists() and not force:
        manifest = load_json(config.lock_manifest)
        database = manifest.get("database", {})
        if database.get("status") == "canonical_parquet_pending_removal":
            _validate_raw_database(config, expected=database)
            _validate_pack_parquet_set(config, require_all=False)
            return _finalize_parquet_removal(config, manifest)
        raise RawDataError(
            f"raw database already exists: {config.database_path}; pass --force to replace it"
        )

    documentation = validate_raw_documentation(config)
    selected = tuple(config.source(name) for name in config.database_sources)
    _validate_pack_parquet_set(config, require_all=True)
    parquet_metadata: dict[str, dict[str, Any]] = {}
    for source in selected:
        path = config.raw_dir / source.output
        if not path.is_file():
            raise RawDataError(f"{source.name}: missing pack input {path}")
        parquet_metadata[source.name] = _validate_parquet(path, source)

    partial = config.database_path.with_suffix(".partial.duckdb")
    partial_wal = Path(f"{partial}.wal")
    partial.unlink(missing_ok=True)
    partial_wal.unlink(missing_ok=True)
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    table_metadata: dict[str, dict[str, Any]] = {}
    try:
        connection = duckdb.connect(str(partial))
        try:
            connection.execute("PRAGMA threads=8")
            for source in selected:
                path = config.raw_dir / source.output
                relation = f"read_parquet('{_sql_string(path)}')"
                source_fingerprint = _relation_fingerprint(
                    connection,
                    relation,
                    source.columns,
                )
                connection.execute(
                    f"CREATE TABLE {_ident(source.name)} AS SELECT * FROM {relation}"
                )
                table = _validate_database_table(connection, source)
                if table["content_fingerprint"] != source_fingerprint["content_fingerprint"]:
                    raise RawDataError(f"{source.name}: Parquet/database fingerprint mismatch")
                table["source_parquet"] = parquet_metadata[source.name]
                table_metadata[source.name] = table
                connection.execute("CHECKPOINT")
        finally:
            connection.close()

        actual_tables = set(table_metadata)
        if actual_tables != set(config.database_sources):
            raise RawDataError("raw database packing did not create every configured table")
        database = {
            "path": config.database_path.name,
            "bytes": partial.stat().st_size,
            "sha256": sha256_file(partial),
            "status": "canonical_parquet_pending_removal",
            "tables": table_metadata,
            "packed_at": utc_now(),
            "excluded_sources": sorted(
                {source.name for source in config.sources} - set(config.database_sources)
            ),
        }
        manifest = load_json(
            config.lock_manifest,
            {"schema_version": 2, "raw_directory": "data/raw", "sources": {}},
        )
        manifest["schema_version"] = 2
        manifest["database"] = database
        manifest["documentation_validation"] = documentation
        manifest["updated_at"] = utc_now()
        os.replace(partial, config.database_path)
        write_json_atomic(config.lock_manifest, manifest)
        _validate_raw_database(config, expected=database)
        return _finalize_parquet_removal(config, manifest)
    except Exception:
        partial.unlink(missing_ok=True)
        partial_wal.unlink(missing_ok=True)
        raise


def inventory(config: RawConfig) -> dict[str, Any]:
    if config.database_path.exists():
        return _database_inventory(config)
    manifest = load_json(
        config.lock_manifest,
        {"schema_version": 1, "raw_directory": "data/raw", "sources": {}},
    )
    previous = deepcopy(manifest)
    manifest.setdefault("sources", {})
    manifest["documentation_validation"] = validate_raw_documentation(config)

    for source in config.sources:
        archive = config.raw_dir / source.archive
        output = config.raw_dir / source.output
        partial = output.with_suffix(".partial.parquet")
        record = manifest["sources"].setdefault(source.name, {})
        record.update(
            {
                "archive": source.archive,
                "archive_member": source.member,
                "compressed_bytes_expected": source.compressed_bytes,
                "uncompressed_bytes_expected": source.uncompressed_bytes,
                "output": source.output,
                "expected_rows": source.expected_rows,
                "columns": [{"name": name, "type": dtype} for name, dtype in source.columns],
            }
        )

        if archive.exists():
            actual_size = archive.stat().st_size
            if actual_size != source.compressed_bytes:
                raise RawDataError(
                    f"{source.name}: archive size mismatch; expected {source.compressed_bytes}, "
                    f"found {actual_size}"
                )
            actual_sha256 = sha256_file(archive)
            locked_sha256 = record.get("archive_sha256")
            if locked_sha256 is None:
                raise RawDataError(
                    f"{source.name}: archive SHA-256 is not locked in {config.lock_manifest}"
                )
            if actual_sha256 != locked_sha256:
                raise RawDataError(
                    f"{source.name}: archive SHA-256 mismatch; "
                    f"expected {locked_sha256}, found {actual_sha256}"
                )
            record["archive_present"] = True
        else:
            record["archive_present"] = False

        if output.exists():
            record["parquet"] = _validate_parquet(output, source)
            if archive.exists():
                if record.get("status") not in {
                    "validated_partial",
                    "canonical_archive_pending_removal",
                }:
                    record["status"] = "archive_and_parquet_conflict"
            else:
                record["status"] = "canonical"
        elif archive.exists():
            if not (
                partial.exists()
                and record.get("status") in {"conversion_in_progress", "validated_partial"}
            ):
                record["status"] = "archive_pending_conversion"
        else:
            record["status"] = "missing"

    previous_without_timestamp = {
        key: value for key, value in previous.items() if key != "updated_at"
    }
    current_without_timestamp = {
        key: value for key, value in manifest.items() if key != "updated_at"
    }
    if current_without_timestamp != previous_without_timestamp:
        manifest["updated_at"] = utc_now()
        write_json_atomic(config.lock_manifest, manifest)
    return manifest


def _write_conversion_state(
    config: RawConfig,
    source: RawSource,
    status: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = load_json(
        config.lock_manifest,
        {"schema_version": 1, "raw_directory": "data/raw", "sources": {}},
    )
    record = manifest.setdefault("sources", {}).setdefault(source.name, {})
    record["status"] = status
    record["archive_present"] = (config.raw_dir / source.archive).exists()
    if metadata is not None:
        record["parquet"] = metadata
    manifest["updated_at"] = utc_now()
    write_json_atomic(config.lock_manifest, manifest)
    return manifest


def _finalize_archive_removal(
    config: RawConfig, source: RawSource, metadata: dict[str, Any]
) -> dict[str, Any]:
    archive = config.raw_dir / source.archive
    manifest = _write_conversion_state(
        config, source, "canonical_archive_pending_removal", metadata
    )
    archive.unlink()
    record = manifest["sources"][source.name]
    record["archive_present"] = False
    record["archive_removed_at"] = utc_now()
    record["status"] = "canonical"
    manifest["updated_at"] = utc_now()
    write_json_atomic(config.lock_manifest, manifest)
    return metadata


def convert(config: RawConfig, source: RawSource, force: bool = False) -> dict[str, Any]:
    if config.database_path.exists():
        raise RawDataError(
            "canonical raw DuckDB already exists; archive conversion is staging-only"
        )
    archive = config.raw_dir / source.archive
    output = config.raw_dir / source.output
    partial = output.with_suffix(".partial.parquet")
    manifest = load_json(config.lock_manifest, {"sources": {}})
    status = manifest.get("sources", {}).get(source.name, {}).get("status")

    if not archive.exists():
        if output.exists():
            return _validate_parquet(output, source)
        raise RawDataError(f"{source.name}: missing archive {archive}")
    if status == "validated_replacement_partial":
        if partial.exists():
            metadata = _validate_parquet(partial, source)
            os.replace(partial, output)
        elif output.exists():
            metadata = _validate_parquet(output, source)
        else:
            raise RawDataError(f"{source.name}: validated replacement output is missing")
        return _finalize_archive_removal(config, source, metadata)
    if output.exists() and status in {"validated_partial", "canonical_archive_pending_removal"}:
        return _finalize_archive_removal(config, source, _validate_parquet(output, source))
    if partial.exists() and status == "validated_partial":
        metadata = _validate_parquet(partial, source)
        os.replace(partial, output)
        return _finalize_archive_removal(config, source, metadata)
    if os.name != "posix":
        raise RawDataError("raw conversion requires POSIX /dev/stdin support")
    replacing_output = output.exists()
    if output.exists() and not force:
        raise RawDataError(f"{source.name}: output exists; pass --force to replace it")

    config.raw_dir.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    _write_conversion_state(
        config,
        source,
        "replacement_in_progress" if replacing_output else "conversion_in_progress",
    )
    command = _archive_command(source, archive)
    converter = [
        sys.executable,
        "-m",
        "kkbox.stream_csv_to_parquet",
        "--config",
        str(config.project_root / "configs" / "raw_sources.toml"),
        "--dataset",
        source.name,
        "--output",
        str(partial),
    ]

    with tempfile.TemporaryFile() as extractor_stderr_file:
        extractor = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=extractor_stderr_file)
        assert extractor.stdout is not None
        downstream = subprocess.Popen(
            converter,
            stdin=extractor.stdout,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        extractor.stdout.close()
        downstream_stdout, downstream_stderr = downstream.communicate()
        extractor_code = extractor.wait()
        extractor_stderr_file.seek(0)
        extractor_stderr = extractor_stderr_file.read().decode(errors="replace")

    if extractor_code != 0 or downstream.returncode != 0:
        partial.unlink(missing_ok=True)
        raise RawDataError(
            f"{source.name}: conversion failed "
            f"(extractor={extractor_code}, converter={downstream.returncode})\n"
            f"extractor: {extractor_stderr[-1000:]}\n"
            f"converter: {downstream_stderr[-1000:]}\n{downstream_stdout[-500:]}"
        )

    metadata = _validate_parquet(partial, source)
    _write_conversion_state(
        config,
        source,
        "validated_replacement_partial" if replacing_output else "validated_partial",
        metadata,
    )
    os.replace(partial, output)
    manifest = _write_conversion_state(
        config, source, "canonical_archive_pending_removal", metadata
    )
    manifest["sources"][source.name]["converted_at"] = utc_now()
    write_json_atomic(config.lock_manifest, manifest)
    return _finalize_archive_removal(config, source, metadata)


def convert_many(config: RawConfig, dataset: str | None, force: bool = False) -> None:
    sources = (config.source(dataset),) if dataset else config.sources
    inventory(config)
    for source in sources:
        metadata = convert(config, source, force=force)
        print(
            json.dumps(
                {
                    "dataset": source.name,
                    "rows": metadata["row_count"],
                    "bytes": metadata["bytes"],
                    "sha256": metadata["sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )


def verify(config: RawConfig) -> dict[str, Any]:
    if config.database_path.exists():
        problems = []
        for pattern in (
            "*.parquet",
            "*.csv",
            "*.7z",
            "*.partial.duckdb",
            "*.duckdb.wal",
        ):
            problems.extend(
                f"obsolete raw artifact remains: {path.name}"
                for path in sorted(config.raw_dir.glob(pattern))
            )
        if problems:
            raise RawDataError("raw verification failed:\n- " + "\n- ".join(problems))
        return _database_inventory(config)

    manifest = inventory(config)
    problems: list[str] = []
    for source in config.sources:
        archive = config.raw_dir / source.archive
        output = config.raw_dir / source.output
        partial = output.with_suffix(".partial.parquet")
        if archive.exists():
            problems.append(f"archive remains: {archive.name}")
        if partial.exists():
            problems.append(f"partial output remains: {partial.name}")
        if not output.exists():
            problems.append(f"missing canonical Parquet: {output.name}")
            continue
        _validate_parquet(output, source)

    csv_files = sorted(config.raw_dir.glob("*.csv"))
    if csv_files:
        problems.extend(f"materialized CSV remains: {path.name}" for path in csv_files)
    if problems:
        raise RawDataError("raw verification failed:\n- " + "\n- ".join(problems))
    return manifest
