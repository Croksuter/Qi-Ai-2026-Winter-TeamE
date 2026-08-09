"""Transactional archive-to-Parquet conversion without materialized CSV files."""

from __future__ import annotations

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


def inventory(config: RawConfig) -> dict[str, Any]:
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
