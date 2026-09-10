"""Configuration contracts for raw inputs and pipeline paths."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RawSource:
    name: str
    archive: str
    member: str
    output: str
    expected_rows: int
    compressed_bytes: int
    uncompressed_bytes: int
    columns: tuple[tuple[str, str], ...]
    key_columns: tuple[str, ...]
    unique_key: bool


@dataclass(frozen=True)
class RawConfig:
    project_root: Path
    raw_dir: Path
    database_path: Path
    database_sources: tuple[str, ...]
    lock_manifest: Path
    sources: tuple[RawSource, ...]

    @classmethod
    def load(cls, path: Path | None = None) -> RawConfig:
        config_path = path or PROJECT_ROOT / "configs" / "raw_sources.toml"
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)

        raw = data["raw"]
        project_root = config_path.resolve().parents[1]
        sources = tuple(
            RawSource(
                name=item["name"],
                archive=item["archive"],
                member=item["member"],
                output=item["output"],
                expected_rows=item["expected_rows"],
                compressed_bytes=item["compressed_bytes"],
                uncompressed_bytes=item["uncompressed_bytes"],
                columns=tuple(item["columns"].items()),
                key_columns=tuple(item.get("key_columns", [])),
                unique_key=item.get("unique_key", False),
            )
            for item in raw["sources"]
        )
        return cls(
            project_root=project_root,
            raw_dir=project_root / raw["directory"],
            database_path=(
                project_root / raw["directory"] / raw.get("database", "kkbox.duckdb")
            ),
            database_sources=tuple(
                raw.get("database_sources", [source.name for source in sources])
            ),
            lock_manifest=project_root / raw["lock_manifest"],
            sources=sources,
        )

    def source(self, name: str) -> RawSource:
        for source in self.sources:
            if source.name == name:
                return source
        available = ", ".join(source.name for source in self.sources)
        raise KeyError(f"unknown raw dataset {name!r}; choose one of: {available}")


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    raw_dir: Path
    raw_db: Path
    stages_dir: Path
    processed_dir: Path
    work_db: Path
    stage_manifest_dir: Path
    threads: int
    inputs: dict[str, str]
    version_pairs: dict[str, tuple[str, str]]
    expected_rows: int
    expected_columns: int
    expected_unique_users: int
    expected_nulls: int

    @classmethod
    def load(cls, path: Path | None = None) -> PipelineConfig:
        config_path = path or PROJECT_ROOT / "configs" / "pipeline.toml"
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)

        pipeline = data["pipeline"]
        verification = data["verification"]
        project_root = config_path.resolve().parents[1]
        return cls(
            project_root=project_root,
            raw_dir=project_root / pipeline["raw_dir"],
            raw_db=project_root / pipeline["raw_db"],
            stages_dir=project_root / pipeline["stages_dir"],
            processed_dir=project_root / pipeline["processed_dir"],
            work_db=project_root / pipeline["work_db"],
            stage_manifest_dir=project_root / pipeline["stage_manifest_dir"],
            threads=pipeline["threads"],
            inputs=dict(data["inputs"]),
            version_pairs={
                name: (pair[0], pair[1]) for name, pair in data["version_pairs"].items()
            },
            expected_rows=verification["expected_rows"],
            expected_columns=verification["expected_columns"],
            expected_unique_users=verification["expected_unique_users"],
            expected_nulls=verification["expected_nulls"],
        )
