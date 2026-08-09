"""The feature composition root is a Python API, not a command-line wrapper."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _main_module() -> ModuleType:
    project_root = Path(__file__).resolve().parents[1]
    path = project_root / "src" / "main.py"
    spec = importlib.util.spec_from_file_location("kkbox_main_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_composition_root_exposes_no_command_line_wrapper() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source = (project_root / "src" / "main.py").read_text(encoding="utf-8")
    module = _main_module()

    assert "argparse" not in source
    assert '__name__ == "__main__"' not in source
    assert not hasattr(module, "main")
    assert not hasattr(module, "_parser")
    assert callable(module.build_ml_features)
    assert callable(module.build_ml_features_from_config)


def test_build_from_config_resolves_the_work_database(tmp_path, monkeypatch) -> None:
    module = _main_module()
    configured_db = tmp_path / "work.duckdb"
    calls: list[tuple[Path, dict[str, object]]] = []

    class Config:
        work_db = configured_db

    class Engineer:
        completed_steps = ("validate", "export")

    monkeypatch.setattr(module.PipelineConfig, "load", lambda path: Config())
    monkeypatch.setattr(
        module,
        "build_ml_features",
        lambda db_path, **options: calls.append((db_path, options)) or Engineer(),
    )

    engineer = module.build_ml_features_from_config(
        emit_summary=False,
        output_path=tmp_path / "out.parquet",
    )

    assert engineer.completed_steps == ("validate", "export")
    assert calls == [
        (
            configured_db,
            {"emit_summary": False, "output_path": tmp_path / "out.parquet"},
        )
    ]


def test_the_package_installs_no_console_script() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest = (project_root / "pyproject.toml").read_text(encoding="utf-8")

    assert "[project.scripts]" not in manifest
    assert not (project_root / "src" / "kkbox" / "cli.py").exists()
    assert not (project_root / "src" / "kkbox" / "__main__.py").exists()


def test_public_package_surface_is_the_chain(tmp_path) -> None:
    import kkbox

    assert set(kkbox.__all__) == {"FeatureEngineer", "FeatureEngineeringError", "__version__"}
    with pytest.raises(AttributeError):
        kkbox.cli  # noqa: B018
