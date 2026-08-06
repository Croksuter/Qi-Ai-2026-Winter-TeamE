from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


def _main_module() -> ModuleType:
    project_root = Path(__file__).resolve().parents[1]
    path = project_root / "src" / "main.py"
    spec = importlib.util.spec_from_file_location("_kkbox_feature_main_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_ml_features_uses_granular_chain_and_optional_export(monkeypatch, tmp_path) -> None:
    module = _main_module()
    calls: list[object] = []

    class FakeFeatureEngineer:
        def __init__(self, *, db_path: Path) -> None:
            calls.append(("init", db_path))
            self.completed_steps = ("validate", "export")

        def __getattr__(self, name: str):
            def chain(*args, **kwargs):
                calls.append((name, args, kwargs))
                return self

            return chain

    monkeypatch.setattr(module, "FeatureEngineer", FakeFeatureEngineer)
    db_path = tmp_path / "work.duckdb"
    output_path = tmp_path / "ml_features.parquet"

    engineer = module.build_ml_features(db_path, output_path=output_path)

    assert isinstance(engineer, FakeFeatureEngineer)
    assert calls[:3] == [
        ("init", db_path),
        (
            "set",
            (),
            {"temp_db_path": None, "preserve_order": True, "overwrite": False},
        ),
        ("summary", (), {"emit": False}),
    ]
    apply_calls = calls[3:11]
    assert [call[0] for call in apply_calls] == ["apply"] * 8
    assert [call[1][0] for call in apply_calls] == [
        module.feature_steps.create_user_last_txn,
        module.feature_steps.create_user_membership_history,
        module.feature_steps.create_user_logs_filtered,
        module.feature_steps.create_user_logs_features,
        module.feature_steps.create_transactions_features,
        module.feature_steps.create_members_features,
        module.feature_steps.create_ml_features,
        module.feature_steps.validate_ml_features,
    ]
    assert [call[2].get("produces") for call in apply_calls] == [
        "user_last_txn",
        "user_membership_history",
        "user_logs_filtered",
        "user_logs_features",
        "transactions_features",
        "members_features",
        "ml_features",
        None,
    ]
    assert calls[11:] == [
        ("table_summary", (("ml_features",),), {"emit": False}),
        ("export", (output_path,), {}),
    ]


def test_main_loads_configured_work_db_without_implicit_export(monkeypatch, tmp_path) -> None:
    module = _main_module()
    config_path = tmp_path / "pipeline.toml"
    work_db = tmp_path / "work.duckdb"
    calls: list[object] = []

    class Config:
        def __init__(self) -> None:
            self.work_db = work_db

    class Engineer:
        completed_steps = ("validate",)

    monkeypatch.setattr(
        module.PipelineConfig,
        "load",
        lambda path: calls.append(("config", path)) or Config(),
    )
    monkeypatch.setattr(
        module,
        "build_ml_features",
        lambda db_path, **options: calls.append(("build", db_path, options)) or Engineer(),
    )

    assert module.main(["--config", str(config_path)]) == 0
    assert calls == [
        ("config", config_path),
        (
            "build",
            work_db,
            {
                "temp_db_path": None,
                "preserve_order": True,
                "overwrite_temp": False,
                "emit_summary": True,
                "output_path": None,
            },
        ),
    ]


def test_main_exports_only_to_an_explicit_output(monkeypatch, tmp_path) -> None:
    module = _main_module()
    work_db = tmp_path / "work.duckdb"
    output_path = tmp_path / "experimental.parquet"
    calls: list[object] = []

    class Config:
        def __init__(self) -> None:
            self.work_db = work_db

    class Engineer:
        completed_steps = ("validate", "export")

    monkeypatch.setattr(module.PipelineConfig, "load", lambda path: Config())
    monkeypatch.setattr(
        module,
        "build_ml_features",
        lambda db_path, **options: calls.append((db_path, options)) or Engineer(),
    )

    temp_db = tmp_path / "temp.duckdb"
    assert (
        module.main(
            [
                "--temp-db",
                str(temp_db),
                "--overwrite-temp",
                "--no-preserve-order",
                "--no-summary",
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    assert calls == [
        (
            work_db,
            {
                "temp_db_path": temp_db,
                "preserve_order": False,
                "overwrite_temp": True,
                "emit_summary": False,
                "output_path": output_path,
            },
        )
    ]


def test_main_rejects_overwrite_without_temp_destination() -> None:
    module = _main_module()

    with pytest.raises(SystemExit) as error:
        module.main(["--overwrite-temp"])

    assert error.value.code == 2
