from __future__ import annotations

import runpy
from pathlib import Path

import kkbox
from kkbox._legacy import feature_steps


def test_migrated_entrypoint_is_a_direct_chain() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source = (project_root / "src" / "main_migrated.py").read_text(encoding="utf-8")

    assert "FeatureEngineer(db_path=" in source
    assert source.count(".apply(") == 8
    assert ".export(feature_output)" in source
    assert ".last_transaction()" not in source
    assert ".membership_history()" not in source
    assert ".validate()" not in source
    assert "PipelineConfig" not in source
    assert "argparse" not in source
    assert "temp_db_path" not in source
    assert "build_ml_features" not in source


def test_migrated_entrypoint_preserves_feature_order_without_database_copy(
    monkeypatch,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "src" / "main_migrated.py"
    calls: list[object] = []

    class FakeFeatureEngineer:
        def __init__(self, *, db_path: Path) -> None:
            calls.append(("init", db_path))

        def __getattr__(self, name: str):
            def chain(*args, **kwargs):
                calls.append((name, args, kwargs))
                return self

            return chain

    monkeypatch.setattr(kkbox, "FeatureEngineer", FakeFeatureEngineer)

    runpy.run_path(str(script), run_name="_kkbox_main_migrated_test")

    data_dir = project_root / "data"
    assert calls == [
        ("init", data_dir / "work" / "kkbox.duckdb"),
        ("set", (), {"preserve_order": True}),
        (
            "apply",
            (feature_steps.create_user_last_txn,),
            {
                "requires": ("members_merge", "transactions_seq"),
                "produces": "user_last_txn",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.create_user_membership_history,),
            {
                "requires": ("members_merge", "transactions_seq"),
                "produces": "user_membership_history",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.create_user_logs_filtered,),
            {
                "requires": ("user_logs_merge", "user_last_txn"),
                "produces": "user_logs_filtered",
            },
        ),
        (
            "apply",
            (feature_steps.create_user_logs_features,),
            {
                "requires": ("user_last_txn", "user_logs_filtered"),
                "produces": "user_logs_features",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.create_transactions_features,),
            {
                "requires": (
                    "user_last_txn",
                    "user_membership_history",
                    "transactions_seq",
                ),
                "produces": "transactions_features",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.create_members_features,),
            {
                "requires": ("members_merge", "transactions_seq"),
                "produces": "members_features",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.create_ml_features,),
            {
                "requires": (
                    "members_merge",
                    "user_logs_features",
                    "transactions_features",
                    "members_features",
                ),
                "produces": "ml_features",
                "key": "user_id",
                "reference_table": "members_merge",
            },
        ),
        (
            "apply",
            (feature_steps.validate_ml_features,),
            {"requires": "ml_features"},
        ),
        ("export", (data_dir / "processed" / "ml_features.migrated.parquet",), {}),
    ]
