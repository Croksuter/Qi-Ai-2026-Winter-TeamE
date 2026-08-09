from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb


def _write_raw_table(db_path: Path, table: str, query: str) -> None:
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(f'CREATE TABLE "{table}" AS {query}')
    finally:
        connection.close()


def test_target_is_a_direct_chain_without_config_or_cli() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source = (project_root / "src" / "main_target.py").read_text(encoding="utf-8")

    assert "FeatureEngineer(db_path=" in source
    assert ".set(" in source
    assert "PipelineConfig" not in source
    assert "argparse" not in source
    assert "build_merged_database" not in source


def test_target_chain_merges_active_tables_without_leaking_temp_database(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    target = tmp_path / "src" / "main_target.py"
    target.parent.mkdir()
    shutil.copy2(project_root / "src" / "main_target.py", target)
    target_source = target.read_text(encoding="utf-8")
    assigned_source = target_source.replace(
        "\n(\n    FeatureEngineer",
        "\nengineer = (\n    FeatureEngineer",
        1,
    )
    assert assigned_source != target_source
    inspection = """
import json as _json
import duckdb as _duckdb

_connection = _duckdb.connect(str(engineer.db_path), read_only=True)
try:
    _report = {
        "tables": [row[0] for row in _connection.execute("SHOW TABLES").fetchall()],
        "train": _connection.execute(
            "SELECT msno, is_churn FROM train ORDER BY msno"
        ).fetchall(),
        "members": _connection.execute(
            "SELECT msno, gender, registration_init_time FROM members ORDER BY msno"
        ).fetchall(),
        "transactions_rows": _connection.execute(
            "SELECT count(*) FROM transactions"
        ).fetchone()[0],
        "user_logs_rows": _connection.execute(
            "SELECT count(*) FROM user_logs"
        ).fetchone()[0],
    }
finally:
    _connection.close()
(WORK_DIR / "main-target-report.json").write_text(
    _json.dumps(_report),
    encoding="utf-8",
)
"""
    target.write_text(assigned_source + inspection, encoding="utf-8")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_db = raw_dir / "kkbox.duckdb"
    sources = {
        "train": "SELECT * FROM (VALUES ('a', 0), ('b', 0)) rows(msno, is_churn)",
        "train_v2": "SELECT * FROM (VALUES ('a', 1), ('c', 0)) rows(msno, is_churn)",
        "transactions": (
            "SELECT * FROM (VALUES ('a', 20170101, 20170201), "
            "('b', 20170102, 20170202)) "
            "rows(msno, transaction_date, membership_expire_date)"
        ),
        "transactions_v2": (
            "SELECT * FROM (VALUES ('a', 20170301, 20170401), "
            "('c', 20170302, 20170402)) "
            "rows(msno, transaction_date, membership_expire_date)"
        ),
        "user_logs": ("SELECT * FROM (VALUES ('a', 20170101), ('b', 20170102)) rows(msno, date)"),
        "user_logs_v2": (
            "SELECT * FROM (VALUES ('a', 20170301), ('c', 20170302)) rows(msno, date)"
        ),
        "members_v3": (
            "SELECT * FROM (VALUES ('a', 'male', 20160101), "
            "('b', 'female', 20160102), ('c', NULL, 20160103)) "
            "rows(msno, gender, registration_init_time)"
        ),
        "sample_submission_zero": ("SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn"),
        "sample_submission_v2": ("SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn"),
    }
    for table, query in sources.items():
        _write_raw_table(raw_db, table, query)
    raw_hash = hashlib.sha256(raw_db.read_bytes()).hexdigest()

    result = subprocess.run(
        [sys.executable, str(target)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "STEP 01 · set" in result.stdout
    assert "═" in result.stdout, "each step opens with a full-width banner"
    assert "work on a disposable copy of the canonical raw database" in result.stdout
    for step_number in range(2, 6):
        assert f"STEP {step_number:02d} · concat_tables" in result.stdout
        assert (
            f"STEP {step_number:02d} · concat_tables · BEFORE ↔ AFTER · TABLES" in result.stdout
        )
    assert "March labels supersede February labels for the same member" in result.stdout
    assert "STEP 06 · summary · BASELINE (S01) ↔ CURRENT" in result.stdout
    assert "STEP 07 · table_summary · BASELINE (S01) ↔ CURRENT" in result.stdout
    assert "STEP 07 · table_summary · END │ DONE │ elapsed" in result.stdout
    assert hashlib.sha256(raw_db.read_bytes()).hexdigest() == raw_hash
    report = json.loads(
        (tmp_path / "data" / "work" / "main-target-report.json").read_text(encoding="utf-8")
    )
    assert set(report["tables"]) == {
        "members",
        "sample_submission_v2",
        "sample_submission_zero",
        "train",
        "transactions",
        "user_logs",
    }
    assert report["train"] == [["a", 1], ["b", 0], ["c", 0]]
    assert report["members"] == [
        ["a", "male", 20160101],
        ["b", "female", 20160102],
        ["c", None, 20160103],
    ]
    assert report["transactions_rows"] == 4
    assert report["user_logs_rows"] == 4
    output_db = tmp_path / "data" / "work" / "kkbox.tmp.duckdb"
    assert not output_db.exists()
    assert not Path(f"{output_db}.wal").exists()
    assert not (tmp_path / "data" / "work" / "kkbox.merged.duckdb").exists()
