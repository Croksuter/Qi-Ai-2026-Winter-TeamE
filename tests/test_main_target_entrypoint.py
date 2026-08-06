from __future__ import annotations

import hashlib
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


def test_target_chain_copies_raw_duckdb_and_exports_database(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    target = tmp_path / "src" / "main_target.py"
    target.parent.mkdir()
    shutil.copy2(project_root / "src" / "main_target.py", target)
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
        "user_logs": (
            "SELECT * FROM (VALUES ('a', 20170101), ('b', 20170102)) rows(msno, date)"
        ),
        "user_logs_v2": (
            "SELECT * FROM (VALUES ('a', 20170301), ('c', 20170302)) rows(msno, date)"
        ),
        "members_v3": (
            "SELECT * FROM (VALUES ('a', 'male', 20160101), "
            "('b', 'female', 20160102), ('c', NULL, 20160103)) "
            "rows(msno, gender, registration_init_time)"
        ),
        "sample_submission_zero": (
            "SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn"
        ),
        "sample_submission_v2": (
            "SELECT 'a'::VARCHAR AS msno, 0::BIGINT AS is_churn"
        ),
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
    assert "[set] START" in result.stdout
    assert "[concat_tables] BEFORE table=train" in result.stdout
    assert "[map] COMPARE table=members_merge column=gender" in result.stdout
    assert "[export] DONE elapsed=" in result.stdout
    assert hashlib.sha256(raw_db.read_bytes()).hexdigest() == raw_hash
    output_db = tmp_path / "data" / "work" / "kkbox.merged.duckdb"
    assert output_db.is_file()
    connection = duckdb.connect(str(output_db), read_only=True)
    try:
        assert {row[0] for row in connection.execute("SHOW TABLES").fetchall()} == {
            "members_merge",
            "train_merge",
            "transactions_merge",
            "user_id_map",
            "user_logs_merge",
        }
        assert connection.execute(
            "SELECT source_id, user_id FROM user_id_map ORDER BY source_id"
        ).fetchall() == [("a", 0), ("b", 1), ("c", 2)]
        assert connection.execute(
            "SELECT user_id, is_churn FROM train_merge ORDER BY user_id"
        ).fetchall() == [(0, 1), (1, 0), (2, 0)]
        assert connection.execute(
            "SELECT user_id, gender, CAST(registration_init_time AS VARCHAR) "
            "FROM members_merge ORDER BY user_id"
        ).fetchall() == [
            (0, 0, "2016-01-01"),
            (1, 1, "2016-01-02"),
            (2, -1, "2016-01-03"),
        ]
    finally:
        connection.close()
