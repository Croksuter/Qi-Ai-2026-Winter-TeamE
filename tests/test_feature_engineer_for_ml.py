from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "src" / "feature_engineer_for_ml.py"

BASE_COLUMNS = 34
EXTENDED_COLUMNS = 46

# Four members, each covering one branch of the corrected anchor:
#   A  plain monthly renewal, expiry lands in March           -> kept
#   B  membership already runs to April by the cutoff         -> DROPPED
#   C  single short plan, free (price 0), no logs in window   -> kept
#   D  long plan shortened by a cancel before the cutoff      -> kept
# B is the case the legacy pipeline kept and the labeller does not: it has a
# March-expiring transaction, but only because of a March cancel that the label
# uses as evidence. Judged from history alone its membership expires 2017-04-01.
_RAW_FIXTURE = {
    "members_v3": """
        SELECT * FROM (VALUES
          ('A', 5, 25, 'male',   7, 20150110),
          ('B', 3, 31, 'female', 9, 20140601),
          ('C', 1,  0, NULL,     4, 20161120),
          ('D', 8, 44, 'male',  13, 20151201)
        ) t(msno, city, bd, gender, registered_via, registration_init_time)
    """,
    "train": "SELECT * FROM (VALUES ('A',0),('B',0),('C',0),('D',0)) t(msno, is_churn)",
    "train_v2": "SELECT * FROM (VALUES ('A',0),('B',1),('C',0),('D',1)) t(msno, is_churn)",
    "transactions": """
        SELECT * FROM (VALUES
          ('A',41,30,149,149,1,20170101,20170201,0),
          ('A',41,30,149,149,1,20170201,20170315,0),
          ('B',40,30,149,149,1,20161201,20170101,0),
          ('B',40,90,447,447,1,20170101,20170401,0),
          ('C',38,30,  0,  0,0,20170210,20170312,0),
          ('D',39,90,447,447,1,20170105,20170405,0),
          ('D',39,90,447,447,0,20170220,20170320,1)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "transactions_v2": """
        SELECT * FROM (VALUES
          ('B',40,90,447,447,0,20170305,20170310,1)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "user_logs": """
        SELECT * FROM (VALUES
          ('A',20170203,4,1,0,2,20,21,5400.0),
          ('A',20170204,2,0,1,1,30,30,7200.0),
          ('A',20170220,9,3,2,0, 8,15,2400.0),
          ('B',20170105,0,0,0,1,12,12,3600.0),
          ('B',20170214,7,2,1,0, 3, 9, 900.0),
          ('C',20160505,2,2,2,2, 2, 2, 500.0),
          ('D',20170120,5,1,1,1,18,17,4200.0),
          ('D',20170215,3,0,0,2,11,11,2700.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
    "user_logs_v2": """
        SELECT * FROM (VALUES
          ('A',20170311,1,0,0,0,40,38,9000.0),
          ('B',20170308,3,1,0,0,25,24,6000.0),
          ('C',20161101,1,1,1,1, 1, 1, 300.0),
          ('D',20170310,2,1,0,1, 9, 9,1800.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
}


def _run_chain(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "src" / "feature_engineer_for_ml.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, script)
    raw_db = tmp_path / "data" / "raw" / "kkbox.duckdb"
    raw_db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(raw_db))
    try:
        for table, query in _RAW_FIXTURE.items():
            connection.execute(f'CREATE TABLE "{table}" AS {query}')
    finally:
        connection.close()
    return subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def _columns(db: Path, table: str) -> list[str]:
    connection = duckdb.connect(str(db), read_only=True)
    try:
        return [row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()]
    finally:
        connection.close()


def test_source_anchors_on_history_not_on_a_march_expiry_search() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    imports = sorted(
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    )
    assert imports == ["from kkbox import FeatureEngineer", "from pathlib import Path"]
    assert source.count("FeatureEngineer(") == 1

    # The corrected anchor, and no trace of the leaking one.
    assert 'HISTORY_CUTOFF = "2017-02-28"' in source
    assert "ANCHOR_FROM_HISTORY" in source
    assert "march_2017_expire_txn" not in source
    assert "ADD_MARCH_ANCHOR" not in source
    assert "CUTOFF_CONTRACT" in source

    # The chain works on a disposable copy and copies each output out of it, so
    # neither named output is ever the live working database.
    assert 'BUILD_DB = WORK_DIR / "kkbox-for-ml.build.duckdb"' in source
    assert "temp_db_path=BUILD_DB" in source
    assert 'BASE_DB_OUTPUT = WORK_DIR / "kkbox-for-ml.duckdb"' in source
    assert 'EXTENDED_DB_OUTPUT = WORK_DIR / "kkbox-for-ml.extended.duckdb"' in source
    assert source.count("db_path=BASE_DB_OUTPUT") == 1
    assert source.count("db_path=EXTENDED_DB_OUTPUT") == 1


def test_chain_emits_a_corrected_database_and_an_extended_one(tmp_path: Path) -> None:
    result = _run_chain(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    base_db = tmp_path / "data" / "work" / "kkbox-for-ml.duckdb"
    extended_db = tmp_path / "data" / "work" / "kkbox-for-ml.extended.duckdb"
    build_db = tmp_path / "data" / "work" / "kkbox-for-ml.build.duckdb"
    assert base_db.is_file()
    assert extended_db.is_file()
    assert not build_db.exists(), "the working copy must not outlive the chain"
    assert not Path(f"{build_db}.wal").exists()

    # The canonical raw database is only ever read.
    raw_db = tmp_path / "data" / "raw" / "kkbox.duckdb"
    connection = duckdb.connect(str(raw_db), read_only=True)
    try:
        raw_tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    finally:
        connection.close()
    assert raw_tables == set(_RAW_FIXTURE)

    base = _columns(base_db, "ml_features")
    extended = _columns(extended_db, "ml_features")
    assert len(base) == BASE_COLUMNS, base
    assert len(extended) == EXTENDED_COLUMNS, extended
    # The extended table is the corrected one plus columns, same order in front,
    # so anything trained on the corrected schema reads the extended file too.
    assert extended[:BASE_COLUMNS] == base
    assert "registered_via" in extended and "registered_via" not in base
    assert "is_free_plan" in extended

    for name in ("ml_features_v2.parquet", "ml_features_v2_extended.parquet"):
        assert (tmp_path / "data" / "processed" / name).is_file()


def test_cohort_follows_the_labeller_not_the_march_expiry_search(tmp_path: Path) -> None:
    result = _run_chain(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    base_db = tmp_path / "data" / "work" / "kkbox-for-ml.duckdb"
    connection = duckdb.connect(str(base_db), read_only=True)
    try:
        rows = connection.execute(
            "SELECT map.msno, m.last_expire_date "
            "FROM members_merge m JOIN user_id_map map USING (user_id) ORDER BY map.msno"
        ).fetchall()
        anchors_after_cutoff = connection.execute(
            "SELECT count(*) FROM user_last_txn u JOIN transactions_seq t "
            "  ON u.user_id = t.user_id AND u.last_seq_id = t.sequence_group_id "
            "  AND u.p_tx_id = t.sequence_id "
            "WHERE t.transaction_date > DATE '2017-02-28'"
        ).fetchone()[0]
    finally:
        connection.close()

    kept = {msno: expiry for msno, expiry in rows}
    # B's membership runs to 2017-04-01 judged from history alone; only the
    # March cancel pulls it back, and that cancel is label evidence.
    assert set(kept) == {"A", "C", "D"}, kept
    assert str(kept["A"]) == "2017-03-15"
    assert str(kept["C"]) == "2017-03-12"
    # D's anchor is the pre-cutoff cancel, so its shortened expiry stands.
    assert str(kept["D"]) == "2017-03-20"
    assert anchors_after_cutoff == 0


def test_extended_columns_carry_the_restored_raw_values(tmp_path: Path) -> None:
    result = _run_chain(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    extended_db = tmp_path / "data" / "work" / "kkbox-for-ml.extended.duckdb"
    connection = duckdb.connect(str(extended_db), read_only=True)
    try:
        rows = connection.execute(
            "SELECT map.msno, f.city, f.registered_via, f.gender, f.gender_missing, "
            "       f.bd, f.bd_missing, f.plan_list_price, f.is_free_plan, "
            "       f.sequence_group_count, f.total_tx_count "
            "FROM ml_features f JOIN user_id_map map USING (user_id) ORDER BY map.msno"
        ).fetchall()
    finally:
        connection.close()

    by_member = {row[0]: row[1:] for row in rows}
    city, via, gender, gender_missing, bd, bd_missing, price, free, groups, txs = by_member["C"]
    assert (city, via) == (1, 4)
    assert (gender, gender_missing) == (-1, 1), "NULL gender is our own -1, and it is flagged"
    assert (bd, bd_missing) == (0, 1), "bd of 0 is not an age"
    assert (price, free) == (0, 1), "a zero list price is flagged, not silently kept"
    assert (groups, txs) == (1, 1)

    # D's anchor is a cancel, so its price falls back to the transaction it
    # cancelled rather than reporting the cancel's own row.
    assert by_member["D"][6] == 447
    assert by_member["D"][4] == 44 and by_member["D"][5] == 0
