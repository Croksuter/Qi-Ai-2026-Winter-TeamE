"""src/main.py builds the retyped database and one database per cutoff.

It is a script, not a module of callables: importing it runs the build. Every
test here reads its source or runs it as a subprocess against a fixture, and
none of them import it — an import would rebuild the real databases.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "src" / "main.py"

COHORTS = (
    ("0131", "2017-01-31"),
    ("0228", "2017-02-28"),
    ("0331", "2017-03-31"),
)

# Four members covering the branches the build has to get right:
#   A  in every cohort, gender male
#   B  January and April cohorts only, gender female
#   C  February and April cohorts, gender NULL -> 2
#   D  February cohort only, and no members_v3 record at all
# D is the case an id domain built from members alone would lose: it has
# transactions and a label but no member row.
_RAW_FIXTURE = {
    "members_v3": """
        SELECT * FROM (VALUES
          ('A', 5, 25, 'male',   7, 20150110),
          ('B', 3, 31, 'female', 9, 20140601),
          ('C', 1,  0, NULL,     4, 20161120)
        ) t(msno, city, bd, gender, registered_via, registration_init_time)
    """,
    "train": "SELECT * FROM (VALUES ('A',0),('B',1)) t(msno, is_churn)",
    "train_v2": "SELECT * FROM (VALUES ('A',1),('C',0),('D',0)) t(msno, is_churn)",
    # the first round's test set is train_v2's cohort; the build asserts this
    "sample_submission_zero": "SELECT * FROM (VALUES ('A',0),('C',0),('D',0)) t(msno, is_churn)",
    "sample_submission_v2": "SELECT * FROM (VALUES ('B',0),('C',0)) t(msno, is_churn)",
    "transactions": """
        SELECT * FROM (VALUES
          ('A',41,30,149,149,1,20170115,20170214,0),
          ('B',40,30,149,149,1,20170120,20170219,0),
          ('D',38,30,100,100,0,20170210,20170312,0)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "transactions_v2": """
        SELECT * FROM (VALUES
          ('A',41,30,149,149,1,20170305,20170404,0),
          ('C',39,90,447,447,1,20170301,20170530,0)
        ) t(msno, payment_method_id, payment_plan_days, plan_list_price,
            actual_amount_paid, is_auto_renew, transaction_date,
            membership_expire_date, is_cancel)
    """,
    "user_logs": """
        SELECT * FROM (VALUES
          ('A',20170105,4,1,0,2,20,21,5400.0),
          ('B',20170210,2,0,1,1,30,30,7200.0),
          ('D',20170220,9,3,2,0, 8,15,2400.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
    "user_logs_v2": """
        SELECT * FROM (VALUES
          ('A',20170310,1,0,0,0,40,38,9000.0),
          ('C',20170325,3,1,0,0,25,24,6000.0)
        ) t(msno, date, num_25, num_50, num_75, num_985, num_100, num_unq, total_secs)
    """,
}


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    """Run the build once against a fixture and hand back its data directory."""

    root = tmp_path_factory.mktemp("kkbox-build")
    script = root / "src" / "main.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, script)

    raw_db = root / "data" / "raw" / "kkbox.duckdb"
    raw_db.parent.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(raw_db))
    try:
        for table, query in _RAW_FIXTURE.items():
            connection.execute(f'CREATE TABLE "{table}" AS {query}')
    finally:
        connection.close()

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return root / "data"


def _tables(db: Path) -> list[str]:
    connection = duckdb.connect(str(db), read_only=True)
    try:
        return sorted(row[0] for row in connection.execute("SHOW TABLES").fetchall())
    finally:
        connection.close()


def test_source_is_a_script_reading_raw_read_only() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    imports = sorted(
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    )
    assert imports == ["from kkbox import FeatureEngineer", "from pathlib import Path"]
    assert "argparse" not in source
    # The canonical raw database is only ever attached read-only: never copied,
    # never checkpointed, so a reader holding it open cannot block the build.
    assert "READ_ONLY" in source
    assert "temp_db_path=RETYPE_BUILD_DB" not in source
    assert source.count("FeatureEngineer(") == 4


def test_retyped_database_decodes_without_filtering(built: Path) -> None:
    retyped = built / "retyped.kkbox.duckdb"
    assert _tables(retyped) == ["churn", "members", "msno_map", "transactions", "user_logs"]

    connection = duckdb.connect(str(retyped), read_only=True)
    try:
        types = {
            table: {row[0]: row[1] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
            for table in ("members", "transactions", "user_logs", "msno_map")
        }
        mapping = connection.execute("SELECT msno, msno_original FROM msno_map ORDER BY msno")
        pairs = dict(mapping.fetchall())
        members = connection.execute(
            "SELECT map.msno_original, m.gender, m.registration_init_time "
            "FROM members m JOIN msno_map map USING (msno) ORDER BY map.msno_original"
        ).fetchall()
    finally:
        connection.close()

    # the id domain covers everyone, including D who has no members_v3 record
    assert set(pairs.values()) == {"A", "B", "C", "D"}
    assert types["msno_map"]["msno_original"] == "VARCHAR"
    for table in ("members", "transactions", "user_logs"):
        assert types[table]["msno"] == "BIGINT"
    assert types["members"]["registration_init_time"] == "DATE"
    assert types["members"]["gender"] == "INTEGER"
    assert types["transactions"]["transaction_date"] == "DATE"
    assert types["transactions"]["membership_expire_date"] == "DATE"
    assert types["user_logs"]["date"] == "DATE"

    by_member = {msno: (gender, registered) for msno, gender, registered in members}
    assert by_member["A"][0] == 0, "male"
    assert by_member["B"][0] == 1, "female"
    assert by_member["C"][0] == 2, "recorded NULL falls in the else bucket"
    assert by_member["D"] == (2, None), "no member record: else gender, no attributes"


def test_churn_carries_one_column_per_cutoff(built: Path) -> None:
    connection = duckdb.connect(str(built / "retyped.kkbox.duckdb"), read_only=True)
    try:
        rows = connection.execute(
            "SELECT map.msno_original, c.cutoff_0131, c.cutoff_0228, c.cutoff_0331 "
            "FROM churn c JOIN msno_map map USING (msno) ORDER BY map.msno_original"
        ).fetchall()
    finally:
        connection.close()

    assert rows == [
        ("A", 0, 1, None),
        ("B", 1, None, 2),
        ("C", None, 0, 2),
        ("D", None, 0, None),
    ]


@pytest.mark.parametrize(("tag", "cutoff"), COHORTS)
def test_cohort_database_stops_at_its_cutoff(built: Path, tag: str, cutoff: str) -> None:
    database = built / f"kaggle-cohort.cutoff-{tag}.kkbox.duckdb"
    assert _tables(database) == ["members", "msno_map", "transactions", "user_logs"], (
        "the churn table is folded into members"
    )

    connection = duckdb.connect(str(database), read_only=True)
    try:
        late_transactions = connection.execute(
            f"SELECT count(*) FROM transactions WHERE transaction_date > DATE '{cutoff}'"
        ).fetchone()[0]
        late_logs = connection.execute(
            f"SELECT count(*) FROM user_logs WHERE date > DATE '{cutoff}'"
        ).fetchone()[0]
        labels = connection.execute(
            "SELECT map.msno_original, m.churn FROM members m JOIN msno_map map USING (msno) "
            "WHERE m.churn IS NOT NULL ORDER BY map.msno_original"
        ).fetchall()
    finally:
        connection.close()

    assert (late_transactions, late_logs) == (0, 0)
    expected = {
        "0131": [("A", 0), ("B", 1)],
        "0228": [("A", 1), ("C", 0), ("D", 0)],
        # the April cohort's labels were never released: the column marks scope
        "0331": [("B", 2), ("C", 2)],
    }[tag]
    assert labels == expected


def test_the_canonical_raw_database_is_untouched(built: Path) -> None:
    assert _tables(built / "raw" / "kkbox.duckdb") == sorted(_RAW_FIXTURE)


def test_the_package_installs_no_console_script() -> None:
    manifest = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    assert "[project.scripts]" not in manifest
    assert not (PROJECT_ROOT / "src" / "kkbox" / "cli.py").exists()
    assert not (PROJECT_ROOT / "src" / "kkbox" / "__main__.py").exists()


def test_public_package_surface_is_the_chain() -> None:
    import kkbox

    assert set(kkbox.__all__) == {"FeatureEngineer", "FeatureEngineeringError", "__version__"}
    with pytest.raises(AttributeError):
        kkbox.cli  # noqa: B018
