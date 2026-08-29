"""src/main.py builds every database, from the id domain to the feature stages.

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

from steps.extended_feature import EXPECTED_EXTENDED_COLUMNS
from steps.sequential import SEQ_FEATURE_COLUMNS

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
    # The step modules must come along: ``steps.common`` derives the project
    # root from its own ``__file__``, so the real package would point the build
    # at the real data directory and rebuild it under whatever else is running.
    shutil.copytree(
        SCRIPT.parent / "steps",
        script.parent / "steps",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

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


def _query(db: Path, sql: str) -> list[tuple]:
    connection = duckdb.connect(str(db), read_only=True)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def _originals(built: Path) -> dict[int, str]:
    """The integer id -> hash mapping, which lives in msnoMap alone."""

    return dict(_query(built / "msnoMap.kkbox.duckdb", "SELECT msno, msno_original FROM msno_map"))


def test_source_is_an_orchestrator_over_the_step_modules() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    imports = sorted(
        line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
    )
    assert imports == [
        (
            "from steps import cohort, common, engineered_feature, extended_feature, "
            "msnomap, retype, sequential"
        ),
        "from steps import rawfeature as rawfeature_step",
        "import steps",
    ]
    assert "argparse" not in source
    assert "FeatureEngineer(" not in source, "every chain lives in its step module"

    # The canonical raw database is only ever attached read-only: never copied,
    # never checkpointed, so a reader holding it open cannot block the build.
    attachments = [
        line
        for sql in sorted((SCRIPT.parent / "steps").glob("*.sql"))
        for line in sql.read_text(encoding="utf-8").splitlines()
        if "ATTACH '$raw_db'" in line
    ]
    assert attachments and all("READ_ONLY" in line for line in attachments)


def test_retyped_database_decodes_without_filtering(built: Path) -> None:
    retyped = built / "retyped.kkbox.duckdb"
    assert _tables(retyped) == ["churn", "members", "transactions", "user_logs"], (
        "the hash -> id mapping lives in msnoMap alone"
    )
    originals = _originals(built)

    connection = duckdb.connect(str(retyped), read_only=True)
    try:
        types = {
            table: {row[0]: row[1] for row in connection.execute(f"DESCRIBE {table}").fetchall()}
            for table in ("members", "transactions", "user_logs")
        }
        members = connection.execute(
            "SELECT msno, gender, registration_init_time FROM members"
        ).fetchall()
    finally:
        connection.close()

    # the id domain covers everyone, including D who has no members_v3 record
    assert set(originals.values()) == {"A", "B", "C", "D"}
    for table in ("members", "transactions", "user_logs"):
        assert types[table]["msno"] == "BIGINT"
    assert types["members"]["registration_init_time"] == "DATE"
    assert types["members"]["gender"] == "INTEGER"
    assert types["transactions"]["transaction_date"] == "DATE"
    assert types["transactions"]["membership_expire_date"] == "DATE"
    assert types["user_logs"]["date"] == "DATE"

    by_member = {originals[msno]: (gender, registered) for msno, gender, registered in members}
    assert by_member["A"][0] == 0, "male"
    assert by_member["B"][0] == 1, "female"
    assert by_member["C"][0] == 2, "recorded NULL falls in the else bucket"
    assert by_member["D"] == (2, None), "no member record: else gender, no attributes"


def test_churn_carries_one_column_per_cutoff(built: Path) -> None:
    originals = _originals(built)
    rows = sorted(
        (originals[msno], *labels)
        for msno, *labels in _query(
            built / "retyped.kkbox.duckdb",
            "SELECT msno, cutoff_0131, cutoff_0228, cutoff_0331 FROM churn",
        )
    )

    assert rows == [
        ("A", 0, 1, None),
        ("B", 1, None, 2),
        ("C", None, 0, 2),
        ("D", None, 0, None),
    ]


@pytest.mark.parametrize(("tag", "cutoff"), COHORTS)
def test_cohort_database_stops_at_its_cutoff(built: Path, tag: str, cutoff: str) -> None:
    database = built / f"cutoff-{tag}.cohortKaggle.kkbox.duckdb"
    assert _tables(database) == ["members", "transactions", "user_logs"], (
        "the churn table is folded into members; no cohort carries the id mapping"
    )
    originals = _originals(built)

    connection = duckdb.connect(str(database), read_only=True)
    try:
        late_transactions = connection.execute(
            f"SELECT count(*) FROM transactions WHERE transaction_date > DATE '{cutoff}'"
        ).fetchone()[0]
        late_logs = connection.execute(
            f"SELECT count(*) FROM user_logs WHERE date > DATE '{cutoff}'"
        ).fetchone()[0]
        labels = sorted(
            (originals[msno], churn)
            for msno, churn in connection.execute(
                "SELECT msno, churn FROM members WHERE churn IS NOT NULL"
            ).fetchall()
        )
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


@pytest.mark.parametrize("tag", ["0131", "0228"])
def test_feature_stages_share_one_sequence_table(built: Path, tag: str) -> None:
    def stage(name: str) -> Path:
        return built / f"cutoff-{tag}.{name}.kkbox.duckdb"

    fingerprint = "SELECT row_count, user_count, content_sum FROM transactions_seq_fingerprint"
    assert _query(stage("engineeredFeature"), fingerprint) == _query(
        stage("sequential"), fingerprint
    )
    assert "transactions_seq" not in _tables(stage("engineeredFeature"))
    assert _tables(stage("sequential")) == [
        "members",
        "seq_features",
        "transactions_seq",
        "transactions_seq_fingerprint",
    ]

    seq_columns = [row[0] for row in _query(stage("sequential"), "DESCRIBE seq_features")]
    assert seq_columns == ["user_id", *SEQ_FEATURE_COLUMNS]
    extended_columns = [row[0] for row in _query(stage("extendedFeature"), "DESCRIBE ml_features")]
    assert extended_columns == list(EXPECTED_EXTENDED_COLUMNS)
    assert not (built / "cutoff-0331.rawfeature.kkbox.duckdb").exists(), (
        "the April cohort has no labels and stops at its cohort database"
    )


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
