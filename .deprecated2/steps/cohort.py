"""cohortKaggle — one cut of the retyped database per competition cutoff.

Transactions and listening logs stop at the cutoff, and that cutoff's label
folds into ``members.churn``. A transaction after the cutoff is what decides
the label, so leaving them in would hand the answer to whatever trains on
this; and no other cutoff's label survives here — the churn table is consumed
and dropped, so the one label a cohort database carries is its own.

SQL ($cutoff, $label_column):

    cohort.cut-and-label.sql   truncate transactions and logs, fold the label in
    cohort.contract.sql        assert the cut happened and the label survived
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR


def build(retyped_db: Path, out_db: Path, cutoff: str, label_column: str, tag: str) -> None:
    params = {"cutoff": cutoff, "label_column": label_column}
    (
        FeatureEngineer(db_path=retyped_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.cohort.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc=f"cut the decoded database down to the {cutoff} cutoff",
        )
        .sql(
            SQL_DIR / "cohort.cut-and-label.sql",
            params=params,
            desc=f"stop the data at {cutoff} and fold the label in",
        )
        .sql(
            SQL_DIR / "cohort.contract.sql",
            params=params,
            desc="nothing past the cutoff survived the cut",
        )
        .table_summary(
            ("members", "transactions", "user_logs"),
            desc=f"the {cutoff} cohort",
        )
        .export(
            db_path=out_db,
            overwrite=True,
            desc="write the cohort database",
        )
    )
