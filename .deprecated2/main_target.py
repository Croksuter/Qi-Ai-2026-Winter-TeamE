"""Direct fluent preparation from the canonical KKBox raw DuckDB."""

from pathlib import Path

from kkbox import FeatureEngineer

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
WORK_DIR = DATA_DIR / "work"

(
    FeatureEngineer(db_path=RAW_DIR / "kkbox.duckdb")
    .set(
        temp_db_path=WORK_DIR / "kkbox.tmp.duckdb",
        overwrite=True,
        preserve_order=True,
        threads=8,
        desc="work on a disposable copy of the canonical raw database",
        memory_limit="4GB",
    )
    .concat_tables(
        ("train", "train_v2"),
        "train",
        key="msno",
        prefer="last",
        remove_src=True,
        overwrite=True,
        desc="March labels supersede February labels for the same member",
    )
    .concat_tables(
        ("transactions", "transactions_v2"),
        "transactions",
        remove_src=True,
        overwrite=True,
        desc="stack both transaction snapshots",
    )
    .concat_tables(
        ("user_logs", "user_logs_v2"),
        "user_logs",
        remove_src=True,
        overwrite=True,
        desc="stack both listening-log snapshots",
    )
    .concat_tables(
        ("members_v3",),
        "members",
        remove_src=True,
        overwrite=True,
        desc="adopt the canonical member table name",
    )
    .summary()
    .table_summary(("members",))
)
