"""Direct fluent preparation from the canonical KKBox raw DuckDB."""

from pathlib import Path

from kkbox import FeatureEngineer

data_dir = Path(__file__).resolve().parents[1] / "data"
raw_dir = data_dir / "raw"
work_dir = data_dir / "work"
merged_tables = (
    "train",
    "transactions",
    "user_logs",
    "members",
)
encoded_date = "CASE WHEN {col} = 0 THEN NULL ELSE strptime({col}::VARCHAR, '%Y%m%d')::DATE END"

(
    FeatureEngineer(db_path=raw_dir / "kkbox.duckdb")
    .set(
        temp_db_path=work_dir / "kkbox.tmp.duckdb",
        overwrite=True,
        preserve_order=True,
        threads=8,
        desc="work on a disposable copy of the canonical raw database",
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
    # .create_unique_id(
    #     [(table, "msno") for table in merged_tables],
    #     id_map="user_id_map",
    #     id_col="user_id",
    #     overwrite_id_map=True,
    #     overwrite_id_col=True,
    #     remove_src_col=True,
    #     id_type=int,
    #     desc="replace the hashed msno with a dense integer key",
    # )
    # .intersect_tables(
    #     merged_tables,
    #     on="user_id",
    #     desc="keep only members present in every source",
    # )
    # .columns(
    #     ("members",),
    #     cols=("gender",),
    #     expr="CASE WHEN {col} IS NULL THEN -1 WHEN {col} = 'male' THEN 0 ELSE 1 END",
    #     desc="encode gender, with -1 for unknown",
    # )
    # .columns(
    #     ("transactions", "user_logs", "members"),
    #     cols=("transaction_date", "membership_expire_date", "date", "registration_init_time"),
    #     expr=encoded_date,
    #     desc="decode YYYYMMDD integers, treating 0 as missing",
    # )
    # .sql("DROP TABLE IF EXISTS sample_submission_zero")
    # .sql("DROP TABLE IF EXISTS sample_submission_v2")
    .summary()
    .table_summary(("members",))
    # .export(db_path=work_dir / "kkbox.merged.duckdb", overwrite=True)
)
