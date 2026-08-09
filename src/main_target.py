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

(
    FeatureEngineer(db_path=raw_dir / "kkbox.duckdb")
    .set(
        temp_db_path=work_dir / "kkbox.tmp.duckdb",
        preserve_order=True,
        overwrite=True,
    )
    .summary()
    .concat_tables(
        ("train", "train_v2"),
        "train",
        key="msno",
        prefer="last",
        remove_src=True,
        overwrite=True,
    )
    .concat_tables(
        ("transactions", "transactions_v2"),
        "transactions",
        remove_src=True,
        overwrite=True,
    )
    .concat_tables(
        ("user_logs", "user_logs_v2"),
        "user_logs",
        remove_src=True,
        overwrite=True,
    )
    .concat_tables(
        ("members_v3",),
        "members",
        remove_src=True,
        overwrite=True,
    )
    # .create_unique_id(
    #     [(table, "msno") for table in merged_tables],
    #     id_map="user_id_map",
    #     overwrite_id_map=True,
    #     id_col="user_id",
    #     remove_src_col=True,
    #     overwrite_id_col=True,
    #     id_type=int,
    # )
    # .intersect_tables(
    #     merged_tables,
    #     on="user_id",
    #     remove_non_intersected=True,
    # )
    # .map(
    #     tables=("members",),
    #     cols=("gender",),
    #     func=lambda gender: -1 if gender is None else (0 if gender == "male" else 1),
    #     return_types=("BIGINT",),
    # )
    # .format_datetime(
    #     tables=("transactions",),
    #     cols=("transaction_date", "membership_expire_date"),
    #     format="%Y%m%d",
    # )
    # .format_datetime(
    #     tables=("user_logs",),
    #     cols=("date",),
    #     format="%Y%m%d",
    # )
    # .format_datetime(
    #     tables=("members",),
    #     cols=("registration_init_time",),
    #     format="%Y%m%d",
    # )
    # .sql("DROP TABLE IF EXISTS sample_submission_zero")
    # .sql("DROP TABLE IF EXISTS sample_submission_v2")
    .summary()
    .table_summary(("members",))
    # .export(db_path=work_dir / "kkbox.merged.duckdb", overwrite=True)
)
