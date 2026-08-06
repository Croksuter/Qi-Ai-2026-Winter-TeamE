"""Direct, in-place migration of the canonical KKBox ML feature process."""

from pathlib import Path

from kkbox import FeatureEngineer
from kkbox._legacy import feature_steps

data_dir = Path(__file__).resolve().parents[1] / "data"
work_db = data_dir / "work" / "kkbox.duckdb"
feature_output = data_dir / "processed" / "ml_features.migrated.parquet"

# The work database must already contain members_merge, transactions_seq, and
# user_logs_merge. Each callable writes its declared derived table; the final
# export copies ml_features rather than duplicating the whole DB.
(
    FeatureEngineer(db_path=work_db)
    .set(preserve_order=True)
    .apply(
        feature_steps.create_user_last_txn,
        requires=("members_merge", "transactions_seq"),
        produces="user_last_txn",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.create_user_membership_history,
        requires=("members_merge", "transactions_seq"),
        produces="user_membership_history",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.create_user_logs_filtered,
        requires=("user_logs_merge", "user_last_txn"),
        produces="user_logs_filtered",
    )
    .apply(
        feature_steps.create_user_logs_features,
        requires=("user_last_txn", "user_logs_filtered"),
        produces="user_logs_features",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.create_transactions_features,
        requires=("user_last_txn", "user_membership_history", "transactions_seq"),
        produces="transactions_features",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.create_members_features,
        requires=("members_merge", "transactions_seq"),
        produces="members_features",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.create_ml_features,
        requires=(
            "members_merge",
            "user_logs_features",
            "transactions_features",
            "members_features",
        ),
        produces="ml_features",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.validate_ml_features,
        requires="ml_features",
    )
    .export(feature_output)
)
