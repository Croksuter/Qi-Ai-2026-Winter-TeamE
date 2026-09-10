"""extendedFeature — ml_features widened to 62 columns.

The first study compressed the raw data into 34 engineered features because a
linear model needs scaled, complete, monotone inputs. A forest does not, so
the 12 columns it could not take come back, and the 16 sequential features
join them from the sequential database, attached read-only. Everything is read
from the history side of the cutoff only, and the anchor's own price falls
back through a cancel exactly as the legacy payment features do.

Restored columns, for reference:

    registered_via       registration channel
    city                 city code
    bd / bd_missing      age; anything outside 1..100 becomes 0 plus a flag
    gender / gender_missing   2 is the retyped "not recorded male/female" bucket
    plan_list_price      list price of the anchored plan
    is_free_plan         the 0-price case as its own flag
    actual_amount_paid   what was actually charged
    discount_amount      list price minus charged (negative on overpay)
    sequence_group_count subscription runs so far
    total_tx_count       transactions so far, across every run

Only ``ml_features`` differs from the engineeredFeature database — no rows are
added or removed, and every other table is carried through unchanged.

SQL: ``extended_feature.widen-ml-features.sql`` ($sequential_db).
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, SQL_DIR, WORK_DIR
from .engineered_feature import (
    BINARY_FEATURE_COLUMNS,
    EXPECTED_ML_FEATURE_COLUMNS,
    MEMBERSHIP_MONTHS_CHECK,
    NONNEGATIVE_FEATURE_COLUMNS,
    value_contract_sql,
)
from .sequential import SEQ_FEATURE_COLUMNS

EXTENDED_ONLY_COLUMNS = (
    "city",
    "registered_via",
    "gender",
    "gender_missing",
    "bd",
    "bd_missing",
    "plan_list_price",
    "actual_amount_paid",
    "discount_amount",
    "is_free_plan",
    "sequence_group_count",
    "total_tx_count",
)
EXPECTED_EXTENDED_COLUMNS = (
    EXPECTED_ML_FEATURE_COLUMNS + EXTENDED_ONLY_COLUMNS + SEQ_FEATURE_COLUMNS
)
EXTENDED_BINARY_COLUMNS = BINARY_FEATURE_COLUMNS + (
    "gender_missing",
    "bd_missing",
    "is_free_plan",
    "has_prior_txn",
)
# gender is 0/1/2 under the retyped encoding, so it joins the non-negative set;
# discount_amount may be negative when a member overpays, so it does not, and
# neither do the sequential term and diff columns — their ranges are held by
# the sequential step's own contract before they ever reach this table.
EXTENDED_NONNEGATIVE_COLUMNS = NONNEGATIVE_FEATURE_COLUMNS + (
    "city",
    "registered_via",
    "gender",
    "bd",
    "plan_list_price",
    "actual_amount_paid",
    "sequence_group_count",
    "total_tx_count",
    "renewal_count",
    "resubscribe_gap_max_days",
    "cancel_count",
    "seq_len_mean",
    "seq_len_max",
)


def build(engineered_db: Path, sequential_db: Path, out_db: Path, parquet: Path, tag: str) -> None:
    (
        FeatureEngineer(db_path=engineered_db)
        .set(
            temp_db_path=WORK_DIR / f"cutoff-{tag}.extendedFeature.build.duckdb",
            overwrite=True,
            baseline=False,
            **ENGINE,
            desc=f"widen the cutoff-{tag} engineered features",
        )
        .sql(
            SQL_DIR / "extended_feature.widen-ml-features.sql",
            params={"sequential_db": sequential_db},
            desc="widen to 62 columns: the 12 restored plus the 16 sequential",
        )
        .expect(
            "ml_features",
            columns=len(EXPECTED_EXTENDED_COLUMNS),
            nulls=0,
            key="user_id",
            reference_table="members",
        )
        .sql(
            value_contract_sql(
                columns=EXPECTED_EXTENDED_COLUMNS,
                binaries=EXTENDED_BINARY_COLUMNS,
                nonnegatives=EXTENDED_NONNEGATIVE_COLUMNS,
                extra_checks=(MEMBERSHIP_MONTHS_CHECK.format(table="ml_features"),),
            ),
            desc="hold the extended table to the same contract with its own schema",
        )
        .table_summary(("ml_features",), desc="the extended feature table")
        .export(
            parquet,
            table="ml_features",
            overwrite=True,
            desc="write the extended feature table for training",
        )
        .export(
            db_path=out_db,
            overwrite=True,
            desc="write the extended database out; the build copy goes away with the chain",
        )
    )
