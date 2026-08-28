"""extendedFeature — ml_features widened to 59 columns.

The first study compressed the raw data into 34 engineered features because a
linear model needs scaled, complete, monotone inputs. A forest does not, so
the 12 columns it could not take come back, and the 13 sequential features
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
"""

from pathlib import Path

from kkbox import FeatureEngineer

from .common import ENGINE, WORK_DIR, reading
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
EXTENDED_BINARY_COLUMNS = BINARY_FEATURE_COLUMNS + ("gender_missing", "bd_missing", "is_free_plan")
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
    "cancel_count",
    "seq_len_mean",
    "seq_len_max",
)

# The sequence table here is the sequential database's: it holds only
# transactions on or before the cutoff by construction, which is why the
# legacy history WHERE is gone.
WIDEN_ML_FEATURES = """
CREATE OR REPLACE TABLE ml_features_extra AS
WITH tx_history AS (
    SELECT
        user_id,
        CAST(max(sequence_group_id) + 1 AS BIGINT) AS sequence_group_count,
        CAST(count(*) AS BIGINT) AS total_tx_count
    FROM seq_src.transactions_seq
    GROUP BY user_id
),
priced AS (
    SELECT
        ult.user_id,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.plan_list_price IS NOT NULL
            THEN pp.plan_list_price ELSE p.plan_list_price
        END AS plan_list_price,
        CASE
            WHEN ult.last_is_cancel = 1 AND pp.actual_amount_paid IS NOT NULL
            THEN pp.actual_amount_paid ELSE p.actual_amount_paid
        END AS actual_amount_paid
    FROM user_last_txn ult
    JOIN seq_src.transactions_seq p
        ON ult.user_id = p.user_id
        AND ult.last_seq_id = p.sequence_group_id
        AND ult.p_tx_id = p.sequence_id
    LEFT JOIN seq_src.transactions_seq pp
        ON ult.user_id = pp.user_id
        AND ult.last_seq_id = pp.sequence_group_id
        AND ult.pp_tx_id = pp.sequence_id
)
SELECT
    m.user_id,
    m.city,
    m.registered_via,
    m.gender,
    -- the retyped encoding is 0 male / 1 female / 2 else; 2 covers both a
    -- recorded NULL and a member no gender was ever recorded for
    CASE WHEN m.gender = 2 THEN 1 ELSE 0 END AS gender_missing,
    -- bd carries values from -7168 to 2016; anything outside a plausible age
    -- becomes 0 and raises its flag rather than dragging a split point with it
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN m.bd ELSE 0 END AS bd,
    CASE WHEN m.bd BETWEEN 1 AND 100 THEN 0 ELSE 1 END AS bd_missing,
    COALESCE(pr.plan_list_price, 0) AS plan_list_price,
    COALESCE(pr.actual_amount_paid, 0) AS actual_amount_paid,
    COALESCE(pr.plan_list_price, 0) - COALESCE(pr.actual_amount_paid, 0) AS discount_amount,
    CASE WHEN COALESCE(pr.plan_list_price, 0) = 0 THEN 1 ELSE 0 END AS is_free_plan,
    COALESCE(th.sequence_group_count, 0) AS sequence_group_count,
    COALESCE(th.total_tx_count, 0) AS total_tx_count
FROM members m
LEFT JOIN priced pr ON m.user_id = pr.user_id
LEFT JOIN tx_history th ON m.user_id = th.user_id;

CREATE OR REPLACE TABLE ml_features_widened AS
SELECT f.*, x.* EXCLUDE (user_id), s.* EXCLUDE (user_id)
FROM ml_features f
JOIN ml_features_extra x USING (user_id)
JOIN seq_src.seq_features s USING (user_id);

DROP TABLE ml_features;
ALTER TABLE ml_features_widened RENAME TO ml_features;
DROP TABLE IF EXISTS ml_features_extra;
"""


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
            reading(sequential_db, "seq_src", WIDEN_ML_FEATURES),
            desc="widen to 59 columns: the 12 restored plus the 13 sequential",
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
