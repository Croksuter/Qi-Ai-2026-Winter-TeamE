from __future__ import annotations

from pathlib import Path
from types import ModuleType

import duckdb
import pytest

from kkbox.config import PipelineConfig
from kkbox.pipeline import PipelineError, _assert_feature_user_grain, _load_legacy_module


@pytest.fixture(scope="module")
def feature_module() -> ModuleType:
    return _load_legacy_module(
        PipelineConfig.load(),
        "feature-engineer-for-ml.py",
        "_kkbox_test_feature_pipeline",
    )


def test_cancel_uses_previous_valid_transaction_for_log_window(
    tmp_path, feature_module: ModuleType
) -> None:
    db_path = tmp_path / "cancel-window.duckdb"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute("""
            CREATE TABLE members_merge (
                user_id BIGINT,
                last_expire_date DATE,
                last_seq_id BIGINT,
                p_tx_id BIGINT,
                pp_tx_id BIGINT,
                is_churn BIGINT,
                registration_init_time DATE
            )
        """)
        connection.execute("""
            INSERT INTO members_merge VALUES
                (1, DATE '2017-03-31', 0, 1, 0, 0, DATE '2017-04-01')
        """)
        connection.execute("""
            CREATE TABLE transactions_seq (
                user_id BIGINT,
                sequence_group_id BIGINT,
                sequence_id BIGINT,
                transaction_date DATE,
                membership_expire_date DATE,
                payment_plan_days BIGINT,
                is_cancel BIGINT,
                payment_method_id BIGINT,
                is_auto_renew BIGINT
            )
        """)
        connection.execute("""
            INSERT INTO transactions_seq VALUES
                (1, 0, 0, DATE '2017-03-01', DATE '2017-03-31', 30, 0, 41, 1),
                (1, 0, 1, DATE '2017-03-31', DATE '2017-03-31', 0, 1, 41, 0)
        """)
        connection.execute("""
            CREATE TABLE user_logs_merge (
                user_id BIGINT,
                date DATE,
                num_25 BIGINT,
                num_50 BIGINT,
                num_75 BIGINT,
                num_985 BIGINT,
                num_100 BIGINT,
                num_unq BIGINT,
                total_secs DOUBLE
            )
        """)
        connection.execute("""
            INSERT INTO user_logs_merge VALUES
                (1, DATE '2017-03-15', 1, 1, 1, 1, 1, 5, 3600)
        """)
    finally:
        connection.close()

    feature_module.create_user_last_txn(db_path=str(db_path))
    feature_module.create_user_logs_filtered(db_path=str(db_path))
    feature_module.create_members_features(db_path=str(db_path))

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        period, start = connection.execute(
            "SELECT membership_period, log_start_date FROM user_last_txn"
        ).fetchone()
        filtered_logs = connection.execute("SELECT count(*) FROM user_logs_filtered").fetchone()[0]
        registration_dur, actual_plan_months = connection.execute(
            "SELECT registration_dur, actual_plan_months FROM members_features"
        ).fetchone()
    finally:
        connection.close()

    assert period == 30
    assert str(start) == "2017-03-01"
    assert filtered_logs == 1
    assert registration_dur == 0
    assert actual_plan_months == 1


def test_log_features_use_duckdb_weekdays_and_expiration_aligned_weeks(
    tmp_path, feature_module: ModuleType
) -> None:
    db_path = tmp_path / "log-features.duckdb"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute("""
            CREATE TABLE user_last_txn (
                user_id BIGINT,
                log_start_date DATE,
                log_end_date DATE,
                membership_period BIGINT
            )
        """)
        connection.execute("""
            INSERT INTO user_last_txn VALUES
                (1, DATE '2017-01-02', DATE '2017-01-09', 7),
                (2, DATE '2017-01-01', DATE '2017-01-16', 15)
        """)
        connection.execute("""
            CREATE TABLE user_logs_filtered (
                user_id BIGINT,
                date DATE,
                num_25 BIGINT,
                num_50 BIGINT,
                num_75 BIGINT,
                num_985 BIGINT,
                num_100 BIGINT,
                num_unq BIGINT,
                total_secs DOUBLE,
                total_hours DOUBLE,
                days_before_expire BIGINT,
                membership_period BIGINT
            )
        """)
        connection.execute("""
            INSERT INTO user_logs_filtered VALUES
                (1, DATE '2017-01-02', 1, 1, 1, 1, 1, 5, 10800, 3, 7, 7),
                (1, DATE '2017-01-07', 1, 1, 1, 1, 1, 5,  3600, 1, 2, 7),
                (2, DATE '2017-01-09', 1, 1, 1, 1, 1, 5,  7200, 2, 7, 15),
                (2, DATE '2017-01-08', 1, 1, 1, 1, 1, 5, 14400, 4, 8, 15),
                (2, DATE '2017-01-15', 1, 1, 1, 1, 1, 5,  3600, 1, 1, 15)
        """)
    finally:
        connection.close()

    feature_module.create_user_logs_features(db_path=str(db_path))

    connection = duckdb.connect(str(db_path), read_only=True)
    try:
        weekday_ratio = connection.execute(
            "SELECT week_day_ratio FROM user_logs_features WHERE user_id = 1"
        ).fetchone()[0]
        week_1, week_2, max_ratio = connection.execute(
            "SELECT week_1, week_2, max_ratio FROM user_logs_features WHERE user_id = 2"
        ).fetchone()
    finally:
        connection.close()

    assert weekday_ratio == pytest.approx(0.75)
    assert week_1 == pytest.approx(3)
    assert week_2 == pytest.approx(4)
    assert max_ratio == pytest.approx(0.75)


def _create_valid_ml_features(db_path: Path, feature_module: ModuleType) -> None:
    integer_columns = {
        "user_id",
        *feature_module.BINARY_FEATURE_COLUMNS,
        "payment_method_id",
        "tx_seq_length",
    }
    expressions = []
    for column in feature_module.EXPECTED_ML_FEATURE_COLUMNS:
        value = "1::BIGINT" if column == "user_id" else "0::BIGINT"
        if column not in integer_columns:
            value = "0.0::DOUBLE"
        expressions.append(f"{value} AS {column}")

    connection = duckdb.connect(str(db_path))
    try:
        connection.execute("CREATE TABLE ml_features AS SELECT " + ", ".join(expressions))
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("mutation", "error_pattern"),
    [
        ("ALTER TABLE ml_features DROP COLUMN actual_plan_months", "schema mismatch"),
        ("UPDATE ml_features SET num_25_avg = NULL", "contains NULL values"),
        (
            "UPDATE ml_features SET total_hours_avg = CAST('NaN' AS DOUBLE)",
            "contains non-finite values",
        ),
        ("UPDATE ml_features SET last_is_cancel = 2", "last_is_cancel outside"),
        ("UPDATE ml_features SET registration_dur = -1", "registration_dur below 0"),
        ("UPDATE ml_features SET max_ratio = 2", "max_ratio outside"),
    ],
    ids=["schema", "null", "nonfinite", "binary", "negative", "ratio"],
)
def test_ml_feature_validator_rejects_contract_violations(
    tmp_path,
    feature_module: ModuleType,
    mutation: str,
    error_pattern: str,
) -> None:
    db_path = tmp_path / "validation.duckdb"
    _create_valid_ml_features(db_path, feature_module)
    feature_module.validate_ml_features(db_path=str(db_path))

    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(mutation)
    finally:
        connection.close()

    with pytest.raises(feature_module.FeatureValidationError, match=error_pattern):
        feature_module.validate_ml_features(db_path=str(db_path))


def test_feature_user_grain_rejects_duplicate_or_missing_users(tmp_path) -> None:
    db_path = tmp_path / "grain.duckdb"
    connection = duckdb.connect(str(db_path))
    try:
        connection.execute(
            "CREATE TABLE members_merge AS SELECT * FROM (VALUES (1), (2)) t(user_id)"
        )
        connection.execute(
            "CREATE TABLE broken_features AS SELECT * FROM (VALUES (1), (1)) t(user_id)"
        )
    finally:
        connection.close()

    with pytest.raises(PipelineError, match="feature user grain failed"):
        _assert_feature_user_grain(db_path, "broken_features")
