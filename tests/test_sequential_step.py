"""The sequential step's SQL, on hand-built histories.

Runs the shared sequence SQL and ``sequential.build-seq-features.sql`` on an
in-memory DuckDB with five members whose histories cover every branch the
features take, then holds the result to ``SEQ_FEATURES_CONTRACT``.
"""

from __future__ import annotations

import string
from datetime import date

import duckdb
import pytest

from steps import sequential
from steps.common import SQL_DIR

SENTINEL = sequential.SEQ_SENTINEL
CUTOFF = "2017-02-28"

# (user_id, transaction_date, membership_expire_date, is_cancel)
# Every plan is 30 days at 149 paid; only the dates matter here.
TRANSACTIONS = [
    # 1: a single transaction - anchor is the first of the history
    (1, date(2017, 1, 10), date(2017, 2, 9), 0),
    # 2: three renewals inside one run, each one day before expiry
    (2, date(2017, 1, 1), date(2017, 1, 31), 0),
    (2, date(2017, 1, 30), date(2017, 3, 2), 0),
    (2, date(2017, 3, 1), date(2017, 4, 1), 0),
    # 3: a run of two, a churn gap, then a run of two - the anchor in the second
    (3, date(2016, 6, 1), date(2016, 7, 1), 0),
    (3, date(2016, 6, 30), date(2016, 7, 31), 0),
    (3, date(2016, 10, 15), date(2016, 11, 14), 0),
    (3, date(2016, 11, 13), date(2016, 12, 14), 0),
    # 4: a cancel as anchor; it falls back to the renewal it cancelled
    (4, date(2017, 1, 1), date(2017, 1, 31), 0),
    (4, date(2017, 1, 25), date(2017, 3, 2), 0),
    (4, date(2017, 2, 10), date(2017, 2, 15), 1),
    # 5: a cancel as anchor whose fallback is the first transaction
    (5, date(2017, 1, 1), date(2017, 1, 31), 0),
    (5, date(2017, 1, 20), date(2017, 1, 25), 1),
]

# (user_id, last_seq_id, p_tx_id, pp_tx_id): the anchor is the last row of
# the history and pp the row before it in the same run, as engineeredFeature
# pins them.
MEMBERS = [
    (1, 0, 0, None),
    (2, 0, 2, 1),
    (3, 1, 1, 0),
    (4, 0, 2, 1),
    (5, 0, 1, 0),
]


def render(name: str, **params: object) -> str:
    text = (SQL_DIR / name).read_text(encoding="utf-8")
    return string.Template(text).substitute({k: str(v) for k, v in params.items()})


@pytest.fixture
def features() -> dict[int, dict[str, object]]:
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE transactions (
            user_id BIGINT, payment_method_id BIGINT, payment_plan_days BIGINT,
            plan_list_price BIGINT, actual_amount_paid BIGINT, is_auto_renew BIGINT,
            transaction_date DATE, membership_expire_date DATE, is_cancel BIGINT
        )
        """
    )
    con.executemany(
        "INSERT INTO transactions VALUES (?, 41, 30, 149, 149, 1, ?, ?, ?)", TRANSACTIONS
    )
    con.execute(
        "CREATE TABLE members (user_id BIGINT, last_seq_id BIGINT, p_tx_id BIGINT, pp_tx_id BIGINT)"
    )
    con.executemany("INSERT INTO members VALUES (?, ?, ?, ?)", MEMBERS)
    con.execute(render("common.create-transactions-seq.sql", data_end=CUTOFF))
    con.execute(render("common.add-actual-plan-days.sql"))
    con.execute(render("common.add-plan-days-diff.sql"))
    con.execute(render("sequential.build-seq-features.sql", sentinel=SENTINEL))
    con.execute(sequential.SEQ_FEATURES_CONTRACT)
    columns = [d[0] for d in con.execute("SELECT * FROM seq_features LIMIT 0").description]
    rows = con.execute("SELECT * FROM seq_features ORDER BY user_id").fetchall()
    con.close()
    return {row[0]: dict(zip(columns, row, strict=True)) for row in rows}


def test_schema_is_the_declared_column_list(features: dict[int, dict[str, object]]) -> None:
    assert tuple(features[1]) == ("user_id", *sequential.SEQ_FEATURE_COLUMNS)
    assert len(features) == 5


def test_single_transaction_member_is_all_sentinels(features: dict[int, dict[str, object]]) -> None:
    f = features[1]
    assert f["has_prior_txn"] == 0
    assert f["last_before_txn_term_days"] == SENTINEL
    assert f["last_before_expire_term_days"] == SENTINEL
    # paid minus granted is real on a first transaction: 30 paid, 30 granted
    assert f["last_plan_days_diff"] == 0
    assert f["renewal_count"] == 0
    assert all(
        f[c] == SENTINEL
        for c in (
            "txn_term_mean_days",
            "txn_term_max_days",
            "expire_term_mean_days",
            "expire_term_max_days",
        )
    )
    assert f["resubscribe_gap_max_days"] == 0
    assert f["cancel_count"] == 0
    assert (f["seq_len_mean"], f["seq_len_max"]) == (0, 0)


def test_in_run_renewals_are_the_rhythm(features: dict[int, dict[str, object]]) -> None:
    f = features[2]
    assert f["has_prior_txn"] == 1
    assert f["last_before_txn_term_days"] == 30
    # a genuine -1: renewed one day before expiry, not the legacy sentinel
    assert f["last_before_expire_term_days"] == -1
    assert f["renewal_count"] == 2
    assert f["txn_term_mean_days"] == pytest.approx(29.5)
    assert f["txn_term_max_days"] == 30
    assert f["expire_term_mean_days"] == pytest.approx(-1)
    assert f["expire_term_max_days"] == -1
    assert f["resubscribe_gap_max_days"] == 0
    assert (f["seq_len_mean"], f["seq_len_max"]) == (0, 0)


def test_churn_gap_and_ended_run_are_separate_from_the_rhythm(
    features: dict[int, dict[str, object]],
) -> None:
    f = features[3]
    # the re-subscription (107 days after the last transaction, 76 after the
    # expiry) is a gap, not a renewal term
    assert f["renewal_count"] == 2
    assert f["txn_term_max_days"] == 29
    assert f["expire_term_max_days"] == -1
    assert f["resubscribe_gap_max_days"] == 76
    # only the run that ended counts; the current run of two is censored
    assert (f["seq_len_mean"], f["seq_len_max"]) == (2, 2)
    assert f["cancel_count"] == 0


def test_cancel_anchor_falls_back_to_the_transaction_it_cancelled(
    features: dict[int, dict[str, object]],
) -> None:
    f = features[4]
    # the anchor is the cancel on 02-10; last_* read the 01-25 renewal instead
    assert f["has_prior_txn"] == 1
    assert f["last_before_txn_term_days"] == 24
    assert f["last_before_expire_term_days"] == -6
    assert f["last_plan_days_diff"] == 0
    # the cancel contributes to cancel_count and nowhere else
    assert f["cancel_count"] == 1
    assert f["renewal_count"] == 1
    assert f["txn_term_mean_days"] == pytest.approx(24)
    assert (f["plan_days_diff_min"], f["plan_days_diff_max"]) == (0, 0)


def test_cancel_fallback_onto_the_first_transaction_is_a_sentinel(
    features: dict[int, dict[str, object]],
) -> None:
    f = features[5]
    assert f["has_prior_txn"] == 0
    assert f["last_before_txn_term_days"] == SENTINEL
    assert f["last_before_expire_term_days"] == SENTINEL
    assert f["cancel_count"] == 1
    assert f["renewal_count"] == 0
    assert f["txn_term_mean_days"] == SENTINEL


def test_contract_rejects_a_flag_that_disagrees_with_its_sentinel() -> None:
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE transactions (
            user_id BIGINT, payment_method_id BIGINT, payment_plan_days BIGINT,
            plan_list_price BIGINT, actual_amount_paid BIGINT, is_auto_renew BIGINT,
            transaction_date DATE, membership_expire_date DATE, is_cancel BIGINT
        )
        """
    )
    con.executemany(
        "INSERT INTO transactions VALUES (?, 41, 30, 149, 149, 1, ?, ?, ?)", TRANSACTIONS
    )
    con.execute(
        "CREATE TABLE members (user_id BIGINT, last_seq_id BIGINT, p_tx_id BIGINT, pp_tx_id BIGINT)"
    )
    con.executemany("INSERT INTO members VALUES (?, ?, ?, ?)", MEMBERS)
    con.execute(render("common.create-transactions-seq.sql", data_end=CUTOFF))
    con.execute(render("common.add-actual-plan-days.sql"))
    con.execute(render("common.add-plan-days-diff.sql"))
    con.execute(render("sequential.build-seq-features.sql", sentinel=SENTINEL))
    con.execute("UPDATE seq_features SET has_prior_txn = 1 WHERE user_id = 1")
    with pytest.raises(duckdb.Error, match="seq_features value contract failed.*has_prior_txn = 0"):
        con.execute(sequential.SEQ_FEATURES_CONTRACT)
    con.close()
