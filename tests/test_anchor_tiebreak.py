"""The anchor's same-day tie-break is the Kaggle labeller's, quirk included.

``data/raw/WSDMChurnLabeller.scala`` (``calculateLastday``, lines 101-133)
orders one member's history-side transactions by date, then - on the same day
- by ``plan_list_price || payment_plan_days || payment_method_id`` compared as
a *string*, then within one plan signature by cancel-after-renewal, later
expiry among renewals, earlier expiry among cancels, and takes the last row.
``engineered_feature.anchor-from-history.sql`` must pick the same row, because
that row's expiry is what the label was computed from. These cases pin every
branch, including the string comparison that a reviewer took for a bug.
"""

from __future__ import annotations

import string
from datetime import date

import duckdb

from steps.common import SQL_DIR

CUTOFF = "2017-02-28"

# (user_id, sequence_group_id, sequence_id, transaction_date, expire,
#  is_cancel, plan_list_price, payment_plan_days, payment_method_id)
ROWS = [
    # 1: later date wins regardless of anything else
    (1, 0, 0, date(2017, 2, 1), date(2017, 3, 3), 0, 149, 30, 41),
    (1, 0, 1, date(2017, 2, 20), date(2017, 3, 22), 0, 149, 30, 41),
    # 2: same day, different plans - the smaller plan_sig *string* wins.
    #    "1490304" (149,30,4) < "1493041" (149,30,41): the cheaper-looking
    #    string is the 149/30/4 row even though 4 < 41 numerically too; and
    #    "9930041" > "1493041", so the 99-price row loses by its first digit.
    (2, 0, 0, date(2017, 2, 20), date(2017, 3, 5), 0, 149, 30, 41),
    (2, 0, 1, date(2017, 2, 20), date(2017, 3, 22), 0, 99, 30, 41),
    (2, 0, 2, date(2017, 2, 20), date(2017, 3, 12), 0, 149, 30, 4),
    # 3: same day, same plan, renewal + cancel - the cancel wins
    (3, 0, 0, date(2017, 2, 20), date(2017, 3, 22), 0, 149, 30, 41),
    (3, 0, 1, date(2017, 2, 20), date(2017, 3, 2), 1, 149, 30, 41),
    # 4: same day, same plan, two renewals - the later expiry wins
    (4, 0, 0, date(2017, 2, 20), date(2017, 3, 5), 0, 149, 30, 41),
    (4, 0, 1, date(2017, 2, 20), date(2017, 3, 22), 0, 149, 30, 41),
    # 5: same day, same plan, two cancels - the earlier expiry wins
    (5, 0, 0, date(2017, 2, 20), date(2017, 3, 22), 1, 149, 30, 41),
    (5, 0, 1, date(2017, 2, 20), date(2017, 3, 2), 1, 149, 30, 41),
    # 6: a transaction after the cutoff is invisible to the anchor
    (6, 0, 0, date(2017, 2, 10), date(2017, 3, 12), 0, 149, 30, 41),
    (6, 0, 1, date(2017, 3, 10), date(2017, 4, 9), 0, 149, 30, 41),
]

EXPECTED_ANCHOR = {
    1: (0, 1, date(2017, 3, 22)),
    2: (0, 2, date(2017, 3, 12)),
    3: (0, 1, date(2017, 3, 2)),
    4: (0, 1, date(2017, 3, 22)),
    5: (0, 1, date(2017, 3, 2)),
    6: (0, 0, date(2017, 3, 12)),
}


def labeller_last_expiry(rows: list[tuple]) -> date:
    """A literal port of calculateLastday's comparator, as the oracle."""

    def before(x: tuple, y: tuple) -> bool:
        _, _, _, xd, xe, xc, xp, xdays, xm = x
        _, _, _, yd, ye, yc, yp, ydays, ym = y
        if xd != yd:
            return xd < yd
        xs, ys = f"{xp}{xdays}{xm}", f"{yp}{ydays}{ym}"
        if xs != ys:
            return xs > ys
        if xc == 1 and yc == 1:
            return xe > ye
        if xc == 0 and yc == 0:
            return xe < ye
        return xc < yc

    ordered = list(rows)
    # insertion sort with the labeller's strict-weak comparator
    for i in range(1, len(ordered)):
        j = i
        while j > 0 and before(ordered[j], ordered[j - 1]):
            ordered[j], ordered[j - 1] = ordered[j - 1], ordered[j]
            j -= 1
    return ordered[-1][4]


def test_anchor_sql_matches_the_labeller_on_every_tie_break() -> None:
    con = duckdb.connect()
    con.execute(
        """
        CREATE TABLE transactions_seq (
            user_id BIGINT, sequence_group_id BIGINT, sequence_id BIGINT,
            transaction_date DATE, membership_expire_date DATE, is_cancel BIGINT,
            plan_list_price BIGINT, payment_plan_days BIGINT, payment_method_id BIGINT
        )
        """
    )
    con.executemany("INSERT INTO transactions_seq VALUES (?,?,?,?,?,?,?,?,?)", ROWS)
    con.execute("CREATE TABLE members AS SELECT DISTINCT user_id FROM transactions_seq")
    sql = (SQL_DIR / "engineered_feature.anchor-from-history.sql").read_text(encoding="utf-8")
    con.execute(string.Template(sql).substitute(cutoff=CUTOFF))
    anchors = {
        row[0]: (row[1], row[2], row[3])
        for row in con.execute(
            "SELECT user_id, last_seq_id, p_tx_id, last_expire_date FROM members ORDER BY 1"
        ).fetchall()
    }
    assert anchors == EXPECTED_ANCHOR

    for user_id, (_, _, expiry) in EXPECTED_ANCHOR.items():
        history = [r for r in ROWS if r[0] == user_id and r[3] <= date(2017, 2, 28)]
        assert labeller_last_expiry(history) == expiry, user_id
