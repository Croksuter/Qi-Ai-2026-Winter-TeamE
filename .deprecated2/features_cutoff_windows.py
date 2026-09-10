"""Cutoff-aligned window features, paper A's way, as a research side table.

Paper A (Li et al., WSDM Cup 2018) anchors nothing: every window is counted
back from the cutoff and is therefore always fully observed. Its top gains
are auto-renew and cancel ratios over those windows. Our canonical features
are anchored on each member's expiry and censored at the cutoff
(docs/feature-attribution.md §2). To put the two designs on one cohort
without touching the canonical export, this script reads the engineered
database (transactions and logs already cut at the cutoff, members already
the final cohort) and writes a side parquet keyed by user_id:

    windows   entire | m1 (30 d) | d7 | d7_28 | w4_8 (28-56 d) | w8_m5 (56-150 d)
    per window, transactions   txn_count, auto_renew_ratio, cancel_ratio
    per window, listening      active_days, total_hours, num_unq
    plus                       days_since_last_txn, days_since_last_log,
                               days_to_last_expiry (expiry - cutoff, can be <= 0)

Ratios are NULL when the window holds no transaction; XGBoost reads NULL as
missing. Output: data/processed/cutoff-<tag>.cutoffWindows.parquet.

    python src/features_cutoff_windows.py
"""

from __future__ import annotations

import time

import duckdb

from steps.common import DATA_DIR, ENGINE
from train_baseline import PROCESSED_DIR

CUTOFFS = {"0131": "2017-01-31", "0228": "2017-02-28"}
WINDOWS = {
    "entire": (100000, 0),
    "m1": (30, 0),
    "d7": (7, 0),
    "d7_28": (28, 7),
    "w4_8": (56, 28),
    "w8_m5": (150, 56),
}


def window_sql(cutoff: str) -> str:
    txn_parts, log_parts = [], []
    for name, (start, end) in WINDOWS.items():
        cond = f"transaction_date > DATE '{cutoff}' - INTERVAL {start} DAY AND transaction_date <= DATE '{cutoff}' - INTERVAL {end} DAY"
        txn_parts.append(
            f"count(*) FILTER (WHERE {cond}) AS txn_count_{name}, "
            f"avg(is_auto_renew) FILTER (WHERE {cond}) AS auto_renew_ratio_{name}, "
            f"avg(is_cancel) FILTER (WHERE {cond}) AS cancel_ratio_{name}"
        )
        lcond = f"date > DATE '{cutoff}' - INTERVAL {start} DAY AND date <= DATE '{cutoff}' - INTERVAL {end} DAY"
        log_parts.append(
            f"count(*) FILTER (WHERE {lcond}) AS active_days_{name}, "
            f"coalesce(sum(total_hours) FILTER (WHERE {lcond}), 0) AS total_hours_{name}, "
            f"coalesce(sum(num_unq) FILTER (WHERE {lcond}), 0) AS num_unq_{name}"
        )
    return f"""
    WITH t AS (
        SELECT user_id, {", ".join(txn_parts)},
               CAST(DATE '{cutoff}' - max(transaction_date) AS INTEGER) AS days_since_last_txn,
               CAST(max(membership_expire_date) - DATE '{cutoff}' AS INTEGER) AS days_to_last_expiry
        FROM transactions GROUP BY user_id
    ),
    l AS (
        SELECT user_id, {", ".join(log_parts)},
               CAST(DATE '{cutoff}' - max(date) AS INTEGER) AS days_since_last_log
        FROM user_logs GROUP BY user_id
    )
    SELECT m.user_id, t.* EXCLUDE (user_id), l.* EXCLUDE (user_id)
    FROM members m
    LEFT JOIN t USING (user_id)
    LEFT JOIN l USING (user_id)
    ORDER BY m.user_id
    """


def build(tag: str) -> None:
    started = time.perf_counter()
    con = duckdb.connect(
        str(DATA_DIR / f"cutoff-{tag}.engineeredFeature.kkbox.duckdb"), read_only=True
    )
    con.execute(
        f"SET threads = {ENGINE['threads']}; SET memory_limit = '{ENGINE['memory_limit']}';"
    )
    out = PROCESSED_DIR / f"cutoff-{tag}.cutoffWindows.parquet"
    con.execute(f"COPY ({window_sql(CUTOFFS[tag])}) TO '{out}' (FORMAT PARQUET)")
    rows, cols = con.execute(
        f"SELECT count(*), (SELECT count(*) FROM (DESCRIBE SELECT * FROM '{out}')) FROM '{out}'"
    ).fetchone()
    con.close()
    print(
        f"[{tag}] {rows:,} members x {cols} columns -> {out.name} ({time.perf_counter() - started:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    for tag in CUTOFFS:
        build(tag)
    print("DONE", flush=True)
