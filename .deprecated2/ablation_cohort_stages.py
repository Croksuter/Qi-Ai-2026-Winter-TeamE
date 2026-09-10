"""Model performance at every stage of cohort extraction and cleaning.

The canonical pipeline removes members in three layers - observed-value
checks (rawfeature), derived-value checks (engineeredFeature) and the anchor
landing in the target month - and only then computes features, so nobody the
filters removed ever has a feature row. This script builds the same 62
features for the whole labelled cohort with every filter turned into a flag
(``exclusion_reasons(user_id, reason)``), then trains the naive baselines on
cumulative member subsets:

    S0  labelled cohort with a transaction before the cutoff (features exist)
    S1  minus the observed-value exclusions       (rawfeature)
    S2  minus the derived-value exclusions        (engineeredFeature)
    S3  minus anchors outside the target month    == the canonical cohort

Two kinds of member can carry no features at all and are dropped from S0
with their reason recorded: no transaction on or before the cutoff, and no
anchor. The exclusion subqueries are read from the canonical step modules
verbatim, so the flags cannot drift from the filters.

Each stage is evaluated two ways on the February cohort: on the same stage's
members (what a study that stopped cleaning there would have reported) and
on the canonical S3 members (a fixed test set, so only the training data
moves). Metrics: ROC-AUC, PR-AUC and recall at precision 0.5.

Outputs:

    data/ablation/cutoff-<tag>.ml_features.parquet      62 features, every member
    data/ablation/cutoff-<tag>.exclusion_reasons.parquet
    data/processed/ablation-cohort-stages.json

Value contracts are not enforced here - the point is to keep the rows the
contracts would reject - and NaN features (a NULL registration date, a
listening total outside [0, 86400]) reach the models: the regression imputes
the median, the forest handles them natively.

Every (stage, model) result is written to the JSON as soon as it exists and
skipped on the next run, so a crash or an interrupt costs one fit, not the
whole matrix; pass stage names to run a subset:

    python src/ablation_cohort_stages.py
    python src/ablation_cohort_stages.py S0_labelled S1_observed_clean
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from kkbox import FeatureEngineer
from provenance import provenance
from steps import engineered_feature, rawfeature
from steps.common import DATA_DIR, ENGINE, SQL_DIR, WORK_DIR, exclude_users_sql
from steps.sequential import SEQ_SENTINEL
from train_baseline import KEY, PROCESSED_DIR, RF_TREES, TARGET, logistic_regression

ABLATION_DIR = DATA_DIR / "ablation"
COHORTS = (
    ("2017-01-31", "2017-02-01", "2017-02-28", "0131"),
    ("2017-02-28", "2017-03-01", "2017-03-31", "0228"),
)
TABLES = ("transactions", "user_logs", "members")
SEQ_TABLES = (*TABLES, "transactions_seq")

STAGES = {
    "S0_labelled": (),
    "S1_observed_clean": (
        "no_logs_before_cutoff",
        "undescribed_member",
        "duplicate_transactions",
        "null_total_secs",
        "out_of_range_expiry",
    ),
    "S2_derived_clean": (
        "out_of_range_plan_days",
        "cancel_before_prev_txn",
        "cancel_before_prev_prev_expire",
        "consecutive_cancels",
    ),
    "S3_anchor_in_target_month": ("anchor_outside_target_month",),
}


def code_digest() -> str:
    """Everything the ablation build depends on: this file, the SQL it renders, the
    step modules whose exclusion programs it parses. Changes anywhere here mean the
    cached parquets and any stored results are stale."""

    hasher = hashlib.sha256()
    here = Path(__file__)
    for path in sorted(
        [
            here,
            *SQL_DIR.glob("*.sql"),
            SQL_DIR / "rawfeature.py",
            SQL_DIR / "engineered_feature.py",
            SQL_DIR / "common.py",
            SQL_DIR / "sequential.py",
        ]
    ):
        hasher.update(path.name.encode())
        hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


def cached(path: Path) -> bool:
    sidecar = path.with_name(path.name + ".hash")
    return (
        path.exists()
        and sidecar.exists()
        and sidecar.read_text(encoding="utf-8").strip() == code_digest()
    )


def stamp(path: Path) -> None:
    path.with_name(path.name + ".hash").write_text(code_digest(), encoding="utf-8")


def subquery_of(exclusion_program: str) -> str:
    """The user-selecting subquery inside a canonical ``exclude_users_sql`` program."""

    head = exclusion_program.split(";\n", 1)[0]
    assert head.startswith("CREATE OR REPLACE TABLE ")
    return head.split(" AS ", 1)[1]


def flag_sql(reason: str, subquery: str) -> str:
    return (
        f"INSERT INTO exclusion_reasons "
        f"SELECT DISTINCT user_id, '{reason}' FROM ({subquery}) AS flagged;"
    )


def widen_in_place_sql() -> str:
    """The extendedFeature widen, reading seq_features from this database."""

    text = (SQL_DIR / "extended_feature.widen-ml-features.sql").read_text(encoding="utf-8")
    kept = [line for line in text.splitlines() if not line.startswith(("ATTACH ", "DETACH "))]
    # members whose whole history is cancels have no non-cancel row and so no
    # seq_features row; canonical never meets them, here they keep their 34
    # columns and take NaN for the 16 sequential ones
    return (
        "\n".join(kept)
        .replace("seq_src.", "")
        .replace("JOIN seq_features s USING (user_id)", "LEFT JOIN seq_features s USING (user_id)")
    )


def build(
    cutoff: str,
    target_start: str,
    target_end: str,
    tag: str,
    cohort_db: Path | None = None,
    out_prefix: str = "cutoff",
) -> None:
    """Flag-not-delete feature build. ``cohort_db``/``out_prefix`` let a research
    variant (e.g. the full-Kaggle cohort of src/full_kaggle_cohort.py) reuse the
    exact same chain on another cohort database without touching these outputs."""

    cohort_db = cohort_db or DATA_DIR / f"cutoff-{tag}.cohortKaggle.kkbox.duckdb"
    no_transactions = "SELECT user_id FROM members EXCEPT SELECT DISTINCT user_id FROM transactions"
    no_anchor = "SELECT user_id FROM members WHERE last_expire_date IS NULL"
    (
        FeatureEngineer(db_path=cohort_db)
        .set(
            temp_db_path=WORK_DIR / f"{out_prefix}-{tag}.ablation.build.duckdb",
            overwrite=True,
            baseline=False,
            # column profiling on 100M log rows at every one of 35 steps is
            # what made the first attempt take half an hour per cutoff
            profile_columns=False,
            **ENGINE,
            desc=f"the whole {cutoff} labelled cohort, every filter a flag",
        )
        .sql(SQL_DIR / "rawfeature.filter-to-labelled-cohort.sql", desc="the labelled cohort")
        .sql(SQL_DIR / "rawfeature.rename-to-legacy.sql", desc="legacy names")
        .sql(
            "CREATE OR REPLACE TABLE exclusion_reasons (user_id BIGINT, reason VARCHAR);",
            desc="one row per member and filter that would have removed them",
        )
        # ---- observed-value checks, flagged ------------------------------
        .sql(
            flag_sql(
                "no_logs_before_cutoff",
                "SELECT user_id FROM members EXCEPT SELECT DISTINCT user_id FROM user_logs",
            ),
            desc="flag members with no listening log before the cutoff",
        )
        .sql(
            flag_sql("no_transactions_before_cutoff", no_transactions)
            + exclude_users_sql(no_transactions, TABLES, temp_table="_no_transactions_temp"),
            desc="members with no transaction before the cutoff have no feature to compute",
        )
        .sql(
            flag_sql("undescribed_member", subquery_of(rawfeature.EXCLUDE_UNDESCRIBED_MEMBERS)),
            desc="flag members members_v3 never described",
        )
        .sql(
            flag_sql(
                "duplicate_transactions", subquery_of(rawfeature.EXCLUDE_DUPLICATE_TRANSACTIONS)
            ),
            desc="flag two non-cancel transactions on one day",
        )
        .sql(SQL_DIR / "rawfeature.nullify-total-secs.sql", desc="corrupt listening totals to NULL")
        .sql(
            flag_sql("null_total_secs", subquery_of(rawfeature.EXCLUDE_NULL_TOTAL_SECS)),
            desc="flag members carrying an unusable listening total",
        )
        .sql(
            flag_sql("out_of_range_expiry", subquery_of(rawfeature.EXCLUDE_OUT_OF_RANGE_EXPIRY)),
            desc="flag expiries outside 2015-2017",
        )
        # ---- engineering ---------------------------------------------------
        .sql(
            SQL_DIR / "common.create-transactions-seq.sql",
            params={"data_end": cutoff},
            desc="subscription runs",
        )
        .sql(SQL_DIR / "common.add-actual-plan-days.sql", desc="actual plan days")
        .sql(SQL_DIR / "common.add-plan-days-diff.sql", desc="plan days diff")
        .sql(
            SQL_DIR / "engineered_feature.anchor-from-history.sql",
            params={"cutoff": cutoff},
            desc="the labeller's anchor",
        )
        .sql(SQL_DIR / "engineered_feature.add-total-hours.sql", desc="seconds to hours")
        # ---- derived-value checks, flagged -------------------------------
        .sql(
            flag_sql(
                "out_of_range_plan_days",
                subquery_of(engineered_feature.EXCLUDE_OUT_OF_RANGE_PLAN_DAYS),
            ),
            desc="flag renewals outside 1-410 days and cancels that extend",
        )
        .sql(
            flag_sql(
                "cancel_before_prev_txn",
                subquery_of(engineered_feature.EXCLUDE_CANCEL_BEFORE_PREV_TXN),
            ),
            desc="flag cancels expiring before the previous transaction",
        )
        .sql(
            flag_sql(
                "cancel_before_prev_prev_expire",
                subquery_of(engineered_feature.EXCLUDE_CANCEL_BEFORE_PREV_PREV_EXPIRE),
            ),
            desc="flag cancels expiring before the expiry two back",
        )
        .sql(
            flag_sql(
                "consecutive_cancels", subquery_of(engineered_feature.EXCLUDE_CONSECUTIVE_CANCELS)
            ),
            desc="flag two cancels in a row",
        )
        .sql(
            flag_sql(
                "anchor_outside_target_month",
                f"SELECT user_id FROM members WHERE last_expire_date < DATE '{target_start}' "
                f"OR last_expire_date > DATE '{target_end}'",
            ),
            desc="flag anchors whose expiry misses the target month",
        )
        .sql(
            flag_sql("no_anchor", no_anchor)
            + exclude_users_sql(no_anchor, SEQ_TABLES, temp_table="_no_anchor_temp"),
            desc="members with no anchor have no expiry to align features on",
        )
        # ---- the 34 + 12 + 16 features, no value contract -----------------
        .sql(SQL_DIR / "engineered_feature.user-last-txn.sql", desc="anchor resolved")
        .expect("user_last_txn", key="user_id", reference_table="members")
        .sql(SQL_DIR / "engineered_feature.user-membership-history.sql", desc="run before anchor")
        .sql(SQL_DIR / "engineered_feature.user-logs-filtered.sql", desc="logs in window")
        .sql(SQL_DIR / "engineered_feature.user-logs-features.sql", desc="22 listening features")
        .sql(SQL_DIR / "engineered_feature.transactions-features.sql", desc="8 payment features")
        .sql(SQL_DIR / "engineered_feature.members-features.sql", desc="2 tenure features")
        .sql(SQL_DIR / "engineered_feature.ml-features.sql", desc="the 34-column join")
        .expect("ml_features", key="user_id", reference_table="members")
        .sql(
            SQL_DIR / "sequential.build-seq-features.sql",
            params={"sentinel": SEQ_SENTINEL},
            desc="16 sequential features",
        )
        .sql(widen_in_place_sql(), desc="widen to 62 columns in place")
        .expect("ml_features", key="user_id", reference_table="members")
        .export(
            ABLATION_DIR / f"{out_prefix}-{tag}.ml_features.parquet",
            table="ml_features",
            overwrite=True,
            desc="every member's features",
        )
        .export(
            ABLATION_DIR / f"{out_prefix}-{tag}.exclusion_reasons.parquet",
            table="exclusion_reasons",
            overwrite=True,
            desc="who each filter would have removed",
        )
    )
    stamp(ABLATION_DIR / f"{out_prefix}-{tag}.ml_features.parquet")
    stamp(ABLATION_DIR / f"{out_prefix}-{tag}.exclusion_reasons.parquet")


def load(tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = duckdb.sql(
        f"SELECT * FROM '{ABLATION_DIR}/cutoff-{tag}.ml_features.parquet' ORDER BY {KEY}"
    ).df()
    reasons = duckdb.sql(
        f"SELECT * FROM '{ABLATION_DIR}/cutoff-{tag}.exclusion_reasons.parquet'"
    ).df()
    # a column with NULLs comes back as a nullable integer dtype carrying pd.NA,
    # which scikit-learn cannot cast; plain float64 turns NA into NaN
    feature_columns = [c for c in features.columns if c != KEY]
    features[feature_columns] = features[feature_columns].astype("float64")
    return features, reasons


def stage_members(features: pd.DataFrame, reasons: pd.DataFrame) -> dict[str, np.ndarray]:
    """Cumulative member masks, one per stage."""

    masks: dict[str, np.ndarray] = {}
    excluded: set[str] = set()
    for stage, stage_reasons in STAGES.items():
        excluded |= set(stage_reasons)
        out = set(reasons.loc[reasons["reason"].isin(excluded), "user_id"])
        masks[stage] = ~features[KEY].isin(out).to_numpy()
    return masks


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float = 0.5) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= target
    return float(recall[:-1][ok].max()) if ok.any() else 0.0


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "recall_at_p50": recall_at_precision(y, p),
    }


def assert_canonical(features: pd.DataFrame, mask: np.ndarray, tag: str) -> None:
    """S3 must be the canonical export to the value, not just to the member set.

    Every cell must agree to 1e-9 once the sentinel is read as missing on both
    sides (the same SQL wrote the same sentinel; NaN on our side can only come
    from the LEFT JOIN widen or a NULL attribute, both of which the canonical
    filters exclude). Anything else means the flag-not-delete build computed a
    different feature for a member the filters keep.
    """

    canonical = duckdb.sql(
        f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.extendedFeature.parquet' ORDER BY {KEY}"
    ).df()
    ours = features.loc[mask].sort_values(KEY).reset_index(drop=True)
    assert list(ours.columns) == list(canonical.columns), "column order differs"
    assert ours[KEY].to_numpy().tolist() == canonical[KEY].to_numpy().tolist(), (
        f"S3 for {tag} is not the canonical cohort: {len(ours):,} vs {len(canonical):,}"
    )
    columns = [c for c in canonical.columns if c != KEY]
    ours_values = ours[columns].to_numpy(dtype="float64")
    canonical_values = canonical[columns].to_numpy(dtype="float64")
    assert not np.isnan(canonical_values).any(), "canonical export carries NaN"
    ours_values = np.where(ours_values == SEQ_SENTINEL, np.nan, ours_values)
    canonical_values = np.where(canonical_values == SEQ_SENTINEL, np.nan, canonical_values)
    close = np.isclose(ours_values, canonical_values, rtol=0, atol=1e-9, equal_nan=True)
    bad = (~close).sum(axis=0)
    assert bad.sum() == 0, f"S3 features differ from canonical for {tag}: " + ", ".join(
        f"{c}:{n}" for c, n in zip(columns, bad, strict=True) if n
    )


RESULTS_PATH = PROCESSED_DIR / "ablation-cohort-stages.json"


def load_results() -> dict[str, dict[str, object]]:
    """Stored results, but only if they came from this code version."""

    if not RESULTS_PATH.exists():
        return {}
    stored = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    if stored.get("code_digest") != code_digest():
        print("stored results are from another code version; starting over", flush=True)
        return {}
    return stored.get("results", {})


def save_results(results: dict[str, dict[str, object]], exclusions: dict[str, object]) -> None:
    inputs = [ABLATION_DIR / f"cutoff-{tag}.ml_features.parquet" for _, _, _, tag in COHORTS]
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "code_digest": code_digest(),
                "provenance": provenance(
                    params={"rf_trees": RF_TREES, "random_state": 0}, inputs=inputs
                ),
                "stages": STAGES,
                "exclusions": exclusions,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def evaluate(stages: tuple[str, ...] = tuple(STAGES)) -> None:
    train_tag, eval_tag = "0131", "0228"
    train_features, train_reasons = load(train_tag)
    eval_features, eval_reasons = load(eval_tag)
    train_masks = stage_members(train_features, train_reasons)
    eval_masks = stage_members(eval_features, eval_reasons)
    assert_canonical(train_features, train_masks["S3_anchor_in_target_month"], train_tag)
    assert_canonical(eval_features, eval_masks["S3_anchor_in_target_month"], eval_tag)
    final_eval = eval_masks["S3_anchor_in_target_month"]

    columns = [c for c in train_features.columns if c not in (KEY, TARGET)]
    exclusions = {
        tag: reasons.groupby("reason")["user_id"].nunique().sort_values(ascending=False).to_dict()
        for tag, reasons in ((train_tag, train_reasons), (eval_tag, eval_reasons))
    }
    results = load_results()
    for stage in stages:
        x_train = train_features.loc[train_masks[stage], columns]
        y_train = train_features.loc[train_masks[stage], TARGET].to_numpy()
        for model_name, model in (
            ("logistic_regression", logistic_regression(x_train.columns)),
            (
                "random_forest",
                RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=0),
            ),
        ):
            if f"{stage}/{model_name}" in results:
                print(f"{stage:28s} {model_name:20s} already scored, skipped", flush=True)
                continue
            started = time.perf_counter()
            model.fit(x_train, y_train)
            entry: dict[str, object] = {
                "train_rows": len(y_train),
                "train_churn": float(y_train.mean()),
                "fit_seconds": round(time.perf_counter() - started),
            }
            for view, mask in (
                ("same_stage_test", eval_masks[stage]),
                ("canonical_test", final_eval),
            ):
                x_eval = eval_features.loc[mask, columns]
                y_eval = eval_features.loc[mask, TARGET].to_numpy()
                p = model.predict_proba(x_eval)[:, 1]
                entry[view] = {
                    "rows": len(y_eval),
                    "churn": float(y_eval.mean()),
                    **score(y_eval, p),
                }
            results[f"{stage}/{model_name}"] = entry
            save_results(results, exclusions)
            same, fixed = entry["same_stage_test"], entry["canonical_test"]
            print(
                f"{stage:28s} {model_name:20s} "
                f"train={entry['train_rows']:>9,} ({entry['train_churn']:.4f})  "
                f"same-stage AUC={same['roc_auc']:.4f} PR={same['pr_auc']:.4f} "
                f"R@P.5={same['recall_at_p50']:.3f} (n={same['rows']:,}, churn={same['churn']:.4f})"
                f"  |  canonical AUC={fixed['roc_auc']:.4f} PR={fixed['pr_auc']:.4f} "
                f"R@P.5={fixed['recall_at_p50']:.3f}",
                flush=True,
            )

    save_results(results, exclusions)
    print("exclusion counts:", json.dumps(exclusions, indent=1))


def run(stages: tuple[str, ...]) -> None:
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; choose from {list(STAGES)}")
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    for cutoff, target_start, target_end, tag in COHORTS:
        if not cached(ABLATION_DIR / f"cutoff-{tag}.ml_features.parquet"):
            build(cutoff, target_start, target_end, tag)
    evaluate(stages)


if __name__ == "__main__":
    run(tuple(sys.argv[1:]) or tuple(STAGES))
