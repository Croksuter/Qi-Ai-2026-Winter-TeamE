"""E4: our features and model on the full Kaggle labelled cohort - the control paper A never had.

Every comparison to paper A so far sat on our cleaned cohort (88% of Kaggle's
labelled members survive the retype transactions-and-logs requirement, 79% of
those survive the value filters). Whether cleaning helped or hurt against A
is undecidable from that seat. This script rebuilds, per cutoff, a cohort
database holding *every* Kaggle-labelled member - the retype decode SQL reused
verbatim, minus its usable filter - runs the flag-not-delete feature chain on
it (src/ablation_cohort_stages.build, unchanged), and scores the same untuned
XGBoost under A's protocol (merged stratified 5-fold x seeds) and the
temporal holdout.

Members without a single pre-cutoff transaction have no anchor and no
feature row; they are dropped with their reason recorded and counted in the
report - A's models see them through membership columns alone, ours cannot.

Outputs:

    data/ablation/fullKaggle-<tag>.cohort.duckdb          typed, cut, labelled
    data/ablation/fullKaggle-<tag>.ml_features.parquet    features for everyone else
    data/ablation/fullKaggle-<tag>.exclusion_reasons.parquet
    data/processed/full-kaggle-xgb.json                   the E4 verdict

    python src/full_kaggle_cohort.py
"""

from __future__ import annotations

import json
import string
import time

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ablation_cohort_stages import ABLATION_DIR, build, cached, stamp
from provenance import provenance, seeds
from steps.common import DATA_DIR, ENGINE, SQL_DIR
from train_baseline import KEY, PROCESSED_DIR, TARGET
from train_gbdt import PARAMS, device, recall_at_precision, summarise

RAW_DB = DATA_DIR / "raw" / "kkbox.duckdb"
MSNOMAP_DB = DATA_DIR / "msnoMap.kkbox.duckdb"
COHORTS = (
    ("2017-01-31", "2017-02-01", "2017-02-28", "cutoff_0131", "0131"),
    ("2017-02-28", "2017-03-01", "2017-03-31", "cutoff_0228", "0228"),
)


def render(name: str, **params: object) -> str:
    text = (SQL_DIR / name).read_text(encoding="utf-8")
    return string.Template(text).substitute({k: str(v) for k, v in params.items()})


def build_cohort_db(cutoff: str, label_column: str, tag: str) -> None:
    """Typed tables for every Kaggle-labelled member of this cutoff, cut at the cutoff."""

    out = ABLATION_DIR / f"fullKaggle-{tag}.cohort.duckdb"
    out.unlink(missing_ok=True)
    con = duckdb.connect(str(out))
    con.execute(
        f"SET threads = {ENGINE['threads']}; SET memory_limit = '{ENGINE['memory_limit']}';"
    )
    con.execute(f"SET temp_directory = '{ENGINE['temp_directory']}';")
    sources = {"raw_db": RAW_DB, "msnomap_db": MSNOMAP_DB}
    started = time.perf_counter()
    con.execute(render("retype.build-churn.sql", **sources))
    con.execute(
        f"CREATE OR REPLACE TABLE _cohort AS SELECT msno FROM churn WHERE {label_column} IN (0, 1)"
    )
    # the retype decode, verbatim, then restricted to this cutoff's labelled
    # members - the transactions-and-logs usable filter is the one step left out
    for name in (
        "retype.build-members.sql",
        "retype.build-transactions.sql",
        "retype.build-user-logs.sql",
    ):
        con.execute(render(name, **sources))
    for table in ("members", "transactions", "user_logs"):
        con.execute(
            f"CREATE OR REPLACE TABLE {table}_kept AS SELECT t.* FROM {table} t "
            f"JOIN _cohort c USING (msno); DROP TABLE {table}; "
            f"ALTER TABLE {table}_kept RENAME TO {table};"
        )
    con.execute("DROP TABLE _cohort")
    con.execute(render("cohort.cut-and-label.sql", cutoff=cutoff, label_column=label_column))
    rows = {
        t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        for t in ("members", "transactions", "user_logs")
    }
    churn = con.execute("SELECT avg(churn) FROM members WHERE churn IN (0,1)").fetchone()[0]
    con.close()
    print(
        f"[{tag}] full-Kaggle cohort: members {rows['members']:,} (churn {churn:.4f}), "
        f"transactions {rows['transactions']:,}, log rows {rows['user_logs']:,} "
        f"({time.perf_counter() - started:.0f}s)",
        flush=True,
    )


def load_features(tag: str) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    frame = duckdb.sql(
        f"SELECT * FROM '{ABLATION_DIR}/fullKaggle-{tag}.ml_features.parquet' ORDER BY {KEY}"
    ).df()
    reasons = duckdb.sql(
        f"SELECT reason, count(DISTINCT user_id) n FROM '{ABLATION_DIR}/fullKaggle-{tag}.exclusion_reasons.parquet' GROUP BY 1"
    ).df()
    dropped = dict(zip(reasons.reason, reasons.n.astype(int), strict=True))
    x = frame.drop(columns=[KEY, TARGET]).astype("float32")
    return x, frame[TARGET].to_numpy(np.int32), dropped


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "recall_at_p50": recall_at_precision(y, p),
    }


def run() -> None:
    dev = device()
    print(f"device: {dev}", flush=True)
    for cutoff, target_start, target_end, label_column, tag in COHORTS:
        if not cached(ABLATION_DIR / f"fullKaggle-{tag}.ml_features.parquet"):
            cohort_db = ABLATION_DIR / f"fullKaggle-{tag}.cohort.duckdb"
            if not cohort_db.exists():
                build_cohort_db(cutoff, label_column, tag)
            build(
                cutoff, target_start, target_end, tag, cohort_db=cohort_db, out_prefix="fullKaggle"
            )
            stamp(ABLATION_DIR / f"fullKaggle-{tag}.cohort.duckdb")

    x1, y1, drop1 = load_features("0131")
    x2, y2, drop2 = load_features("0228")
    out: dict[str, object] = {
        "provenance": provenance(
            params={**PARAMS, "device": dev, "seeds": list(seeds()), "folds": 5},
            inputs=[ABLATION_DIR / f"fullKaggle-{t}.ml_features.parquet" for t in ("0131", "0228")],
        ),
        "cohort": {
            "0131": {"with_features": len(y1), "churn": float(y1.mean()), "dropped": drop1},
            "0228": {"with_features": len(y2), "churn": float(y2.mean()), "dropped": drop2},
            "kaggle_labelled": {"0131": 992931, "0228": 970960},
            "paper_A_merged": {"rows": 1963891, "churn": 0.0768},
        },
        "results": {},
    }
    print(
        f"features: 0131 {len(y1):,} ({y1.mean():.4f}) dropped {drop1} | 0228 {len(y2):,} ({y2.mean():.4f}) dropped {drop2}",
        flush=True,
    )

    started = time.perf_counter()
    temporal = []
    for seed in seeds():
        model = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(x1, y1)
        temporal.append({"seed": seed, **score(y2, model.predict_proba(x2)[:, 1])})
    t = summarise(temporal)
    t["seconds"] = round(time.perf_counter() - started)

    xm = pd.concat([x1, x2], ignore_index=True)
    ym = np.concatenate([y1, y2])
    started = time.perf_counter()
    folds = []
    for seed in seeds():
        for fold, (tr, te) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=seed).split(xm, ym)
        ):
            model = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(
                xm.iloc[tr], ym[tr]
            )
            folds.append(
                {
                    "seed": seed,
                    "fold": fold,
                    **score(ym[te], model.predict_proba(xm.iloc[te])[:, 1]),
                }
            )
    cv = summarise(folds)
    cv["seconds"] = round(time.perf_counter() - started)
    cv["merged_rows"] = int(len(ym))
    cv["merged_churn"] = float(ym.mean())

    out["results"]["xgboost_60"] = {"temporal_0131_to_0228": t, "merged_stratified_5fold": cv}
    print(
        f"full-Kaggle XGB-60: temporal AUC={t['roc_auc']:.4f}±{t['roc_auc_std']:.4f} | "
        f"A-protocol CV AUC={cv['roc_auc']:.4f}±{cv['roc_auc_std']:.4f} logloss={cv['log_loss']:.4f} "
        f"(rows {cv['merged_rows']:,}, churn {cv['merged_churn']:.4f}) vs A 0.8919/0.1448",
        flush=True,
    )
    (PROCESSED_DIR / "full-kaggle-xgb.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
