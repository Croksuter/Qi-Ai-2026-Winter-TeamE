"""How much of the feature table is the distance from the cutoff to the anchor expiry?

Logs stop at the cutoff, but the expiry-aligned windows end at the anchor's
expiry, which lies in the target month - so a member whose expiry is d days
after the cutoff has no observable log in the last d days before expiry.
week_1 (days 1-7 before expiry) is identically zero for d >= 8, and so on.
The review (docs/review-round-1.md X3) argued that several features are
therefore transforms of one latent variable d. This script measures it:

    1. d = last_expire_date - cutoff for every member (from the engineered DB),
       and the share of members with week_k == 0 by d bucket;
    2. the ROC-AUC of d alone as a churn score, on the temporal holdout;
    3. the linear R^2 of every feature on d (how much of each column d explains);
    4. XGBoost on the temporal holdout with (a) d alone, (b) the 62 features,
       (c) the 62 features residualised on d plus d, (d) the 62 features with
       the censored windows (week_1..4, log_acc, max_ratio) removed.

Writes data/processed/diag-censoring.json.

    python src/diag_censoring.py
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from provenance import provenance, seeds
from train_baseline import KEY, PROCESSED_DIR, TARGET
from train_gbdt import PARAMS, device

CUTOFF = {"0131": "2017-01-31", "0228": "2017-02-28"}
CENSORED = ("week_1", "week_2", "week_3", "week_4", "log_acc", "max_ratio")


def load(tag: str) -> pd.DataFrame:
    features = duckdb.sql(
        f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.extendedFeature.parquet'"
    ).df()
    con = duckdb.connect(
        f"{PROCESSED_DIR.parent}/cutoff-{tag}.engineeredFeature.kkbox.duckdb", read_only=True
    )
    anchors = con.execute(
        f"SELECT user_id, CAST(last_expire_date - DATE '{CUTOFF[tag]}' AS INTEGER) AS d FROM members"
    ).df()
    con.close()
    frame = features.merge(anchors, on=KEY, how="inner")
    assert len(frame) == len(features), "every member needs an anchor"
    return frame.sort_values(KEY).reset_index(drop=True)


def residualise(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each feature minus its linear fit on d, fitted on the training rows."""

    d_train = train[["d"]].to_numpy(dtype="float64")
    d_test = test[["d"]].to_numpy(dtype="float64")
    r_train, r_test = train.copy(), test.copy()
    for c in columns:
        fit = LinearRegression().fit(d_train, train[c].to_numpy(dtype="float64"))
        r_train[c] = train[c].to_numpy(dtype="float64") - fit.predict(d_train)
        r_test[c] = test[c].to_numpy(dtype="float64") - fit.predict(d_test)
    return r_train, r_test


def xgb_auc(x_train, y_train, x_test, y_test, dev: str) -> dict[str, float]:
    aucs, prs = [], []
    for seed in seeds():
        m = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(x_train, y_train)
        p = m.predict_proba(x_test)[:, 1]
        aucs.append(roc_auc_score(y_test, p))
        prs.append(average_precision_score(y_test, p))
    return {
        "roc_auc": float(np.mean(aucs)),
        "roc_auc_std": float(np.std(aucs, ddof=1)),
        "pr_auc": float(np.mean(prs)),
        "pr_auc_std": float(np.std(prs, ddof=1)),
    }


def run() -> None:
    dev = device()
    train, test = load("0131"), load("0228")
    columns = [c for c in train.columns if c not in (KEY, TARGET, "d")]
    out: dict[str, object] = {
        "provenance": provenance(
            params={**PARAMS, "device": dev, "seeds": list(seeds())},
            inputs=[
                PROCESSED_DIR / f"cutoff-{t}.extendedFeature.parquet" for t in ("0131", "0228")
            ],
        )
    }

    # 1. censoring by d bucket, on the evaluation cohort
    bins = [0, 7, 14, 21, 28, 31]
    test["d_bucket"] = pd.cut(
        test["d"], bins=bins, labels=["1-7", "8-14", "15-21", "22-28", "29-31"]
    )
    by_bucket = test.groupby("d_bucket", observed=True).agg(
        members=(KEY, "size"),
        churn=(TARGET, "mean"),
        **{f"{c}_zero": (c, lambda v: float((v == 0).mean())) for c in CENSORED},
    )
    out["censoring_by_d_bucket"] = json.loads(by_bucket.to_json(orient="index"))
    print(by_bucket.round(3).to_string(), flush=True)

    # 2. d alone as a score
    out["d_alone"] = {
        "roc_auc_temporal": float(roc_auc_score(test[TARGET], test["d"])),
        "roc_auc_temporal_negated": float(roc_auc_score(test[TARGET], -test["d"])),
        "corr_with_churn_train": float(np.corrcoef(train["d"], train[TARGET])[0, 1]),
    }
    print("d alone AUC:", out["d_alone"], flush=True)

    # 3. R^2 of each feature on d
    d = train[["d"]].to_numpy(dtype="float64")
    r2 = {}
    for c in columns:
        v = train[c].to_numpy(dtype="float64")
        if np.nanstd(v) == 0:
            r2[c] = 0.0
            continue
        r2[c] = float(LinearRegression().fit(d, v).score(d, v))
    out["r2_on_d"] = dict(sorted(r2.items(), key=lambda kv: -kv[1]))
    print("top R^2 on d:", list(out["r2_on_d"].items())[:10], flush=True)

    # 4. XGBoost arms
    y_train, y_test = train[TARGET].to_numpy(np.int32), test[TARGET].to_numpy(np.int32)
    f32 = lambda frame, cols: frame[cols].astype("float32")
    arms: dict[str, object] = {}
    arms["d_only"] = xgb_auc(f32(train, ["d"]), y_train, f32(test, ["d"]), y_test, dev)
    arms["features_62"] = xgb_auc(f32(train, columns), y_train, f32(test, columns), y_test, dev)
    arms["features_62_plus_d"] = xgb_auc(
        f32(train, [*columns, "d"]), y_train, f32(test, [*columns, "d"]), y_test, dev
    )
    uncensored = [c for c in columns if c not in CENSORED]
    arms["features_without_censored_windows"] = xgb_auc(
        f32(train, uncensored), y_train, f32(test, uncensored), y_test, dev
    )
    r_train, r_test = residualise(train, test, columns)
    arms["residualised_on_d_plus_d"] = xgb_auc(
        f32(r_train, [*columns, "d"]), y_train, f32(r_test, [*columns, "d"]), y_test, dev
    )
    out["xgboost_arms"] = arms
    for name, r in arms.items():
        print(
            f"{name:36s} AUC={r['roc_auc']:.4f}±{r['roc_auc_std']:.4f} PR={r['pr_auc']:.4f}±{r['pr_auc_std']:.4f}",
            flush=True,
        )
    (PROCESSED_DIR / "diag-censoring.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
