"""Sampling strategies on the exported features, scored the way papers B and the first study score.

The first study's axis was the sampling strategy (none, random under, a
bootstrap hybrid, a SMOTE-NC hybrid) under a logistic regression, reported as
recall at the 0.5 decision threshold. Paper B (Nimmagadda et al., 2017) trains
each classifier on the full stratified split and on a 1:1 under-sampled one,
and reports recall at precision 0.5 on an untouched test set (churn 8%). This
script runs both readings on our exports so the two can be placed on one
axis:

    samplers    none / random_under 1:1 / random_over 1:1 / SMOTE-NC 1:1 (k=4,
                the first study's choice) / hybrid: majority under-sampled to N
                and minority SMOTE-NC'd up to N (the first study's "SMOTE-NC
                based hybrid", N = 100k per class)
    models      logistic regression (the study's baseline), random forest,
                XGBoost (CUDA when available)
    protocols   B-like: 0131+0228 merged, stratified 80:20, test untouched
                temporal: train 0131, evaluate 0228
    test views  as is, and negatives sub-sampled so the test churn rate is B's
                8% ("base-rate matched") - same trained model, re-scored

Sampling touches the training rows only. Every model sees the same
preprocessing in this script - the sequential sentinel mapped to NaN and
median-imputed on the training rows, categoricals kept as integer codes and
declared as such to SMOTE-NC - because SMOTE cannot interpolate through a
-999 sentinel or a NaN. That makes these RF/XGBoost numbers slightly
different from the other baseline tables, which feed the trees the raw
export; compare within this file.

For each fit the JSON keeps ROC-AUC, PR-AUC, recall at precision 0.5, and
recall/precision at the 0.5 threshold (the first study's number), plus the
no-sampling model's full precision-recall curve so the sampled models'
threshold-0.5 operating points can be placed on it: a point on the curve is a
threshold shift, a point above it is a genuine ranking gain.

Writes data/processed/baseline-sampling.json.

    python src/train_sampling.py
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from provenance import provenance
from steps.sequential import SEQ_SENTINEL
from train_baseline import CATEGORICAL, KEY, PROCESSED_DIR, RF_TREES, TARGET

RANDOM_STATE = 0
HYBRID_PER_CLASS = 100_000
SMOTE_K = 4
B_TEST_CHURN = 0.08
FEATURE_SETS = ("engineeredFeature", "extendedFeature")


def load(feature_set: str, tag: str) -> tuple[pd.DataFrame, np.ndarray]:
    frame = duckdb.sql(
        f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.{feature_set}.parquet' ORDER BY {KEY}"
    ).df()
    x = frame.drop(columns=[KEY, TARGET]).astype("float32")
    return x, frame[TARGET].to_numpy(np.int32)


def impute_sentinel(train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """Sentinel -> NaN -> training median, on every frame, fitted on the training rows."""

    frames = [train, *others]
    masked = [f.mask(f == SEQ_SENTINEL) for f in frames]
    medians = masked[0].median()
    return [m.fillna(medians) for m in masked]


def sample(
    name: str, x: pd.DataFrame, y: np.ndarray, categorical_idx: list[int]
) -> tuple[pd.DataFrame, np.ndarray]:
    if name == "none":
        return x, y
    if name == "random_under":
        sampler = RandomUnderSampler(random_state=RANDOM_STATE)
    elif name == "random_over":
        sampler = RandomOverSampler(random_state=RANDOM_STATE)
    elif name == "smote_nc":
        sampler = SMOTENC(
            categorical_features=categorical_idx, k_neighbors=SMOTE_K, random_state=RANDOM_STATE
        )
    elif name == "hybrid_under_smote_nc":
        n = HYBRID_PER_CLASS
        under = RandomUnderSampler(sampling_strategy={0: n}, random_state=RANDOM_STATE)
        x, y = under.fit_resample(x, y)
        sampler = SMOTENC(
            categorical_features=categorical_idx,
            sampling_strategy={1: n},
            k_neighbors=SMOTE_K,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(name)
    xs, ys = sampler.fit_resample(x, y)
    return pd.DataFrame(xs, columns=x.columns), np.asarray(ys, dtype=np.int32)


def logistic_regression(columns: pd.Index) -> Pipeline:
    categorical = [c for c in CATEGORICAL if c in columns]
    numeric = [c for c in columns if c not in categorical]
    return Pipeline(
        [
            (
                "columns",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]),
                            numeric,
                        ),
                        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def xgb_device() -> str:
    try:
        xgb.XGBClassifier(device="cuda", n_estimators=1).fit(np.zeros((4, 1)), [0, 1, 0, 1])
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def models(columns: pd.Index, device: str) -> list[tuple[str, object]]:
    return [
        ("logistic_regression", logistic_regression(columns)),
        (
            "random_forest",
            RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=RANDOM_STATE),
        ),
        (
            "xgboost",
            xgb.XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                tree_method="hist",
                device=device,
                random_state=RANDOM_STATE,
            ),
        ),
    ]


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float = 0.5) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= target
    return float(recall[:-1][ok].max()) if ok.any() else 0.0


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    predicted = (p >= 0.5).astype(int)
    return {
        "rows": len(y),
        "churn": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "recall_at_p50": recall_at_precision(y, p),
        "recall_at_thr50": float(recall_score(y, predicted, zero_division=0)),
        "precision_at_thr50": float(precision_score(y, predicted, zero_division=0)),
        "positive_rate_at_thr50": float(predicted.mean()),
    }


def curve(y: np.ndarray, p: np.ndarray, points: int = 200) -> dict[str, list[float]]:
    precision, recall, thresholds = precision_recall_curve(y, p)
    idx = np.linspace(0, len(thresholds) - 1, min(points, len(thresholds))).astype(int)
    return {
        "threshold": [float(thresholds[i]) for i in idx],
        "precision": [float(precision[i]) for i in idx],
        "recall": [float(recall[i]) for i in idx],
    }


def base_rate_matched(y: np.ndarray, rate: float, seed: int = RANDOM_STATE) -> np.ndarray:
    """Indices of a test subset whose churn rate is ``rate``: all positives, fewer negatives."""

    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    keep_neg = int(round(len(pos) * (1 - rate) / rate))
    if keep_neg >= len(neg):
        return np.arange(len(y))
    return np.sort(np.concatenate([pos, rng.choice(neg, keep_neg, replace=False)]))


def run() -> None:
    device = xgb_device()
    print(f"device: {device}", flush=True)
    out_path = PROCESSED_DIR / "baseline-sampling.json"
    done: dict[str, object] = (
        json.loads(out_path.read_text(encoding="utf-8")).get("results", {})
        if out_path.exists()
        else {}
    )
    results: dict[str, object] = {
        "provenance": provenance(
            params={
                "rf_trees": RF_TREES,
                "hybrid_per_class": HYBRID_PER_CLASS,
                "smote_k": SMOTE_K,
                "b_test_churn": B_TEST_CHURN,
                "random_state": RANDOM_STATE,
                "xgb_device": device,
            },
            inputs=[
                PROCESSED_DIR / f"cutoff-{t}.{f}.parquet"
                for f in FEATURE_SETS
                for t in ("0131", "0228")
            ],
        ),
        "settings": {
            "rf_trees": RF_TREES,
            "hybrid_per_class": HYBRID_PER_CLASS,
            "smote_k": SMOTE_K,
            "b_test_churn": B_TEST_CHURN,
            "random_state": RANDOM_STATE,
            "xgb_device": device,
        },
        "results": done,
    }
    for feature_set in FEATURE_SETS:
        x1, y1 = load(feature_set, "0131")
        x2, y2 = load(feature_set, "0228")
        xm = pd.concat([x1, x2], ignore_index=True)
        ym = np.concatenate([y1, y2])
        xb_tr, xb_te, yb_tr, yb_te = train_test_split(
            xm, ym, test_size=0.2, stratify=ym, random_state=RANDOM_STATE
        )
        del xm
        protocols = {
            "B_like_merged_80_20": (xb_tr, yb_tr, xb_te, yb_te),
            "temporal_0131_to_0228": (x1, y1, x2, y2),
        }
        categorical_idx = [i for i, c in enumerate(x1.columns) if c in CATEGORICAL]
        for protocol, (x_tr, y_tr, x_te, y_te) in protocols.items():
            x_tr, x_te = impute_sentinel(x_tr, x_te)
            matched = base_rate_matched(y_te, B_TEST_CHURN)
            for sampler in (
                "none",
                "random_under",
                "random_over",
                "smote_nc",
                "hybrid_under_smote_nc",
            ):
                started = time.perf_counter()
                xs, ys = sample(sampler, x_tr, y_tr, categorical_idx)
                sampling_seconds = round(time.perf_counter() - started, 1)
                for model_name, model in models(x_tr.columns, device):
                    key = f"{feature_set}/{protocol}/{sampler}/{model_name}"
                    if key in results["results"]:
                        print(f"{key} already scored, skipped", flush=True)
                        continue
                    started = time.perf_counter()
                    model.fit(xs, ys)
                    p = model.predict_proba(x_te)[:, 1]
                    entry = {
                        "train_rows": len(ys),
                        "train_churn": float(ys.mean()),
                        "sampling_seconds": sampling_seconds,
                        "fit_seconds": round(time.perf_counter() - started, 1),
                        "test": score(y_te, p),
                        "test_base_rate_matched_8pct": score(y_te[matched], p[matched]),
                    }
                    if sampler == "none":
                        entry["pr_curve"] = curve(y_te, p)
                    results["results"][key] = entry
                    t, b = entry["test"], entry["test_base_rate_matched_8pct"]
                    print(
                        f"{feature_set[:8]} {protocol[:8]} {sampler:22s} {model_name:20s} "
                        f"n={entry['train_rows']:>9,} ({entry['train_churn']:.2f}) "
                        f"AUC={t['roc_auc']:.4f} PR={t['pr_auc']:.4f} R@P.5={t['recall_at_p50']:.3f} "
                        f"R@thr.5={t['recall_at_thr50']:.3f} P@thr.5={t['precision_at_thr50']:.3f} | "
                        f"8%: R@P.5={b['recall_at_p50']:.3f} PR={b['pr_auc']:.4f} "
                        f"({sampling_seconds}s+{entry['fit_seconds']}s)",
                        flush=True,
                    )
                    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
