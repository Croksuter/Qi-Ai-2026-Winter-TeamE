"""One gradient-boosted model on the exports, on the GPU, under both protocols, with variance.

Paper A's score comes from a LightGBM ensemble; this is the cheapest honest
counterpart - one XGBoost model with mild defaults (500 trees, depth 6,
learning rate 0.05), histogram splits on CUDA - scored the two ways the
comparison document uses: A's own protocol (0131+0228 merged, stratified
5-fold CV) and the temporal holdout (train 0131, evaluate 0228). No tuning;
the point is how much of the gap to A a GBDT closes on its own.

Every fit is repeated over ``provenance.seeds()`` (model seed and, for the
CV, fold assignment), fold-level values are kept, and the seed-0 temporal
model's predictions on the 0228 cohort are written to
data/processed/predictions/ so paired tests (DeLong, member bootstrap) can
run without refitting.

Writes data/processed/baseline-gbdt.json. Needs the CUDA build of xgboost
(environment.yml); falls back to the CPU if no device is available.

    python src/train_gbdt.py
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from provenance import provenance, seeds
from train_baseline import KEY, PROCESSED_DIR, TARGET

PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 6, "tree_method": "hist"}
FEATURE_SETS = ("engineeredFeature", "extendedFeature")
METRICS = ("roc_auc", "pr_auc", "log_loss", "recall_at_p50")
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"


def device() -> str:
    try:
        xgb.XGBClassifier(device="cuda", n_estimators=1).fit(np.zeros((4, 1)), [0, 1, 0, 1])
        return "cuda"
    except xgb.core.XGBoostError:
        return "cpu"


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float = 0.5) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= target
    return float(recall[:-1][ok].max()) if ok.any() else 0.0


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "recall_at_p50": recall_at_precision(y, p),
    }


def summarise(runs: list[dict[str, float]]) -> dict[str, object]:
    out: dict[str, object] = {"runs": runs, "n": len(runs)}
    for metric in METRICS:
        values = np.array([r[metric] for r in runs])
        out[metric] = float(values.mean())
        out[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def load(feature_set: str, tag: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    frame = duckdb.sql(
        f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.{feature_set}.parquet' ORDER BY {KEY}"
    ).df()
    return (
        frame.drop(columns=[KEY, TARGET]).astype("float32"),
        frame[TARGET].to_numpy(np.int32),
        frame[KEY].to_numpy(),
    )


def run() -> None:
    dev = device()
    print(f"device: {dev}", flush=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    inputs = [
        PROCESSED_DIR / f"cutoff-{tag}.{fs}.parquet" for fs in FEATURE_SETS for tag in ("0131", "0228")
    ]
    results: dict[str, object] = {
        "provenance": provenance(
            params={**PARAMS, "device": dev, "seeds": list(seeds()), "folds": 5, "dtype": "float32"},
            inputs=inputs,
        ),
        "results": {},
    }
    for feature_set in FEATURE_SETS:
        x1, y1, _ = load(feature_set, "0131")
        x2, y2, ids2 = load(feature_set, "0228")
        started = time.perf_counter()
        temporal: list[dict[str, float]] = []
        for seed in seeds():
            model = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(x1, y1)
            p = model.predict_proba(x2)[:, 1]
            temporal.append({"seed": seed, **score(y2, p)})
            if seed == seeds()[0]:
                pd.DataFrame({KEY: ids2, TARGET: y2, "p": p}).to_parquet(
                    PREDICTIONS_DIR / f"temporal-0228.xgboost.{feature_set}.parquet", index=False
                )
        temporal_summary = summarise(temporal)
        temporal_summary["seconds"] = round(time.perf_counter() - started)

        xm = pd.concat([x1, x2], ignore_index=True)
        ym = np.concatenate([y1, y2])
        started = time.perf_counter()
        folds: list[dict[str, float]] = []
        for seed in seeds():
            for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(xm, ym)):
                model = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(xm.iloc[tr], ym[tr])
                folds.append({"seed": seed, "fold": fold, **score(ym[te], model.predict_proba(xm.iloc[te])[:, 1])})
        cv_summary = summarise(folds)
        cv_summary["seconds"] = round(time.perf_counter() - started)

        results["results"][feature_set] = {
            "temporal_0131_to_0228": temporal_summary,
            "merged_stratified_5fold": cv_summary,
        }
        print(
            f"[{feature_set}] temporal AUC={temporal_summary['roc_auc']:.4f}±{temporal_summary['roc_auc_std']:.4f} "
            f"PR={temporal_summary['pr_auc']:.4f}±{temporal_summary['pr_auc_std']:.4f} | "
            f"A-protocol CV AUC={cv_summary['roc_auc']:.4f}±{cv_summary['roc_auc_std']:.4f} "
            f"PR={cv_summary['pr_auc']:.4f}±{cv_summary['pr_auc_std']:.4f} logloss={cv_summary['log_loss']:.4f} "
            f"(n={cv_summary['n']}, {cv_summary['seconds']}s)",
            flush=True,
        )
        (PROCESSED_DIR / "baseline-gbdt.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
