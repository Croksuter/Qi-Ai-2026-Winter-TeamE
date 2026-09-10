"""E8: how sturdy is the out-of-time number - reverse direction and training-set bootstrap.

The temporal holdout (train January, evaluate February) is one month
transition: n = 1. Two probes of its stability, same models and settings as
the baseline tables:

    reverse     train on 0228, evaluate on 0131 - the transition the other way
    bootstrap   resample the 0131 training cohort by member (80% draws,
                20 repeats), refit, score the fixed 0228 test - the CI of the
                out-of-time AUC under training-set sampling

Models: LR (deterministic), RF-100, XGBoost - all on the 60-column export.
Writes data/processed/oot-robustness.json.

    python src/oot_robustness.py
"""

from __future__ import annotations

import json
import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from provenance import provenance, seeds
from train_baseline import PROCESSED_DIR, RF_TREES, logistic_regression, random_forest
from train_gbdt import PARAMS, device, load

BOOT_REPEATS = 20
BOOT_FRACTION = 0.8


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def make(name: str, columns, dev: str, seed: int):
    if name == "logistic_regression":
        return logistic_regression(columns)
    if name == "random_forest":
        return random_forest(seed)
    return xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS)


def run() -> None:
    dev = device()
    print(f"device: {dev}", flush=True)
    x1, y1, _ = load("extendedFeature", "0131")
    x2, y2, _ = load("extendedFeature", "0228")
    out: dict[str, object] = {
        "provenance": provenance(
            params={
                **PARAMS,
                "rf_trees": RF_TREES,
                "device": dev,
                "boot_repeats": BOOT_REPEATS,
                "boot_fraction": BOOT_FRACTION,
            },
            inputs=[
                PROCESSED_DIR / f"cutoff-{t}.extendedFeature.parquet" for t in ("0131", "0228")
            ],
        ),
        "results": {},
    }

    for model_name in ("logistic_regression", "random_forest", "xgboost"):
        entry: dict[str, object] = {}
        started = time.perf_counter()
        forward = make(model_name, x1.columns, dev, seeds()[0]).fit(x1, y1)
        entry["forward_0131_to_0228"] = score(y2, forward.predict_proba(x2)[:, 1])
        reverse = make(model_name, x2.columns, dev, seeds()[0]).fit(x2, y2)
        entry["reverse_0228_to_0131"] = score(y1, reverse.predict_proba(x1)[:, 1])

        rng = np.random.default_rng(0)
        n = len(y1)
        draws = []
        for repeat in range(BOOT_REPEATS):
            idx = rng.choice(n, int(n * BOOT_FRACTION), replace=True)
            model = make(model_name, x1.columns, dev, seeds()[0]).fit(x1.iloc[idx], y1[idx])
            draws.append(score(y2, model.predict_proba(x2)[:, 1]))
        aucs = np.array([d["roc_auc"] for d in draws])
        prs = np.array([d["pr_auc"] for d in draws])
        entry["bootstrap_train_0131"] = {
            "draws": draws,
            "roc_auc_mean": float(aucs.mean()),
            "roc_auc_ci95": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
            "pr_auc_mean": float(prs.mean()),
            "pr_auc_ci95": [float(np.percentile(prs, 2.5)), float(np.percentile(prs, 97.5))],
        }
        entry["seconds"] = round(time.perf_counter() - started)
        out["results"][model_name] = entry
        f, r, b = (
            entry["forward_0131_to_0228"],
            entry["reverse_0228_to_0131"],
            entry["bootstrap_train_0131"],
        )
        print(
            f"{model_name:20s} forward AUC={f['roc_auc']:.4f} reverse AUC={r['roc_auc']:.4f} | "
            f"bootstrap {b['roc_auc_mean']:.4f} CI[{b['roc_auc_ci95'][0]:.4f},{b['roc_auc_ci95'][1]:.4f}] "
            f"({entry['seconds']}s)",
            flush=True,
        )
        (PROCESSED_DIR / "oot-robustness.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8"
        )
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
