"""Uncertainty for the temporal-holdout comparisons: DeLong on paired AUCs, member bootstrap for the rest.

Every model in the round writes its seed-0 predictions on the 0228 cohort to
data/processed/predictions/; that is one test set, so model-to-model
differences can be tested paired:

- ROC-AUC: DeLong's covariance (Sun & Xu fast algorithm) gives a z-test for
  the difference of two correlated AUCs on the same rows;
- PR-AUC and recall at precision 0.5 have no closed form, so the members are
  resampled with replacement (1,000 draws) and the 2.5/97.5 percentiles of
  each metric and of each pairwise difference are reported.

Comparisons: XGB-60 vs XGB-32, XGB-60 vs RF-60, RF-60 vs RF-32, LR-60 vs
LR-32, XGB-60 vs LR-60. Writes data/processed/stat-paired.json.

    python src/stat_paired.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from provenance import provenance
from train_baseline import KEY, PROCESSED_DIR, TARGET

PREDICTIONS_DIR = PROCESSED_DIR / "predictions"
MODELS = {
    "LR-32": "temporal-0228.logistic_regression.engineeredFeature.parquet",
    "LR-60": "temporal-0228.logistic_regression.extendedFeature.parquet",
    "RF-32": "temporal-0228.random_forest.engineeredFeature.parquet",
    "RF-60": "temporal-0228.random_forest.extendedFeature.parquet",
    "XGB-32": "temporal-0228.xgboost.engineeredFeature.parquet",
    "XGB-60": "temporal-0228.xgboost.extendedFeature.parquet",
}
PAIRS = [
    ("XGB-60", "XGB-32"),
    ("XGB-60", "RF-60"),
    ("RF-60", "RF-32"),
    ("LR-60", "LR-32"),
    ("XGB-60", "LR-60"),
]
BOOTSTRAPS = 1000


def delong_components(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Placement values V10 (per positive) and V01 (per negative), and the AUC."""

    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    r_pos, r_neg = ranks[:m], ranks[m:]
    auc = (r_pos.sum() - m * (m + 1) / 2) / (m * n)
    v10 = (r_pos - stats.rankdata(pos)) / n
    v01 = 1.0 - (r_neg - stats.rankdata(neg)) / m
    return v10, v01, float(auc)


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> dict[str, float]:
    v10a, v01a, auc_a = delong_components(y, p_a)
    v10b, v01b, auc_b = delong_components(y, p_b)
    m, n = len(v10a), len(v01a)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    cov = s10 / m + s01 / n
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (auc_a - auc_b) / np.sqrt(var_diff)
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "diff": auc_a - auc_b,
        "se_diff": float(np.sqrt(var_diff)),
        "ci95": [
            auc_a - auc_b - 1.96 * np.sqrt(var_diff),
            auc_a - auc_b + 1.96 * np.sqrt(var_diff),
        ],
        "z": float(z),
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }


def recall_at_precision(y: np.ndarray, p: np.ndarray, target: float = 0.5) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= target
    return float(recall[:-1][ok].max()) if ok.any() else 0.0


def run() -> None:
    frames = {name: pd.read_parquet(PREDICTIONS_DIR / f) for name, f in MODELS.items()}
    base = frames["XGB-60"][[KEY, TARGET]]
    for name, f in frames.items():
        assert (f[KEY].to_numpy() == base[KEY].to_numpy()).all(), name
    y = base[TARGET].to_numpy()
    preds = {name: f["p"].to_numpy() for name, f in frames.items()}
    out: dict[str, object] = {
        "provenance": provenance(
            params={"bootstraps": BOOTSTRAPS, "seed": 0},
            inputs=[PREDICTIONS_DIR / f for f in MODELS.values()],
        ),
        "rows": len(y),
        "churn": float(y.mean()),
        "point": {
            name: {
                "roc_auc": float(roc_auc_score(y, p)),
                "pr_auc": float(average_precision_score(y, p)),
                "recall_at_p50": recall_at_precision(y, p),
            }
            for name, p in preds.items()
        },
        "delong": {},
        "bootstrap": {},
    }
    for a, b in PAIRS:
        out["delong"][f"{a} - {b}"] = delong_test(y, preds[a], preds[b])
        d = out["delong"][f"{a} - {b}"]
        print(
            f"DeLong {a} - {b}: Δ={d['diff']:+.4f} CI95=[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] z={d['z']:.2f} p={d['p_value']:.2e}",
            flush=True,
        )

    rng = np.random.default_rng(0)
    n = len(y)
    samples: dict[str, dict[str, list[float]]] = {
        name: {"pr_auc": [], "recall_at_p50": []} for name in preds
    }
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for name, p in preds.items():
            pb = p[idx]
            samples[name]["pr_auc"].append(float(average_precision_score(yb, pb)))
            samples[name]["recall_at_p50"].append(recall_at_precision(yb, pb))
    for name in preds:
        out["bootstrap"][name] = {
            metric: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for metric, v in samples[name].items()
        }
    for a, b in PAIRS:
        for metric in ("pr_auc", "recall_at_p50"):
            diff = np.array(samples[a][metric]) - np.array(samples[b][metric])
            out["bootstrap"][f"{a} - {b}"] = out["bootstrap"].get(f"{a} - {b}", {})
            out["bootstrap"][f"{a} - {b}"][metric] = {
                "diff": float(diff.mean()),
                "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                "p_two_sided": float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
            }
        b_ = out["bootstrap"][f"{a} - {b}"]
        print(
            f"bootstrap {a} - {b}: ΔPR={b_['pr_auc']['diff']:+.4f} CI=[{b_['pr_auc']['ci95'][0]:+.4f},{b_['pr_auc']['ci95'][1]:+.4f}] "
            f"ΔR@P.5={b_['recall_at_p50']['diff']:+.3f} CI=[{b_['recall_at_p50']['ci95'][0]:+.3f},{b_['recall_at_p50']['ci95'][1]:+.3f}]",
            flush=True,
        )
    (PROCESSED_DIR / "stat-paired.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
