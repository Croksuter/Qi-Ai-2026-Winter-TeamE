"""E9: the cohort-cleaning ablation with its confounds controlled.

The first ablation's fixed-test column still confounded two things the
review named: each stage trains on a different number of rows, and the
forest was a single seed whose stage-to-stage differences turned out to sit
inside row-order noise. This run holds both:

    size control    every stage's training set is stratified-downsampled to
                    the S3 size (685,528 members), so only *composition*
                    differs stage to stage; the full-size arm is kept beside
                    it so the row-count effect is the difference of the two
    seed control    LR once (deterministic), RF-100 over seeds 0-4 with the
                    sampling redrawn per seed - a stage difference has to
                    beat the seed sd to be claimed

Evaluation is always the fixed canonical 0228 cohort. Reads the ablation
parquets (src/ablation_cohort_stages.py must have built them under the
current code digest). Writes data/processed/ablation-controlled.json,
resumable per (stage, size, model).

    python src/ablation_controlled.py
"""

from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ablation_cohort_stages import STAGES, cached, load, stage_members
from ablation_cohort_stages import ABLATION_DIR as _ABL
from provenance import provenance, seeds
from train_baseline import PROCESSED_DIR, RF_TREES, TARGET, logistic_regression, random_forest

OUT = PROCESSED_DIR / "ablation-controlled.json"


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}


def downsample(mask: np.ndarray, y: np.ndarray, target: int, seed: int) -> np.ndarray:
    """A stratified subset of ``mask`` with ``target`` members, label shares kept."""

    idx = np.flatnonzero(mask)
    if len(idx) <= target:
        return mask
    rng = np.random.default_rng(seed)
    keep = []
    for label in (0, 1):
        members = idx[y[idx] == label]
        take = round(target * (len(members) / len(idx)))
        keep.append(rng.choice(members, take, replace=False))
    out = np.zeros_like(mask)
    out[np.concatenate(keep)] = True
    return out


def run() -> None:
    for tag in ("0131", "0228"):
        assert cached(_ABL / f"cutoff-{tag}.ml_features.parquet"), f"stale ablation parquet {tag}"
    train_features, train_reasons = load("0131")
    eval_features, eval_reasons = load("0228")
    train_masks = stage_members(train_features, train_reasons)
    eval_mask = stage_members(eval_features, eval_reasons)["S3_anchor_in_target_month"]
    columns = [c for c in train_features.columns if c not in ("user_id", TARGET)]
    x_eval = eval_features.loc[eval_mask, columns]
    y_eval = eval_features.loc[eval_mask, TARGET].to_numpy()
    s3_size = int(train_masks["S3_anchor_in_target_month"].sum())

    existing = (
        json.loads(OUT.read_text(encoding="utf-8")).get("results", {}) if OUT.exists() else {}
    )
    out: dict[str, object] = {
        "provenance": provenance(
            params={"rf_trees": RF_TREES, "seeds": list(seeds()), "s3_size": s3_size},
            inputs=[_ABL / f"cutoff-{t}.ml_features.parquet" for t in ("0131", "0228")],
        ),
        "fixed_test": {"rows": int(len(y_eval)), "churn": float(y_eval.mean())},
        "results": existing,
    }

    for stage in STAGES:
        base_mask = train_masks[stage]
        for size_arm in ("full_size", "downsampled_to_s3"):
            for model_name in ("logistic_regression", "random_forest"):
                key = f"{stage}/{size_arm}/{model_name}"
                if key in out["results"]:
                    print(f"{key:64s} already scored, kept", flush=True)
                    continue
                started = time.perf_counter()
                runs = []
                model_seeds = (0,) if model_name == "logistic_regression" else seeds()
                for seed in model_seeds:
                    mask = (
                        base_mask
                        if size_arm == "full_size"
                        else downsample(base_mask, train_features[TARGET].to_numpy(), s3_size, seed)
                    )
                    x_train = train_features.loc[mask, columns]
                    y_train = train_features.loc[mask, TARGET].to_numpy()
                    model = (
                        logistic_regression(x_train.columns)
                        if model_name == "logistic_regression"
                        else random_forest(seed)
                    )
                    model.fit(x_train, y_train)
                    runs.append(
                        {
                            "seed": seed,
                            "train_rows": int(mask.sum()),
                            "train_churn": float(y_train.mean()),
                            **score(y_eval, model.predict_proba(x_eval)[:, 1]),
                        }
                    )
                aucs = np.array([r["roc_auc"] for r in runs])
                prs = np.array([r["pr_auc"] for r in runs])
                out["results"][key] = {
                    "runs": runs,
                    "roc_auc": float(aucs.mean()),
                    "roc_auc_std": float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0,
                    "pr_auc": float(prs.mean()),
                    "pr_auc_std": float(prs.std(ddof=1)) if len(prs) > 1 else 0.0,
                    "seconds": round(time.perf_counter() - started),
                }
                r = out["results"][key]
                print(
                    f"{key:64s} AUC={r['roc_auc']:.4f}±{r['roc_auc_std']:.4f} "
                    f"PR={r['pr_auc']:.4f}±{r['pr_auc_std']:.4f} n={runs[0]['train_rows']:,} ({r['seconds']}s)",
                    flush=True,
                )
                OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
