"""The naive baselines under the WSDM Cup 2018 paper's local-validation protocol, with variance.

Li et al. (An Ensemble Approach to Streaming Service Churn Prediction, WSDM
Cup 2018) merge train.csv and train_v2.csv - our cutoffs 0131 and 0228 - and
report stratified 5-fold CV log-loss and AUC. This script scores our exported
feature tables the same way, and adds what the first round lacked:

- every fold's value is kept, and the stratified split is repeated over
  ``provenance.seeds()`` so a mean carries a standard deviation across both
  fold assignment and model seed;
- a second split grouped by user_id (deterministic, run once): 88% of
  members sit in both cutoffs, so a stratified split lets a member's
  other-cutoff row into the training folds, and the grouped split measures
  what that overlap is worth to the model;
- the merged cohort's row count, churn rate and member overlap are written to
  the JSON instead of stdout.

Writes data/processed/baseline-cv-like-A.json. See docs/comparison-paper-A.md
for the reading of the numbers.

    python src/train_baseline_cv.py
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from provenance import provenance, seeds
from train_baseline import KEY, PROCESSED_DIR, RF_TREES, TARGET, logistic_regression

FEATURE_SETS = ("engineeredFeature", "extendedFeature")
METRICS = ("roc_auc", "pr_auc", "log_loss")


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def summarise(folds: list[dict[str, float]]) -> dict[str, object]:
    out: dict[str, object] = {"folds": folds, "n": len(folds)}
    for metric in METRICS:
        values = np.array([f[metric] for f in folds])
        out[metric] = float(values.mean())
        out[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def make(model_name: str, columns: pd.Index, seed: int):
    if model_name == "logistic_regression":
        return logistic_regression(columns)
    return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=seed)


def run() -> None:
    inputs = [
        PROCESSED_DIR / f"cutoff-{tag}.{fs}.parquet" for fs in FEATURE_SETS for tag in ("0131", "0228")
    ]
    out: dict[str, object] = {
        "provenance": provenance(
            params={"rf_trees": RF_TREES, "seeds": list(seeds()), "folds": 5}, inputs=inputs
        ),
        "cohort": {},
        "results": {},
    }
    for feature_set in FEATURE_SETS:
        frames = []
        for tag in ("0131", "0228"):
            f = duckdb.sql(f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.{feature_set}.parquet'").df()
            f["cutoff"] = tag
            frames.append(f)
        df = pd.concat(frames, ignore_index=True)
        x = df.drop(columns=[KEY, TARGET, "cutoff"])
        y = df[TARGET].astype(int).to_numpy()
        groups = df[KEY].to_numpy()
        members = df.groupby(KEY)["cutoff"].nunique()
        out["cohort"][feature_set] = {
            "rows": int(len(df)),
            "churn": float(y.mean()),
            "members": int(len(members)),
            "members_in_both_cutoffs": int((members == 2).sum()),
            "rows_from_members_in_both": float((members == 2).sum() * 2 / len(df)),
        }
        print(f"[{feature_set}] rows={len(df):,} churn={y.mean():.4f} both={(members == 2).sum():,}", flush=True)

        for model_name in ("logistic_regression", "random_forest"):
            started = time.perf_counter()
            stratified: list[dict[str, float]] = []
            for seed in seeds():
                splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(splitter.split(x, y)):
                    model = make(model_name, x.columns, seed)
                    model.fit(x.iloc[tr], y[tr])
                    stratified.append(
                        {"seed": seed, "fold": fold, **score(y[te], model.predict_proba(x.iloc[te])[:, 1])}
                    )
            grouped: list[dict[str, float]] = []
            for fold, (tr, te) in enumerate(GroupKFold(5).split(x, y, groups)):
                model = make(model_name, x.columns, seeds()[0])
                model.fit(x.iloc[tr], y[tr])
                grouped.append(
                    {"seed": seeds()[0], "fold": fold, **score(y[te], model.predict_proba(x.iloc[te])[:, 1])}
                )
            elapsed = round(time.perf_counter() - started)
            for split_name, folds in (("stratified", stratified), ("grouped_by_member", grouped)):
                r = summarise(folds)
                r["seconds"] = elapsed
                out["results"][f"{feature_set}/{model_name}/{split_name}"] = r
                print(
                    f"[{feature_set}] {model_name:20s} {split_name:18s} "
                    f"AUC={r['roc_auc']:.4f}±{r['roc_auc_std']:.4f} PR={r['pr_auc']:.4f}±{r['pr_auc_std']:.4f} "
                    f"logloss={r['log_loss']:.4f} (n={r['n']})",
                    flush=True,
                )
            (PROCESSED_DIR / "baseline-cv-like-A.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
