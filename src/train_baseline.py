"""Baseline churn models on the exported feature tables: logistic regression and random forest.

The first study's baselines, kept naive on purpose: scikit-learn defaults, no
tuning, no class weighting. Two feature sets meet two models:

    engineeredFeature   the first study's 34 columns
    extendedFeature     34 + 12 restored raw columns + 16 sequential features

Train on the January cohort (cutoff 2017-01-31), evaluate on the February
cohort (cutoff 2017-02-28). The two cohorts share 88% of their members, so a
random split across them would score the model on members it has already
seen with near-identical features; the cutoff order is the only honest split.

Logistic regression needs numbers on one scale with no sentinels: the four
integer-coded categoricals are one-hot encoded, the sequential sentinel
(SEQ_SENTINEL) becomes NaN and is median-imputed - its flag columns
(has_prior_txn, renewal_count) already say where it was - and everything is
standardised. The forest takes the table as exported. The forest is repeated
over ``provenance.seeds()`` so its number carries a standard deviation; the
regression is deterministic and runs once.

Neither model uses an accelerator: scikit-learn's solvers are CPU code, and on
685k rows the regression converges in seconds while the forest parallelises
over every core.

Outputs, under data/processed/:

    baseline-metrics.json                          every (feature set, model) pair, with provenance
    baseline-lr-<set>.coefficients.csv             standardised coefficients
    baseline-rf-<set>.importances.csv              impurity importances (seed 0)
    predictions/temporal-0228.<model>.<set>.parquet seed-0 predictions on the 0228 cohort

Run it directly; it takes no arguments.

    python src/train_baseline.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from provenance import provenance, seeds
from steps.sequential import SEQ_SENTINEL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"

TRAIN_TAG = "0131"
EVAL_TAG = "0228"
FEATURE_SETS = ("engineeredFeature", "extendedFeature")
TARGET = "is_churn"
KEY = "user_id"
CATEGORICAL = ("city", "registered_via", "gender", "payment_method_id")
RANDOM_STATE = 0
# One forest size for every table in docs/: the first round mixed 300 here with
# 100 elsewhere, and that alone moved AUC by 0.004-0.006 (docs/review-round-1.md X1).
RF_TREES = 100

console = Console()


def load(feature_set: str, tag: str) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    path = PROCESSED_DIR / f"cutoff-{tag}.{feature_set}.parquet"
    frame = duckdb.sql(f"SELECT * FROM '{path}' ORDER BY {KEY}").df()
    return frame.drop(columns=[KEY, TARGET]), frame[TARGET].astype(int), frame[KEY].to_numpy()


def sentinel_to_nan(values: np.ndarray) -> np.ndarray:
    values = np.array(values, dtype=float)
    values[values == SEQ_SENTINEL] = np.nan
    return values


def logistic_regression(columns: pd.Index) -> Pipeline:
    categorical = [column for column in CATEGORICAL if column in columns]
    numeric = [column for column in columns if column not in categorical]
    numeric_steps = Pipeline(
        [
            ("sentinel", FunctionTransformer(sentinel_to_nan, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    columns_out = ColumnTransformer(
        [
            ("num", numeric_steps, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("columns", columns_out), ("model", LogisticRegression(max_iter=1000))])


def random_forest(seed: int = RANDOM_STATE) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=seed)


def score(y: pd.Series, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def summarise(runs: list[dict[str, float]]) -> dict[str, object]:
    out: dict[str, object] = {"runs": runs, "n": len(runs)}
    for metric in ("roc_auc", "pr_auc", "log_loss"):
        values = np.array([r[metric] for r in runs])
        out[metric] = float(values.mean())
        out[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def run() -> None:
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    inputs = [
        PROCESSED_DIR / f"cutoff-{tag}.{fs}.parquet" for fs in FEATURE_SETS for tag in (TRAIN_TAG, EVAL_TAG)
    ]
    results: dict[str, object] = {
        "provenance": provenance(
            params={"rf_trees": RF_TREES, "seeds": list(seeds()), "lr": "max_iter=1000, C=1"},
            inputs=inputs,
        ),
        "results": {},
    }
    report = Table(title=f"train {TRAIN_TAG} → evaluate {EVAL_TAG}")
    for column in ("features", "model", "train AUC", "eval AUC ± sd", "eval PR-AUC", "eval log loss", "fit s"):
        report.add_column(column, justify="right" if column not in ("features", "model") else "left")

    for feature_set in FEATURE_SETS:
        x_train, y_train, _ = load(feature_set, TRAIN_TAG)
        x_eval, y_eval, ids_eval = load(feature_set, EVAL_TAG)
        assert list(x_train.columns) == list(x_eval.columns)

        for model_name in ("logistic_regression", "random_forest"):
            model_seeds = (RANDOM_STATE,) if model_name == "logistic_regression" else seeds()
            started = time.perf_counter()
            runs: list[dict[str, float]] = []
            train_auc = float("nan")
            for seed in model_seeds:
                model = logistic_regression(x_train.columns) if model_name == "logistic_regression" else random_forest(seed)
                model.fit(x_train, y_train)
                p = model.predict_proba(x_eval)[:, 1]
                runs.append({"seed": seed, **score(y_eval, p)})
                if seed == model_seeds[0]:
                    train_auc = float(roc_auc_score(y_train, model.predict_proba(x_train)[:, 1]))
                    pd.DataFrame({KEY: ids_eval, TARGET: y_eval.to_numpy(), "p": p}).to_parquet(
                        PREDICTIONS_DIR / f"temporal-{EVAL_TAG}.{model_name}.{feature_set}.parquet", index=False
                    )
                    if model_name == "logistic_regression":
                        names = model.named_steps["columns"].get_feature_names_out()
                        pd.DataFrame({"feature": names, "coefficient": model.named_steps["model"].coef_[0]}).sort_values(
                            "coefficient", key=np.abs, ascending=False
                        ).to_csv(PROCESSED_DIR / f"baseline-lr-{feature_set}.coefficients.csv", index=False)
                    else:
                        pd.DataFrame({"feature": x_train.columns, "importance": model.feature_importances_}).sort_values(
                            "importance", ascending=False
                        ).to_csv(PROCESSED_DIR / f"baseline-rf-{feature_set}.importances.csv", index=False)
            elapsed = time.perf_counter() - started
            summary = summarise(runs)
            results["results"][f"{feature_set}/{model_name}"] = {
                "feature_set": feature_set,
                "model": model_name,
                "columns": int(x_train.shape[1]),
                "train": {"cutoff": TRAIN_TAG, "rows": int(len(y_train)), "churn": float(y_train.mean()), "roc_auc": train_auc},
                "eval": {"cutoff": EVAL_TAG, "rows": int(len(y_eval)), "churn": float(y_eval.mean()), **summary},
                "fit_seconds": round(elapsed, 1),
            }
            report.add_row(
                feature_set,
                model_name,
                f"{train_auc:.4f}",
                f"{summary['roc_auc']:.4f} ± {summary['roc_auc_std']:.4f}",
                f"{summary['pr_auc']:.4f}",
                f"{summary['log_loss']:.4f}",
                f"{elapsed:.0f}",
            )
            (PROCESSED_DIR / "baseline-metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    console.print(report)
    console.print(f"written {PROCESSED_DIR / 'baseline-metrics.json'}")


if __name__ == "__main__":
    run()
