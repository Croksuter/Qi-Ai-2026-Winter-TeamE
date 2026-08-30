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
standardised. The forest takes the table as exported.

Neither model uses an accelerator: scikit-learn's solvers are CPU code, and on
685k rows the regression converges in seconds while the forest parallelises
over every core. torch is imported only to report which device the
environment offers (CUDA on the GPU box), for the models that come after
these baselines.

Outputs, under data/processed/:

    baseline-metrics.json                  every (feature set, model) pair
    baseline-lr-<set>.coefficients.csv     standardised coefficients
    baseline-rf-<set>.importances.csv      impurity importances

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
import torch
from rich.console import Console
from rich.table import Table
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from steps.sequential import SEQ_SENTINEL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_TAG = "0131"
EVAL_TAG = "0228"
FEATURE_SETS = ("engineeredFeature", "extendedFeature")
TARGET = "is_churn"
KEY = "user_id"
CATEGORICAL = ("city", "registered_via", "gender", "payment_method_id")
RANDOM_STATE = 0

console = Console()


def accelerator() -> str:
    if torch.cuda.is_available():
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(feature_set: str, tag: str) -> tuple[pd.DataFrame, pd.Series]:
    path = PROCESSED_DIR / f"cutoff-{tag}.{feature_set}.parquet"
    frame = duckdb.sql(f"SELECT * FROM '{path}' ORDER BY {KEY}").df()
    return frame.drop(columns=[KEY, TARGET]), frame[TARGET].astype(int)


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
    return Pipeline(
        [
            ("columns", columns_out),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)


def score(y: pd.Series, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def run() -> None:
    console.print(f"[bold]accelerator available:[/] {accelerator()} (baselines run on CPU)")
    results: dict[str, dict[str, object]] = {}
    report = Table(title=f"train {TRAIN_TAG} → evaluate {EVAL_TAG}")
    for column in (
        "features",
        "model",
        "train AUC",
        "eval AUC",
        "eval PR-AUC",
        "eval log loss",
        "fit s",
    ):
        report.add_column(
            column, justify="right" if column not in ("features", "model") else "left"
        )

    for feature_set in FEATURE_SETS:
        x_train, y_train = load(feature_set, TRAIN_TAG)
        x_eval, y_eval = load(feature_set, EVAL_TAG)
        assert list(x_train.columns) == list(x_eval.columns)

        for model_name, model in (
            ("logistic_regression", logistic_regression(x_train.columns)),
            ("random_forest", random_forest()),
        ):
            started = time.perf_counter()
            model.fit(x_train, y_train)
            elapsed = time.perf_counter() - started
            train_metrics = score(y_train, model.predict_proba(x_train)[:, 1])
            eval_metrics = score(y_eval, model.predict_proba(x_eval)[:, 1])
            results[f"{feature_set}/{model_name}"] = {
                "feature_set": feature_set,
                "model": model_name,
                "columns": int(x_train.shape[1]),
                "train": {"cutoff": TRAIN_TAG, "rows": len(y_train), **train_metrics},
                "eval": {"cutoff": EVAL_TAG, "rows": len(y_eval), **eval_metrics},
                "fit_seconds": round(elapsed, 1),
            }
            report.add_row(
                feature_set,
                model_name,
                f"{train_metrics['roc_auc']:.4f}",
                f"{eval_metrics['roc_auc']:.4f}",
                f"{eval_metrics['pr_auc']:.4f}",
                f"{eval_metrics['log_loss']:.4f}",
                f"{elapsed:.0f}",
            )

            if model_name == "logistic_regression":
                names = model.named_steps["columns"].get_feature_names_out()
                weights = pd.DataFrame(
                    {"feature": names, "coefficient": model.named_steps["model"].coef_[0]}
                ).sort_values("coefficient", key=np.abs, ascending=False)
                weights.to_csv(
                    PROCESSED_DIR / f"baseline-lr-{feature_set}.coefficients.csv", index=False
                )
            else:
                weights = pd.DataFrame(
                    {"feature": x_train.columns, "importance": model.feature_importances_}
                ).sort_values("importance", ascending=False)
                weights.to_csv(
                    PROCESSED_DIR / f"baseline-rf-{feature_set}.importances.csv", index=False
                )

    console.print(report)
    (PROCESSED_DIR / "baseline-metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    console.print(f"written {PROCESSED_DIR / 'baseline-metrics.json'}")


if __name__ == "__main__":
    run()
