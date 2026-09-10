"""Run the experiments described by experiments/*.yml on the exported feature tables.

    python src/experiment.py experiments/baseline.yml [more.yml ...]

One yml = one experiment: a feature table, a split, a sampler, a list of
models and their parameters, seeds. A parameter given as a list is a grid
and expands into one run per combination. Results go to
data/processed/experiments/<name>.json; the printed line per run is the
same numbers. See experiments/baseline.yml for every key.
"""

import itertools
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "experiments"

KEY, TARGET = "user_id", "is_churn"
CATEGORICAL = ("city", "registered_via", "gender", "payment_method_id")
SENTINEL = -999  # the sequential features' "nothing to aggregate" value
METRICS = ("roc_auc", "pr_auc", "log_loss", "recall_at_precision", "recall_at_threshold", "precision_at_threshold")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load(features: str, cutoffs: list[str], include: list[str] | None, exclude: list[str] | None):
    """Rows of the given cutoffs stacked; returns (X, y, user_id)."""
    frame = pd.concat(
        [duckdb.sql(f"SELECT * FROM '{PROCESSED}/cutoff-{tag}.{features}.parquet' ORDER BY {KEY}").df()
         for tag in cutoffs],
        ignore_index=True,
    )
    x = frame.drop(columns=[KEY, TARGET])
    if include:
        x = x[list(include)]
    if exclude:
        x = x.drop(columns=list(exclude))
    return x.astype("float32"), frame[TARGET].to_numpy(np.int32), frame[KEY].to_numpy()


def split_indices(kind: str, y: np.ndarray, ids: np.ndarray, seed: int,
                  test_size: float, folds: int, group_by_member: bool):
    """Yield (name, train_idx, test_idx) over one stacked table for one seed."""
    if kind == "holdout":
        if group_by_member:
            tr, te = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(y, y, ids))
        else:
            tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
        yield "holdout", tr, te
    elif kind == "kfold":
        if group_by_member:
            parts = GroupKFold(folds).split(y, y, ids)
        else:
            parts = StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y)
        for fold, (tr, te) in enumerate(parts):
            yield f"fold{fold}", tr, te
    else:
        raise ValueError(f"unknown split kind {kind}")


def sample(kind: str, ratio: float, k_neighbors: int, x: pd.DataFrame, y: np.ndarray, seed: int):
    """Resample the training rows; ratio = minority / majority after sampling."""
    if kind == "none":
        return x, y
    if kind == "random_under":
        sampler = RandomUnderSampler(sampling_strategy=ratio, random_state=seed)
    elif kind == "random_over":
        sampler = RandomOverSampler(sampling_strategy=ratio, random_state=seed)
    elif kind == "smote_nc":
        # SMOTE interpolates, so the sentinel has to become a real value first
        x = x.mask(x == SENTINEL)
        x = x.fillna(x.median())
        cat_idx = [i for i, c in enumerate(x.columns) if c in CATEGORICAL]
        sampler = SMOTENC(categorical_features=cat_idx, sampling_strategy=ratio,
                          k_neighbors=k_neighbors, random_state=seed)
    else:
        raise ValueError(f"unknown sampling kind {kind}")
    xs, ys = sampler.fit_resample(x, y)
    return pd.DataFrame(xs, columns=x.columns), np.asarray(ys, dtype=np.int32)


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def sentinel_to_nan(values):
    values = np.array(values, dtype=float)
    values[values == SENTINEL] = np.nan
    return values


def make_model(kind: str, params: dict, columns: pd.Index, seed: int):
    if kind == "logistic_regression":
        # one-hot categoricals, sentinel -> NaN -> median, standardise; the linear model needs it
        categorical = [c for c in CATEGORICAL if c in columns]
        numeric = [c for c in columns if c not in categorical]
        numeric_steps = Pipeline([
            ("sentinel", FunctionTransformer(sentinel_to_nan, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        prep = ColumnTransformer([("num", numeric_steps, numeric),
                                  ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
        return Pipeline([("columns", prep), ("model", LogisticRegression(random_state=seed, **params))])
    if kind == "random_forest":
        return RandomForestClassifier(random_state=seed, **{"n_jobs": -1, **params})
    if kind == "xgboost":
        return xgb.XGBClassifier(random_state=seed, **{"tree_method": "hist", **params})
    raise ValueError(f"unknown model kind {kind}")


def expand(spec: dict) -> list[tuple[str, dict]]:
    """A dict whose values may be lists -> every combination, each with a 'k=v,k=v' label."""
    fixed = {k: v for k, v in spec.items() if not isinstance(v, list)}
    grid = {k: v for k, v in spec.items() if isinstance(v, list)}
    if not grid:
        return [("", fixed)]
    out = []
    for values in itertools.product(*grid.values()):
        chosen = dict(zip(grid, values))
        out.append((",".join(f"{k}={v}" for k, v in chosen.items()), {**fixed, **chosen}))
    return out


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def score(y: np.ndarray, p: np.ndarray, precision_target: float, threshold: float) -> dict:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = precision[:-1] >= precision_target
    predicted = p >= threshold
    tp = float((predicted & (y == 1)).sum())
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(log_loss(y, p)),
        "recall_at_precision": float(recall[:-1][ok].max()) if ok.any() else 0.0,
        "recall_at_threshold": tp / max(float((y == 1).sum()), 1),
        "precision_at_threshold": tp / max(float(predicted.sum()), 1),
    }


def summarise(runs: list[dict]) -> dict:
    out = {"n": len(runs), "runs": runs}
    for m in METRICS:
        values = np.array([r[m] for r in runs])
        out[m] = float(values.mean())
        out[f"{m}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return out


def provenance(cfg: dict) -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain") != "",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": {m: __import__(m).__version__ for m in ("sklearn", "xgboost", "imblearn", "duckdb", "numpy")},
        "config": cfg,
    }


# --------------------------------------------------------------------------
# one experiment
# --------------------------------------------------------------------------
def run(path: Path) -> None:
    cfg = yaml.safe_load(path.read_text())

    # ---- parse the yml once, into plain values -------------------------
    name = cfg.get("name", path.stem)
    features = cfg["features"]
    include = cfg.get("columns", {}).get("include")
    exclude = cfg.get("columns", {}).get("exclude")
    seeds = list(cfg.get("seeds", [0]))
    save_predictions = bool(cfg.get("save_predictions", False))
    precision_target = cfg.get("metrics", {}).get("recall_at_precision", 0.5)
    threshold = cfg.get("metrics", {}).get("threshold", 0.5)

    split = cfg["split"]
    split_kind = split["kind"]
    train_cutoffs = [str(c) for c in split.get("train", [])]
    test_cutoff = str(split["test"]) if "test" in split else None
    cutoffs = [str(c) for c in split.get("cutoffs", [])]
    test_size = float(split.get("test_size", 0.2))
    folds = int(split.get("folds", 5))
    group_by_member = bool(split.get("group_by_member", False))

    # samplers: (label, kind, ratio, k_neighbors); grid keys other than kind go into the label
    sampling = cfg.get("sampling", {"kind": "none"})
    grid_keys = [k for k, v in sampling.items() if isinstance(v, list) and k != "kind"]
    samplers = []
    for _, s in expand(sampling):
        kind = s.get("kind", "none")
        label = kind + ("[" + ",".join(f"{k}={s[k]}" for k in grid_keys) + "]" if kind != "none" and grid_keys else "")
        if label not in [lab for lab, *_ in samplers]:  # 'none' ignores ratio: one entry, not one per ratio
            samplers.append((label, kind, float(s.get("ratio", 1.0)), int(s.get("k_neighbors", 5))))

    # models: (label, kind, params); every yml key but name/kind is a constructor argument
    models = []
    for m in cfg["models"]:
        m = dict(m)
        model_name, model_kind = m.pop("name"), m.pop("kind")
        for param_label, params in expand(m):
            models.append((model_name + (f"[{param_label}]" if param_label else ""), model_kind, params))

    # ---- data --------------------------------------------------------------
    if split_kind == "temporal":
        x_train, y_train, _ = load(features, train_cutoffs, include, exclude)
        x_test, y_test, ids_test = load(features, [test_cutoff], include, exclude)
    else:
        x_all, y_all, ids_all = load(features, cutoffs, include, exclude)

    # ---- fit every (seed, split, sampler, model) ----------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{name}.json"
    results = {"provenance": provenance(cfg), "results": {}}
    runs = {f"{sampler_label}/{model_label}": [] for sampler_label, *_ in samplers for model_label, *_ in models}
    started = time.perf_counter()
    for seed in seeds:
        if split_kind == "temporal":
            parts = [("temporal", x_train, y_train, x_test, y_test, ids_test)]
        else:
            parts = [(part, x_all.iloc[tr], y_all[tr], x_all.iloc[te], y_all[te], ids_all[te])
                     for part, tr, te in split_indices(split_kind, y_all, ids_all, seed,
                                                       test_size, folds, group_by_member)]
        for part, x_tr, y_tr, x_te, y_te, id_te in parts:
            for sampler_label, sampler_kind, ratio, k_neighbors in samplers:
                xs, ys = sample(sampler_kind, ratio, k_neighbors, x_tr, y_tr, seed)
                for model_label, model_kind, params in models:
                    label = f"{sampler_label}/{model_label}"
                    t0 = time.perf_counter()
                    model = make_model(model_kind, params, xs.columns, seed).fit(xs, ys)
                    p = model.predict_proba(x_te)[:, 1]
                    entry = {"seed": seed, "split": part, "train_rows": int(len(ys)),
                             "train_churn": float(ys.mean()), "test_rows": int(len(y_te)),
                             "test_churn": float(y_te.mean()), "seconds": round(time.perf_counter() - t0, 1),
                             **score(y_te, p, precision_target, threshold)}
                    runs[label].append(entry)
                    print(f"{name} seed={seed} {part:8s} {label:48s} "
                          f"AUC={entry['roc_auc']:.4f} PR={entry['pr_auc']:.4f} logloss={entry['log_loss']:.4f} "
                          f"R@P{precision_target}={entry['recall_at_precision']:.3f} ({entry['seconds']}s)", flush=True)
                    if save_predictions and seed == seeds[0]:
                        pred_path = OUT / "predictions" / f"{name}.{label.replace('/', '.')}.{part}.parquet"
                        pred_path.parent.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame({KEY: id_te, TARGET: y_te, "p": p}).to_parquet(pred_path, index=False)
            results["results"] = {label: summarise(r) for label, r in runs.items() if r}
            out_path.write_text(json.dumps(results, indent=1))

    print(f"\n{name}: {round(time.perf_counter() - started)}s -> {out_path}")
    for label, r in results["results"].items():
        print(f"  {label:48s} AUC={r['roc_auc']:.4f}±{r['roc_auc_std']:.4f} PR={r['pr_auc']:.4f}±{r['pr_auc_std']:.4f} "
              f"logloss={r['log_loss']:.4f} R@P{precision_target}={r['recall_at_precision']:.3f} (n={r['n']})")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(Path(arg))
