"""Which columns carry the score: feature-set arms under one model, one protocol pair.

Two questions from the review (docs/review-round-1.md S6, S12), answered with
the same XGBoost (train_gbdt.PARAMS) on the same rows, seeds and folds, so
only the column list moves:

    attribution   34 legacy | 34 + 12 restored | 34 + 16 sequential | 62
                  - the "+0.0086 from the sequential features" claim was
                  read off a 34 -> 62 jump that added 28 columns
    label lookup  62 minus {last_is_auto_renew, last_is_cancel} - the two
                  columns that read the subscription state the label is
                  mechanically tied to; and the 62 restricted to the
                  auto-renew = 1 sub-population, where prediction has to
                  come from behaviour
    duplicates    62 minus the deterministic duplicates the review listed
                  (had_churn, cancel_exist, has_prior_txn, discount_amount,
                  is_free_plan) - they should cost nothing
    cutoff windows (only when data/processed/cutoff-<tag>.cutoffWindows.parquet
                  exists, from src/features_cutoff_windows.py): paper A's
                  cutoff-aligned window features alone, on top of the 32, and
                  on top of the 60 - anchor-aligned vs cutoff-aligned on one
                  cohort, one model

Scored on the temporal holdout (train 0131 -> evaluate 0228) and under the
merged stratified 5-fold CV, over provenance.seeds(). Writes
data/processed/feature-arms.json.

    python src/train_feature_arms.py
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from provenance import provenance, seeds
from steps.engineered_feature import EXPECTED_ML_FEATURE_COLUMNS
from steps.extended_feature import EXTENDED_ONLY_COLUMNS
from steps.sequential import SEQ_FEATURE_COLUMNS
from train_baseline import KEY, PROCESSED_DIR, TARGET
from train_gbdt import PARAMS, device, load, score, summarise

LEGACY = tuple(c for c in EXPECTED_ML_FEATURE_COLUMNS if c not in (KEY, TARGET))
LOOKUP = ("last_is_auto_renew", "last_is_cancel")
DUPLICATES = ("had_churn", "cancel_exist", "has_prior_txn", "discount_amount", "is_free_plan")
ALL = (*LEGACY, *EXTENDED_ONLY_COLUMNS, *SEQ_FEATURE_COLUMNS)

ARMS: dict[str, tuple[str, ...]] = {
    "legacy_32": LEGACY,
    "legacy_plus_restored_12": (*LEGACY, *EXTENDED_ONLY_COLUMNS),
    "legacy_plus_sequential_16": (*LEGACY, *SEQ_FEATURE_COLUMNS),
    "all_60": ALL,
    "all_minus_label_lookup": tuple(c for c in ALL if c not in LOOKUP),
    "all_minus_duplicates": tuple(c for c in ALL if c not in DUPLICATES),
}


def fit_eval(x_tr, y_tr, x_te, y_te, dev: str, seed: int) -> dict[str, float]:
    model = xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS).fit(x_tr, y_tr)
    return score(y_te, model.predict_proba(x_te)[:, 1])


def run() -> None:
    dev = device()
    print(f"device: {dev}", flush=True)
    x1, y1, id1 = load("extendedFeature", "0131")
    x2, y2, id2 = load("extendedFeature", "0228")
    assert set(ALL) == set(x1.columns), set(ALL) ^ set(x1.columns)
    arms = dict(ARMS)
    side = {t: PROCESSED_DIR / f"cutoff-{t}.cutoffWindows.parquet" for t in ("0131", "0228")}
    if all(path.exists() for path in side.values()):
        windows = {}
        for tag, ids in (("0131", id1), ("0228", id2)):
            w = duckdb.sql(f"SELECT * FROM '{side[tag]}' ORDER BY {KEY}").df()
            assert (w[KEY].to_numpy() == ids).all(), f"cutoffWindows {tag} member order"
            windows[tag] = w.drop(columns=[KEY]).astype("float32")
        window_cols = tuple(windows["0131"].columns)
        x1 = pd.concat([x1, windows["0131"]], axis=1)
        x2 = pd.concat([x2, windows["0228"]], axis=1)
        arms["cutoff_windows_only"] = window_cols
        arms["legacy_32_plus_cutoff_windows"] = (*LEGACY, *window_cols)
        arms["all_60_plus_cutoff_windows"] = (*ALL, *window_cols)
        print(f"cutoff-window side table joined: {len(window_cols)} columns", flush=True)
    xm = pd.concat([x1, x2], ignore_index=True)
    ym = np.concatenate([y1, y2])
    out: dict[str, object] = {
        "provenance": provenance(
            params={**PARAMS, "device": dev, "seeds": list(seeds()), "folds": 5},
            inputs=[
                PROCESSED_DIR / f"cutoff-{t}.extendedFeature.parquet" for t in ("0131", "0228")
            ],
        ),
        "arms": {k: list(v) for k, v in arms.items()},
        "results": {},
    }
    auto_renew_train = x1["last_is_auto_renew"].to_numpy() == 1
    auto_renew_eval = x2["last_is_auto_renew"].to_numpy() == 1
    populations = {
        "all_members": (np.ones(len(x1), bool), np.ones(len(x2), bool)),
        "auto_renew_only": (auto_renew_train, auto_renew_eval),
    }
    existing = {}
    out_path = PROCESSED_DIR / "feature-arms.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8")).get("results", {})
    for arm, columns in arms.items():
        cols = list(columns)
        for pop, (m_tr, m_te) in populations.items():
            if pop == "auto_renew_only" and arm != "all_minus_label_lookup":
                continue
            key = f"{arm}/{pop}"
            if key in existing:
                out["results"][key] = existing[key]
                print(f"{key:44s} already scored, kept", flush=True)
                continue
            started = time.perf_counter()
            temporal = [
                {
                    "seed": s,
                    **fit_eval(x1.loc[m_tr, cols], y1[m_tr], x2.loc[m_te, cols], y2[m_te], dev, s),
                }
                for s in seeds()
            ]
            entry: dict[str, object] = {
                "columns": len(cols),
                "temporal_0131_to_0228": {
                    **summarise(temporal),
                    "train_rows": int(m_tr.sum()),
                    "eval_rows": int(m_te.sum()),
                    "eval_churn": float(y2[m_te].mean()),
                },
            }
            if pop == "all_members":
                folds = []
                for s in seeds():
                    for fold, (tr, te) in enumerate(
                        StratifiedKFold(5, shuffle=True, random_state=s).split(xm, ym)
                    ):
                        folds.append(
                            {
                                "seed": s,
                                "fold": fold,
                                **fit_eval(
                                    xm.iloc[tr][cols], ym[tr], xm.iloc[te][cols], ym[te], dev, s
                                ),
                            }
                        )
                entry["merged_stratified_5fold"] = summarise(folds)
            entry["seconds"] = round(time.perf_counter() - started)
            out["results"][key] = entry
            t = entry["temporal_0131_to_0228"]
            cv = entry.get("merged_stratified_5fold")
            print(
                f"{key:44s} cols={len(cols):2d} temporal AUC={t['roc_auc']:.4f}±{t['roc_auc_std']:.4f} "
                f"PR={t['pr_auc']:.4f}±{t['pr_auc_std']:.4f}"
                + (
                    f" | CV AUC={cv['roc_auc']:.4f}±{cv['roc_auc_std']:.4f} PR={cv['pr_auc']:.4f}"
                    if cv
                    else ""
                )
                + f" ({entry['seconds']}s)",
                flush=True,
            )
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
