"""Does a member's February row give away their January label in the merged CV?

Paper A's protocol merges the two labelled cohorts and cross-validates over
the rows. A member who is in the 0228 cohort must have re-subscribed after
their February expiry, so - for the 88% of members present in both - the
mere existence of their 0228 row implies label_0131 = 0, and that row's
features (which include February transactions) sit in the training folds
next to the 0131 row they explain. The review (docs/review-round-1.md X6)
asked how much of that a model can actually exploit. Three measurements:

    answer sheet    train on 0228 features, predict label_0131 of the same
                    member (members in both cohorts, grouped 5-fold): AUC far
                    above 0.5 means the February row encodes the January label
    pooled vs own   the merged stratified CV's out-of-fold predictions, scored
                    per cutoff, against each cutoff's own 5-fold CV - if the
                    pooled model scores the 0131 rows higher than a model
                    that never saw a February row, the overlap is being used
    cutoff feature  the merged CV with `cutoff` added as a column - a free
                    gain would mean month identity itself carries signal

XGBoost (train_gbdt.PARAMS), seeds from provenance. Writes
data/processed/diag-merged-leakage.json.

    python src/diag_merged_leakage.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from provenance import provenance, seeds
from train_baseline import PROCESSED_DIR
from train_gbdt import PARAMS, device, load


def fit_predict(x_tr, y_tr, x_te, dev: str, seed: int) -> np.ndarray:
    return (
        xgb.XGBClassifier(device=dev, random_state=seed, **PARAMS)
        .fit(x_tr, y_tr)
        .predict_proba(x_te)[:, 1]
    )


def run() -> None:
    dev = device()
    x1, y1, id1 = load("extendedFeature", "0131")
    x2, y2, id2 = load("extendedFeature", "0228")
    out: dict[str, object] = {
        "provenance": provenance(
            params={**PARAMS, "device": dev, "seeds": list(seeds())},
            inputs=[
                PROCESSED_DIR / f"cutoff-{t}.extendedFeature.parquet" for t in ("0131", "0228")
            ],
        )
    }

    # 1. answer sheet: 0228 features -> label_0131, members in both cohorts
    both = np.intersect1d(id1, id2)
    pos1 = pd.Series(np.arange(len(id1)), index=id1).loc[both].to_numpy()
    pos2 = pd.Series(np.arange(len(id2)), index=id2).loc[both].to_numpy()
    x_feb, y_jan = x2.iloc[pos2].reset_index(drop=True), y1[pos1]
    oof = np.zeros(len(both))
    for tr, te in GroupKFold(5).split(x_feb, y_jan, both):
        oof[te] = fit_predict(x_feb.iloc[tr], y_jan[tr], x_feb.iloc[te], dev, seeds()[0])
    out["answer_sheet"] = {
        "members_in_both": len(both),
        "label_0131_churn_among_them": float(y_jan.mean()),
        "roc_auc": float(roc_auc_score(y_jan, oof)),
        "pr_auc": float(average_precision_score(y_jan, oof)),
        "note": "0228 features predicting the same member's 0131 label, grouped 5-fold",
    }
    print("answer sheet:", out["answer_sheet"], flush=True)

    # 2. pooled CV scored per cutoff vs each cutoff's own CV
    xm = pd.concat([x1, x2], ignore_index=True)
    ym = np.concatenate([y1, y2])
    cutoff = np.concatenate([np.zeros(len(y1), int), np.ones(len(y2), int)])
    pooled_by_cutoff = {"0131": [], "0228": []}
    own = {"0131": [], "0228": []}
    with_cutoff_col = []
    for seed in seeds():
        oof = np.zeros(len(ym))
        oof_c = np.zeros(len(ym))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(xm, ym):
            oof[te] = fit_predict(xm.iloc[tr], ym[tr], xm.iloc[te], dev, seed)
            xc = xm.assign(cutoff=cutoff.astype("float32"))
            oof_c[te] = fit_predict(xc.iloc[tr], ym[tr], xc.iloc[te], dev, seed)
        for tag, flag in (("0131", 0), ("0228", 1)):
            m = cutoff == flag
            pooled_by_cutoff[tag].append(float(roc_auc_score(ym[m], oof[m])))
        with_cutoff_col.append(float(roc_auc_score(ym, oof_c)))
        for tag, (x, y) in (("0131", (x1, y1)), ("0228", (x2, y2))):
            oof_own = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
                oof_own[te] = fit_predict(x.iloc[tr], y[tr], x.iloc[te], dev, seed)
            own[tag].append(float(roc_auc_score(y, oof_own)))
    out["pooled_vs_own"] = {
        tag: {
            "pooled_cv_scored_on_this_cutoff": {
                "mean": float(np.mean(pooled_by_cutoff[tag])),
                "std": float(np.std(pooled_by_cutoff[tag], ddof=1)),
            },
            "own_cutoff_cv": {
                "mean": float(np.mean(own[tag])),
                "std": float(np.std(own[tag], ddof=1)),
            },
            "gain_from_pooling": float(np.mean(pooled_by_cutoff[tag]) - np.mean(own[tag])),
        }
        for tag in ("0131", "0228")
    }
    out["merged_cv_with_cutoff_column"] = {
        "mean": float(np.mean(with_cutoff_col)),
        "std": float(np.std(with_cutoff_col, ddof=1)),
    }
    for tag, r in out["pooled_vs_own"].items():
        print(
            f"{tag}: pooled-on-cutoff AUC={r['pooled_cv_scored_on_this_cutoff']['mean']:.4f} own-CV AUC={r['own_cutoff_cv']['mean']:.4f} gain={r['gain_from_pooling']:+.4f}",
            flush=True,
        )
    print(
        f"merged CV with cutoff column: {out['merged_cv_with_cutoff_column']['mean']:.4f}",
        flush=True,
    )
    (PROCESSED_DIR / "diag-merged-leakage.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    run()
