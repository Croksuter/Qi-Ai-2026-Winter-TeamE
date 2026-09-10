"""The naive baselines under the Stanford CS229 paper's split, scored the way it scores.

Nimmagadda, Subramaniam and Wong (Churn prediction of subscription user for
a music streaming service, 2017) hold out 20% of a merged ~1.8M-row set,
stratified, and report recall at precision 0.5 off the precision-recall
curve. This script applies that split to our merged 0131+0228 exports and
also scores the temporal 0131 -> 0228 holdout the same way, so the recall
numbers in docs/comparison-paper-A.md sit on stated base rates. Because 88%
of members sit in both cutoffs, the B-like split is run twice: stratified as
B did it, and grouped by member so no member's other-cutoff row lands in the
training side (docs/review-round-1.md C10).

Writes data/processed/baseline-recall-at-precision.json.

    python src/train_baseline_recall.py
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from provenance import provenance
from train_baseline import KEY, PROCESSED_DIR, RF_TREES, TARGET, logistic_regression


def recall_at_precision(y, p, target=0.5):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec[:-1] >= target
    return float(rec[:-1][ok].max()) if ok.any() else 0.0


def load(fs, tag):
    f = duckdb.sql(f"SELECT * FROM '{PROCESSED_DIR}/cutoff-{tag}.{fs}.parquet'").df()
    return f.drop(columns=[KEY, TARGET]), f[TARGET].astype(int).values, f[KEY].values


out = {
    "provenance": provenance(
        params={"rf_trees": RF_TREES, "random_state": 0, "test_size": 0.2},
        inputs=[
            PROCESSED_DIR / f"cutoff-{t}.{f}.parquet"
            for f in ("engineeredFeature", "extendedFeature")
            for t in ("0131", "0228")
        ],
    ),
    "results": {},
}
for fs in ("engineeredFeature", "extendedFeature"):
    X1, y1, g1 = load(fs, "0131")
    X2, y2, g2 = load(fs, "0228")
    Xm = pd.concat([X1, X2], ignore_index=True)
    ym = np.concatenate([y1, y2])
    Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.2, stratify=ym, random_state=0)
    gm = np.concatenate([g1, g2])
    gtr, gte = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(Xm, ym, gm))
    protocols = {
        "B_like_merged_80_20": (Xtr, ytr, Xte, yte),
        "B_like_merged_80_20_grouped_by_member": (Xm.iloc[gtr], ym[gtr], Xm.iloc[gte], ym[gte]),
        "temporal_0131_to_0228": (X1, y1, X2, y2),
    }
    for model_name, make in (
        ("logistic_regression", lambda c=X1.columns: logistic_regression(c)),
        (
            "random_forest",
            lambda: RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=0),
        ),
    ):
        for proto, (a, b, c, d) in protocols.items():
            t0 = time.perf_counter()
            m = make()
            m.fit(a, b)
            p = m.predict_proba(c)[:, 1]
            r = {
                "pr_auc": float(average_precision_score(d, p)),
                "roc_auc": float(roc_auc_score(d, p)),
                "recall_at_p50": recall_at_precision(d, p),
                "test_churn": float(d.mean()),
                "seconds": round(time.perf_counter() - t0),
            }
            out["results"][f"{fs}/{model_name}/{proto}"] = r
            print(
                f"[{fs}] {model_name:20s} {proto:22s} PR-AUC={r['pr_auc']:.4f} ROC={r['roc_auc']:.4f} recall@P0.5={r['recall_at_p50']:.3f} churn={r['test_churn']:.4f} ({r['seconds']}s)",
                flush=True,
            )
(PROCESSED_DIR / "baseline-recall-at-precision.json").write_text(json.dumps(out, indent=2))
print("DONE")
