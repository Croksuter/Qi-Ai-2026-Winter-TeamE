# Chainable feature engineering

The active API exposes feature construction as a small sequence of explicit,
chainable stages:

```python
from kkbox import FeatureEngineer

(
    FeatureEngineer(db_path="data/work/kkbox.duckdb")
    .build_user_context()
    .build_log_features()
    .build_transaction_features()
    .build_member_features()
    .assemble()
    .validate()
    .export("data/processed/ml_features.parquet")
)
```

Every method returns the same `FeatureEngineer` instance. Missing input tables,
missing outputs, and empty outputs fail at the stage boundary. `run()` executes
the full chain through validation when a custom subset is not needed.

The pre-refactor source tree is preserved under
`.deprecated/src-legacy-2026-08-06/`. Active orchestration must not import from
that snapshot. Transitional SQL implementations live under
`kkbox._legacy`; new orchestration and validation belong in public modules.
