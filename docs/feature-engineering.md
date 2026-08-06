# Chainable feature engineering

The active API exposes every feature table as an atomic chain step:

```python
from kkbox import FeatureEngineer

(
    FeatureEngineer(db_path="data/work/kkbox.duckdb")
    .last_transaction()
    .membership_history()
    .filter_logs()
    .log_features()
    .transaction_features()
    .member_features()
    .assemble()
    .validate()
    .export("data/processed/ml_features.parquet")
)
```

Every method returns the same `FeatureEngineer` instance. Missing input tables,
missing outputs, and empty outputs fail at the stage boundary. `run()` executes
the full chain through validation when a custom subset is not needed. The
coarser `build_user_context()`, `build_log_features()`,
`build_transaction_features()`, and `build_member_features()` methods remain as
convenience groups.

## Row filters

Use a trusted DuckDB SQL predicate for native execution:

```python
engineer.filter("is_churn = 0 AND actual_plan_months >= 1")
```

Or pass a Python predicate and name its input columns:

```python
engineer.filter(
    lambda months, hours: months >= 1 and hours > 0,
    inputs=("actual_plan_months", "total_hours_avg"),
)
```

An empty result fails and preserves the original table unless
`allow_empty=True` is explicit.

## Custom mapped features

`map()` registers the callable as a connection-local DuckDB UDF. Input types
come from the table schema; the output type must be explicit.

```python
engineer.map(
    "hours_per_month",
    lambda hours, months: hours / months if months else 0.0,
    inputs=("total_hours_avg", "actual_plan_months"),
    return_type="DOUBLE",
)
```

Existing columns are protected by default. Overwriting requires an explicit
flag and preserves the column position:

```python
engineer.map(
    "age",
    lambda age: min(age, 100),
    inputs="age",
    return_type="BIGINT",
    overwrite=True,
)
```

DuckDB's default callable policy is NULL-in/NULL-out. Set
`null_handling="special"` only when the callable handles `None` itself. Python
UDFs execute outside DuckDB's native SQL engine and are slower on large tables;
prefer SQL predicates for filters that can be expressed in SQL. Callables are
registered as pure functions and therefore must be deterministic. The
`user_id` key cannot be mapped or overwritten.

Both transformations build a staging table inside a transaction. Callable or
SQL failures roll back without replacing the original table.

The pre-refactor source tree is preserved under
`.deprecated/src-legacy-2026-08-06/`. Active orchestration must not import from
that snapshot. Transitional SQL implementations live under
`kkbox._legacy`; new orchestration and validation belong in public modules.
