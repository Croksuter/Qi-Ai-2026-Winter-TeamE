# Chainable feature engineering

The active API exposes reusable database operations. Domain-specific feature
functions are supplied to the generic `apply()` method with explicit table and
key contracts:

```python
from kkbox import FeatureEngineer
from kkbox._legacy import feature_steps

(
    FeatureEngineer(db_path="data/work/kkbox.duckdb")
    .apply(
        feature_steps.create_user_last_txn,
        requires=("members_merge", "transactions_seq"),
        produces="user_last_txn",
        key="user_id",
        reference_table="members_merge",
    )
    .apply(
        feature_steps.validate_ml_features,
        requires="ml_features",
    )
    .export("data/processed/ml_features.parquet")
)
```

Every method returns the same `FeatureEngineer` instance. `apply()` passes the
active path as `db_path`, forwards optional `kwargs`, checks every `requires`
table before execution, and checks every `produces` table afterward. Outputs
are non-empty by default. `key` rejects NULL or duplicate keys;
`reference_table` additionally requires exact key-set parity.

`FeatureEngineer` intentionally has no `last_transaction()`, `assemble()`,
`validate()`, `run()`, or other KKBox-specific orchestration methods. The
composition root owns domain order while the fluent class remains reusable.

## Per-method observability

Every concrete chain step logs its target scope and lifecycle as compact Rich
tables by default:

```text
STEP 03 START · map
╭──────────┬────────────────────────╮
│ Database │ data/work/kkbox.duckdb │
│ Tables   │ ml_features            │
│ Columns  │ score, double_score    │
╰──────────┴────────────────────────╯

STEP 03 · map · BEFORE ↔ AFTER · TABLES
╭─────────────┬──────────────────────────┬────────────────────────────┬────────────────────────┬──────────────────────────╮
│ Table       │ State                    │ Rows                       │ Columns                │ Schema                   │
│ ml_features │ ready ――(Δ retained)――→  │ 650,419 ――(Δ +0)――→ 650,419 │ 34 ――(Δ +1)――→ 35      │ profiled ――(Δ + feature) │
│             │ ready                    │                            │                        │ ――→ profiled             │
╰─────────────┴──────────────────────────┴────────────────────────────┴────────────────────────┴──────────────────────────╯

STEP 03 · map · BEFORE ↔ AFTER · COLUMNS · QUALITY
╭─────────────┬──────────────┬───────────────────────────────────────────────╮
│ Table       │ Column       │ Nullity                                       │
│ ml_features │ double_score │ 4 (0.00%) ――(Δ -4; -0.00 pp)――→ 0 (0.00%)     │
╰─────────────┴──────────────┴───────────────────────────────────────────────╯

STEP 03 · map · BEFORE ↔ AFTER · COLUMNS · DISTRIBUTION
╭─────────────┬──────────────┬───────────────────────────────────────────────╮
│ Table       │ Column       │ Range                                         │
│ ml_features │ double_score │ 0 → 10 ――(Δ changed)――→ 0 → 20                 │
╰─────────────┴──────────────┴───────────────────────────────────────────────╯

STEP 03 · map │ transform running │ elapsed 00:01
STEP 03 END · map │ DONE │ elapsed 00:04
```

Top-level chain calls increment `STEP` from 1. Nested implementation calls stay
inside their parent's number, so every `START` has one matching `END`. The
elapsed-time line refreshes in place every second by default, like `tqdm`,
instead of appending heartbeat lines. Comparison tables allocate one column per
metric. Every comparable cell uses
`before ――(Δ delta)――→ after`; table metrics include state, rows, columns, and
schema. Column metrics are split into compact `QUALITY` and `DISTRIBUTION`
tables for narrow terminals and include state, type, exact NULL count and
percentage, approximate distinct count, type-correct minimum/maximum range, and
an order-independent content fingerprint. String columns omit range aggregation
and display `—` because lexical endpoints are not useful feature-quality bounds.
Failed methods use the same comparison layout before the compact error table and
final `ERROR` progress line.

`summary()` and `table_summary()` do not compare their own identical input and
output. The first summary checkpoint establishes the chain baseline and prints a
single column-quality table. Later summary checkpoints compare that baseline
with the current database using `BASELINE (Sxx) ↔ CURRENT`, where `Sxx` is the
baseline STEP number. Put the first
`summary()` immediately after `set()` when the baseline must represent the start
of the working chain. Baseline creation profiles every table even when the first
checkpoint is a selected `table_summary()`; its displayed current summary stays
scoped to the requested tables. This prevents unselected pre-existing tables
from being reported as newly created later.

The same structured values are retained in `engineer.operation_history` for
programmatic inspection. Each record contains `step_number`, method name,
status, target scope, elapsed time, before/after snapshots, comparison, and any
error. Summary records additionally expose `comparison_basis` and
`baseline_established`. Returned history values are detached copies and cannot
mutate the engineer's records.

For a quieter exploratory run, disable console logs and history with
`FeatureEngineer(..., log_steps=False)`. Keep lifecycle logs but skip the
column-level aggregate scans with `profile_columns=False`. The one-second
progress refresh cadence can be overridden with `progress_interval=<seconds>`.

## Temporary database lifetime

`set(temp_db_path=...)` transfers ownership of that database copy to the
`FeatureEngineer` instance. `close()`, context-manager exit, or object
finalization removes the owned `.duckdb`, `.duckdb.wal`, and interrupted-copy
`.partial` files. The source database passed to `FeatureEngineer(db_path=...)`
is never removed.

Use a context manager when a deterministic cleanup boundary matters:

```python
with FeatureEngineer(raw_db) as engineer:
    engineer.set(temp_db_path=work_db, overwrite=True).summary()
    engineer.export(db_path=persistent_output, overwrite=True)
```

Anything needed after the chain ends must be exported to a different persistent
path before exit. Direct chains such as `main_target.py` leave no temporary
DuckDB behind after the expression completes.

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

## General DuckDB transform chain

The same object can prepare relational inputs before the ML-specific stages.
Built-in table replacements use staging tables, and every operation returns the
same object:

```python
from kkbox import FeatureEngineer

engineer = (
    FeatureEngineer("data/work/raw.duckdb")
    .set(create=True, preserve_order=True)
    .load_parquet(
        {
            "train_v1": "data/raw/train.parquet",
            "train_v2": "data/raw/train_v2.parquet",
        }
    )
    .concat_tables(
        ("train_v1", "train_v2"),
        "train",
        key="msno",
        prefer="last",
        remove_src=True,
    )
    .create_unique_id(
        [("train", "msno")],
        id_map="user_id_map",
        id_col="user_id",
        remove_src_col=True,
        id_type=int,
    )
    .summary()
)
```

Use `concat_tables()` for versioned datasets with the same schema.
`merge_table()` is a horizontal SQL join and fails when non-key column names
overlap; it must not be used as a substitute for v1/v2 concatenation.
`create_unique_id()` orders the full source-key domain before assigning integer
IDs. String IDs use a deterministic digest rather than random UUIDs.

Column operations support explicit table selection or `tables="all"`:

```python
engineer = (
    engineer
    .rename_col(("members",), map=[("bd", "age")])
    .remove_col(("members",), cols=("age",))
    .duplicate_col(("members",), cols=("city",), suffix="_copy")
    .map(
        tables=("members",),
        cols=("gender", "city"),
        func=lambda gender, city: (
            -1 if gender is None else (0 if gender == "male" else 1),
            city,
        ),
        return_types=("BIGINT", "BIGINT"),
    )
    .format_datetime(
        tables=("members",),
        cols=("registration_init_time",),
        format="%Y%m%d",
    )
    .sql("CREATE TABLE selected_members AS SELECT * FROM members")
    .table_summary(("members", "selected_members"))
    .export(db_path="data/work/merged.duckdb")
)
```

When tables are explicitly listed, a missing column is an error. With
`tables="all"`, relations without the requested column are skipped. Multi-column
`map()` requires explicit `return_types` whenever output types change. Its
callable must be deterministic because DuckDB may reuse pure UDF results.

`preserve_order=True` enables DuckDB's `preserve_insertion_order` setting. It
does not replace `ORDER BY` and cannot guarantee a semantic row order after a
join, aggregation, or explicit sort. Reproducible exports therefore still sort
their output explicitly.

## Target-style raw preparation entrypoint

`src/main_target.py` is a direct executable transform chain. It intentionally
has no config loader, CLI parser, or wrapper function. Paths and source table
names are visible next to the chained operations.

```bash
uv run python src/main_target.py
```

The active chain copies `data/raw/kkbox.duckdb` to
`data/work/kkbox.tmp.duckdb`, merges the versioned raw tables in place, emits
table summaries, and deletes the temporary database when the chain expression
ends. The later ID mapping, intersection, value mapping, date formatting, table
deletion, and persistent export examples are currently commented and do not
run. Re-enable an explicit `export()` step when a persistent research artifact
is required. Paths resolve from the script file, so execution does not depend
on the shell's current directory.

This target entrypoint prepares merged, common-user relational tables for
experimentation. It does not replace the canonical pipeline's churn-transition
filtering, transaction-sequence stages, feature manifest, or final verification
gate. Call `kkbox.pipeline.run_pipeline(config)` for canonical model input production.

## Migrated feature entrypoint

`src/main_migrated.py` is the direct, no-CLI composition of the historical ML
feature sequence. It expresses all eight domain steps through generic `apply()`
calls, then atomically exports only `ml_features`:

```bash
uv run python src/main_migrated.py
```

The script works in-place on `data/work/kkbox.duckdb`. It does not copy or
re-export the complete DuckDB, so its additional persistent output is only
`data/processed/ml_features.migrated.parquet`. This separate research artifact
cannot silently replace the manifest-backed canonical `ml_features.parquet`.
The work DB must already contain
`members_merge`, `transactions_seq`, and `user_logs_merge`; missing prerequisites
fail before the corresponding callable runs. This research entrypoint does not
write canonical stage manifests. Use the pipeline runner when manifest-backed
production output is required.

## Executable composition root

`src/main.py` contains the same generic `apply()` sequence behind configurable
CLI options:

```bash
uv run python src/main.py
uv run python src/main.py --config configs/pipeline.toml
uv run python src/main.py --temp-db data/work/features-experiment.duckdb
uv run python src/main.py --output data/processed/experimental_ml_features.parquet
```

It reads the configured work database and builds and validates `ml_features`
without exporting by default. `--output` enables an explicit manual or
experimental Parquet export, but this direct path does not update the pipeline
stage manifest. Produce the canonical `data/processed/ml_features.parquet` with
`kkbox.pipeline.run_pipeline(config, from_stage="features", to_stage="features")`
instead. The work
database must already contain the merge and transaction-sequence tables; raw
ingest, merge, filters, and sequence construction remain owned by the pipeline
runner.

`--temp-db` atomically copies that existing work database and continues every
subsequent chain operation on the copy. Existing destinations require
`--overwrite-temp`. `src/main.py` emits pre/post table summaries by default;
`--no-summary` suppresses them.

The pre-refactor source tree is preserved under
`.deprecated/src-legacy-2026-08-06/`. Active orchestration must not import from
that snapshot. Transitional SQL implementations live under
`kkbox._legacy`; new orchestration and validation belong in public modules.
