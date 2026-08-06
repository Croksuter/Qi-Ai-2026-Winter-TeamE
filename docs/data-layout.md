# Data layout

`data/` is local-only and ignored by Git. Small contracts and integrity metadata live in
`configs/` and `manifests/`.

## Canonical inputs

`data/raw/kkbox.duckdb` is the immutable source layer used by every pipeline run. It contains all
nine configured raw tables: the seven modeling inputs plus `sample_submission_zero` and
`sample_submission_v2`. The pipeline copies this database to `data/work/` and mutates only the
copy.

Parquet files in `data/raw/` are migration staging artifacts, not canonical inputs. `raw pack`
requires the configured set of nine Parquet files, writes and validates a partial DuckDB, atomically
publishes `kkbox.duckdb`, records its SHA-256 and per-table fingerprints, and only then deletes those
Parquet files. An unknown or missing Parquet aborts the operation before the database is built or
anything is deleted.

Archive conversion requires a POSIX environment because DuckDB reads the extractor stream from
`/dev/stdin`. When local `data/raw/*.md` files are present, inventory validates every documented
CSV member against `configs/raw_sources.toml`; absent local Markdown does not block a clean checkout.
`raw convert` is therefore a recovery/import command that precedes `raw pack`; it never materializes
a CSV file.

## Generated data

- `data/work/`: disposable DuckDB state.
- `data/stages/`: stage checkpoints from the current pipeline.
- `data/processed/`: final model-ready datasets.
- `data/.deprecated/`: legacy data retained until the deletion gate in `AUDIT.md` is cleared.

## Commands

```bash
uv run kkbox raw inventory
uv run kkbox raw verify
uv run kkbox pipeline run --clean
uv run kkbox pipeline run --from filters --to features
uv run kkbox pipeline verify
```

Use `uv run kkbox raw pack` only while migrating a complete nine-file Parquet staging set. For
archive recovery, run `raw convert` first and `raw pack` second. A canonical DB is never replaced
implicitly.

Pipeline stages are `ingest`, `merge`, `filters`, `sequences`, and `features`. Starting after
`merge` restores the previous verified checkpoint into a newly created work database.
