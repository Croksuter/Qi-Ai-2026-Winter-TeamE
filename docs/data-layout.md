# Data layout

`data/` is local-only and ignored by Git. Small contracts and integrity metadata live in
`configs/` and `manifests/`.

## Canonical inputs

`data/raw/*.parquet` is the immutable source layer used by every pipeline run. The `raw convert`
command replaces each temporary `.csv.7z` archive only after validating its Parquet output. It
never materializes a CSV file.

Archive conversion requires a POSIX environment because DuckDB reads the extractor stream from
`/dev/stdin`. When local `data/raw/*.md` files are present, inventory validates every documented
CSV member against `configs/raw_sources.toml`; absent local Markdown does not block a clean checkout.

## Generated data

- `data/work/`: disposable DuckDB state.
- `data/stages/`: stage checkpoints from the current pipeline.
- `data/processed/`: final model-ready datasets.
- `data/.deprecated/`: legacy data retained until the deletion gate in `AUDIT.md` is cleared.

## Commands

```bash
uv run kkbox raw inventory
uv run kkbox raw convert
uv run kkbox raw verify
uv run kkbox pipeline run --clean
uv run kkbox pipeline run --from filters --to features
uv run kkbox pipeline verify
```

Pipeline stages are `ingest`, `merge`, `filters`, `sequences`, and `features`. Starting after
`merge` restores the previous verified checkpoint into a newly created work database.
