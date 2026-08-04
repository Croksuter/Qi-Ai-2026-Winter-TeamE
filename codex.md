# KKBox Codex handoff

## Canonical execution

Use only the package CLI for raw conversion and pipeline mutation.

```bash
uv run kkbox raw inventory
uv run kkbox raw convert
uv run kkbox raw verify
uv run kkbox pipeline run --clean
uv run kkbox pipeline verify
```

`src/main.py` and `src/feature-engineer-for-ml.py` are import-only legacy transform libraries.
Their direct script entrypoints are disabled.

## Data ownership

- Canonical input: `data/raw/*.parquet`
- Rebuildable database: `data/work/kkbox.duckdb`
- Stage checkpoints: `data/stages/<stage>/*.parquet`
- Final output: `data/processed/ml_features.parquet`
- Preserved legacy evidence: `data/.deprecated/legacy-2026-08-04/`
- Raw integrity lock: `manifests/raw_sources.lock.json`
- Runtime stage evidence: ignored `manifests/stages/*.json`

Never delete canonical raw Parquet. Never delete deprecated data until every gate in `AUDIT.md`
passes and the user explicitly confirms deletion.

## Read order

1. `README.md`
2. `docs/data-layout.md`
3. `AUDIT.md`
4. `configs/raw_sources.toml`
5. `configs/pipeline.toml`

Historical counts and manual execution snippets in older research notes are not runtime contracts.
The CLI, configs, manifests, and `AUDIT.md` are authoritative.
