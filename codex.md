# KKBox Codex handoff

## Canonical execution

There is no command-line wrapper. Drive raw conversion and pipeline mutation through the
package's Python API only.

```python
from kkbox import pipeline, raw
from kkbox.config import PipelineConfig, RawConfig

raw_config = RawConfig.load()
raw.inventory(raw_config)
raw.convert_many(raw_config, dataset=None)
raw.verify(raw_config)

config = PipelineConfig.load()
pipeline.run_pipeline(config, clean=True)
pipeline.verify_pipeline(config)
```

`kkbox._legacy` holds frozen transform implementations. Import them through `kkbox.pipeline`
or `FeatureEngineer.apply`; their direct script entrypoints are disabled.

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
The Python API, configs, manifests, and `AUDIT.md` are authoritative.
