# KKBox churn research pipeline

KKBox Churn Prediction Challenge 데이터를 재현 가능한 DuckDB 원본과 단계별 처리로
정리한 연구 파이프라인이다.

## 데이터 계약

- canonical 원본: `data/raw/kkbox.duckdb` (9개 원본 테이블)
- 임시 변환물: `data/raw/*.parquet` (`raw pack` 성공 시 삭제)
- 임시 archive: `data/raw/*.csv.7z` (`raw convert` 성공 시 삭제)
- 작업 DB: `data/work/kkbox.duckdb` (매 실행마다 재생성)
- 단계 checkpoint: `data/stages/<stage>/*.parquet`
- 최종 feature: `data/processed/ml_features.parquet`
- legacy snapshot: `data/.deprecated/legacy-2026-08-04/`
- 추적되는 무결성 정보: `manifests/*.json`

`data/` 전체는 Git에서 제외한다. 원본과 산출물의 행 수, 스키마, SHA-256, 내용
fingerprint만 manifest로 추적한다.

## 시작하기

명령줄 래퍼는 없다. 모든 작업은 Python API로 호출한다.

```bash
conda env create -f environment.yml
conda activate kkbox
```

환경은 `environment.yml` 하나다 — Python 3.11, conda-forge + rapidsai. NVIDIA 드라이버(CUDA 13 기준
580 이상)가 있는 머신에서는 pytorch·xgboost·cuML이 모두 GPU로 풀린다. Python이 3.11인 이유는
RAPIDS cuML(GPU random forest / logistic regression)이 3.11 전용이기 때문이다. GPU 메모리는 넉넉하지만
(RTX 2060 SUPER 8 GB에서 피크 ~1 GB) cuML의 random forest는 숲을 호스트 RAM에 두므로 685k행에서
100 trees ≈ 5 GB, 300 trees ≈ 9 GB가 필요하다 — 15 GB 머신에선 트리 수를 제한하거나
`systemd-run --user --scope -p MemoryMax=6G`로 격리해 돌린다.

```python
from kkbox import raw, pipeline
from kkbox.config import PipelineConfig, RawConfig

raw_config = RawConfig.load()
raw.inventory(raw_config)
raw.verify(raw_config)

config = PipelineConfig.load()
pipeline.run_pipeline(config, clean=True)
pipeline.verify_pipeline(config)
```

`raw.pack_database`는 Parquet staging 파일이 있는 최초 마이그레이션에서 한 번만 실행한다.
이미 canonical DB가 있으면 자동 덮어쓰지 않는다. 새 archive에서 복구할 때만
`raw.convert_many`를 사용한다. 이 함수는 POSIX `/dev/stdin`으로 CSV를 디스크에 만들지 않고
Zstd Parquet을 만든다. `raw.pack_database`는 9개 Parquet을 같은 이름의 DuckDB 테이블로
적재하고 행 수·스키마·키·내용 fingerprint와 DB SHA-256을 검증한 뒤 Parquet을 삭제한다.
파이프라인은 canonical DB를 작업 경로로 복사한 후 복사본만 변경한다.

```python
raw.convert_many(raw_config, dataset=None)   # archive 복구 때만
raw.pack_database(raw_config)                # 9개 Parquet staging을 DB로 확정할 때만
```

## 단계별 실행

사용 가능한 단계는 다음 순서다.

```text
ingest -> merge -> filters -> sequences -> features
```

```python
pipeline.run_pipeline(config, from_stage="ingest", to_stage="merge")
pipeline.run_pipeline(config, from_stage="filters", to_stage="features")
```

중간 단계부터 시작하면 직전 checkpoint를 검증해 새 작업 DB로 복원한다. `clean=True`는
checkpoint를 삭제하므로 `from_stage="ingest"`와만 함께 사용할 수 있다. 누락 원본, 누락
테이블, 빈 테이블, 스키마 또는 fingerprint 불일치는 warning으로 건너뛰지 않고 실패한다.

## Feature 체인 직접 사용

`FeatureEngineer`는 하나의 DuckDB를 소유하고 모든 단계를 staged transaction으로 적용한다.
`set`이 체인 baseline을 잡으므로 이후 `summary`는 항상 시작 시점과 비교된다.

```python
from kkbox import FeatureEngineer

(
    FeatureEngineer("data/raw/kkbox.duckdb")
    .set(temp_db_path="data/work/kkbox.tmp.duckdb", overwrite=True, threads=8)
    .concat_tables(("train", "train_v2"), "train", key="msno", desc="3월 라벨 우선")
    .columns("all", cols=("msno",), rename="user_id")
    .aggregate("user_logs", "log_features", by="user_id", aggs={"log_days": "count(*)"})
    .merge_table(("members", "log_features"), "ml_features", on="user_id", how="left")
    .expect("ml_features", key="user_id", nulls=0)
    .export("data/processed/ml_features.parquet")
)
```

## 프로젝트 구조

```text
configs/                 데이터 원본, 버전 대응, 최종 검증 계약
docs/                    데이터 배치와 운영 설명
manifests/               raw 및 단계별 무결성 manifest
src/kkbox/               canonical orchestration, fluent DuckDB/feature API
src/main.py              세부 체인으로 작성된 ML feature composition root
.deprecated/src-legacy-2026-08-06/
                         이전 src 전체의 immutable snapshot
tests/                   신규 계약과 실패 경로 테스트
AUDIT.md                 발견된 migration 위험과 상태
```

## 최종 검증 계약

`ml_features.parquet`은 다음 조건을 모두 만족해야 한다.

- 650,419행
- 34컬럼
- 고유 `user_id` 650,419개
- NULL 0개

legacy 대용량 Parquet은 `AUDIT.md`의 삭제 gate가 모두 통과하고 사용자가 확인하기 전까지
삭제하지 않는다.
