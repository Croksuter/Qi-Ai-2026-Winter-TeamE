# KKBox 프로젝트 구조 가이드

이 문서는 현재 raw-Parquet 기반 연구 파이프라인의 실행 경계만 설명한다. 과거
`data/data.duckdb`, `data/csv/`, `src/feature-engineer.py` 경로는 더 이상 실행 계약이 아니다.

## 실행 진입점

모든 데이터 변경은 `kkbox` CLI로 수행한다.

```bash
uv run kkbox raw inventory
uv run kkbox raw convert
uv run kkbox raw verify
uv run kkbox pipeline run --clean
uv run kkbox pipeline verify
```

`src/main.py`와 `src/feature-engineer-for-ml.py`는 새 orchestration이 호출하는 legacy transform
함수 모음이다. 직접 실행은 차단되어 있다.

## 데이터 경계

```text
data/raw/*.parquet
  -> data/work/kkbox.duckdb
  -> data/stages/<stage>/*.parquet
  -> data/processed/ml_features.parquet
```

- `data/raw/*.parquet`: 보존할 canonical 원본
- `data/work/kkbox.duckdb`: 매 실행마다 다시 만드는 작업 DB
- `data/stages/`: 재시작 가능한 단계 checkpoint
- `data/processed/`: 최종 feature 출력
- `data/.deprecated/legacy-2026-08-04/`: 검증 완료 전 삭제 금지인 legacy snapshot
- `manifests/raw_sources.lock.json`: raw archive와 canonical Parquet 무결성 기록
- `manifests/stages/`: 로컬 실행 시 재생성되는 runtime manifest

`data/` 전체와 runtime stage manifest는 Git에서 제외된다. 원본 데이터와 deprecated 데이터는
사용자 삭제 확인 전까지 제거하지 않는다.

## 파이프라인 단계

```text
ingest -> merge -> filters -> sequences -> features
```

중간 단계부터 실행하면 직전 checkpoint를 검증한 뒤 빈 작업 DB에 복원한다.

```bash
uv run kkbox pipeline run --from filters --to sequences
uv run kkbox pipeline run --from features --to features
```

누락 raw 파일, 누락 또는 빈 테이블, manifest hash 불일치, checkpoint fingerprint 불일치는
warning으로 건너뛰지 않고 실패한다.

## 현재 재현 상태

- 9개 canonical raw Parquet 변환 및 검증 완료
- merge checkpoint는 보존된 legacy preprocess와 내용 일치
- deterministic sequence stage는 같은 filters checkpoint에서 두 번 실행해 manifest 전체 일치
- 최종 feature는 34컬럼, 고유 사용자, NULL 계약은 만족하지만 행 수가 677,903으로 생성됨
- 보존된 650,419-row final artifact는 보존 checkpoint보다 먼저 생성된 별도 DB 계보임

열린 blocker와 삭제 gate의 최신 근거는 루트 `AUDIT.md`를 기준으로 한다. 데이터 위치와
운영 절차의 상세 계약은 `docs/data-layout.md`를 기준으로 한다.
