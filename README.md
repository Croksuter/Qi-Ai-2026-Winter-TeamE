# KKBox churn research pipeline

KKBox Churn Prediction Challenge 데이터를 canonical DuckDB 원본에서 cutoff별 feature
데이터베이스까지 단계별 SQL로 만드는 파이프라인이다.

## 실행

```bash
bash src/conda.sh          # environment.yml로 kkbox 환경 생성, 있으면 갱신 (--fresh: 재생성)
conda activate kkbox
python src/build.py
```

`src/build.py`가 전부다. 단계마다 원본 DB를 복사(또는 빈 DB로 시작)해 `sql/`의 `.sql` 하나를
`$param` 치환 후 그대로 실행하고, 결과를 `COPY FROM DATABASE`로 새 DB에 내보낸다
(feature 단계는 `ml_features`를 zstd Parquet으로도 내보낸다). 메모리 상한(4GB, 초과분은
`data/work/spill`로), thread 수, 출력 경로만 파일 상단에 있다. 필요 없는 단계는 `__main__`
블록에서 주석 처리한다.

## 단계

```text
sql/01-msnomap.sql             raw -> msnoMap.kkbox.duckdb            msno 정수 id 도메인
sql/02-retype.sql              raw -> retyped.kkbox.duckdb            DATE 변환, 스냅샷 병합, cutoff별 churn
sql/03-cohort.sql              retyped -> cutoff-XXXX.cohortKaggle    cutoff에서 절단, 라벨 병합
sql/04-rawfeature.sql          cohort -> cutoff-XXXX.rawfeature       관측값 기준 유저 필터
sql/05-engineered_feature.sql  rawfeature -> cutoff-XXXX.engineeredFeature   시퀀스, 앵커, 파생값 필터, 34 feature
sql/06-sequential.sql          engineered -> cutoff-XXXX.sequential   시퀀스 feature 16개
sql/07-extended_feature.sql    engineered + sequential -> cutoff-XXXX.extendedFeature   62 feature
```

산출물은 `data/*.kkbox.duckdb`와 `data/processed/cutoff-XXXX.{engineeredFeature,extendedFeature}.parquet`.
`data/` 전체는 Git에서 제외한다.

## 실험

```bash
python src/experiment.py experiments/baseline.yml
```

`src/experiment.py`가 yml 하나를 실험 하나로 실행한다. yml에는 feature 테이블, 분할 방식
(`temporal` / `holdout` / `kfold`, 멤버 단위 분할 여부, 비율·fold 수), 학습 행 샘플링
(`none` / `random_under` / `random_over` / `smote_nc`, 비율), 모델 목록(LR / RF / XGBoost와
그대로 전달되는 파라미터), seed, 지표 기준값이 들어간다. 파라미터 값을 리스트로 주면 grid가 되어
조합마다 한 번씩 돈다. 결과는 `data/processed/experiments/<name>.json`(seed·fold별 값과 평균·표준편차,
git commit, 라이브러리 버전, 설정 전체)에 쓰인다. 모든 키의 설명은 `experiments/baseline.yml`에 있다.

## 프로젝트 구조

```text
sql/               단계별 SQL (위 표)
src/build.py       SQL을 DB에 적용하고 내보내는 코드
src/experiment.py  experiments/*.yml을 실행하는 실험 코드
src/conda.sh       conda 환경 생성·갱신
experiments/       실험 설정 yml
configs/        raw 원본 계약
docs/           데이터 배치, 실험 기록
manifests/      raw 무결성 manifest
results/        실험 결과 snapshot
.deprecated2/   이전 src 전체 (kkbox 패키지, steps, 학습·실험 스크립트)
.deprecated/    그 이전 src snapshot
```

`.deprecated2/`의 학습·실험 스크립트(`train_*.py`, `ablation_*.py` 등)와 `tests/`는 이전
`src/` 구조를 import하므로 그 위치에서 그대로 실행되지 않는다.
