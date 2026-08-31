# 논문 A와의 비교·분석 검토

> A = Li, Vu, Pham, Nguyen, Chen, Lee, *An Ensemble Approach to Streaming Service Churn
> Prediction*, WSDM Cup 2018 (KKBox Churn Prediction Challenge, private LB top-10).
> 우리 수치는 `src/train_baseline.py`(시간순 holdout), `src/train_baseline_cv.py`(A 프로토콜
> 재현), `src/train_baseline_recall.py`(B 프로토콜), `src/train_gbdt.py`(XGBoost-CUDA)의 산출물
> `data/processed/baseline-*.json`에서 온다. 2026-08-30 기준, 커밋 `6bf794f` 이후 export.

## 1. 두 연구의 설정

| | 논문 A | 우리 (2차 연구 파이프라인) |
|---|---|---|
| 학습 데이터 | train.csv + train_v2.csv **행 결합** (1,963,891행, churn 7.68%) | cutoff-0131 (685,528명, 5.55%) / cutoff-0228 (673,486명, 7.20%) — 정제 후 |
| 코호트 정제 | 없음 (Kaggle 전원) | 관측값·파생값 검증 필터로 라벨 코호트의 약 79% 유지 (`data/docs/brief.md` funnel) |
| cut-off | 2/01, 3/01, 4/01 — 배타적 경계 = 우리 1/31, 2/28, 3/31 | 1/31, 2/28, 3/31 (동일 지점) |
| 피처 원점 | **cut-off 고정**, 상대 시간창 (day 7 / 7-28 / week 4-8 / 8w–5m) | **멤버별 anchor 만료일** (타깃 월 안에 분산) + 시퀀스 원장 |
| 피처 수 | 121 (membership 9, 청취 ~80, 거래 통계·비율 ~30) | 32 (1차 연구 공식) / 60 (+12 복원 +16 시퀀스) |
| 모델 | LightGBM v1–v6, XGBoost, LR, NN → 2층 앙상블, fold bagging | sklearn 기본값 LR, RF(100 trees, 전 표 동일) — 의도적으로 naive; XGBoost 500/6/0.05 무튜닝 |
| 검증 | 결합 데이터 stratified 5-fold CV + Kaggle LB | 0131 학습 → 0228 평가 (시간순) ; 추가로 A 프로토콜 재현 |
| 지표 | log-loss (LB), CV log-loss·AUC (Table 5) | AUC, PR-AUC, log-loss |
| 캘리브레이션 | LB 프로빙으로 4월 churn 3.57% 추정 → 확률 평균을 거기 맞춰 스케일링 | 없음 |
| 보고 결과 | CV log-loss **0.1448**, CV AUC **0.8919** (121 피처); top-30만으로 0.1460 / 0.8907; LB 0.10076 / 0.10187 | 아래 §3 |

## 2. 무엇을 비교할 수 있고 무엇을 비교하면 안 되는가

1. **log-loss는 비교 불가.** A 자신의 두 수치가 증명한다 — 같은 모델이 CV(churn 7.68%) 0.1448,
   LB(4월, 3.57%) 0.1008. 기저율이 바뀌면 log-loss는 모델과 무관하게 움직인다. 우리 코호트
   기저율(결합 6.37%, 0228 단독 7.20%)은 A의 어느 쪽과도 다르다.
2. **비교 가능한 것은 CV AUC 0.8919 하나.** 단 A의 CV는 "두 달을 섞은 in-time CV"다. 우리
   시간순 holdout(1월 학습 → 2월 평가)은 더 엄격한 out-of-time 평가라 같은 모델이라도 낮게
   나온다. 그래서 A 프로토콜을 우리 데이터에 그대로 재현해 나란히 놓았다(§3).
3. **A 프로토콜의 멤버 누수 의혹은 기각.** 결합 행의 89.8%가 두 번 등장하는 멤버라
   stratified 5-fold에선 같은 멤버의 1월 행이 학습, 2월 행이 검증에 들어간다. 이 누수가 AUC를
   부풀리는지 `GroupKFold(user_id)`로 측정했다 — 차이 없음 (LR ±0.0001, RF ±0.0004). 트리
   모델이 특정 멤버를 외워도 한 달 뒤 그 멤버의 라벨을 맞추는 데 도움이 안 된다. A의 0.8919는
   이 점에서는 정직한 수치다.
4. **코호트가 다르다.** 우리 정제는 이상 거래·연속 취소·재구독 경계 사례를 빼며, 이들은 평균보다
   이탈적이다(정제 단계마다 churn율 하락). "예측하기 쉬운 이상 사례"가 빠지면 AUC가 내려갈 수
   있고, "노이즈"가 빠지면 올라갈 수 있다. 방향과 크기는 미정제 코호트에 같은 모델을 돌려야
   안다(§5 실험 1).

## 3. 결과

### 3.1 A 프로토콜 재현 — 0131+0228 결합, stratified 5-fold CV

| 모델 | 피처 | CV AUC ± sd | CV PR-AUC | CV log-loss | grouped-by-member AUC | n |
|---|---|---|---|---|---|---|
| **A: LightGBM 앙상블** | 121 | **0.8919** | — | 0.1448 | — | — |
| A: LightGBM (top-30) | 30 | 0.8907 | — | 0.1460 | — | — |
| LR | 32 | 0.8488 ± 0.0016 | 0.4455 | 0.1664 | 0.8487 ± 0.0010 | 25/5 |
| RF-100 | 32 | 0.8631 ± 0.0015 | 0.4647 | 0.2730 | 0.8633 ± 0.0007 | 25/5 |
| LR | 60 | 0.8526 ± 0.0016 | 0.4596 | 0.1638 | 0.8526 ± 0.0008 | 25/5 |
| RF-100 | 60 | 0.8748 ± 0.0013 | 0.4856 | 0.2534 | 0.8747 ± 0.0012 | 25/5 |
| **XGBoost** | 32 | **0.8868 ± 0.0014** | 0.5049 | 0.1546 | — | 25 |
| **XGBoost** | 60 | **0.8955 ± 0.0012** | 0.5178 | 0.1515 | — | 25 |

RF의 log-loss가 LR보다 나쁜 것은 기본 RF가 확률을 보정하지 않기 때문. 결합 코호트 1,359,014행, churn 6.37%, 멤버 756,972명 중 양쪽 존재 602,042명(행의 88.6%). ± sd는 stratified는 fold 배정 × seed(5×5), grouped는 5 fold. XGBoost는 GPU hist라 seed 결정론적.

### 3.2 시간순 holdout — 0131 학습 → 0228 평가

| 모델 | 피처 | AUC ± sd | PR-AUC ± sd | log-loss | CV 대비 AUC |
|---|---|---|---|---|---|
| LR | 32 | 0.8439 | 0.4820 | 0.1836 | -0.0050 |
| RF-100 | 32 | 0.8284 ± 0.0021 | 0.4477 ± 0.0025 | 0.2445 | -0.0347 |
| LR | 60 | 0.8472 | 0.4916 | 0.1810 | -0.0055 |
| RF-100 | 60 | 0.8450 ± 0.0045 | 0.4663 ± 0.0082 | 0.2194 | -0.0297 |
| **XGBoost** | 32 | **0.8599** | 0.4956 | 0.1785 | -0.0268 |
| **XGBoost** | 60 | **0.8711** | 0.5059 | 0.1757 | -0.0244 |

같은 모델·같은 트리 수(RF 100)끼리의 차이다. RF의 seed sd(0.002~0.005)가 XGB·LR보다 크다.

### 3.3 PR 계열 — 논문 B의 recall @ precision 0.5

A는 PR 지표가 없다. B(Nimmagadda, Subramaniam, Wong, Stanford CS229 2017; draft의 [4])는
PR 곡선을 지표로 채택하지만 수치로 보고하는 것은 **precision 0.5에서의 recall**뿐이다
(Table 1; ~1.8M 예시 병합, stratified 80:20, churn 8%, 결측 평균 대체). 우리 값은
`src/train_baseline_recall.py`로 계산했다

| | 모델 | recall@P0.5 | 테스트 churn |
|---|---|---|---|
| B | LR (full의 20%) / LR balanced | 0.58 / 0.60 | 8% |
| B | NN full / balanced | 0.63 / 0.59 | 8% |
| B | XGBoost full / balanced | **0.67 / 0.69** | 8% |
| 우리, B 프로토콜(stratified) | LR 32 / 60 | 0.457 / 0.495 | 6.37% |
| 우리, B 프로토콜(stratified) | RF 32 / 60 | 0.487 / 0.518 | 6.37% |
| 우리, B 프로토콜(grouped by member) | LR 32 / 60 | 0.488 / 0.517 | 6.43% |
| 우리, B 프로토콜(grouped by member) | RF 32 / 60 | 0.506 / 0.533 | 6.43% |
| 우리, 시간순 0131→0228 | LR 32 / 60 | 0.507 / 0.542 | 7.20% |
| 우리, 시간순 0131→0228 | RF 32 / 60 | 0.520 / 0.548 | 7.20% |

기저율 8% 정합·샘플링 비교는 `docs/sampling-strategies.md` §1.

### 3.4 GBDT 하나 — XGBoost (CUDA), 튜닝 없음

A의 수치는 LightGBM 앙상블에서 나온다. 가장 싼 대응물로 XGBoost 단일 모델(500 trees, depth 6,
lr 0.05, hist, GPU)을 같은 두 프로토콜로 돌렸다 (`src/train_gbdt.py`, `baseline-gbdt.json`).

| 모델 | 피처 | A 프로토콜 CV AUC ± sd | CV PR-AUC | CV log-loss | 시간순 AUC | 시간순 PR-AUC | 시간순 R@P.5 |
|---|---|---|---|---|---|---|---|
| **A: LightGBM 앙상블** | 121 | **0.8919** | — | 0.1448 | — | — | — |
| XGBoost | 32 | 0.8868 ± 0.0014 | 0.5049 | 0.1546 | 0.8599 | 0.4956 | 0.570 |
| XGBoost | 60 | 0.8955 ± 0.0012 | 0.5178 | 0.1515 | 0.8711 | 0.5059 | 0.588 |

## 4. 분석 (리뷰 후 수정, 2026-08-31)

### 4.1 A와의 차이 — "상회"가 아니라 "같은 분할 방식·다른 코호트에서 동급"

XGBoost-60의 A 프로토콜 CV는 0.8955 ± 0.0012(fold × seed 25회), A의 121피처 앙상블은 0.8919. 차이 +0.0036은
우리 CV 노이즈(sd 0.0012)보다 크지만 **paired가 아니다**: 행 1.36M vs 1.96M, churn 6.37% vs 7.68%, 정제 코호트
(Kaggle의 88% × 79%) vs 전원, 60 vs 121 피처, 2026년 XGBoost vs 2018년 LightGBM. 서로 다른 데이터의 두 수에
표본분포는 없다. 논문 표현은 "같은 분할 방식에서 단일 무튜닝 GBDT가 동급(0.8955 vs 0.8919)". Kaggle 전원 코호트
위의 재실행(E4)이 있어야 방향을 말할 수 있다.

격차의 출처(naive RF-60 0.8748 → XGB-60 0.8955, +0.021)는 모델이다 — 이 차이는 seed sd(RF 0.0013, XGB 0.0012)를
크게 넘는다. 32 → 60 피처의 이득 +0.011(시간순 DeLong CI [0.010, 0.012])은 견고하되 출처는 시퀀스가 아니라 복원
12열이다(`docs/feature-attribution.md`). 코호트 정제가 격차를 설명하는지는 **미검출**(`docs/ablation-cohort-stages.md`).

### 4.2 in-time CV와 out-of-time holdout — 같은 모델·같은 설정끼리

| 모델 | 피처 | CV AUC | 시간순 AUC | 차이 |
|---|---|---|---|---|
| LR | 32 / 60 | 0.8488 / 0.8526 | 0.8439 / 0.8472 | −0.005 / −0.005 |
| RF-100 | 32 / 60 | 0.8631 / 0.8748 | 0.8284 / 0.8450 | −0.035 / −0.030 |
| XGBoost | 32 / 60 | 0.8868 / 0.8955 | 0.8599 / 0.8711 | −0.027 / −0.024 |

같은 트리 수끼리 비교한 값이다(1차 문서의 −0.022는 300트리 holdout − 100트리 CV였다). 멤버 중복 누수가 아니라
(`docs/protocol-diagnostics.md` §1: 결합 CV 이용 이득 ±0.0003) **월 간 분포 이동**: 1월 코호트(5.55%)로 배워
2월(7.20%)을 맞추는 과제가 두 달을 섞어 배우는 과제보다 어렵고, 비선형 모델일수록 크게 떨어진다. 단 out-of-time은
월 전이 1회(n = 1)이며 두 코호트는 멤버 88%가 겹쳐 독립 표본이 아니다 — 역방향·멤버 부트스트랩(E8) 전까지
"배포 조건 0.87"은 점추정으로만.

### 4.3 설계 차이 — anchor 정렬 vs cut-off 상대창

- A는 anchor를 계산하지 않고 cut-off 고정 상대창을 쓴다. 1차 연구의 anchor 누수(3월 만료 검색 시 churn 41.22% vs
  2.84%)가 설계상 불가능한 대신 사건 정렬을 포기한다.
- 우리 anchor 동률 규칙은 라벨러(`WSDMChurnLabeller.scala` 101-133행)와 **동일**하다 — plan_sig 문자열 비교의 quirk
  까지(`docs/review-round-1.md` S1). 대가는 만료일 정렬 창의 검열: `week_k`는 d = 만료일 − cutoff ≥ 7k+1이면 항등
  0(`docs/feature-attribution.md` §2). 그러나 검열 6열을 빼도 −0.002이고 d 단독 AUC는 0.531 — 검열은 서술할 사실이지
  점수의 출처가 아니다.
- 두 설계를 한 코호트·한 모델에서 맞붙인 결과는 `docs/feature-attribution.md` §1의 cutoff-window arm 참조.

### 4.4 1차 연구(draft) 결과와의 관계

draft의 표 3은 B와 recall로 비교한다(샘플링 후 LR 0.83). B의 값은 precision 0.5 고정 recall, draft의 값은 임계값 0.5의
무제약 recall이라 지표가 다르고, 기저율도 13→4% / 8% / 6.4~7.2%로 제각각이다. 샘플링의 효과는 임계값 이동으로
확정됐다(`docs/sampling-strategies.md`). 또 1차 연구의 5-fold CV는 anchor 누수가 있던 코호트 위였으므로 1차 수치와
2차 수치를 같은 표에 두지 않는다 — 1차는 "예비 연구와 그 한계" 절로.

## 5. 실험 상태

| | 상태 |
|---|---|
| RF 트리 수 통일·seed·provenance·fold별 값 (P0-1·2) | 완료, 전 표 재생성 |
| anchor 동률 규칙 (P0-3) | 라벨러와 동일 확인, 테스트 고정 |
| ablation 값 수준 동치·캐시 (P0-4) | 완료, 양 cutoff 통과 |
| E2 paired 검정 | 완료 (`docs/protocol-diagnostics.md` §2) |
| E3 검열 진단 | 완료 (`docs/feature-attribution.md` §2) |
| E5·E6 라벨 조회·4-way 귀속 | 완료 (`docs/feature-attribution.md` §1) |
| E7 cutoff 상대창 피처 | 측 테이블 생성 완료, arm 실행 중 |
| E10·E11 샘플링·B 기저율 | 완료 (`docs/sampling-strategies.md`) |
| E12 결합 CV 답안지 | 완료 (`docs/protocol-diagnostics.md` §1) |
| E4 Kaggle 전원 코호트 대조군 | 미실행 — retype 단계까지 flag 빌드 필요 |
| E8 out-of-time 반복 | 미실행 |
| E9 통제된 ablation(seed·다운샘플) | 미실행 |

## 6. 요약

- A 원문 검증됨. 비교 지표는 CV AUC 하나. 같은 분할 방식에서 단일 무튜닝 XGBoost-60 = 0.8955 ± 0.0012 vs A 0.8919 —
  **동급**, 코호트·피처·연도가 달라 우열은 미판정.
- 격차의 출처는 모델(+0.021). 32 → 60의 +0.011은 견고하나 복원 12열의 몫. 시퀀스 16은 CV +0.003, 시간순 +0.001.
- 결합 CV는 원리상 답안지를 포함(AUC 0.99)하나 행 단위 모델은 이용 못 함(이득 ±0.0003) — GroupKFold를 기본으로.
- 우리만 가진 수치: out-of-time XGB-60 0.8711(월 전이 1회), auto-renew=1 부분모집단 0.731.
