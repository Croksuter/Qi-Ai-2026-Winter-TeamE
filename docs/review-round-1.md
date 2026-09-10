# 1차 라운드 리뷰 종합 — 의문·비판과 보강 계획

> 2026-08-30. 독립 리뷰어 5명(통계·프로토콜 / 누출·정합성 / 서사·기여 / 피처·모델 / 재현성)이
> `docs/comparison-paper-A.md`, `docs/ablation-cohort-stages.md`, 브리핑, draft, 논문 A·B 원문, 코드와
> 산출물 JSON을 읽고 낸 비판을 종합했다. 리뷰어들은 서로의 결과를 보지 못했다 — 같은 지적이 여러
> 곳에서 나왔다면 그것이 가장 강한 신호다.

## 0. 한 줄 판정

현재 문서의 헤드라인 주장 대부분은 **현 증거로는 쓸 수 없다.** 결과 자체가 틀렸다기보다, (1) 통제되지
않은 설정 하나(RF 트리 수)가 모든 헤드라인 차이보다 크고, (2) 분산 추정이 전무하며, (3) 피처의 상당수가
검열 구조 때문에 "만료일까지 남은 일수"의 변환이고, (4) anchor 동률 규칙 — 검증 결과 라벨러와 동일(버그 아님, S1 참고). 서사도
바꿔야 한다 — draft의 논지("전처리·샘플링 > 모델 복잡도")는 우리 자신의 ablation이 반증한다.

## 1. 교차 확인된 결함 (2명 이상 독립 지적)

| # | 결함 | 지적 | 증거 | 위협받는 주장 |
|---|---|---|---|---|
| X1 | **RF 트리 수 미통제.** `train_baseline.py` 300 vs `train_baseline_cv.py`·`train_baseline_recall.py`·`ablation_cohort_stages.py` 100. 같은 temporal split에서 트리 수만으로 AUC 0.0040(34)/0.0059(62) 이동 | 통계·피처·재현성 | `baseline-metrics.json` RF-62 0.8524 vs `baseline-recall-at-precision.json` 0.8465; comparison §3.2 "CV 대비" 열은 300트리 holdout − 100트리 CV | A 대비 +0.0036, 정제 +0.002, §4.2 "RF 분포이동 −0.022", ablation S3 = canonical(RF 0.8465 ≠ 0.8524), 표 캡션 "RF(300)" |
| X2 | **분산 추정 전무.** seed 0 단일, fold별 값 미저장(`np.mean`만) — 사후 std 복원 불가 | 통계·서사·피처·재현성 | `train_baseline_cv.py:64-66`, `train_gbdt.py:92-94` | 0.0036·0.002·0.0086·±0.0004 전부 |
| X3 | **검열이 피처를 다른 것으로 만든다.** 로그는 cutoff에서 잘리고 창의 끝점은 타깃 월 만료일. d = expire − cutoff ≥ 8이면 `week_1` ≡ 0, `log_acc`·`max_ratio` ≡ 0; `*_avg`는 분모(`membership_period`)가 cutoff를 넘어 d에 비례해 축소; `registration_dur`도 종점이 만료일 | 누출·피처 | RF 중요도 week_4 3위 > week_3 22위 > week_2 35위 > week_1 46위 — 검열 강도 순, 이탈 이론의 정반대 | "62 피처" 서사, 청취 피처 해석 전체, A(고정 창)와의 피처 비교, feature-engineering.md의 week 서사 |
| X4 | **ablation +0.016은 교란된 열에서 읽었다.** 같은-단계 열은 학습셋·테스트셋·기저율·구성이 동시에 바뀜. 통제된 고정-테스트 열은 LR +0.002 / RF −0.008 비단조(0.8388→0.8499→0.8489→0.8465) | 통계·누출 | ablation 문서 §결과·§읽기 2 | "AUC를 움직이는 건 코호트 정의", "정제는 격차와 무관" |
| X5 | **"A 프로토콜 동일"은 분할 방식만 같다.** 행 1.96M vs 1.36M, churn 7.68% vs 6.37%, 전원 vs 정제 79%(실제로는 Kaggle의 87.6%인 S0에서 다시 79%), 121 vs 62 피처. 두 수의 차에 표본분포 없음 | 통계·서사·누출 | comparison §1·§3.1 | "A 상회 +0.0036" |
| X6 | **merged CV "누수 아님"은 과잉.** GroupKFold 동일이 보이는 건 암기 이득 없음뿐. 구조적으로 같은 멤버의 0228 행 존재 ⇒ label_0131 = 0(2월 만료 후 갱신 필요); 준식별자(city·bd·registered_via·registration_dur)로 결합 가능 | 누출·통계·재현성(B 표엔 group split조차 없음) | comparison §2-3; `train_baseline_recall.py:47` stratify only | "누수 의혹 기각", "A의 0.8919는 정직" |
| X7 | **recall 비교 무효.** draft 0.83은 언더샘플링 후 무제약 recall(임계값 미명시), B는 precision 0.5 고정, 기저율 13→4% / 8% / 6.4~7.2% 제각각. 4개 샘플링 기법이 전부 정확히 0.83 = 랭킹이 아니라 임계값 이동 | 서사·통계 | draft 표 3, B Table 1 | draft의 "샘플링이 성능 결정", "선행 연구 상회", §3.3 병기 |
| X8 | **draft 논지가 자기 증거와 충돌.** 정제 전구간 LR +0.002 vs 모델 교체 +0.021 — 데이터 축 효과가 모델 축의 1/10 | 서사·통계 | ablation JSON vs gbdt JSON | 논문 제목·결론 |
| X9 | **피처 수 32/60 vs 34/62**(`columns` 필드 = user_id·is_churn 제외). 멤버 중복 88% vs 89.8%. "논문 어디에도 없는" 전칭 | 서사·재현성 | baseline-metrics.json, 브리핑 | 표기 신뢰 |
| X10 | **결과가 버전 관리 밖.** `data/` 전체 gitignore, JSON에 params·seed·커밋 없음, 문서 표는 손으로 옮김, 89.8%·1,359,014행은 스크립트 없음 | 재현성·통계 | `.gitignore:17` | 모든 표 |

## 2. 단독 지적이지만 중대한 것

| # | 결함 | 리뷰어 | 증거 | 처리 |
|---|---|---|---|---|
| S1 | ~~anchor 동률 규칙 버그~~ **→ 검증 결과 버그 아님.** `WSDMChurnLabeller.scala` `calculateLastday`(101-133행)가 정확히 이 순서다: 같은 날이면 `plan_sig`(price‖days‖method 문자열) 사전순 최소가 이김; 같은 sig 안에서만 cancel 우선·갱신은 max 만료·취소는 min 만료. 우리 SQL은 quirk까지 라벨러를 재현한다. "고치면" 2,006/2,627명(churn 0.6~1.1%, 같은 날 취소+갱신 = 실제 갱신자)이 코호트에서 잘못 빠진다. 조치: SQL 주석에 근거, 동률 규칙 테스트 추가. 원문 지적:  `anchor-from-history.sql:24-30` 정렬이 `transaction_date DESC, plan_sig ASC, is_cancel DESC` — `plan_sig`는 `price‖days‖method` 구분자 없는 문자열의 **사전순**이라 `is_cancel DESC`가 실행되지 않음. 같은 날 취소+갱신 쌍의 anchor가 자릿수 우연으로 결정 → `last_expire_date` → S3 포함 여부가 임의 | 누출 | 알려진 60명 불일치의 원인 | **코드 수정 + 재빌드.** 영향 인원 측정 후 각주 또는 코호트 재정의 |
| S2 | **S0는 Kaggle 전원이 아니다.** (측정: 0131 −121,575명 12.2%, 0228 −115,800명 11.9%; 제외 멤버 churn 5.2%/5.5%로 잔류보다 낮음 — funnel 행 추가 예정) `retype.filter-to-usable.sql`이 churn을 transactions ∩ user_logs로 좁혀 992,931/970,960 → 869,764/853,205(−12.4%/−12.1%), 문서는 "거래 없음 1,592"만 사유로 듦 | 누출 | ablation §단계 | funnel에 상류 행 추가; "전원 코호트" 표현 삭제 |
| S3 | **결정론적 중복 피처.** `had_churn ≡ (sequence_group_count > 1)`; `resubscribe_gap_max_days > 0`·`seq_len_max > 0`도 동일 사건. RF 중요도 had_churn 56위, cancel_exist 57위, has_prior_txn 59위, discount_amount·is_free_plan도 사망 | 피처 | importances.csv | 제거 후 무변화 확인, "16 시퀀스" 수 정정 |
| S4 | **`seq_len_* = 0`은 두 번째 센티널인데 LR이 −999만 NaN으로 바꿈** → 0이 실수치로 학습 | 피처 | `_SEQ_RANGES` vs `sentinel_to_nan` | LR 파이프라인에서 0도 처리하거나 플래그로 |
| S5 | **LR 계수표 해석 불가.** payment_method one-hot 33개가 \|coef\| 총량의 73%(34)/51%(62), 무정규화·희소 범주 | 피처 | coefficients.csv | 빈도표, C 스윕, 희소 grouping 후 재발행; 현 표는 논문에 넣지 않음 |
| S6 | **`last_is_auto_renew`는 라벨 메커니즘 조회.** RF 1위(0.056), 자동 과금이면 비이탈이 거의 기계적 | 피처 | importances.csv | {last_is_auto_renew, last_is_cancel} 제거 arm + auto_renew=1 부분모집단 arm 필수 |
| S7 | ~~ablation assert가 피처 값을 안 본다~~ **→ 해결.** 전 62열 값 수준 assert(센티널을 양쪽 NaN으로 정규화, atol 1e-9) 추가, 양 cutoff 통과 — flag-not-delete 빌드가 S3 멤버의 피처를 canonical과 동일하게 계산함이 증명됨. 원문: 멤버셋·churn 평균만. LEFT JOIN widen(canonical은 INNER), 값 계약 없음, float64 캐스팅으로 NULL → NaN(canonical은 −999) — RF는 파이프라인 없이 맨 모델이라 분기가 달라짐 | 누출·재현성 | `ablation_cohort_stages.py:301-309` | 전 컬럼 동치 assert (센티널↔NaN 1:1 매핑 증명 포함) |
| S8 | ~~ablation 캐시 stale 가능~~ **→ 해결.** 스크립트+SQL+step 모듈 content digest로 parquet `.hash` 사이드카·JSON `code_digest` 도입, 다르면 재빌드·결과 폐기. 원문: parquet 존재 시 재빌드 안 함, `.hash` 없음; `load_results()` 병합으로 코드 버전이 섞인 JSON 가능 | 재현성 | `:399`, `:315` | content-addressed 캐시 + JSON에 code digest |
| S9 | **환경 이식성.** `cuml`을 import하는 코드 없음(`grep` 0건)인데 필수 의존, macOS/CPU에서 solve 실패, `pyproject`에 xgboost 없음, `target-version="py313"` 방치, sklearn 상한 없음 | 재현성 | environment.yml | CPU 기본 + `environment-gpu.yml` 분리, lock 커밋 |
| S10 | **XGBoost 0.8955 견고성.** 500/6/0.05 단일, early stopping·validation 없음, fold 재배치 1개 | 피처·통계 | train_gbdt.py | seed×fold 반복, 스윕, LightGBM 교차 |
| S11 | **out-of-time n=1**, 멤버 88% 중복이라 두 월은 독립 표본 아님 | 통계 | comparison §3.2 | 역방향 + 멤버 부트스트랩 |
| S12 | 시퀀스 피처 기여 "+0.0086"은 34→62가 28열 추가(복원 12 + 시퀀스 16)라 오귀속 | 서사 | 브리핑 | 4-way 귀속 실험 |
| S13 | PR-AUC 하락을 "기저율"로 설명하지만 무정보 하한 이동 0.021 vs 관측 0.062 — 2/3는 미설명 | 통계 | ablation §읽기 1 | lift(PR-AUC/base rate) 병기, "일부는"으로 |
| S14 | 다중비교 — 100셀 이상에서 볼드 사후 선택 | 통계 | 전 표 | 사전 등록된 주비교 3개만 볼드 |

## 3. 주장별 판정

| 주장 | 판정 | 근거 |
|---|---|---|
| XGBoost-62가 A(0.8919)를 0.8955로 상회 | **철회** → "같은 분할 방식·다른 코호트에서 동급" | X1·X2·X5. 트리 수 하나로 0.006 움직이는 세계에서 0.0036 |
| 격차의 출처는 모델 | **유지(약화)** | RF→XGB +0.021은 트리 수 노이즈보다 큼. 단 "전부"는 삭제 |
| 멤버 중복 누수 없음 | **철회·측정 완료** → 답안지 AUC 0.991(원리상 존재), 결합 CV 이용 이득 +0.0002/−0.0003(측정 0). `docs/protocol-diagnostics.md` | X6·E12 |
| 코호트 정제는 A 격차와 무관 | **철회** → "미검출" | X4·S2 |
| AUC를 움직이는 건 코호트 정의(+0.016) | **철회** → 고정 테스트 기준 LR +0.002 / RF 비단조 | X4 |
| S3가 빼는 106k는 라벨 노이즈 | **재서술** → "추정 대상(estimand)의 변경". 그들은 유효한 Kaggle 라벨을 가진 멤버 | 누출 리뷰 |
| PR·recall 하락은 기저율 | **약화** → "일부", lift 병기 | S13 |
| 시퀀스 피처 +0.0086 | **철회·측정 완료** → 시퀀스 16: 시간순 +0.0010 / CV +0.0028; 복원 12: +0.0135 / +0.0065. `docs/feature-attribution.md` | S12·E6 |
| out-of-time 0.8687 | **유지(CI 붙여서)** | S11 |
| 정제가 학습 품질 소폭 이득 | **보류** → seed 분산 측정 후 | X2 |
| draft: 샘플링이 성능 결정 / 선행 연구 상회 | **철회** | X7·X8 |
| week_1..4 = 만료 전 주별 청취량 | **재서술·측정 완료** → 검열 100% 구조적(표), d 단독 AUC 0.531, 검열 6열 제거 −0.002. `docs/feature-attribution.md` | X3·E3 |

## 4. 보강 계획 (우선순위·비용)

### P0 — 어떤 숫자도 재사용하기 전에 (코드·설정 결함)

| 항목 | 작업 | 비용 |
|---|---|---|
| P0-1 | RF 트리 수 단일 상수(`RF_TREES=100`)로 통일, 다섯 스크립트 공유. **모든 표 재생성** | 코드 완료, 재실행 진행 중 |
| P0-2 | 모든 스크립트: fold별·seed별 값 JSON 저장, `provenance` 헤더(`src/provenance.py`), seed {0..4}, 0228 예측 벡터 저장(`data/processed/predictions/`) | 코드 완료, 재실행 진행 중 |
| P0-3 | ~~anchor 동률 규칙 수정~~ → 라벨러 원문과 대조해 **동일함 확인**(S1). SQL 주석·테스트로 고정, 재빌드 후 출력 불변 확인 | 완료 |
| P0-4 | ablation: 전 컬럼 동치 assert, content digest 캐시, JSON code digest | 코드 완료·assert 통과, 재실행 대기 |
| P0-5 | 결과 레지스트리 `results/<date>-<sha>/*.json` — `scripts/register_results.sh` + gitignore 예외 완료; 문서 표 source 주석·`test_docs_numbers.py`는 미완 | 부분 완료 |
| P0-6 | 피처 수 정본 **32/60**(user_id·is_churn 제외)로 통일; 결합 코호트 행·churn·중복(602,042명, 행의 88.6%)은 `baseline-cv-like-A.json` `cohort`에 기록 | 완료 |
| P0-7 | 환경: `pyproject`에 xgboost·imbalanced-learn·`target-version=py311` 반영. CPU/GPU 분리는 사용자 지시(단일 env)와 충돌해 보류 — 단일 env 유지, README에 GPU 전제 명시 | 부분 완료(의도적) |

### P1 — 주장을 살리거나 버리는 실험

| 항목 | 목적 | 절차 | 비용 |
|---|---|---|---|
| E1 노이즈 바닥 | 모든 Δ의 하한 | XGB-34/62, RF-62, LR-62 × seed 0–9 × (A 프로토콜 CV, temporal). mean±std, seed range | <1h (GPU XGB, CPU RF) |
| ~~E2 paired 검정~~ 완료 — `docs/protocol-diagnostics.md` §2 | 같은 테스트셋 쌍 비교 | 0228 예측 벡터 저장 → DeLong(XGB-62 vs 34, XGB vs RF, LR-62 vs 34) + 멤버 단위 부트스트랩 1,000회로 PR-AUC·recall CI | 수분 |
| ~~E3 검열 진단~~ 완료 — `docs/feature-attribution.md` §2 | X3 정량화 | d = expire − cutoff 열 생성; d 구간별 week_k = 0 비율; AUC(d 단독); 62 피처를 d에 잔차화한 뒤 XGB 재학습. d 단독 AUC > 0.6이면 청취 창 서사 철회 | 1h |
| ~~E4 A 대조군~~ 완료 — 전원 코호트(1.96M행) CV AUC 0.9085 vs A 0.8919, log-loss는 A 우위 (`docs/comparison-paper-A.md` §4.1) | X5 | flag-not-delete 빌드를 retype 단계까지 끌어올려 Kaggle 전원(1.96M행, 7.68%) 복원 → XGB-62 같은 행집합에서 5-fold × 5 seed. 거기서 0.8919 이상이면 "동급 이상", 아니면 "동급" | 빌드 1h + fit 10분 |
| ~~E5 라벨 조회 ablation~~ 완료 — 2열 제거 −0.014 시간순, auto-renew=1 부분모집단 AUC 0.731 (`docs/feature-attribution.md`) | S6 | {last_is_auto_renew, last_is_cancel} 제거 arm; auto_renew = 1 부분모집단 arm | 1h |
| ~~E6 4-way 피처 귀속~~ 완료 — `docs/feature-attribution.md` §1 | S12 | 34 / 34+12복원 / 34+16시퀀스 / 62, 동일 XGB·seed·fold | 1h |
| E7 cutoff-정렬 창 피처 + 정면 대결 | X3·A 대비 우위 | `sequential` SQL 1파일: auto_renew_ratio·cancel_ratio·txn_count·total_hours·num_unq·log_days × {entire, 1m, day7, day7-28, week4-8, week8-5m}. 4 arm: 62 anchor / 34+cutoff창 / 62+cutoff창 / cutoff창 only | 1일 |
| ~~E8 out-of-time 반복~~ 완료 — LR·XGB 대칭, RF만 역방향 −0.023 (`docs/protocol-diagnostics.md` §2b) | S11 | 역방향 0228→0131; 0131 멤버 단위 80% 부트스트랩 ×20 → 0228 고정 테스트 CI; 0331은 PSI 드리프트 진단만 | 30분 |
| ~~E9 ablation 통제~~ 완료 — 크기 효과 0, 노이즈 정제 효과 0, S2→S3만 LR +0.002, RF 판별 불가 (`docs/ablation-cohort-stages.md`) | X4 | 고정 테스트만 본문; 각 단계 학습셋을 S3 크기로 층화 다운샘플(n 효과 제거); seed 10; RF 트리 고정 | LR 30분, RF 3h |
| ~~E10 샘플링 재해석~~ 완료 — `docs/sampling-strategies.md` §2 (LR·XGB ΔP ±0.005 = 임계값 이동) | X7 | holdout 위 무샘플링 XGB·LR의 임계값 스윕 PR 곡선 + 각 샘플링 결과를 그 곡선 위 점으로. 곡선 위에 얹히면 임계값 효과 확정 | 1h |
| ~~E11 B 비교~~ 완료 — 기저율 8% 정합 + grouped split (`docs/sampling-strategies.md` §1, `baseline-recall-at-precision.json`) | X7 | churn 8%로 서브샘플 정합 후 recall@P0.5; B 프로토콜에 GroupShuffleSplit 병기 | 30분 |
| ~~E12 merged-CV 답안지 검정~~ 완료 — `docs/protocol-diagnostics.md` §1 | X6 | 양 코호트 공통 멤버만으로 `0228 피처 → label_0131` 분류 AUC; pooled CV 예측을 cutoff별 분해; `cutoff` 피처 추가 CV | 20분 |

### P2 — 견고성·정리

XGB 스윕(lr×trees×depth, early stopping) + LightGBM 교차확인 · 중복 피처 제거 후 무변화 확인 · LR C 스윕·희소 범주 grouping · `seq_len=0` 처리 · lift(PR-AUC/base rate) 병기 · 주비교 3개 사전 등록, 나머지 볼드 해제 · `steps.run` digest·train 스크립트 테스트.

## 5. 서사 재구성 (서사 리뷰어 안, 다른 넷과 정합)

주장 순서(강→약):
1. **레이블 정렬(anchor)은 추정 대상을 바꾸고, 노이즈 정제는 기저율을 바꾼다.** 통제된 실험으로 크기를 다시 잰다(E9). 반직관적이고 새로운 결과.
2. **그것을 측정하는 방법론** — flag-not-delete 재빌드로 라벨 코호트 전원의 피처를 만들어 단계별 부분집합 비교, S3 = canonical을 값 수준으로 assert(P0-4).
3. **out-of-time 평가 보고** — A·B는 하지 않는다(전칭 금지). CV 대 holdout 갭이 월간 분포이동의 크기.
4. **그 위에서 무튜닝 GBDT가 A와 동급**, 코호트·연도·피처 차이 명시, ±std 필수.

버릴 것: "전처리가 성능을 올린다"(+0.002), "샘플링이 recall을 올린다"(임계값), B와의 recall 직접 비교,
"선행 연구 고복잡도 모델 상회", 1차 0.83을 2차 표에 넣는 것. **1차 연구는 "예비 연구와 그 한계" 절로
강등** — anchor 누수를 발견해 코호트를 다시 세웠고 1차 수치는 폐기했다는 실패 서술이 1번의 동기가 된다.

## 6. 그대로 쓰면 안 되는 문장 (통합)

- "XGBoost-62 0.8955(A +0.0036)" / "논문 A 상회" — paired 아님, CI 없음, 트리 수만 바꿔도 0.006.
- "코호트 정제는 격차와 무관" — 미검출이지 무관 증명 아님. 근거인 같은-단계 비교는 테스트셋이 다름.
- "이들을 빼면 AUC가 +0.016 … AUC를 움직이는 것은 코호트 정의" — 교란된 열. 통제 열은 +0.002 / −0.008.
- "S3가 빼는 106k는 라벨 노이즈" — 유효 라벨 보유 멤버. estimand 변경.
- "PR-AUC·recall@P0.5의 단조 하락은 기저율이다" — 하한 이동 0.021 vs 관측 0.062.
- "A 프로토콜의 멤버 누수 의혹은 기각", "A의 0.8919는 정직한 수치" — 암기 이득 미검출까지만.
- "anchor를 라벨러 정의로 못 박고" — 동률 규칙이 라벨러와 다르고 내부적으로 임의(S1).
- "실제 배포 조건(다음 달)에서 0.85" — 단일 월 전이, 멤버 88% 중복.
- "random split은 누출이므로 시간순이 유일한 정직한 분할" — 자체 GroupKFold 결과와 모순.
- "논문 어디에도 없는 out-of-time 수치" — 검증 불가 전칭.
- 표 캡션 "RF(300 trees)" — §3.1·§3.3은 100.
- "청취 가속도", "만료 전 주별 청취량"을 행동 피처로 소개하는 문장 — 검열 구조 선언 없이는 오도.
- draft: "샘플링 적용 여부에 의해 결정적으로 좌우됨을 입증", "모델 복잡성보다 … 샘플링이 더 결정적", "실증적으로 규명", "선행 연구의 고복잡도 모델을 상회하는 재현율", "필수 단계였지만".

## 7. 리뷰어 간 이견·주의

- 통계 리뷰어는 "정제 효과 미검출"을, 서사 리뷰어는 "정제 +0.002는 유지하되 약화"를 권함 — E9가 결정했다: 노이즈 정제는 '효과 미검출'이 아니라 '크기·seed 통제 후에도 효과 없음'(LR +0.0003), 유일한 실효는 S2→S3 정의 정렬 LR +0.002. 본문은 '정제 효과 없음 + 정의 정렬 +0.002'로 쓴다.
- 누출 리뷰어의 X6(0228 행 존재 ⇒ label_0131 = 0)은 구조적으로 참이나, 모델이 준식별자로 행을 결합해야 실효 — GroupKFold ±0.0004는 "현 용량에선 작다"는 뜻. E12로 상한을 잰다.
- 피처 리뷰어의 "XGB 500/6/0.05는 under-fit 쪽"은 학습곡선 없는 추정. P2 스윕으로 확인.
