# 단계·스테이지·실험 원장 (D · S · E)

> 2차 연구의 세 계층을 하나의 스키마로 정리한 색인. 항목마다 **정의 — 입력 → 출력 — 검증 — 판정/결과 — 근거**.
> D 번호는 이 원장이 부여한 색인이고(코드에서는 이름으로 식별), S·E 번호는 코드·리뷰 문서의 원 라벨이다.
> 수치 규약: 모든 지표에 지표명(AUC/PR-AUC/…)을 붙이고, 모든 ±에 변동의 출처를 붙인다
> (교차검증 ± = 분할 재배정 5 × 5 fold = 25회 재학습 간 sd; temporal RF ± = 데이터 고정·모델 seed 5개 간 sd;
> DeLong CI = 고정 테스트 표본의 우연성; 부트스트랩 CI = 명시된 재추출 대상).

---

## D — 데이터 파이프라인 단계 (`src/main.py` → `src/steps/`)

공통 계약: 각 단계의 digest = 자기 `.py` + `common.py` + 자기 `<step>.*.sql` + 호출 인자 + upstream 해시.
산출물마다 `.hash` sidecar — 일치하면 스킵, 상류가 바뀌면 연쇄 무효화. 연구 빌드는 `profile_columns=False`
(컷오프당 약 8분; 켜면 30분).

| # | 단계 | 입력 → 출력 | 하는 일 | 검증 |
|---|---|---|---|---|
| D1 | `msnomap` | `raw/kkbox.duckdb` → `msnoMap.kkbox.duckdb` | msno 해시 → 정수 user_id 매핑 | 매핑 전단사 |
| D2 | `retype` | raw + D1 → `retyped.kkbox.duckdb` | 9개 원본 테이블 디코드·타입 확정, churn 라벨 테이블 구축, usable 필터(거래·로그 both 존재 — Kaggle 라벨 회원의 12% 제거: 0131 −121,575 / 0228 −115,800, 제거분 이탈률 5.2%/5.5% < 잔류분 6.6%/9.5%) | `assert-submission-cohort` |
| D3 | `cohort` ×3 (0131/0228/0331) | D2 → `cutoff-<tag>.cohortKaggle.kkbox.duckdb` | 컷오프에서 시간 절단(cut) + 해당 월 라벨 부착. 0331은 라벨이 없어 여기서 종료 | `cohort.contract` |
| D4 | `rawfeature` | D3 → `cutoff-<tag>.rawfeature.kkbox.duckdb` | 라벨 코호트로 제한, 공통 유저 필터, `total_secs` 이상치 NULL화, legacy 명칭 정렬 | — |
| D5 | `engineered_feature` | D4 → `engineeredFeature` DB + `cutoff-<tag>.engineeredFeature.parquet` | 1차 연구 32피처 재현. anchor = **라벨러(WSDMChurnLabeller) 동률 규칙 verbatim**(가격‖기간‖결제수단 문자열 사전순 → is_cancel → 만료일; "고치면" 컷오프당 약 2,000명 오탈락 — `tests/test_anchor_tiebreak.py`로 고정), `transactions_seq`(gap 30일), 로그 창 집계 | `cutoff-contract`: 어떤 피처도 컷오프 이후 관측 금지 — 위반 시 빌드 실패 |
| D6 | `sequential` | D5 → `sequential` DB | 시퀀스 피처 16개. SEQ_SENTINEL=−999 + `has_prior_txn`/`renewal_count` 플래그, 과거 run만 사용 | `fingerprint-transactions-seq` + `assert-fingerprint`: 재구축 동일성 증명 |
| D7 | `extended_feature` | D5 + D6 → `extendedFeature` DB + `cutoff-<tag>.extendedFeature.parquet` | 60피처 확장 = 32(D5) + 12(1차가 버린 원시 열 복원) + 16(D6) | 열 계약(`EXPECTED_ML_FEATURE_COLUMNS`/`EXTENDED_ONLY_COLUMNS`) |

부속(연구용 측면 산출): `src/features_cutoff_windows.py` — 논문 A식 컷오프 상대 시간창 39열 측면 parquet(E7의 재료),
`src/ablation_cohort_stages.py` — D3~D7과 값 수준 동치(`assert_canonical`, 60열 오차 1e-9)가 증명된 flag-not-delete
재구축(S·E4·E9의 재료).

## S — 코호트 정제 스테이지 (`src/ablation_cohort_stages.py` STAGES)

정의: 플래그 누적. S(k) = S(k−1) − 해당 사유 플래그 보유 회원. 아래 회원 수는 0131 학습 코호트
(S0 869,764명은 Kaggle 라벨 992,931명에서 D2 usable 필터 −121,575, 컷오프 이전 거래 전무 −1,592를 뺀 것).
판정 열은 E9(크기·seed 통제, 고정 0228 테스트 673,486명·이탈률 7.20%, 다운샘플 arm = 전 단계 685,528명).

| 스테이지 | 제외 사유 (0131 회원 수) | 회원 수 (이탈률) | E9 판정 — LR AUC / RF AUC ± sd(모델 seed 5) |
|---|---|---|---|
| S0 라벨 전원 | — | 869,764 (6.53%) | 0.8449 / 0.8473 ± 0.0033 |
| S1 관측값 정제 | no_logs_before_cutoff 5,621 · undescribed_member 26 · duplicate_transactions 32,316 · null_total_secs 39,255 · out_of_range_expiry 8,372 | 790,308 (5.99%) | 0.8451 / 0.8480 ± 0.0031 |
| S2 파생값 정제 | out_of_range_plan_days 38,247 · cancel_before_prev_txn 7,321 · cancel_before_prev_prev_expire 11,065 · consecutive_cancels 3,393 | 771,146 (5.70%) | 0.8452 / 0.8497 ± 0.0017 |
| S3 만료일 정렬 | anchor_outside_target_month 106,124 | 685,528 (5.55%) | **0.8472** / 0.8450 ± 0.0045 |

종합 판정(E9 확정): 학습 크기 효과 ≈ 0(전체 vs 다운샘플이 전 단계 seed 변동 이내) · 노이즈 정제(S0→S2)의
구성 효과 = LR AUC +0.0003, 없음 · 유일한 실효 = S2→S3 LR AUC +0.0020, 그리고 이 단계는 노이즈 제거가 아니라
**추정 대상 정의의 정렬** · RF는 단계 차이가 seed sd(0.0011~0.0045)에 잠겨 판별 불가.
같은-단계 열(테스트·기저율 동반 이동)은 효과 추정에 사용 금지 — 이전 "AUC +0.016" 철회 근거.

## E — 진단 실험 (리뷰 라운드 P1)

| # | 질문 | 방법 | 핵심 결과 | 판정 | 근거 |
|---|---|---|---|---|---|
| E1 | 모든 Δ의 노이즈 하한은? | seed 0–9 × 모델 × 프로토콜 | seed 0–4 반복은 P0-2로 수행(RF temporal seed sd 0.002~0.005, XGB 0, CV 분할 sd 0.0012). seed 10개·파라미터 민감도는 잔여 | **부분 대체, 잔여** | `baseline-metrics.json` |
| E2 | 모델·피처 차이는 유의한가? | 고정 0228 테스트 DeLong + 회원 부트스트랩 1,000회 | XGB 60 vs 32 AUC +0.0112, DeLong 95% CI [+0.0104, +0.0120](테스트 표본의 우연성); 모델 교체(RF→XGB) AUC +0.021~0.025 | 피처 이득·모델 이득 모두 실재 | `protocol-diagnostics.md` §2 |
| E3 | 만료 전 주별 청취 피처는 실측인가? | d = expire−cutoff 구간별 week_k 분포, d 단독 AUC, 제거 arm | d ≥ 7k+1이면 week_k ≡ 0(구조적 검열); d 단독 AUC 0.531; 검열 6열 제거 시 AUC −0.002 | 측정 아니라 검열 — 서사에서 철회, 단 누수는 아님 | `feature-attribution.md` §2 |
| E4 | 전원 코호트에서 A를 이기나? | Kaggle 라벨 전원 재구성(원본 정확 일치) → XGB-60, A 프로토콜 | 결합 1,959,272행·이탈률 7.59%(A 1,963,891행·7.68%)에서 CV AUC **0.9085 ± 0.0008**(25회 재학습) vs A 0.8919; CV log-loss 0.1514 vs A 0.1448 | **순위(AUC) +0.017 상회, 확률 눈금(log-loss)은 열세** | `comparison-paper-A.md` §4.1, `full-kaggle-xgb.json` |
| E5 | 구독 상태 2열이 라벨 조회인가? | {last_is_auto_renew, last_is_cancel} 제거 arm + auto-renew=1 부분모집단 | 2열 제거 시 temporal AUC −0.014; auto-renew=1 집단 AUC 0.731 | 상태 조회 몫 큼 — 행동 예측력은 0.731로 별도 보고 | `feature-attribution.md` §1b |
| E6 | 60피처 이득의 출처는? | 32 / 32+12복원 / 32+16시퀀스 / 60, 동일 XGB·fold | temporal AUC: 0.8599 / 0.8734 / 0.8609 / 0.8711 — 복원 12열 +0.014, 시퀀스 16열 +0.001 | "+0.011의 몫은 복원 원시 열" — 시퀀스 서사 철회 | `feature-attribution.md` §1 |
| E7 | A식 컷오프 상대창은 더 나은가? | 39열 측면 parquet, 4 arm | 창만 39열 temporal AUC 0.8441 < 32피처 0.8599; 60+39 = temporal 0.8760 / CV 0.8994 ± 0.0012(25회 재학습) | 창 단독 열세, 결합 시 최고치 | `feature-attribution.md` §1 |
| E8 | temporal 수치는 월 전이 1회짜리인가? | 역방향(0228→0131) + 0131 학습 회원 80% 부트스트랩 ×20 | LR 정/역 AUC 0.8472/0.8502 · XGB 0.8711/0.8753(대칭); RF 0.8465/**0.8236**(−0.023). 부트스트랩 CI(학습셋 재추출): XGB [0.8656, 0.8733] | LR·XGB 견고, RF는 단독 인용 금지 | `protocol-diagnostics.md` §2b, `oot-robustness.json` |
| E9 | 정제 효과는 크기·seed 통제 후에도 있나? | 각 스테이지를 S3 크기로 층화 다운샘플 × LR/RF(seed 5), 고정 테스트 | 위 S 표 — 크기 효과 0, 노이즈 정제 0, S2→S3만 LR AUC +0.002, RF 판별 불가 | 1차 "정제가 중요" 기각, "정의 정렬 +0.002"만 존속 | `ablation-cohort-stages.md`, `ablation-controlled.json` |
| E10 | 샘플링은 성능인가 임계값 이동인가? | 샘플링 (재현율, 정밀도) 점을 무샘플링 임계값 곡선에 겹침 | LR·XGB 전 기법: 곡선과 정밀도 차 ±0.005~0.012 — 임계값 이동. RF under/hybrid만 고재현 구간 정밀도 +0.006~+0.059 실이득; SMOTE-NC는 12조합 전부 정밀도 −0.06~−0.29 | 1차 "재현율 0.29→0.83"은 기준선 이동 | `sampling-strategies.md` §2 |
| E11 | B(recall@P0.5)와 기저율 맞춰 비교하면? | churn 8% 서브샘플 정합 + grouped split 병기 | 정밀도 0.5 기준 재현율: LR 0.567~0.579 vs B 0.58/0.60(동률), XGB 0.616 vs B 0.67/0.69(−0.05) | LR 동급, XGB는 B의 신경망에 못 미침 | `sampling-strategies.md` §1 |
| E12 | 결합 CV의 답안지는 실제로 쓰이나? | 공통 회원 602,042명, 0228 피처 → label_0131 분류; pooled CV 분해 | 답안지 AUC 0.991(원리상 존재); 행 단위 모델의 실현 이득 AUC ±0.0003(측정상 0) | 원리 위험·실측 무해 — 기본 프로토콜은 GroupKFold | `protocol-diagnostics.md` §1 |

---

*작성 2026-09-01 · 스냅샷 `results/20260831-5470a3c-dirty/` · 상세 판정은 각 근거 문서.*
