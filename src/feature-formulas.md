# Feature 계산식 정리

`feature-engineer-for-ml.py`에서 계산하는 모든 피처의 수식 정리

---

## 기본 정의

```
# members_merge에서 참조
last_expire_date = members_merge.last_expire_date  (2017년 3월 기준 마지막 만료일)
last_seq_id = members_merge.last_seq_id  (마지막 시퀀스 그룹 ID)
p_tx_id = members_merge.p_tx_id  (마지막 트랜잭션 ID)
pp_tx_id = members_merge.pp_tx_id  (이전 트랜잭션 ID, NULL 가능)

# 계산 변수
p_tx = transactions_seq WHERE sequence_id = p_tx_id  (마지막 트랜잭션)
effective_start_tx = p_tx.is_cancel = 1이면 pp_tx, 아니면 p_tx
membership_period = last_expire_date - effective_start_tx.transaction_date
days_before_expire = last_expire_date - log_date
gap_days = date - LAG(date)  (연속 로그 날짜 간 간격)
```

---

## 1. User Logs Features (22개)

### 1.1 기본 평균 (7개)

| Feature | Formula |
|---------|---------|
| `num_25_avg` | ∑(num_25) / membership_period |
| `num_50_avg` | ∑(num_50) / membership_period |
| `num_75_avg` | ∑(num_75) / membership_period |
| `num_985_avg` | ∑(num_985) / membership_period |
| `num_100_avg` | ∑(num_100) / membership_period |
| `num_unq_avg` | ∑(num_unq) / membership_period |
| `total_hours_avg` | ∑(total_secs / 3600) / membership_period |

### 1.2 접속 텀 (4개)

| Feature | Formula |
|---------|---------|
| `log_term_min` | min(gap_days) / 30 |
| `log_term_max` | max(gap_days) / 30 |
| `log_term_avg` | mean(gap_days) / 30 |
| `log_term_median` | median(gap_days) / 30 |

- 모든 접속 텀은 개월(month) 단위로 정규화

### 1.3 접속 비율 (1개)

| Feature | Formula |
|---------|---------|
| `log_days_ratio` | COUNT(DISTINCT date) / membership_period |

### 1.4 주중/주말 비율 (1개)

| Feature | Formula |
|---------|---------|
| `week_day_ratio` | mean(weekday_hours_w / total_hours_w) |

- `weekday_hours_w` = 주 w의 월~금 청취시간
- `total_hours_w` = 주 w의 전체 청취시간

### 1.5 청취 가속도 (1개)

| Feature | Formula |
|---------|---------|
| `log_acc` | last_week_hours / (first_week_hours + last_week_hours) |

- `first_week_hours` = 멤버십 시작 첫 7일 청취시간 (`days_before_expire > membership_period - 7`)
- `last_week_hours` = 만료 전 마지막 7일 청취시간 (`days_before_expire BETWEEN 1 AND 7`)
- 분모가 0이면 최종 feature는 0으로 채운다.

### 1.6 최대 대비 비율 (1개)

| Feature | Formula |
|---------|---------|
| `max_ratio` | last_week_hours / max(week_hours_w) |

- `max(week_hours_w)` = 만료일에 정렬한 7일 bucket 중 최대 청취시간
- `last_week_hours` = 만료 전 마지막 7일 청취시간

### 1.7 주간 표준편차 (1개)

| Feature | Formula |
|---------|---------|
| `log_std` | stddev(week_hours_w) |

- `week_hours_w` = `FLOOR((days_before_expire - 1) / 7)`로 묶은 각 7일 구간의 총 청취시간

### 1.8 만료 전 주별 청취량 (4개)

| Feature | Formula |
|---------|---------|
| `week_1` | ∑(total_hours) where days_before_expire ∈ [1, 7] |
| `week_2` | ∑(total_hours) where days_before_expire ∈ [8, 14] |
| `week_3` | ∑(total_hours) where days_before_expire ∈ [15, 21] |
| `week_4` | ∑(total_hours) where days_before_expire ∈ [22, 28] |

### 1.9 청취 비율 (2개)

| Feature | Formula |
|---------|---------|
| `num_25_ratio` | ∑(num_25) / ∑(num_25 + num_50 + num_75 + num_985 + num_100) |
| `num_100_ratio` | ∑(num_100) / ∑(num_25 + num_50 + num_75 + num_985 + num_100) |

---

## 2. Transactions Features (8개)

| Feature | Formula |
|---------|---------|
| `payment_plan_months` | 가장 최근 non-cancel 트랜잭션의 payment_plan_days / 30 |
| `last_is_cancel` | p_tx의 is_cancel (0 또는 1) |
| `last_is_auto_renew` | p_tx가 cancel이면 pp_tx, 아니면 p_tx의 is_auto_renew |
| `payment_method_id` | p_tx의 payment_method_id |
| `membership_months` | p_tx 이전 last_seq의 max(expire_date) - min(transaction_date), 이후 / 30 |
| `tx_seq_length` | p_tx 이전 last_seq 트랜잭션 수 |
| `cancel_exist` | p_tx 이전 last_seq에 cancel이 있으면 1 |
| `had_churn` | 1 if last_seq_id > 0 else 0 |

### 상세 설명

- **p_tx**: members_merge.p_tx_id로 참조되는 트랜잭션 (2017년 3월 만료 기준 마지막 트랜잭션)
- **last_seq**: members_merge.last_seq_id로 참조되는 시퀀스 그룹
- **sequence_group**: 연속된 멤버십 기간을 하나의 그룹으로 묶은 것
- **had_churn**: last_seq_id > 0이면 이전에 이탈 후 재가입한 경험이 있음
- **payment_plan_months**: p_tx가 cancel인 경우 pp_tx의 payment_plan_days / 30 사용
- 모든 기간 피처는 개월(month) 단위로 정규화

---

## 3. Members Features (2개)

| Feature | Formula |
|---------|---------|
| `registration_dur` | max((last_expire_date - registration_init_time) / 30, 0) |
| `actual_plan_months` | p_tx가 non-cancel → (p_tx.membership_expire_date - p_tx.transaction_date) / 30<br>p_tx가 cancel → (p_tx.membership_expire_date - pp_tx.transaction_date) / 30 |

### 상세 설명

- **registration_dur**: last_expire_date로부터 registration_init_time까지의 개월 수 (일수/30),
  원본 날짜 역전은 0으로 하한 처리
- **actual_plan_months**: 실제 멤버십 기간 (개월 단위)
  - p_tx가 non-cancel인 경우: (membership_expire_date - transaction_date) / 30
  - p_tx가 cancel인 경우: (p_tx.membership_expire_date - pp_tx.transaction_date) / 30

---

## NULL/NaN 처리

- 로그 집계값과 비율은 데이터가 없거나 분모가 0이면 최종 SELECT에서 0으로 채운다.
- 로그가 없는 사용자의 `log_term_*`은 전체 `membership_period / 30`을 사용한다.
- 최종 `ml_features`는 NULL과 NaN/Inf를 허용하지 않는다.
- `fill_nan`과 `default_value` 파라미터는 현재 구현에 존재하지 않는다.

---

## 피처 요약

| 카테고리 | 피처 수 | 피처 목록 |
|----------|---------|-----------|
| User Logs - 기본 평균 | 7 | num_25_avg, num_50_avg, num_75_avg, num_985_avg, num_100_avg, num_unq_avg, total_hours_avg |
| User Logs - 접속 텀 | 4 | log_term_min, log_term_max, log_term_avg, log_term_median |
| User Logs - 접속 비율 | 1 | log_days_ratio |
| User Logs - 주중/주말 | 1 | week_day_ratio |
| User Logs - 가속도 | 1 | log_acc |
| User Logs - 최대 대비 | 1 | max_ratio |
| User Logs - 표준편차 | 1 | log_std |
| User Logs - 주별 청취 | 4 | week_1, week_2, week_3, week_4 |
| User Logs - 청취 비율 | 2 | num_25_ratio, num_100_ratio |
| Transactions | 8 | payment_plan_months, last_is_cancel, last_is_auto_renew, payment_method_id, membership_months, tx_seq_length, cancel_exist, had_churn |
| Members | 2 | registration_dur, actual_plan_months |
| **총계** | **32** | (타겟 is_churn 제외) |
