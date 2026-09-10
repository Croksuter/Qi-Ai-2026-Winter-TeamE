# `FeatureEngineer` API

DuckDB 하나를 소유하고 모든 단계를 staged transaction으로 적용하는 fluent 체인이다.
모든 메서드는 `self`를 반환하므로 끊김 없이 이어 쓸 수 있고, 실패한 단계는 데이터베이스를
건드리지 않은 채 예외를 던진다(fail-closed).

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

---

## 목차

| 분류 | 메서드 |
|------|--------|
| [수명주기](#1-수명주기) | [`set`](#set) · [`export`](#export) · [`close`](#close) |
| [관측](#2-관측) | [`summary`](#summary) · [`table_summary`](#table_summary) |
| [관계 연산](#3-관계-연산) | [`concat_tables`](#concat_tables) · [`merge_table`](#merge_table) · [`intersect_tables`](#intersect_tables) · [`create_unique_id`](#create_unique_id) |
| [변형](#4-변형) | [`columns`](#columns) · [`aggregate`](#aggregate) · [`latest`](#latest) |
| [계약 검증](#5-계약-검증) | [`expect`](#expect) |
| [탈출구](#6-탈출구) | [`sql`](#sql) · [`apply`](#apply) |
| [조회 프로퍼티](#7-조회-프로퍼티) | `completed_steps` · `last_summary` · `operation_history` · `settings` |

---

## 공통 규칙

**단계마다 전체 폭 배너로 열린다.** 배너 자체가 단계 사이의 경계라, 결과 표 주위에 별도
구분선이 없다.

```text
════════════════════════════════════════════════════════════════════════
STEP 01 · set
  "work on a disposable copy of the canonical raw database"
  src: data/raw/kkbox.duckdb
  tmp: data/work/kkbox.tmp.duckdb
════════════════════════════════════════════════════════════════════════
STEP 02 · concat_tables
  "March labels supersede February labels for the same member"
  tables: train, train_v2
  cols:   msno
  dest:   merged
```

배너 다음 줄이 `STEP nn · 메서드`, 그 아래가 `desc`(따옴표로 감싸 사람이 쓴 문장임을 구분),
나머지가 이 단계의 범위다. 필드는 한 줄에 하나씩 `key: value`로 나오고 키가 정렬된다.
값이 길면 자기 값 열 아래로 이어진다.

| 키 | 뜻 |
|----|-----|
| `src` / `tmp` | `set`이 고른 원본과 작업 사본. `temp_db_path` 없이 부르면 `db` 하나 |
| `tables` | 이 단계가 읽거나 쓰는 relation |
| `cols` | 대상 컬럼 (없으면 생략) |
| `dest` | 만들어지는 relation |
| `out` | 내보내는 파일 (`export`) |

데이터베이스 경로는 **`set`에서만** 나온다. 이후 단계는 `set`이 남긴 DB를 그대로 쓰므로
매번 반복하지 않는다.

**진행 표시는 스코프 필드와 같은 들여쓰기의 한 줄이다.** 실행 중에는 스피너가 돌고, 끝나면
그 자리에 결과 기호가 남는다.

```text
  ⠹ elapsed in 00:12     실행 중
  ✔ elapsed in 00:14     성공
  ✖ elapsed in 00:03     실패
```

터미널이 아닐 때는 애니메이션을 돌리지 않고 끝난 줄 하나만 적는다 — 파일로 리다이렉트한
로그에 캐리지 리턴이 쌓이지 않는다. 회전 속도는 `set(progress_interval=)`로 조절한다.

**모든 변형 메서드는 `desc`를 받는다.** 이 단계가 왜 존재하는지 적는 자유 텍스트로,
두 곳에 기록된다.

- 배너의 인용 줄
- `operation_history[i]["description"]` (실패한 단계 포함)

**행 수 보존이 기본이다.** 타입 있는 메서드는 staging 테이블을 만들어 행 수를 검증한 뒤에만
원본과 교체한다. 빈 결과도 기본적으로 거부한다. 이 가드는 `set(strict_rows=False)`로 끌 수
있지만, 의도적으로 행 수를 바꾸는 단계는 메서드별 인자(`preserve_grain=False` 등)로
표현하는 편이 낫다.

**`tables="all"`과 명시적 선택은 실패 방식이 다르다.** `"all"`이면 해당 컬럼이 없는 테이블은
조용히 건너뛴다. 테이블을 명시하면 컬럼이 없을 때 실패한다(`columns`는 `skip_missing`으로
조절).

**식별자는 SQL에 닿기 전에 검증된다.** 테이블·컬럼 이름은 `^[A-Za-z_][A-Za-z0-9_]*$`를
만족해야 하며, 아니면 데이터베이스를 열기도 전에 `FeatureEngineeringError`가 난다.

---

## 1. 수명주기

### `set`

```python
.set(
    *,
    temp_db_path=None, overwrite=False, create=False, baseline=True,
    preserve_order=None, threads=None, memory_limit=None, temp_directory=None,
    log_steps=None, profile_columns=None, progress_interval=None, strict_rows=None,
    desc=None,
) -> Self
```

체인을 설정하고, 선택적으로 데이터베이스 복사본 위에서 계속한다.

**대상 데이터베이스**

| 인자 | 설명 |
|------|------|
| `temp_db_path` | 원본을 원자적으로 복사하고 사본에서 계속한다. `close()`가 삭제한다. 원본은 절대 변경되지 않는다 |
| `overwrite` | 기존 `temp_db_path`를 덮어쓴다 |
| `create` | 데이터베이스가 없으면 새로 만든다 (없이 호출하면 실패) |
| `baseline` | 이 단계 끝의 전체 relation 상태를 체인 baseline으로 캡처한다 (기본 `True`) |

**엔진 설정** — 이후 체인이 여는 모든 연결에 적용된다.

| 인자 | 예시 | 설명 |
|------|------|------|
| `threads` | `8` | DuckDB 병렬도 |
| `memory_limit` | `"16GB"` | 상한 초과 시 spill. `'8GB'`/`'512MB'` 형식만 허용 |
| `temp_directory` | `"data/tmp"` | spill 위치. 없으면 생성한다 |
| `preserve_order` | `True` | `preserve_insertion_order`. 결정적 출력에 필요 |

**관측·정책 설정**

| 인자 | 설명 |
|------|------|
| `log_steps` | 관측 전체(콘솔 + `operation_history` + 프로파일링)를 끈다 |
| `profile_columns` | 컬럼 프로파일(NULL 수, 근사 고유값, min/max, fingerprint)만 끈다 |
| `progress_interval` | 스피너 회전 주기(초). 기본 0.1 |
| `color` | 리포트 색상. `None`이면 자동(`FORCE_COLOR`/`NO_COLOR` 존중), `False`면 escape 시퀀스를 전혀 내지 않음 |
| `strict_rows` | 행 수 보존 가드 |

> **설정 인자는 전부 `None`=유지다.** 체인 중간에 다시 불러도 넘긴 것만 바뀐다.
> 무거운 단계 앞에서만 조이는 식으로 쓸 수 있다.
>
> ```python
> .set(profile_columns=False, memory_limit="32GB", desc="219M행 집계 준비")
> .aggregate("user_logs", "log_features", by="user_id", aggs={...})
> .set(profile_columns=True)
> ```

> **`set(log_steps=False)`는 다음 단계부터 적용된다.** `set` 자신은 이미 관측이 시작된 뒤에
> 설정을 바꾸기 때문이다. 첫 단계부터 끄려면 생성자에 넘긴다:
> `FeatureEngineer(path, log_steps=False)`.

### `export`

```python
.export(output_path=None, *, db_path=None, table="ml_features", overwrite=False, desc=None) -> Self
```

- `output_path` — 테이블 하나를 Parquet으로 (zstd, `ORDER BY ALL`로 결정적 정렬)
- `db_path` — 데이터베이스 전체를 복사

둘 다 `.partial` 파일에 쓴 뒤 원자적으로 rename하므로, 실패해도 기존 대상 파일이 남는다.
둘을 동시에 주면 실패한다.

### `close`

```python
.close() -> None
```

진행 표시를 멈추고 이 체인이 소유한 임시 데이터베이스를 `.wal`/`.partial`까지 삭제한다.
두 번 불러도 안전하다. `with` 블록이나 객체 소멸 시점에도 자동 정리되지만, 예외 없이
끝나는 스크립트에서는 명시적으로 부르는 편이 확실하다.

```python
with FeatureEngineer(src) as engineer:
    engineer.set(temp_db_path=work).sql("...")
# 여기서 work 삭제됨 — 예외가 났어도 마찬가지
```

---

## 2. 관측

### `summary`

```python
.summary(*, emit=True, desc=None) -> Self
```

모든 relation을 프로파일링해 **체인 baseline과 비교**한다.

### `table_summary`

```python
.table_summary(tables="all", *, emit=True, desc=None) -> Self
```

선택한 relation만 프로파일링해 baseline과 비교한다.

**baseline이 잡히는 시점**

1. `set(baseline=True)` (기본값) — `set`이 끝나는 시점 상태
2. `set(baseline=False)`거나 `set` 없이 시작했다면 — 첫 summary 호출이 baseline을 세운다

첫 호출은 `SUMMARY · CHAIN BASELINE` 표를, 이후 호출은
`BASELINE (S01) ↔ CURRENT` 비교 표를 낸다. 즉 몇 단계를 지나든 **항상 시작 시점과 비교**되므로
누적 변화를 볼 수 있다. `emit=False`면 콘솔 출력 없이 `last_summary`/`operation_history`만
채운다.

**비교 표 읽는 법**

| 표기 | 의미 |
|------|------|
| `650,419` | 변화 없음 (한 값만 표시) |
| `700,000 ――(Δ -49,581)――→ 650,419` | 수치 변화. `Δ`는 수치에만 쓴다 |
| `VARCHAR → BIGINT` | 범주형 변화 |
| `1 (50.00%) ――(Δ -1; -50.00 pp)――→ 0 (0.00%)` | NULL 수와 비율 |
| `[2, 10]` | min/max 범위 (문자열 컬럼은 생략) |
| `—` | 해당 없음 / 측정 안 함 (변화 없음이 아니다) |
| `changed` / `same` | 값 fingerprint 비교 결과 |

**셀 표기는 State가 결정한다.** 전이는 양쪽이 다 존재할 때만 의미가 있으므로, 한쪽만 있는
상태에서는 반쪽 화살표를 쓰지 않는다.

| State | 지표 셀 |
|-------|---------|
| `retained` | 전이 표기 (`2 ――(Δ +1)――→ 3`, 변화 없으면 값 하나) |
| `created` | 새 값만 (`3`) — 전이할 이전 값이 없다 |
| `removed` / `missing` | 전부 `—` — State 칸이 이미 전부를 말한다 |

```text
╭───────┬──────────┬──────┬─────────┬────────╮
│ Table │ State    │ Rows │ Columns │ Schema │
├───────┼──────────┼──────┼─────────┼────────┤
│ gone  │ removed  │ —    │ —       │ —      │
│ keep  │ retained │ 2    │ 2       │ none   │
│ fresh │ created  │ 3    │ 2       │ —      │
╰───────┴──────────┴──────┴─────────┴────────╯
```

Schema 칸은 `retained`일 때만 변경 목록을 낸다. 새 테이블의 전체 스키마는 변경 내역이
아니라 정의라서 `—`로 두고, 필요하면 `summary` baseline 표에서 본다.

**색상은 훑어보기용이다.** 무엇이 바뀌었는지 눈으로 먼저 찾게 하는 게 목적이지 좋고 나쁨을
판정하지 않는다. 운명 하나당 색 하나이고, 셀 전체에 칠해서 행이 한눈에 읽힌다.

| 색 | 의미 |
|----|------|
| 빨강 | 삭제됨 — `removed` / `missing` 행 전체 |
| 초록 | 추가됨 — `created` 행 전체, 배너의 destination |
| 파랑 | 바뀜 — 값이 실제로 달라진 셀만 |
| 하양 | 나머지 전부 — 변화 없는 값, `—`, `same`, `none`, `retained` |

`retained` 행에서는 바뀐 셀만 파랑이고 나머지는 하양이라, 긴 표에서도 어느 컬럼이 움직였는지
바로 보인다.

`set(color=True/False)`로 강제할 수 있다. 기본값은 Rich의 자동 판별이라 터미널이면 켜지고
파이프면 꺼지며, `FORCE_COLOR`/`NO_COLOR` 환경변수를 따른다. 로그를 파일로 남길 때
`set(color=False)`를 주면 escape 시퀀스가 전혀 섞이지 않는다.

---

## 3. 관계 연산

### `concat_tables`

```python
.concat_tables(src, dst, *, key=None, prefer="last", remove_src=False, overwrite=False, desc=None) -> Self
```

호환되는 테이블을 세로로 쌓는다. v1/v2 스냅샷 병합이 전형적인 용도다.

- 소스들의 스키마가 **완전히 동일**해야 한다 (다르면 어느 테이블이 어긋났는지 알려준다)
- `key`를 주면 각 소스가 그 키에 대해 유일하고 NULL이 없어야 하며, 양쪽에 있는 키는
  `prefer`가 결정한다 (`"last"`=뒤 소스 우선)
- `remove_src=True`면 병합 후 소스 테이블을 지운다

```python
.concat_tables(("train", "train_v2"), "train",
               key="msno", prefer="last", remove_src=True, overwrite=True,
               desc="3월 라벨이 2월 라벨을 덮어씀")
```

### `merge_table`

```python
.merge_table(src, dst, *, on, how="inner", remove_src=False, overwrite=False,
             preserve_grain=None, desc=None) -> Self
```

정확히 두 테이블을 공유 키로 조인한다.

**두 가지 보증이 핵심이다.**

1. **컬럼명 충돌 감지** — 키가 아닌 컬럼 이름이 겹치면 실패한다. 그냥 `SELECT *`로 조인하면
   컬럼이 조용히 중복되거나 모호해진다.
2. **grain 가드 (`preserve_grain`)** — feature engineering 최악의 버그인 fan-out 조인을 막는다.
   오른쪽 테이블의 키가 유일하지 않으면 left join이 행을 조용히 뻥튀기하는데, 이걸 잡아낸다.
   `inner`/`left`는 기본 켜짐. 의도적 fan-out이면 `preserve_grain=False`.

```python
.merge_table(("members", "log_features"), "ml_features", on="user_id", how="left")
# log_features에 user_id가 중복이면:
# FeatureEngineeringError: left join changed the grain of ml_features;
#   the user_id key is not unique in log_features: expected=650419, actual=812004
```

### `intersect_tables`

```python
.intersect_tables(tables, *, on, desc=None) -> Self
```

나열한 모든 테이블을 **공통으로 존재하는 키**로만 제한한다. 코호트 정렬 작업이다.

여러 테이블을 하나의 트랜잭션으로 바꾸므로, 중간에 실패하면 전부 원상복구된다. 교집합이
비면 실패한다 — 모든 테이블을 비우는 사고를 막는다.

```python
.intersect_tables(("train", "transactions", "user_logs", "members"), on="user_id",
                  desc="모든 소스에 존재하는 유저만 남김")
```

### `create_unique_id`

```python
.create_unique_id(base_ids, *, id_map="unique_id_map", id_col="unique_id",
                  overwrite_id_map=False, overwrite_id_col=False,
                  remove_src_col=False, id_type=int, desc=None) -> Self
```

여러 테이블에 걸친 **공유 surrogate key 도메인**을 만들고 각 테이블에 매핑한다.
해시 문자열 ID를 조밀한 정수 ID로 바꾸는 작업.

- `base_ids` — `(테이블, 자연키 컬럼)` 쌍의 목록
- `id_type=int` → 정렬된 키 순서로 0부터 부여 (**결정적** — 같은 입력이면 같은 ID)
- `id_type=str` → `md5(key)`
- `remove_src_col=True`면 원래 키 컬럼을 지운다
- 매핑 테이블 `id_map`이 남으므로 나중에 원래 키를 되찾을 수 있다

```python
.create_unique_id(
    [(t, "msno") for t in ("train", "transactions", "user_logs", "members")],
    id_map="user_id_map", id_col="user_id", remove_src_col=True, id_type=int,
)
```

---

## 4. 변형

### `columns`

```python
.columns(tables="all", *, cols, rename=None, expr=None, copy_to=None, drop=False,
         skip_missing=True, overwrite=False, desc=None) -> Self
```

**하나의 컬럼 연산을 여러 테이블에 한 트랜잭션으로** 적용한다.
`rename` / `expr` / `copy_to` / `drop=True` 중 **정확히 하나**를 골라야 한다.

| 모드 | 하는 일 |
|------|---------|
| `rename="user_id"` | 컬럼명 변경. `cols`와 길이가 같아야 한다 |
| `expr="..."` | SQL 표현식으로 값을 바꾼다. `{col}`이 인용된 컬럼명으로 확장된다 |
| `copy_to="city_copy"` | 컬럼을 복제한다 |
| `drop=True` | 컬럼을 지운다 |

`expr`이 템플릿이라는 게 핵심이다 — 같은 변환을 여러 테이블 × 여러 컬럼에 한 번에 건다.

```python
# msno를 가진 모든 테이블에서 한 번에 이름 변경 (없는 테이블은 건너뜀)
.columns("all", cols=("msno",), rename="user_id")

# YYYYMMDD 정수를 DATE로, 0은 결측으로 — 3개 테이블 4개 컬럼에 동시 적용
.columns(("transactions", "user_logs", "members"),
         cols=("transaction_date", "membership_expire_date", "date", "registration_init_time"),
         expr="CASE WHEN {col} = 0 THEN NULL ELSE strptime({col}::VARCHAR, '%Y%m%d')::DATE END",
         desc="raw의 0은 결측 날짜")

.columns(("members",), cols=("gender",),
         expr="CASE WHEN {col} IS NULL THEN -1 WHEN {col} = 'male' THEN 0 ELSE 1 END")
```

**`skip_missing`** (기본 `True`) — 테이블에 해당 컬럼이 없으면 그 테이블은 손대지 않는다.
`False`면 실패한다. `tables="all"`일 때는 항상 건너뛴다.

**`protected_columns`** — 클래스 속성으로 `{"user_id"}`가 지정돼 있다. 이 컬럼은 `drop` 불가,
`expr`은 `overwrite=True` 없이는 불가. `rename`으로 *만드는* 건 허용된다 (키를 세우는 방법이라서).

행 수는 항상 보존되며, 어긴 표현식은 실패한다.

### `aggregate`

```python
.aggregate(src, dst, *, by, aggs, where=None, having=None, overwrite=False, desc=None) -> Self
```

이벤트 테이블을 **키당 한 행으로** 집계한다. 219M행 로그 → 650K행 피처.

`aggs`는 `{출력 컬럼: SQL 집계 표현식}`. `by`가 컬럼 하나면 결과가 그 키에 대해 유일한지
자동 단언하므로, 그룹핑 실수가 나중 조인이 아니라 여기서 잡힌다.

```python
.aggregate("user_logs", "log_features", by="user_id",
           aggs={
               "log_days":      "count(*)",
               "hours_avg":     "avg(total_hours)",
               "hours_max":     "max(total_hours)",
               "num_unq_total": "sum(num_unq)",
               "last_log_date": "max(date)",
           },
           where="total_hours BETWEEN 0 AND 24",
           desc="유저별 청취 행동 요약")
```

### `latest`

```python
.latest(src, dst, *, by, order, keep="last", overwrite=False, desc=None) -> Self
```

키당 한 행만 남긴다 — `order` 기준 첫 행 또는 마지막 행.

`order`의 모든 컬럼이 tie-break으로도 쓰이므로 결과가 재실행에 걸쳐 **결정적**이다.
손으로 `row_number() OVER (...)`를 쓸 때 흔히 빠뜨리는 부분이다.

```python
.latest("transactions_seq", "user_last_txn", by="user_id",
        order=("transaction_date", "membership_expire_date", "sequence_id"),
        keep="last", desc="유저별 마지막 결제 트랜잭션")
```

---

## 5. 계약 검증

### `expect`

```python
.expect(table, *, key=None, rows=None, columns=None, nulls=None,
        reference_table=None, desc=None) -> Self
```

테이블의 형태를 **명시적인 체인 단계**로 단언한다. 위반한 절을 모아 한 번에 보고한다.

| 인자 | 검사 내용 |
|------|-----------|
| `rows` | 정확한 행 수 |
| `columns` | 정확한 컬럼 수 |
| `nulls` | 전체 컬럼의 NULL 총합 |
| `key` | 키당 정확히 한 행, NULL 키 없음 |
| `reference_table` | 키 집합이 기준 테이블과 정확히 일치 (`key` 필요) |

`configs/pipeline.toml`의 `[verification]` 계약과 직결된다.

```python
.expect("ml_features", key="user_id", rows=650_419, columns=34, nulls=0,
        reference_table="members_merge", desc="최종 산출물 계약")
```

---

## 6. 탈출구

### `sql`

```python
.sql(query, *, expect_rows=None, desc=None) -> Self
```

신뢰된 DuckDB SQL을 **하나의 트랜잭션 단계**로 실행한다. 타입 있는 메서드로 표현되지 않는
모든 작업이 여기로 온다.

`expect_rows`에 테이블 이름을 주면 그 테이블의 행 수가 문장 전후로 같아야 한다 —
타입 메서드가 자동으로 걸어주던 가드를 raw SQL에서도 쓰는 방법이다.

```python
.sql("DROP TABLE IF EXISTS sample_submission_zero")

.sql("""
    CREATE OR REPLACE TABLE members AS
    SELECT * REPLACE (CASE WHEN bd BETWEEN 1 AND 100 THEN bd END AS bd)
    FROM members
""", expect_rows="members", desc="비현실적 나이를 NULL로")
```

> 문자열 보간으로 쿼리를 만들 때는 값이 신뢰된 출처인지 확인할 것. `sql()`은 이름 검증을
> 하지 않는다 — 이름이 검증되길 원하면 타입 있는 메서드를 쓴다.

### `apply`

```python
.apply(function, *, requires=(), produces=(), kwargs=None, key=None,
       reference_table=None, require_rows=True, name=None, desc=None) -> Self
```

Python 콜러블을 데이터베이스에 대해 실행하되, **테이블 계약을 앞뒤로 검사**한다.
SQL로 표현하기 어려운 다단계 로직이나 legacy 변환을 감쌀 때 쓴다.

콜러블은 활성 데이터베이스 경로를 `db_path`로 받고, `kwargs`가 그대로 전달된다.

| 인자 | 검사 시점 |
|------|-----------|
| `requires` | 실행 **전** — 없으면 콜러블을 아예 부르지 않는다 |
| `produces` | 실행 **후** — 존재 확인, `require_rows=True`면 비어있지 않은지도 |
| `key` + `reference_table` | 실행 후 — 산출 테이블의 키 grain과 기준 테이블과의 키 집합 일치 |
| `name` | 단계 이름 (기본값은 함수의 `__name__`) |

```python
from kkbox._legacy import feature_steps

.apply(feature_steps.create_user_logs_features,
       requires=("user_last_txn", "user_logs_filtered"),
       produces="user_logs_features",
       key="user_id", reference_table="members_merge",
       desc="legacy 청취 피처 SQL")
```

---

## 7. 조회 프로퍼티

| 프로퍼티 | 반환 |
|----------|------|
| `completed_steps` | 성공한 단계 이름 튜플 (`("set", "concat:train", "columns", ...)`) |
| `last_summary` | 마지막 summary 스냅샷 (복사본이라 수정해도 내부 상태에 영향 없음) |
| `operation_history` | 단계별 before/after 리포트 (복사본) |
| `settings` | 현재 설정 — `set`이 받는 형태 그대로 |

`operation_history` 각 레코드의 구조:

```python
{
    "step_number": 3,
    "operation": "merge_table",
    "status": "completed",              # 또는 "failed"
    "description": "피처 테이블 부착",   # desc 인자
    "started_at": "2026-08-09T14:22:31+09:00",
    "duration_seconds": 12.4,
    "targets": {"tables": (...), "columns": (...), "destination": "ml_features"},
    "before": {...},                    # 스냅샷
    "after": {...},
    "comparison": {"tables": {"ml_features": {"row_count_delta": 0, ...}}},
    "comparison_basis": "operation_input",   # summary는 "chain_summary_baseline"
    "error": "FeatureEngineeringError: ...", # status="failed"일 때만
}
```

실패한 단계도 기록되므로, 예외를 잡은 뒤 `operation_history[-1]`로 무엇이 어긋났는지
그대로 볼 수 있다.

---

## 오류 처리

모든 실패는 `FeatureEngineeringError`(RuntimeError 하위)다.

```python
from kkbox import FeatureEngineer, FeatureEngineeringError

try:
    engineer.merge_table(("a", "b"), "c", on="user_id", how="left")
except FeatureEngineeringError:
    failed = engineer.operation_history[-1]
    print(failed["description"], failed["error"])
```

실패한 단계는 데이터베이스를 변경하지 않는다. staging 테이블을 만들어 검증한 뒤에만
원본과 교체하고, 검증에 걸리면 트랜잭션을 롤백하기 때문이다.

콘솔 출력 실패(파이프 끊김 등)는 변환을 중단시키지 않는다 — 관측은 best-effort로 처리되고
이후 출력만 조용히 꺼진다.
