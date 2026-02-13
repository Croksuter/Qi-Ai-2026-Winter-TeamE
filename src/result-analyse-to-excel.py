"""
Result Analysis to Excel - Optimize Sheet Generator

각 metric-sampling_method별 결과 xlsx 파일에서 하이퍼파라미터 그리드 행렬을
생성하고 "val-heat" 시트에 저장합니다.

행렬 구조 (RF 예시: 10x10 + avg = 11x11):
    - 행: min_node_size (5, 10, ..., 50)
    - 열: max_tree_depth (5, 10, ..., 50)
    - 값: 해당 metric 디렉토리에 대응하는 metric 값 (val sheet, class 1)
    - 마지막 열: 해당 행의 평균
    - 마지막 행: 해당 열의 평균
    - 우하단 코너: 전체 행렬 평균

사용법:
    uv run python src/result-analyse-to-excel.py
"""

import os
import re
import logging
import warnings
from copy import copy

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# 로깅 설정
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================================
# 상수
# ============================================================================

# metric 디렉토리명 → train sheet의 metric 컬럼 매핑
METRIC_COLUMN_MAP = {
    "metric-Recall": "Recall",
    "metric-MCC": "Best MCC",
    "metric-PR": "PR AUC",
}

# 그리드 파라미터가 아닌 컬럼 (접두어 매칭에서 제외)
METADATA_SUFFIXES = ("-start", "-end", "-step")


# ============================================================================
# 1. 모델 접두어 감지
# ============================================================================
def detect_model_prefix(columns: list[str]) -> str | None:
    """
    컬럼명에서 모델 접두어 (RF-, LR- 등)를 감지합니다.

    Args:
        columns: DataFrame 컬럼 리스트

    Returns:
        감지된 접두어 문자열 또는 None
    """
    prefixes_seen = set()
    for col in columns:
        idx = col.find("-")
        if idx > 0:
            candidate = col[:idx]
            if candidate.isupper() and len(candidate) <= 4:
                prefixes_seen.add(candidate)

    # RF, LR 등 알려진 접두어 우선
    for p in ["RF", "LR", "GB", "XG", "SVM"]:
        if p in prefixes_seen:
            return p

    return None


# ============================================================================
# 2. 그리드 하이퍼파라미터 감지
# ============================================================================
def detect_grid_params(
    df: pd.DataFrame,
    prefix: str,
) -> list[str]:
    """
    그리드 탐색에 사용된 하이퍼파라미터 컬럼을 감지합니다.

    prefix가 붙은 컬럼 중 -start, -end, -step으로 끝나지 않고
    2개 이상의 고유값을 가진 컬럼을 반환합니다.

    Args:
        df: train sheet DataFrame
        prefix: 모델 접두어 (RF, LR 등)

    Returns:
        그리드 파라미터 컬럼명 리스트
    """
    grid_cols = []

    for col in df.columns:
        if not col.startswith(f"{prefix}-"):
            continue
        if any(col.endswith(s) for s in METADATA_SUFFIXES):
            continue
        if df[col].nunique() > 1:
            grid_cols.append(col)

    return grid_cols


# ============================================================================
# 3. 행/열 파라미터 결정
# ============================================================================
def determine_row_col_params(
    grid_params: list[str],
) -> tuple[str, str]:
    """
    두 그리드 파라미터 중 행/열 축을 결정합니다.

    min/node/child 관련 파라미터 → 행 축
    max/depth/tree 관련 파라미터 → 열 축

    Args:
        grid_params: 2개의 그리드 파라미터 컬럼명

    Returns:
        (row_param, col_param) 튜플
    """
    row_keywords = ("min", "node", "child")
    col_keywords = ("max", "depth", "tree")

    row_param = None
    col_param = None

    for p in grid_params:
        p_lower = p.lower()
        if any(kw in p_lower for kw in row_keywords):
            row_param = p
        elif any(kw in p_lower for kw in col_keywords):
            col_param = p

    # Fallback: 알파벳 순서
    if row_param is None or col_param is None:
        sorted_params = sorted(grid_params)
        row_param = sorted_params[0]
        col_param = sorted_params[1]

    return row_param, col_param


# ============================================================================
# 4. Class 1 (minority) 행 추출
# ============================================================================
def extract_class1_rows(
    df: pd.DataFrame,
    param_cols: list[str],
) -> pd.DataFrame:
    """
    각 하이퍼파라미터 조합에서 class 1 (minority, churn) 행만 추출합니다.

    판별 기준: TruePositives < TrueNegatives
    (소수 클래스는 TP가 TN보다 항상 작음)

    Args:
        df: train sheet DataFrame
        param_cols: 하이퍼파라미터 컬럼 리스트

    Returns:
        class 1 행만 포함된 DataFrame
    """
    class1 = df[df["TruePositives"] < df["TrueNegatives"]].copy()
    class1 = class1.drop_duplicates(subset=param_cols, keep="last")
    return class1


# ============================================================================
# 5. Optimize 행렬 생성
# ============================================================================
def build_optimize_matrix(
    df_class1: pd.DataFrame,
    row_param: str,
    col_param: str,
    metric_col: str,
) -> pd.DataFrame:
    """
    하이퍼파라미터 그리드 행렬을 생성합니다.

    Args:
        df_class1: class 1 행만 포함된 DataFrame
        row_param: 행 축 하이퍼파라미터 컬럼명
        col_param: 열 축 하이퍼파라미터 컬럼명
        metric_col: 값으로 사용할 metric 컬럼명

    Returns:
        행/열 평균 + 전체 평균이 포함된 (N+1) x (M+1) DataFrame
    """
    # Pivot
    pivot = df_class1.pivot_table(
        index=row_param,
        columns=col_param,
        values=metric_col,
        aggfunc="first",
    )
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    # 행 평균 (각 행의 끝에 추가 열)
    pivot["avg"] = pivot.mean(axis=1)

    # 열 평균 (각 열의 끝에 추가 행) — avg 열 제외하고 계산
    data_cols = [c for c in pivot.columns if c != "avg"]
    col_avgs = pivot[data_cols].mean(axis=0)

    # 전체 평균 (avg 행/열 제외한 원본 데이터만)
    all_vals = pivot[data_cols].values.flatten()
    overall_avg = float(np.nanmean(all_vals))

    avg_values = list(col_avgs) + [overall_avg]
    avg_row = pd.DataFrame(
        [avg_values],
        columns=pivot.columns,
        index=pd.Index(["avg"]),
    )

    result = pd.concat([pivot, avg_row])
    return result


# ============================================================================
# 6. 값 검증
# ============================================================================
def validate_train_data(
    df: pd.DataFrame,
    grid_params: list[str],
    metric_col: str,
) -> bool:
    """
    train sheet 데이터의 유효성을 검증합니다.

    검증 항목:
    - 필수 컬럼 존재 여부 (TruePositives, TrueNegatives, metric)
    - 하이퍼파라미터 고유값 수
    - metric 값의 NaN 비율
    - 행 수 = 예상 조합 수 × 2 (±1 허용)

    Args:
        df: train sheet DataFrame
        grid_params: 그리드 파라미터 컬럼 리스트
        metric_col: metric 컬럼명

    Returns:
        True면 유효, False면 문제 있음
    """
    valid = True

    # 필수 컬럼 확인
    required_cols = ["TruePositives", "TrueNegatives"] + grid_params + [metric_col]
    for col in required_cols:
        if col not in df.columns:
            logger.error(f"    [검증] 필수 컬럼 누락: {col}")
            valid = False

    if not valid:
        return False

    # 하이퍼파라미터 고유값 확인
    for p in grid_params:
        unique_vals = sorted(df[p].unique())
        n_unique = len(unique_vals)
        logger.info(f"    [검증] {p}: {n_unique}개 고유값 {unique_vals}")
        if n_unique < 2:
            logger.warning(f"    [검증] {p}: 고유값이 2개 미만")

    # 예상 행 수 확인
    expected_pairs = 1
    for p in grid_params:
        expected_pairs *= df[p].nunique()
    expected_rows = expected_pairs * 2
    actual_rows = len(df)
    if abs(actual_rows - expected_rows) > expected_pairs * 0.1:
        logger.warning(
            f"    [검증] 행 수 불일치: 기대 ~{expected_rows}, 실제 {actual_rows}"
        )

    # Metric NaN 비율
    nan_count = df[metric_col].isna().sum()
    if nan_count > 0:
        logger.warning(
            f"    [검증] {metric_col} NaN: {nan_count}/{len(df)} "
            f"({nan_count / len(df) * 100:.1f}%)"
        )

    # Class 1 행 수 확인
    class1_count = (df["TruePositives"] < df["TrueNegatives"]).sum()
    if class1_count == 0:
        logger.error(f"    [검증] class 1 행이 없음 (TP < TN 없음)")
        valid = False
    else:
        logger.info(
            f"    [검증] class 1 행: {class1_count}/{actual_rows} "
            f"(기대 ~{expected_pairs})"
        )

    return valid


# ============================================================================
# 7. 셀 색상 매핑 (0~1 → Red-Yellow-Green)
# ============================================================================

# Excel 기본 3색 스케일 색상
_COLOR_LOW = (248, 105, 107)   # #F8696B (빨강)
_COLOR_MID = (255, 235, 132)   # #FFEB84 (노랑)
_COLOR_HIGH = (99, 190, 123)   # #63BE7B (초록)

# avg 행/열용 색상 (회색 계열)
_COLOR_AVG_LOW = (220, 200, 200)   # 연한 붉은 회색
_COLOR_AVG_MID = (220, 220, 200)   # 연한 노란 회색
_COLOR_AVG_HIGH = (200, 220, 200)  # 연한 초록 회색


def _interpolate_rgb(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """두 RGB 색상 사이를 선형 보간합니다 (t: 0~1)."""
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def value_to_fill(
    value: float,
    v_min: float,
    v_max: float,
    is_avg: bool = False,
) -> PatternFill:
    """
    값을 [v_min, v_max] 범위 기준으로 정규화하여 셀 배경색을 생성합니다.

    색상 스케일 (Excel 기본 3색 스케일):
        v_min → 빨강 (#F8696B)
        중간  → 노랑 (#FFEB84)
        v_max → 초록 (#63BE7B)

    avg 셀은 채도를 낮춘 회색 계열로 구분합니다.

    Args:
        value: metric 값
        v_min: 색상 스케일 하한 (margin 적용 후)
        v_max: 색상 스케일 상한 (margin 적용 후)
        is_avg: True면 avg 행/열용 색상 사용

    Returns:
        openpyxl PatternFill 객체
    """
    if v_max == v_min:
        t = 0.5
    else:
        t = (value - v_min) / (v_max - v_min)
    t = max(0.0, min(1.0, t))

    if is_avg:
        low, mid, high = _COLOR_AVG_LOW, _COLOR_AVG_MID, _COLOR_AVG_HIGH
    else:
        low, mid, high = _COLOR_LOW, _COLOR_MID, _COLOR_HIGH

    if t <= 0.5:
        rgb = _interpolate_rgb(low, mid, t / 0.5)
    else:
        rgb = _interpolate_rgb(mid, high, (t - 0.5) / 0.5)

    hex_color = f"{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    return PatternFill(start_color=hex_color, end_color=hex_color, fill_type="solid")


def apply_heatmap_style(
    ws,
    matrix: pd.DataFrame,
    margin_ratio: float = 0.1,
) -> None:
    """
    optimize 시트에 히트맵 색상과 서식을 적용합니다.

    색상 범위는 행렬 데이터(avg 제외)의 [min, max]에 margin을 추가하여
    결정합니다. 값 차이가 미미해도 색상 대비가 뚜렷하게 나타납니다.

    - 데이터 셀: [min-margin, max+margin] 기준 Red-Yellow-Green 그라디언트
    - avg 셀: 같은 범위, 채도를 낮춘 회색 계열 그라디언트
    - 헤더 셀: 진한 배경 + 흰색 볼드 텍스트
    - 전체: 얇은 테두리, 가운데 정렬

    Args:
        ws: openpyxl Worksheet
        matrix: optimize 행렬 DataFrame (avg 포함)
        margin_ratio: min/max 바깥으로 확장할 비율 (기본 10%)
    """
    n_rows = matrix.shape[0]  # 데이터 행 + avg 행
    n_cols = matrix.shape[1]  # 데이터 열 + avg 열

    # avg 제외한 데이터 영역에서 min/max 계산
    data_only = matrix.iloc[:-1, :-1]
    v_min = float(np.nanmin(data_only.values))
    v_max = float(np.nanmax(data_only.values))
    v_range = v_max - v_min

    # margin 적용: 범위의 margin_ratio만큼 양쪽으로 확장
    margin = v_range * margin_ratio
    v_min -= margin
    v_max += margin

    # 스타일 상수
    thin_side = Side(style="thin", color="CCCCCC")
    gray_side = Side(style="medium", color="888888")
    red_side = Side(style="medium", color="FF0000")
    blue_side = Side(style="medium", color="0000FF")
    yellow_side = Side(style="medium", color="FFC000")
    thin_border = Border(
        left=thin_side, right=thin_side, top=thin_side, bottom=thin_side,
    )
    header_fill = PatternFill(
        start_color="4472C4", end_color="4472C4", fill_type="solid",
    )
    header_font = Font(bold=True, color="FFFFFF", size=10)
    data_font = Font(size=10)
    center_align = Alignment(horizontal="center", vertical="center")

    # --- 데이터 영역에서 최댓값 위치 찾기 (avg 제외) ---
    data_only = matrix.iloc[:-1, :-1]
    max_val = float(np.nanmax(data_only.values))
    max_positions = set()
    for i in range(data_only.shape[0]):
        for j in range(data_only.shape[1]):
            v = data_only.iloc[i, j]
            if pd.notna(v) and float(v) == max_val:
                max_positions.add((i, j))

    # 최댓값이 복수인 경우 → 파라미터 합이 최소인 위치에 파란 border
    optimal_max_pos = None
    if len(max_positions) > 1:
        row_vals = list(matrix.index[:-1])   # avg 제외한 행 파라미터값
        col_vals = list(matrix.columns[:-1])  # avg 제외한 열 파라미터값
        optimal_max_pos = min(
            max_positions,
            key=lambda pos: float(row_vals[pos[0]]) + float(col_vals[pos[1]]),
        )

    # avg 행에서 최댓값 열, avg 열에서 최댓값 행 찾기
    avg_row_vals = matrix.iloc[-1, :-1]
    avg_col_vals = matrix.iloc[:-1, -1]

    avg_row_max = float(np.nanmax(avg_row_vals.values))
    avg_col_max = float(np.nanmax(avg_col_vals.values))

    avg_row_max_cols = set()
    for j, v in enumerate(avg_row_vals):
        if pd.notna(v) and float(v) == avg_row_max:
            avg_row_max_cols.add(j)

    avg_col_max_rows = set()
    for i, v in enumerate(avg_col_vals):
        if pd.notna(v) and float(v) == avg_col_max:
            avg_col_max_rows.add(i)

    # --- 수렴 영역 감지 (행별 depth 방향, delta < 0.0005) ---
    convergence_threshold = 0.0005
    n_data_rows = data_only.shape[0]
    n_data_cols = data_only.shape[1]

    conv_start_cols: dict[int, int] = {}
    for i in range(n_data_rows):
        conv_start = None

        # 우측 끝 non-NaN 열 찾기
        rightmost = None
        for j in range(n_data_cols - 1, -1, -1):
            if pd.notna(data_only.iloc[i, j]):
                rightmost = j
                break
        if rightmost is None or rightmost == 0:
            continue

        for j in range(rightmost, 0, -1):
            v_curr = data_only.iloc[i, j]
            v_prev = data_only.iloc[i, j - 1]
            if pd.isna(v_curr) or pd.isna(v_prev):
                break
            if abs(float(v_curr) - float(v_prev)) >= convergence_threshold:
                break
            else:
                conv_start = j - 1
        if conv_start is not None:
            conv_start_cols[i] = conv_start

    # 수렴 셀 집합 (데이터 영역 좌표, NaN 제외)
    conv_cells: set[tuple[int, int]] = set()
    for row_i, start_col in conv_start_cols.items():
        for col_j in range(start_col, n_data_cols):
            if pd.notna(data_only.iloc[row_i, col_j]):
                conv_cells.add((row_i, col_j))

    # --- 헤더 행 (row 1): 좌상단 + 열 값들 ---
    for col_idx in range(1, n_cols + 2):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    # --- 헤더 열 (column 1): 행 값들 ---
    for row_idx in range(2, n_rows + 2):
        cell = ws.cell(row=row_idx, column=1)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    # --- 데이터 셀 색상 + border 적용 ---
    for i in range(n_rows):
        is_avg_row = (i == n_rows - 1)
        for j in range(n_cols):
            is_avg_col = (j == n_cols - 1)
            is_avg = is_avg_row or is_avg_col

            cell = ws.cell(row=i + 2, column=j + 2)
            cell.alignment = center_align
            cell.number_format = "0.0000"
            cell.font = data_font

            if cell.value is not None:
                cell.fill = value_to_fill(
                    float(cell.value), v_min, v_max, is_avg=is_avg,
                )

            # border 결정: thin 기본, 조건에 따라 각 변 개별 설정
            left = thin_side
            right = thin_side
            top = thin_side
            bottom = thin_side

            # avg 행 최댓값 열 → 그룹 border (외곽만)
            if j in avg_row_max_cols:
                left = gray_side
                right = gray_side
                if i == 0:
                    top = gray_side
                if i == n_rows - 1:
                    bottom = gray_side

            # avg 열 최댓값 행 → 그룹 border (외곽만)
            if i in avg_col_max_rows:
                top = gray_side
                bottom = gray_side
                if j == 0:
                    left = gray_side
                if j == n_cols - 1:
                    right = gray_side

            # 데이터 영역 최댓값 → 빨간 border (4면 모두)
            if not is_avg and (i, j) in max_positions:
                left = right = top = bottom = red_side

            # 최적 최댓값 → 파란 border (4면 모두)
            if optimal_max_pos is not None and (i, j) == optimal_max_pos:
                left = right = top = bottom = blue_side

            # 수렴 영역 → 노란 border (최우선, 인접 셀이 영역 밖인 변만)
            if not is_avg and (i, j) in conv_cells:
                if (i, j - 1) not in conv_cells:
                    left = yellow_side
                if (i, j + 1) not in conv_cells:
                    right = yellow_side
                if (i - 1, j) not in conv_cells:
                    top = yellow_side
                if (i + 1, j) not in conv_cells:
                    bottom = yellow_side

            cell.border = Border(
                left=left, right=right, top=top, bottom=bottom,
            )

    # --- 열 너비 / 행 높이 통일 ---
    for c in range(1, n_cols + 2):
        col_letter = ws.cell(row=1, column=c).column_letter
        ws.column_dimensions[col_letter].width = 7
    for r in range(1, n_rows + 2):
        ws.row_dimensions[r].height = 31


# ============================================================================
# 7.1. 행렬을 워크시트에 쓰기
# ============================================================================
def _write_matrix_to_sheet(
    ws,
    matrix: pd.DataFrame,
    row_label: str,
    col_label: str,
) -> None:
    """
    optimize 행렬 데이터를 워크시트에 씁니다.

    Args:
        ws: openpyxl Worksheet
        matrix: optimize 행렬 DataFrame (avg 포함)
        row_label: 행 축 레이블 (row_param 이름)
        col_label: 열 축 레이블 (col_param 이름)
    """
    # 헤더 행: 좌상단에 "row_label \ col_label" 레이블
    ws.cell(row=1, column=1, value=f"{row_label} \\ {col_label}")
    for j, col_val in enumerate(matrix.columns):
        ws.cell(row=1, column=j + 2, value=col_val if col_val != "avg" else "avg")

    # 데이터 행
    for i, (idx, row) in enumerate(matrix.iterrows()):
        ws.cell(row=i + 2, column=1, value=idx if idx != "avg" else "avg")
        for j, val in enumerate(row):
            if pd.notna(val):
                ws.cell(row=i + 2, column=j + 2, value=round(float(val), 4))


# ============================================================================
# 8. Optimize 시트 추가
# ============================================================================
def add_optimize_sheet(
    xlsx_path: str,
    metric_dir: str,
) -> bool:
    """
    xlsx 파일에 val-heat 시트(val 기반)와 train-heat 시트(K-fold 평균)를
    추가합니다.

    - val-heat: val 시트의 class 1 행으로 하이퍼파라미터 그리드 행렬 생성
    - train-heat: train 시트의 K-fold 결과를 조합별 평균하여 행렬 생성

    Args:
        xlsx_path: xlsx 파일 경로
        metric_dir: metric 디렉토리 이름 (metric-Recall 등)

    Returns:
        True면 성공, False면 건너뜀
    """
    filename = os.path.basename(xlsx_path)
    logger.info(f"  처리 중: {filename}")

    # Metric 컬럼 결정
    metric_col = METRIC_COLUMN_MAP.get(metric_dir)
    if metric_col is None:
        logger.warning(f"    알 수 없는 metric: {metric_dir}, 건너뜀")
        return False

    # Val 시트 읽기 (이전 train 시트 역할)
    try:
        df_val = pd.read_excel(xlsx_path, sheet_name="val")
    except Exception as e:
        logger.error(f"    val 시트 읽기 실패: {e}")
        return False

    # Metric 컬럼 존재 확인
    if metric_col not in df_val.columns:
        logger.warning(f"    metric 컬럼 '{metric_col}' 없음, 건너뜀")
        return False

    # 모델 접두어 감지
    prefix = detect_model_prefix(df_val.columns.tolist())
    if prefix is None:
        logger.warning(f"    모델 접두어 감지 실패, 건너뜀")
        return False

    # 그리드 파라미터 감지
    grid_params = detect_grid_params(df_val, prefix)

    if len(grid_params) != 2:
        logger.info(
            f"    {prefix} 모델: 그리드 파라미터 {len(grid_params)}개 "
            f"(2개 필요): {grid_params}, 건너뜀"
        )
        return False

    logger.info(f"    모델: {prefix}, 파라미터: {grid_params}, metric: {metric_col}")

    # 값 검증
    if not validate_train_data(df_val, grid_params, metric_col):
        logger.error(f"    검증 실패, 건너뜀")
        return False

    # 행/열 축 결정
    row_param, col_param = determine_row_col_params(grid_params)
    logger.info(f"    행 축: {row_param}, 열 축: {col_param}")

    # --- Val 기반 val-heat 시트 ---
    df_class1_val = extract_class1_rows(df_val, grid_params)
    logger.info(f"    [val] class 1 행 추출: {len(df_class1_val)}개")

    matrix_val = build_optimize_matrix(
        df_class1_val, row_param, col_param, metric_col,
    )
    n_data_rows = matrix_val.shape[0] - 1
    n_data_cols = matrix_val.shape[1] - 1
    logger.info(
        f"    [val] 행렬 크기: {n_data_rows}x{n_data_cols} "
        f"(+avg = {matrix_val.shape})"
    )
    logger.info(f"    [val] 전체 평균: {matrix_val.iloc[-1, -1]:.6f}")

    wb = load_workbook(xlsx_path)

    if "val-heat" in wb.sheetnames:
        del wb["val-heat"]
    ws_val = wb.create_sheet("val-heat")
    _write_matrix_to_sheet(ws_val, matrix_val, row_param, col_param)
    apply_heatmap_style(ws_val, matrix_val)
    logger.info(f"    val-heat 시트 저장 완료")

    # --- Train 기반 train-heat 시트 (K-fold 평균) ---
    try:
        df_train = pd.read_excel(xlsx_path, sheet_name="train")
        if metric_col in df_train.columns:
            # Class 1 필터 + K-fold 조합별 평균
            class1_train = df_train[
                df_train["TruePositives"] < df_train["TrueNegatives"]
            ]
            averaged = class1_train.groupby(
                grid_params, as_index=False,
            )[metric_col].mean()

            matrix_train = build_optimize_matrix(
                averaged, row_param, col_param, metric_col,
            )
            logger.info(
                f"    [train] K-fold 평균 행렬 크기: "
                f"{matrix_train.shape[0]-1}x{matrix_train.shape[1]-1} (+avg)"
            )
            logger.info(
                f"    [train] 전체 평균: {matrix_train.iloc[-1, -1]:.6f}"
            )

            if "train-heat" in wb.sheetnames:
                del wb["train-heat"]
            ws_train = wb.create_sheet("train-heat")
            _write_matrix_to_sheet(ws_train, matrix_train, row_param, col_param)
            apply_heatmap_style(ws_train, matrix_train)
            logger.info(f"    train-heat 시트 저장 완료 (K-fold 평균)")
    except Exception as e:
        logger.warning(f"    train K-fold 히트맵 생성 실패: {e}")

    wb.save(xlsx_path)
    return True


# ============================================================================
# 8. 전체 결과 디렉토리 처리
# ============================================================================
def process_result_directory(
    result_dir: str,
) -> None:
    """
    data/result 디렉토리의 모든 xlsx 파일을 처리합니다.

    디렉토리 구조:
        data/result/{metric}/{sampling_method}/{model}-result-{timestamp}.xlsx

    Args:
        result_dir: 결과 디렉토리 경로
    """
    logger.info(f"=== Result Analysis 시작 ===")
    logger.info(f"  결과 디렉토리: {result_dir}")

    if not os.path.exists(result_dir):
        logger.error(f"  디렉토리가 존재하지 않습니다: {result_dir}")
        return

    processed = 0
    skipped = 0

    # metric 디렉토리 순회
    for metric_dir in sorted(os.listdir(result_dir)):
        metric_path = os.path.join(result_dir, metric_dir)
        if not os.path.isdir(metric_path) or not metric_dir.startswith("metric-"):
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"  {metric_dir}")
        logger.info(f"{'='*60}")

        # sampling method 디렉토리 순회
        for sampling_dir in sorted(os.listdir(metric_path)):
            sampling_path = os.path.join(metric_path, sampling_dir)
            if not os.path.isdir(sampling_path):
                continue

            logger.info(f"\n  [{sampling_dir}]")

            # xlsx 파일 순회
            for filename in sorted(os.listdir(sampling_path)):
                # 임시 파일, 비-xlsx, result가 아닌 파일 건너뜀
                if filename.startswith("~$"):
                    continue
                if not filename.endswith(".xlsx"):
                    continue
                if "result" not in filename:
                    continue

                xlsx_path = os.path.join(sampling_path, filename)

                try:
                    success = add_optimize_sheet(xlsx_path, metric_dir)
                    if success:
                        processed += 1
                    else:
                        skipped += 1
                except Exception as e:
                    logger.error(f"    처리 실패: {e}", exc_info=True)
                    skipped += 1

    logger.info(f"\n{'='*60}")
    logger.info(f"=== Result Analysis 완료 ===")
    logger.info(f"  optimize 시트 추가: {processed}개")
    logger.info(f"  건너뜀: {skipped}개")
    logger.info(f"{'='*60}")


# ============================================================================
# 9. Random Forest Optimize 통합 Workbook 생성
# ============================================================================
def _normalize_separator(s: str) -> str:
    """문자열 내 구분자 (-, _, /, 공백 등)를 _로 통일합니다."""
    return re.sub(r"[-_/\s]+", "_", s)


def _extract_train_test_summary(
    xlsx_path: str,
    metric_name: str,
    sampling_dir: str,
) -> dict | None:
    """
    RF xlsx에서 train/test 비교 요약을 추출합니다.

    Args:
        xlsx_path: xlsx 파일 경로
        metric_name: metric 이름 (Recall, MCC, PR 등)
        sampling_dir: sampling 디렉토리 이름

    Returns:
        요약 dict 또는 None (추출 실패 시)
    """
    metric_col = METRIC_COLUMN_MAP.get(f"metric-{metric_name}")
    if metric_col is None:
        return None

    try:
        df_val = pd.read_excel(xlsx_path, sheet_name="val")
        df_test = pd.read_excel(xlsx_path, sheet_name="test")
    except Exception:
        return None

    prefix = detect_model_prefix(df_val.columns.tolist())
    if prefix is None:
        return None

    grid_params = detect_grid_params(df_val, prefix)
    if len(grid_params) != 2:
        return None

    row_param, col_param = determine_row_col_params(grid_params)

    # Val: class 1 행렬 + 최댓값
    df_class1_val = extract_class1_rows(df_val, grid_params)
    matrix = build_optimize_matrix(df_class1_val, row_param, col_param, metric_col)
    data_only = matrix.iloc[:-1, :-1]
    train_avg = float(matrix.iloc[-1, -1])
    train_max = float(np.nanmax(data_only.values))

    # Train max 위치 (tie 시 파라미터 합 최소)
    max_positions = []
    for i in range(data_only.shape[0]):
        for j in range(data_only.shape[1]):
            v = data_only.iloc[i, j]
            if pd.notna(v) and float(v) == train_max:
                max_positions.append((i, j))

    train_max_node, train_max_depth = None, None
    if max_positions:
        best = min(
            max_positions,
            key=lambda p: float(data_only.index[p[0]]) + float(data_only.columns[p[1]]),
        )
        train_max_node = int(data_only.index[best[0]])
        train_max_depth = int(data_only.columns[best[1]])

    # Test: class 1 결과
    df_class1_test = df_test[df_test["TruePositives"] < df_test["TrueNegatives"]]
    if df_class1_test.empty:
        return None

    test_row = df_class1_test.iloc[0]
    test_depth = int(test_row[col_param])
    test_node = int(test_row[row_param])
    test_metric = float(test_row[metric_col])

    # Val metric (KNIME 선택 파라미터 기준)
    train_at_knime = None
    match = df_class1_val[
        (df_class1_val[row_param] == test_node)
        & (df_class1_val[col_param] == test_depth)
    ]
    if not match.empty:
        train_at_knime = float(match.iloc[0][metric_col])

    delta = (train_at_knime - test_metric) if train_at_knime is not None else None
    delta_pct = (
        (delta / train_at_knime * 100)
        if (delta is not None and train_at_knime != 0)
        else None
    )

    return {
        "sampling": _normalize_separator(sampling_dir),
        "metric": metric_name,
        "depth": test_depth,
        "node": test_node,
        "train": train_at_knime,
        "test": test_metric,
        "delta": delta,
        "delta_pct": delta_pct,
        "train_avg": train_avg,
        "train_max": train_max,
        "train_max_depth": train_max_depth,
        "train_max_node": train_max_node,
    }


def _add_summary_sheet(
    wb: Workbook,
    summaries: list[dict],
) -> None:
    """
    Consolidated workbook에 train/test 비교 summary 시트를 추가합니다.

    Args:
        wb: 대상 Workbook
        summaries: _extract_train_test_summary 반환값 리스트
    """
    if not summaries:
        return

    ws = wb.create_sheet("summary", 0)  # 첫 번째 시트로 삽입

    # 헤더 정의
    headers = [
        "Sampling",
        "Metric",
        "Depth",
        "Node",
        "Train",
        "Test",
        "Δ",
        "Δ%",
        "Train Avg",
        "Train Max",
        "Max Depth",
        "Max Node",
    ]

    # 스타일
    header_fill = PatternFill(
        start_color="4472C4", end_color="4472C4", fill_type="solid",
    )
    header_font = Font(bold=True, color="FFFFFF", size=10)
    data_font = Font(size=10)
    center_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin", color="CCCCCC"),
        right=Side(style="thin", color="CCCCCC"),
        top=Side(style="thin", color="CCCCCC"),
        bottom=Side(style="thin", color="CCCCCC"),
    )

    # 헤더 행
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    # 데이터 행
    for r, s in enumerate(summaries, 2):
        values = [
            s["sampling"],
            s["metric"],
            s["depth"],
            s["node"],
            round(s["train"], 4) if s["train"] is not None else None,
            round(s["test"], 4),
            round(s["delta"], 4) if s["delta"] is not None else None,
            round(s["delta_pct"], 2) if s["delta_pct"] is not None else None,
            round(s["train_avg"], 4),
            round(s["train_max"], 4),
            s["train_max_depth"],
            s["train_max_node"],
        ]
        for c, v in enumerate(values, 1):
            cell = ws.cell(row=r, column=c, value=v)
            cell.font = data_font
            cell.alignment = center_align
            cell.border = thin_border

            # 숫자 서식
            if isinstance(v, float):
                if c == 8:  # Δ%
                    cell.number_format = "0.00"
                else:
                    cell.number_format = "0.0000"

    # 열 너비
    col_widths = [18, 8, 7, 7, 9, 9, 9, 7, 9, 9, 9, 9]
    for c, w in enumerate(col_widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = w

    # 행 높이
    for r in range(1, len(summaries) + 2):
        ws.row_dimensions[r].height = 22

    logger.info(f"  summary 시트 추가 ({len(summaries)}개 행)")


def create_consolidated_workbook(
    result_dir: str,
    output_path: str,
) -> None:
    """
    모든 random_forest optimize 시트를 하나의 xlsx로 합칩니다.

    시트명: {sampling_method}-{metric} (구분자 _ 통일)
    정렬: sampling_method → metric 순

    Args:
        result_dir: 결과 디렉토리 경로 (data/result)
        output_path: 출력 xlsx 경로
    """
    logger.info("=== Consolidated Workbook 생성 시작 ===")
    logger.info(f"  출력 경로: {output_path}")

    # RF optimize 시트 소스 수집: (sampling, metric, xlsx_path)
    entries: list[tuple[str, str, str]] = []

    for metric_dir in sorted(os.listdir(result_dir)):
        metric_path = os.path.join(result_dir, metric_dir)
        if not os.path.isdir(metric_path) or not metric_dir.startswith("metric-"):
            continue
        metric_name = metric_dir.split("metric-", 1)[1]

        for sampling_dir in sorted(os.listdir(metric_path)):
            sampling_path = os.path.join(metric_path, sampling_dir)
            if not os.path.isdir(sampling_path):
                continue

            for filename in sorted(os.listdir(sampling_path)):
                if filename.startswith("~$") or not filename.endswith(".xlsx"):
                    continue
                if not filename.startswith("random_forest"):
                    continue
                entries.append((
                    sampling_dir,
                    metric_name,
                    os.path.join(sampling_path, filename),
                ))

    # sampling_method → metric 순 정렬
    entries.sort(key=lambda x: (x[0], x[1]))
    logger.info(f"  대상 파일: {len(entries)}개")

    wb_out = Workbook()
    wb_out.remove(wb_out.active)

    # summary 데이터 수집
    summaries: list[dict] = []
    for sampling, metric, xlsx_path in entries:
        summary = _extract_train_test_summary(xlsx_path, metric, sampling)
        if summary is not None:
            summaries.append(summary)

    sheet_count = 0
    for sampling, metric, xlsx_path in entries:
        try:
            wb_src = load_workbook(xlsx_path)
        except Exception as e:
            logger.error(f"  파일 열기 실패: {os.path.basename(xlsx_path)}: {e}")
            continue

        if "val-heat" not in wb_src.sheetnames:
            logger.warning(f"  val-heat 시트 없음: {os.path.basename(xlsx_path)}")
            wb_src.close()
            continue

        ws_src = wb_src["val-heat"]
        sheet_name = (
            f"{_normalize_separator(sampling)}-{_normalize_separator(metric)}"
        )
        ws_out = wb_out.create_sheet(title=sheet_name)

        # 셀 + 스타일 복사
        for row in ws_src.iter_rows():
            for cell in row:
                new_cell = ws_out.cell(
                    row=cell.row, column=cell.column, value=cell.value,
                )
                if cell.has_style:
                    new_cell.font = copy(cell.font)
                    new_cell.fill = copy(cell.fill)
                    new_cell.border = copy(cell.border)
                    new_cell.alignment = copy(cell.alignment)
                    new_cell.number_format = cell.number_format

        # 열 너비 / 행 높이 복사
        for col_letter, dim in ws_src.column_dimensions.items():
            ws_out.column_dimensions[col_letter].width = dim.width
        for row_num, dim in ws_src.row_dimensions.items():
            ws_out.row_dimensions[row_num].height = dim.height

        wb_src.close()
        sheet_count += 1
        logger.info(f"  {sheet_name} ← {os.path.basename(xlsx_path)}")

    if sheet_count > 0:
        # summary 시트 추가 (첫 번째 위치)
        _add_summary_sheet(wb_out, summaries)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        wb_out.save(output_path)
        logger.info(
            f"=== Consolidated Workbook 저장 완료: "
            f"{output_path} ({sheet_count}개 optimize + summary) ===\n"
        )
    else:
        logger.warning("=== optimize 시트가 없어 파일을 생성하지 않았습니다 ===\n")


# ============================================================================
# 10. LR metric별 solver × sampling 행렬 생성
# ============================================================================
def _build_lr_metric_matrix(
    result_dir: str,
    metric_dir: str,
) -> pd.DataFrame | None:
    """
    LR의 solver × sampling 행렬을 생성합니다.

    Args:
        result_dir: 결과 디렉토리 (data/result)
        metric_dir: metric 디렉토리 이름 (metric-Recall 등)

    Returns:
        solver × sampling + avg 행렬 또는 None
    """
    metric_col = METRIC_COLUMN_MAP.get(metric_dir)
    if metric_col is None:
        return None

    data: dict[tuple[str, str], float] = {}
    metric_path = os.path.join(result_dir, metric_dir)
    if not os.path.isdir(metric_path):
        return None

    for sampling_dir in sorted(os.listdir(metric_path)):
        sampling_path = os.path.join(metric_path, sampling_dir)
        if not os.path.isdir(sampling_path):
            continue

        for filename in sorted(os.listdir(sampling_path)):
            if filename.startswith("~$") or not filename.endswith(".xlsx"):
                continue
            if not filename.startswith("logistic_regression"):
                continue

            xlsx_path = os.path.join(sampling_path, filename)
            try:
                df = pd.read_excel(xlsx_path, sheet_name="val")
            except Exception:
                continue

            if metric_col not in df.columns or "solver-string" not in df.columns:
                continue

            class1 = df[df["TruePositives"] < df["TrueNegatives"]]
            sampling_norm = _normalize_separator(sampling_dir)
            for _, row in class1.iterrows():
                solver = str(row["solver-string"])
                data[(solver, sampling_norm)] = float(row[metric_col])

    if not data:
        return None

    solvers = sorted(set(s for s, _ in data.keys()))
    samplings = sorted(set(s for _, s in data.keys()))

    matrix = pd.DataFrame(index=solvers, columns=samplings, dtype=float)
    for (solver, sampling), value in data.items():
        matrix.loc[solver, sampling] = value

    # avg 행/열
    matrix["avg"] = matrix.mean(axis=1)
    data_cols = [c for c in matrix.columns if c != "avg"]
    col_avgs = matrix[data_cols].mean(axis=0)
    overall_avg = float(np.nanmean(matrix[data_cols].values.flatten()))

    avg_row = pd.DataFrame(
        [list(col_avgs) + [overall_avg]],
        columns=matrix.columns,
        index=pd.Index(["avg"]),
    )
    return pd.concat([matrix, avg_row])


# ============================================================================
# 11. LR train/test 요약 수집
# ============================================================================
def _collect_lr_summaries(
    result_dir: str,
) -> list[dict]:
    """모든 LR 파일에서 train/test 비교 요약을 수집합니다."""
    results: list[dict] = []

    for metric_dir in sorted(os.listdir(result_dir)):
        metric_path = os.path.join(result_dir, metric_dir)
        if not os.path.isdir(metric_path) or not metric_dir.startswith("metric-"):
            continue
        metric_name = metric_dir.split("metric-", 1)[1]
        metric_col = METRIC_COLUMN_MAP.get(metric_dir)
        if metric_col is None:
            continue

        for sampling_dir in sorted(os.listdir(metric_path)):
            sampling_path = os.path.join(metric_path, sampling_dir)
            if not os.path.isdir(sampling_path):
                continue

            for filename in sorted(os.listdir(sampling_path)):
                if filename.startswith("~$") or not filename.endswith(".xlsx"):
                    continue
                if not filename.startswith("logistic_regression"):
                    continue

                xlsx_path = os.path.join(sampling_path, filename)
                try:
                    df_val = pd.read_excel(xlsx_path, sheet_name="val")
                    df_test = pd.read_excel(xlsx_path, sheet_name="test")
                except Exception:
                    continue

                class1_val = df_val[
                    df_val["TruePositives"] < df_val["TrueNegatives"]
                ]
                class1_test = df_test[
                    df_test["TruePositives"] < df_test["TrueNegatives"]
                ]
                if class1_test.empty or metric_col not in df_test.columns:
                    continue

                test_row = class1_test.iloc[0]
                test_solver = str(test_row["solver-string"])
                test_metric = float(test_row[metric_col])

                # Val metric (KNIME이 선택한 solver 기준)
                val_match = class1_val[
                    class1_val["solver-string"] == test_solver
                ]
                train_metric = (
                    float(val_match.iloc[0][metric_col])
                    if not val_match.empty
                    else None
                )

                delta = (
                    (train_metric - test_metric)
                    if train_metric is not None
                    else None
                )
                delta_pct = (
                    (delta / train_metric * 100)
                    if (delta is not None and train_metric != 0)
                    else None
                )

                results.append({
                    "sampling": _normalize_separator(sampling_dir),
                    "metric": metric_name,
                    "solver": test_solver,
                    "train": train_metric,
                    "test": test_metric,
                    "delta": delta,
                    "delta_pct": delta_pct,
                })

    results.sort(key=lambda x: (x["sampling"], x["metric"]))
    return results


# ============================================================================
# 12. LR summary 시트 추가
# ============================================================================
def _add_lr_summary_sheet(
    wb: Workbook,
    summaries: list[dict],
) -> None:
    """LR train/test 비교 summary 시트를 추가합니다."""
    if not summaries:
        return

    ws = wb.create_sheet("summary", 0)

    headers = ["Sampling", "Metric", "Solver", "Train", "Test", "Δ", "Δ%"]

    header_fill = PatternFill(
        start_color="4472C4", end_color="4472C4", fill_type="solid",
    )
    header_font = Font(bold=True, color="FFFFFF", size=10)
    data_font = Font(size=10)
    center_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin", color="CCCCCC"),
        right=Side(style="thin", color="CCCCCC"),
        top=Side(style="thin", color="CCCCCC"),
        bottom=Side(style="thin", color="CCCCCC"),
    )

    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    for r, s in enumerate(summaries, 2):
        values = [
            s["sampling"], s["metric"], s["solver"],
            round(s["train"], 4) if s["train"] is not None else None,
            round(s["test"], 4),
            round(s["delta"], 4) if s["delta"] is not None else None,
            round(s["delta_pct"], 2) if s["delta_pct"] is not None else None,
        ]
        for c, v in enumerate(values, 1):
            cell = ws.cell(row=r, column=c, value=v)
            cell.font = data_font
            cell.alignment = center_align
            cell.border = thin_border
            if isinstance(v, float):
                cell.number_format = "0.00" if c == 7 else "0.0000"

    col_widths = [18, 8, 7, 9, 9, 9, 7]
    for c, w in enumerate(col_widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = w
    for r in range(1, len(summaries) + 2):
        ws.row_dimensions[r].height = 22

    logger.info(f"  LR summary 시트 추가 ({len(summaries)}개 행)")


# ============================================================================
# 13. LR vs RF 비교 시트 추가
# ============================================================================
def _add_comparison_sheet(
    wb: Workbook,
    lr_summaries: list[dict],
    rf_summaries: list[dict],
) -> None:
    """LR vs RF 비교 시트를 추가합니다."""
    if not lr_summaries or not rf_summaries:
        return

    ws = wb.create_sheet("comparison", 0)

    headers = [
        "Sampling", "Metric",
        "LR Solver", "LR Train", "LR Test",
        "RF Train", "RF Test",
        "Δ Test (RF-LR)", "Winner",
    ]

    header_fill = PatternFill(
        start_color="4472C4", end_color="4472C4", fill_type="solid",
    )
    header_font = Font(bold=True, color="FFFFFF", size=10)
    data_font = Font(size=10)
    bold_font = Font(bold=True, size=10)
    center_align = Alignment(horizontal="center", vertical="center")
    thin_border = Border(
        left=Side(style="thin", color="CCCCCC"),
        right=Side(style="thin", color="CCCCCC"),
        top=Side(style="thin", color="CCCCCC"),
        bottom=Side(style="thin", color="CCCCCC"),
    )

    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center_align
        cell.border = thin_border

    # RF 요약을 (sampling, metric) 키로 인덱싱
    rf_map = {(s["sampling"], s["metric"]): s for s in rf_summaries}

    row_idx = 2
    for lr in lr_summaries:
        key = (lr["sampling"], lr["metric"])
        rf = rf_map.get(key, {})

        lr_test = lr.get("test")
        rf_test = rf.get("test")
        delta_test = (rf_test - lr_test) if (rf_test and lr_test) else None

        if rf_test is not None and lr_test is not None:
            winner = "RF" if rf_test > lr_test else ("LR" if lr_test > rf_test else "Tie")
        else:
            winner = None

        values = [
            lr["sampling"],
            lr["metric"],
            lr.get("solver"),
            round(lr["train"], 4) if lr.get("train") is not None else None,
            round(lr_test, 4) if lr_test is not None else None,
            round(rf.get("train"), 4) if rf.get("train") is not None else None,
            round(rf_test, 4) if rf_test is not None else None,
            round(delta_test, 4) if delta_test is not None else None,
            winner,
        ]

        for c, v in enumerate(values, 1):
            cell = ws.cell(row=row_idx, column=c, value=v)
            cell.font = bold_font if c == 9 else data_font
            cell.alignment = center_align
            cell.border = thin_border
            if isinstance(v, float):
                cell.number_format = "0.0000"

        row_idx += 1

    col_widths = [18, 8, 9, 9, 9, 9, 9, 12, 8]
    for c, w in enumerate(col_widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = w
    for r in range(1, row_idx):
        ws.row_dimensions[r].height = 22

    logger.info(f"  comparison 시트 추가 ({row_idx - 2}개 행)")


# ============================================================================
# 14. LR Consolidated Workbook 생성
# ============================================================================
def create_lr_consolidated_workbook(
    result_dir: str,
    output_path: str,
) -> None:
    """
    LR optimize 행렬 + summary + RF 비교를 하나의 xlsx로 생성합니다.

    시트 구성:
        - comparison: LR vs RF 비교
        - summary: LR train/test 비교
        - optimize-{metric}: metric별 solver × sampling 행렬 (히트맵)

    Args:
        result_dir: 결과 디렉토리 경로 (data/result)
        output_path: 출력 xlsx 경로
    """
    logger.info("=== LR Consolidated Workbook 생성 시작 ===")
    logger.info(f"  출력 경로: {output_path}")

    wb = Workbook()
    wb.remove(wb.active)

    sheet_count = 0

    # metric별 optimize 시트 생성
    for metric_dir in sorted(os.listdir(result_dir)):
        metric_path = os.path.join(result_dir, metric_dir)
        if not os.path.isdir(metric_path) or not metric_dir.startswith("metric-"):
            continue
        metric_name = metric_dir.split("metric-", 1)[1]

        matrix = _build_lr_metric_matrix(result_dir, metric_dir)
        if matrix is None:
            logger.warning(f"  {metric_name}: LR 행렬 생성 실패, 건너뜀")
            continue

        sheet_name = f"optimize-{_normalize_separator(metric_name)}"
        ws = wb.create_sheet(title=sheet_name)

        # 헤더 행
        ws.cell(row=1, column=1, value="solver \\ sampling")
        for j, col_val in enumerate(matrix.columns):
            ws.cell(row=1, column=j + 2, value=col_val)

        # 데이터 행
        for i, (idx, row) in enumerate(matrix.iterrows()):
            ws.cell(row=i + 2, column=1, value=idx)
            for j, val in enumerate(row):
                if pd.notna(val):
                    ws.cell(row=i + 2, column=j + 2, value=round(float(val), 4))

        # 히트맵 적용
        apply_heatmap_style(ws, matrix)

        sheet_count += 1
        logger.info(
            f"  {sheet_name}: {matrix.shape[0]-1} solvers × "
            f"{matrix.shape[1]-1} samplings"
        )

    if sheet_count == 0:
        logger.warning("=== LR optimize 시트가 없어 파일 미생성 ===\n")
        return

    # LR summary 시트
    lr_summaries = _collect_lr_summaries(result_dir)
    _add_lr_summary_sheet(wb, lr_summaries)

    # RF summary 수집 (comparison용)
    rf_summaries: list[dict] = []
    for metric_dir in sorted(os.listdir(result_dir)):
        metric_path = os.path.join(result_dir, metric_dir)
        if not os.path.isdir(metric_path) or not metric_dir.startswith("metric-"):
            continue
        metric_name = metric_dir.split("metric-", 1)[1]

        for sampling_dir in sorted(os.listdir(metric_path)):
            sampling_path = os.path.join(metric_path, sampling_dir)
            if not os.path.isdir(sampling_path):
                continue
            for filename in sorted(os.listdir(sampling_path)):
                if filename.startswith("~$") or not filename.endswith(".xlsx"):
                    continue
                if not filename.startswith("random_forest"):
                    continue
                xlsx_path = os.path.join(sampling_path, filename)
                s = _extract_train_test_summary(xlsx_path, metric_name, sampling_dir)
                if s is not None:
                    rf_summaries.append(s)

    rf_summaries.sort(key=lambda x: (x["sampling"], x["metric"]))

    # comparison 시트
    _add_comparison_sheet(wb, lr_summaries, rf_summaries)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    wb.save(output_path)
    logger.info(
        f"=== LR Consolidated Workbook 저장 완료: "
        f"{output_path} ({sheet_count}개 optimize + summary + comparison) ===\n"
    )


# ============================================================================
# 메인 실행
# ============================================================================
if __name__ == "__main__":
    RESULT_DIR = "data/result"
    RF_OUTPUT = "data/result/random_forest-result.xlsx"
    LR_OUTPUT = "data/result/logistic_regression-result.xlsx"

    # optimize 시트 생성 (각 RF xlsx에)
    process_result_directory(
        result_dir=RESULT_DIR,
    )

    # RF 통합 workbook 생성
    create_consolidated_workbook(
        result_dir=RESULT_DIR,
        output_path=RF_OUTPUT,
    )

    # LR 통합 workbook 생성 (+ RF 비교)
    create_lr_consolidated_workbook(
        result_dir=RESULT_DIR,
        output_path=LR_OUTPUT,
    )
