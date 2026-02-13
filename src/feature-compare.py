"""
KKBox Filter Comparison Analysis

filter-3과 filter-12의 _merge 테이블을 비교 분석합니다.

분석 항목:
1. 기본 통계 비교 (행 수)
2. 상관관계 행렬 히트맵 (members_merge, transactions_merge, user_logs_merge)
3. 주요 Feature 비율 비교 (is_churn, gender, city, registered_via, is_auto_renew, is_cancel)

사용법:
    uv run python src/feature-compare.py
"""

import os
import logging

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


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
# 1. 데이터 로드 및 정리
# ============================================================================
def load_filter_tables(
    con: duckdb.DuckDBPyConnection,
    parquet_dir: str,
    prefix: str,
    tables: list[str],
    sample_config: dict[str, int] | None = None,
) -> list[str]:
    """
    Parquet 파일들을 임시 테이블로 로드합니다.

    대용량 테이블은 sample_config를 통해 샘플링할 수 있습니다.

    Args:
        con: DuckDB 연결
        parquet_dir: Parquet 파일 디렉토리
        prefix: 테이블 이름 prefix (예: "tmp_f3_")
        tables: 로드할 테이블 이름 리스트
        sample_config: 테이블별 샘플 크기 (예: {"user_logs_merge": 500000})

    Returns:
        list[str]: 생성된 테이블 이름 리스트
    """
    logger.info(f"=== Parquet Load Start ({prefix}) ===")
    logger.info(f"  Directory: {parquet_dir}")

    if sample_config is None:
        sample_config = {}

    created_tables = []

    for table in tables:
        parquet_path = os.path.join(parquet_dir, f"{table}.parquet")

        if not os.path.exists(parquet_path):
            logger.warning(f"  {table}: file not found, skipping")
            continue

        tmp_name = f"{prefix}{table}"
        sample_size = sample_config.get(table)

        if sample_size is not None:
            con.execute(f"""
                CREATE TABLE {tmp_name} AS
                SELECT * FROM read_parquet('{parquet_path}')
                USING SAMPLE {sample_size}
            """)
            row_count = con.execute(f"SELECT COUNT(*) FROM {tmp_name}").fetchone()[0]
            logger.info(f"  {tmp_name}: {row_count:,} rows (sampled, target={sample_size:,})")
        else:
            con.execute(f"""
                CREATE TABLE {tmp_name} AS
                SELECT * FROM read_parquet('{parquet_path}')
            """)
            row_count = con.execute(f"SELECT COUNT(*) FROM {tmp_name}").fetchone()[0]
            logger.info(f"  {tmp_name}: {row_count:,} rows")

        created_tables.append(tmp_name)

    logger.info(f"=== Parquet Load Done ({prefix}) ===\n")
    return created_tables


def cleanup_filter_tables(
    con: duckdb.DuckDBPyConnection,
    prefix: str,
) -> None:
    """
    prefix로 시작하는 임시 테이블들을 삭제합니다.

    Args:
        con: DuckDB 연결
        prefix: 삭제할 테이블 prefix
    """
    logger.info(f"=== Cleanup Start ({prefix}) ===")

    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    dropped = 0

    for table in tables:
        if table.startswith(prefix):
            con.execute(f"DROP TABLE IF EXISTS {table}")
            logger.info(f"  Dropped: {table}")
            dropped += 1

    logger.info(f"  Total dropped: {dropped}")
    logger.info(f"=== Cleanup Done ===\n")


# ============================================================================
# 2. 기본 통계 비교
# ============================================================================
def compare_basic_stats(
    con: duckdb.DuckDBPyConnection,
    prefix_a: str,
    prefix_b: str,
    label_a: str,
    label_b: str,
    tables: list[str],
    output_dir: str,
) -> None:
    """
    두 필터의 기본 통계(행 수)를 비교하고 시각화합니다.

    Args:
        con: DuckDB 연결
        prefix_a: 첫 번째 필터 prefix
        prefix_b: 두 번째 필터 prefix
        label_a: 첫 번째 필터 레이블
        label_b: 두 번째 필터 레이블
        tables: 비교할 테이블 리스트
        output_dir: 이미지 저장 디렉토리
    """
    logger.info(f"=== Basic Stats Comparison ===")

    existing = [row[0] for row in con.execute("SHOW TABLES").fetchall()]

    stats_data = []
    for table in tables:
        tbl_a = f"{prefix_a}{table}"
        tbl_b = f"{prefix_b}{table}"

        count_a = con.execute(f"SELECT COUNT(*) FROM {tbl_a}").fetchone()[0] if tbl_a in existing else 0
        count_b = con.execute(f"SELECT COUNT(*) FROM {tbl_b}").fetchone()[0] if tbl_b in existing else 0

        diff = count_a - count_b
        diff_pct = (diff / count_a * 100) if count_a > 0 else 0

        stats_data.append({
            "table": table,
            "count_a": count_a,
            "count_b": count_b,
            "diff": diff,
            "diff_pct": diff_pct,
        })

        logger.info(f"  {table}:")
        logger.info(f"    {label_a}: {count_a:,}")
        logger.info(f"    {label_b}: {count_b:,}")
        logger.info(f"    Removed: {diff:,} ({diff_pct:.2f}%)")

    # Chart
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(stats_data))
    width = 0.35

    counts_a = [d["count_a"] for d in stats_data]
    counts_b = [d["count_b"] for d in stats_data]
    tick_labels = [d["table"].replace("_merge", "").replace("_", "\n") for d in stats_data]

    bars_a = ax.bar(
        x - width / 2, counts_a, width,
        label=label_a, color="#4C72B0", alpha=0.85, edgecolor="white",
    )
    bars_b = ax.bar(
        x + width / 2, counts_b, width,
        label=label_b, color="#DD8452", alpha=0.85, edgecolor="white",
    )

    for bar, cnt in zip(bars_a, counts_a):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{cnt:,}", ha="center", va="bottom", fontsize=8, fontweight="bold",
        )
    for bar, cnt, data in zip(bars_b, counts_b, stats_data):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{cnt:,}\n({data['diff_pct']:.1f}% removed)",
            ha="center", va="bottom", fontsize=7,
        )

    ax.set_xlabel("Table", fontsize=12)
    ax.set_ylabel("Row Count", fontsize=12)
    ax.set_title(
        f"Row Count Comparison: {label_a} vs {label_b}",
        fontsize=14, fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "basic_stats_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"  Chart saved: {output_path}")
    logger.info(f"=== Basic Stats Comparison Done ===\n")


# ============================================================================
# 3. 상관관계 행렬 비교
# ============================================================================
def compare_correlation(
    con: duckdb.DuckDBPyConnection,
    table_suffix: str,
    prefix_a: str,
    prefix_b: str,
    label_a: str,
    label_b: str,
    exclude_cols: list[str],
    output_dir: str,
    null_handling: str = "fillzero",
) -> None:
    """
    두 필터의 상관관계 행렬을 비교하고 side-by-side 히트맵을 생성합니다.

    Args:
        con: DuckDB 연결
        table_suffix: 테이블 이름 (예: "members_merge")
        prefix_a: 첫 번째 필터 prefix
        prefix_b: 두 번째 필터 prefix
        label_a: 첫 번째 필터 레이블
        label_b: 두 번째 필터 레이블
        exclude_cols: 상관관계에서 제외할 컬럼 리스트
        output_dir: 이미지 저장 디렉토리
        null_handling: NULL 처리 ("dropna" or "fillzero")
    """
    logger.info(f"=== Correlation Comparison: {table_suffix} ===")

    tbl_a = f"{prefix_a}{table_suffix}"
    tbl_b = f"{prefix_b}{table_suffix}"

    existing = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    if tbl_a not in existing or tbl_b not in existing:
        logger.warning(f"  Table not found ({tbl_a} or {tbl_b}), skipping")
        return

    numeric_types = ["INTEGER", "BIGINT", "DOUBLE", "FLOAT", "REAL", "SMALLINT", "TINYINT"]
    exclude_lower = [c.lower() for c in exclude_cols]

    def get_numeric_cols(table_name: str) -> list[str]:
        cols_info = con.execute(f"DESCRIBE {table_name}").fetchall()
        return [
            row[0] for row in cols_info
            if any(nt in row[1].upper() for nt in numeric_types)
            and row[0].lower() not in exclude_lower
        ]

    cols_a = get_numeric_cols(tbl_a)
    cols_b = get_numeric_cols(tbl_b)
    common_cols = [c for c in cols_a if c in cols_b]

    if len(common_cols) < 2:
        logger.warning(f"  Not enough common numeric columns ({len(common_cols)}), skipping")
        return

    logger.info(f"  Common numeric columns ({len(common_cols)}): {common_cols}")

    cols_str = ", ".join(common_cols)
    df_a = con.execute(f"SELECT {cols_str} FROM {tbl_a}").fetchdf()
    df_b = con.execute(f"SELECT {cols_str} FROM {tbl_b}").fetchdf()

    if null_handling == "dropna":
        df_a = df_a.dropna()
        df_b = df_b.dropna()
    elif null_handling == "fillzero":
        df_a = df_a.fillna(0)
        df_b = df_b.fillna(0)

    logger.info(f"  {label_a}: {len(df_a):,} rows")
    logger.info(f"  {label_b}: {len(df_b):,} rows")

    corr_a = df_a.corr()
    corr_b = df_b.corr()

    # Log high correlations
    for label, corr in [(label_a, corr_a), (label_b, corr_b)]:
        logger.info(f"\n  [{label}] |r| >= 0.5:")
        found = False
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                val = corr.iloc[i, j]
                if abs(val) >= 0.5:
                    logger.info(f"    {corr.columns[i]} <-> {corr.columns[j]}: {val:.4f}")
                    found = True
        if not found:
            logger.info(f"    (none)")

    # Plot side-by-side heatmaps
    n = len(common_cols)
    annot = n <= 15
    cell_size = 0.7
    fig_h = max(6, n * cell_size)
    fig_w = fig_h

    fig, axes = plt.subplots(1, 2, figsize=(fig_w * 2 + 3, fig_h))

    heatmap_kw = dict(
        annot=annot,
        fmt=".2f" if annot else "",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson r", "shrink": 0.8},
        annot_kws={"size": max(5, 9 - n // 4)} if annot else {},
    )

    sns.heatmap(corr_a, ax=axes[0], **heatmap_kw)
    axes[0].set_title(f"{label_a}\n(N={len(df_a):,})", fontsize=12, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8)

    sns.heatmap(corr_b, ax=axes[1], **heatmap_kw)
    axes[1].set_title(f"{label_b}\n(N={len(df_b):,})", fontsize=12, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8)

    fig.suptitle(
        f"Correlation Matrix Comparison: {table_suffix}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"correlation_{table_suffix}.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save CSV
    csv_a = os.path.join(output_dir, f"correlation_{table_suffix}_{label_a.replace('-', '_')}.csv")
    csv_b = os.path.join(output_dir, f"correlation_{table_suffix}_{label_b.replace('-', '_')}.csv")
    corr_a.to_csv(csv_a)
    corr_b.to_csv(csv_b)

    logger.info(f"\n  Heatmap saved: {output_path}")
    logger.info(f"  CSV saved: {csv_a}, {csv_b}")
    logger.info(f"=== Correlation Comparison: {table_suffix} Done ===\n")


# ============================================================================
# 4. Feature 비율 비교
# ============================================================================
def _sort_key(val: str) -> tuple:
    """Sort values numerically if possible, otherwise alphabetically."""
    try:
        return (0, float(val), "")
    except (ValueError, TypeError):
        return (1, 0, str(val))


def compare_feature_ratio(
    con: duckdb.DuckDBPyConnection,
    table_suffix: str,
    column_name: str,
    prefix_a: str,
    prefix_b: str,
    label_a: str,
    label_b: str,
    output_dir: str,
    value_labels: dict | None = None,
    top_n: int | None = None,
    chart_title: str | None = None,
) -> None:
    """
    두 필터의 특정 Feature 비율을 비교하고 시각화합니다.

    Args:
        con: DuckDB 연결
        table_suffix: 테이블 이름
        column_name: 비교할 컬럼 이름
        prefix_a: 첫 번째 필터 prefix
        prefix_b: 두 번째 필터 prefix
        label_a: 첫 번째 필터 레이블
        label_b: 두 번째 필터 레이블
        output_dir: 이미지 저장 디렉토리
        value_labels: 값에 대한 레이블 매핑 (키는 문자열로 변환되어 비교됨)
        top_n: 상위 N개만 표시 (None이면 전체)
        chart_title: 차트 제목 (None이면 자동)
    """
    logger.info(f"=== Feature Ratio: {column_name} ({table_suffix}) ===")

    tbl_a = f"{prefix_a}{table_suffix}"
    tbl_b = f"{prefix_b}{table_suffix}"

    existing = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    for tbl in [tbl_a, tbl_b]:
        if tbl not in existing:
            logger.warning(f"  {tbl}: not found, skipping")
            return
        cols = [row[0] for row in con.execute(f"DESCRIBE {tbl}").fetchall()]
        if column_name not in cols:
            logger.warning(f"  {column_name} not in {tbl}, skipping")
            return

    # Convert value_labels keys to string for flexible matching
    str_labels = {}
    if value_labels:
        for k, v in value_labels.items():
            str_labels[str(k)] = v

    def get_dist(table_name: str) -> tuple[pd.DataFrame, int]:
        total = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        dist = con.execute(f"""
            SELECT
                CAST({column_name} AS VARCHAR) AS value,
                COUNT(*) AS count
            FROM {table_name}
            WHERE {column_name} IS NOT NULL
            GROUP BY CAST({column_name} AS VARCHAR)
            ORDER BY count DESC
        """).fetchdf()
        dist["pct"] = (dist["count"] / total * 100).round(4)
        return dist, total

    dist_a, total_a = get_dist(tbl_a)
    dist_b, total_b = get_dist(tbl_b)

    # Log
    for label, dist, total in [(label_a, dist_a, total_a), (label_b, dist_b, total_b)]:
        logger.info(f"\n  [{label}] {column_name} (N={total:,}):")
        for _, row in dist.head(20).iterrows():
            vl = str_labels.get(str(row["value"]), str(row["value"]))
            logger.info(f"    {vl}: {int(row['count']):,} ({row['pct']:.2f}%)")

    # Apply top_n
    if top_n:
        top_vals = set(
            dist_a.head(top_n)["value"].tolist()
            + dist_b.head(top_n)["value"].tolist()
        )
        dist_a = dist_a[dist_a["value"].isin(top_vals)]
        dist_b = dist_b[dist_b["value"].isin(top_vals)]

    # Merge
    all_values = sorted(
        set(dist_a["value"].tolist() + dist_b["value"].tolist()),
        key=_sort_key,
    )

    merged = pd.DataFrame({"value": all_values})
    merged = merged.merge(
        dist_a[["value", "count", "pct"]].rename(columns={"count": "count_a", "pct": "pct_a"}),
        on="value", how="left",
    ).merge(
        dist_b[["value", "count", "pct"]].rename(columns={"count": "count_b", "pct": "pct_b"}),
        on="value", how="left",
    ).fillna(0)

    merged["label"] = merged["value"].map(lambda v: str_labels.get(str(v), str(v)))

    # Plot
    n_vals = len(merged)
    fig_width = max(8, n_vals * 1.5)
    fig, (ax_count, ax_pct) = plt.subplots(
        2, 1, figsize=(fig_width, 10), height_ratios=[1, 1],
    )

    x = np.arange(n_vals)
    w = 0.35
    rot = 0 if n_vals <= 5 else 45
    ha = "center" if n_vals <= 5 else "right"

    # --- Count chart ---
    bars_a = ax_count.bar(
        x - w / 2, merged["count_a"], w,
        label=label_a, color="#4C72B0", alpha=0.85,
    )
    bars_b = ax_count.bar(
        x + w / 2, merged["count_b"], w,
        label=label_b, color="#DD8452", alpha=0.85,
    )

    for bar, cnt in zip(bars_a, merged["count_a"]):
        if cnt > 0:
            ax_count.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{int(cnt):,}", ha="center", va="bottom", fontsize=7, rotation=rot,
            )
    for bar, cnt in zip(bars_b, merged["count_b"]):
        if cnt > 0:
            ax_count.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{int(cnt):,}", ha="center", va="bottom", fontsize=7, rotation=rot,
            )

    ax_count.set_ylabel("Count", fontsize=11)
    ax_count.set_title("Count", fontsize=12, fontweight="bold")
    ax_count.set_xticks(x)
    ax_count.set_xticklabels(merged["label"], rotation=rot, ha=ha)
    ax_count.legend(fontsize=10)
    ax_count.grid(axis="y", alpha=0.3, linestyle="--")
    ax_count.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # --- Percentage chart ---
    bars_a_pct = ax_pct.bar(
        x - w / 2, merged["pct_a"], w,
        label=label_a, color="#4C72B0", alpha=0.85,
    )
    bars_b_pct = ax_pct.bar(
        x + w / 2, merged["pct_b"], w,
        label=label_b, color="#DD8452", alpha=0.85,
    )

    for bar, pct in zip(bars_a_pct, merged["pct_a"]):
        if pct > 0.01:
            ax_pct.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{pct:.2f}%", ha="center", va="bottom", fontsize=7, rotation=rot,
            )
    for bar, pct in zip(bars_b_pct, merged["pct_b"]):
        if pct > 0.01:
            ax_pct.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{pct:.2f}%", ha="center", va="bottom", fontsize=7, rotation=rot,
            )

    ax_pct.set_ylabel("Percentage (%)", fontsize=11)
    ax_pct.set_xlabel(column_name, fontsize=11)
    ax_pct.set_title("Percentage", fontsize=12, fontweight="bold")
    ax_pct.set_xticks(x)
    ax_pct.set_xticklabels(merged["label"], rotation=rot, ha=ha)
    ax_pct.legend(fontsize=10)
    ax_pct.grid(axis="y", alpha=0.3, linestyle="--")

    title = chart_title or f"{column_name} Distribution"
    fig.suptitle(
        f"{title}\n({label_a}: N={total_a:,} | {label_b}: N={total_b:,})",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{column_name}_comparison.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"\n  Chart saved: {output_path}")
    logger.info(f"=== Feature Ratio: {column_name} Done ===\n")


# ============================================================================
# 5. 비교 요약
# ============================================================================
def print_comparison_summary(
    con: duckdb.DuckDBPyConnection,
    prefix_a: str,
    prefix_b: str,
    label_a: str,
    label_b: str,
) -> None:
    """
    두 필터의 핵심 지표를 요약 비교합니다.

    Args:
        con: DuckDB 연결
        prefix_a: 첫 번째 필터 prefix
        prefix_b: 두 번째 필터 prefix
        label_a: 첫 번째 필터 레이블
        label_b: 두 번째 필터 레이블
    """
    logger.info(f"{'=' * 60}")
    logger.info(f" COMPARISON SUMMARY: {label_a} vs {label_b}")
    logger.info(f"{'=' * 60}")

    existing = [row[0] for row in con.execute("SHOW TABLES").fetchall()]

    # Row counts
    logger.info(f"\n  [Row Counts]")
    for suffix in ["train_merge", "members_merge", "transactions_merge", "user_logs_merge"]:
        tbl_a = f"{prefix_a}{suffix}"
        tbl_b = f"{prefix_b}{suffix}"
        if tbl_a in existing and tbl_b in existing:
            cnt_a = con.execute(f"SELECT COUNT(*) FROM {tbl_a}").fetchone()[0]
            cnt_b = con.execute(f"SELECT COUNT(*) FROM {tbl_b}").fetchone()[0]
            diff = cnt_a - cnt_b
            pct = diff / cnt_a * 100 if cnt_a > 0 else 0
            logger.info(f"    {suffix}: {cnt_a:,} -> {cnt_b:,} (removed {diff:,}, {pct:.2f}%)")

    # Churn rate
    logger.info(f"\n  [Churn Rate]")
    for prefix, label in [(prefix_a, label_a), (prefix_b, label_b)]:
        tbl = f"{prefix}train_merge"
        if tbl in existing:
            cols = [row[0] for row in con.execute(f"DESCRIBE {tbl}").fetchall()]
            if "is_churn" in cols:
                total = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                churn = con.execute(f"SELECT COUNT(*) FROM {tbl} WHERE is_churn = 1").fetchone()[0]
                rate = churn / total * 100 if total > 0 else 0
                logger.info(f"    {label}: {churn:,} / {total:,} = {rate:.2f}%")

    # Gender distribution
    logger.info(f"\n  [Gender Distribution]")
    for prefix, label in [(prefix_a, label_a), (prefix_b, label_b)]:
        tbl = f"{prefix}members_merge"
        if tbl in existing:
            cols = [row[0] for row in con.execute(f"DESCRIBE {tbl}").fetchall()]
            if "gender" in cols:
                dist = con.execute(f"""
                    SELECT
                        CAST(gender AS VARCHAR) AS g,
                        COUNT(*) AS cnt,
                        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct
                    FROM {tbl}
                    GROUP BY gender
                    ORDER BY cnt DESC
                """).fetchdf()
                logger.info(f"    {label}:")
                for _, row in dist.iterrows():
                    logger.info(f"      gender={row['g']}: {int(row['cnt']):,} ({row['pct']:.2f}%)")

    logger.info(f"\n{'=' * 60}\n")


# ============================================================================
# 메인 실행
# ============================================================================
if __name__ == "__main__":
    # ========================================================================
    # 상수 설정
    # ========================================================================
    PARQUET_DIR_F3 = "data/parquet/filter-3"
    PARQUET_DIR_F12 = "data/parquet/filter-12"
    OUTPUT_DIR = "data/analysis/filter-comparison"

    PREFIX_F3 = "tmp_f3_"
    PREFIX_F12 = "tmp_f12_"
    LABEL_F3 = "filter-3"
    LABEL_F12 = "filter-12"

    MERGE_TABLES = [
        "train_merge",
        "members_merge",
        "transactions_merge",
        "user_logs_merge",
    ]

    SAMPLE_CONFIG = {
        "user_logs_merge": 500_000,
    }

    # ========================================================================
    # In-memory DuckDB (기존 DB 영향 없음)
    # ========================================================================
    con = duckdb.connect(":memory:")
    con.execute("PRAGMA threads=8;")

    # ========================================================================
    # Phase 1: 데이터 로드
    # ========================================================================

    # 1.1 filter-3 로드
    load_filter_tables(
        con=con,
        parquet_dir=PARQUET_DIR_F3,
        prefix=PREFIX_F3,
        tables=MERGE_TABLES,
        sample_config=SAMPLE_CONFIG,
    )

    # 1.2 filter-12 로드
    load_filter_tables(
        con=con,
        parquet_dir=PARQUET_DIR_F12,
        prefix=PREFIX_F12,
        tables=MERGE_TABLES,
        sample_config=SAMPLE_CONFIG,
    )

    # ========================================================================
    # Phase 2: 기본 통계 비교
    # ========================================================================

    # 2.1 행 수 비교
    compare_basic_stats(
        con=con,
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        tables=MERGE_TABLES,
        output_dir=OUTPUT_DIR,
    )

    # ========================================================================
    # Phase 3: 상관관계 행렬 비교
    # ========================================================================

    # 3.1 members_merge 상관관계
    compare_correlation(
        con=con,
        table_suffix="members_merge",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        exclude_cols=["user_id", "registration_init_time", "last_expire", "last_expire_date"],
        output_dir=OUTPUT_DIR,
    )

    # 3.2 transactions_merge 상관관계
    compare_correlation(
        con=con,
        table_suffix="transactions_merge",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        exclude_cols=["user_id", "transaction_date", "membership_expire_date"],
        output_dir=OUTPUT_DIR,
    )

    # 3.3 user_logs_merge 상관관계
    compare_correlation(
        con=con,
        table_suffix="user_logs_merge",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        exclude_cols=["user_id", "date"],
        output_dir=OUTPUT_DIR,
    )

    # ========================================================================
    # Phase 4: Feature 비율 비교
    # ========================================================================

    # 4.1 is_churn (train_merge)
    compare_feature_ratio(
        con=con,
        table_suffix="train_merge",
        column_name="is_churn",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        value_labels={0: "Retained (0)", 1: "Churned (1)"},
        chart_title="Churn Distribution (train_merge)",
    )

    # 4.2 gender (members_merge)
    compare_feature_ratio(
        con=con,
        table_suffix="members_merge",
        column_name="gender",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        value_labels={-1: "Unknown (-1)", 0: "Female (0)", 1: "Male (1)"},
        chart_title="Gender Distribution (members_merge)",
    )

    # 4.3 city (members_merge, Top 10)
    compare_feature_ratio(
        con=con,
        table_suffix="members_merge",
        column_name="city",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        top_n=10,
        chart_title="City Distribution (members_merge, Top 10)",
    )

    # 4.4 registered_via (members_merge)
    compare_feature_ratio(
        con=con,
        table_suffix="members_merge",
        column_name="registered_via",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        chart_title="Registration Channel (members_merge)",
    )

    # 4.5 is_auto_renew (transactions_merge)
    compare_feature_ratio(
        con=con,
        table_suffix="transactions_merge",
        column_name="is_auto_renew",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        value_labels={0: "Manual (0)", 1: "Auto (1)"},
        chart_title="Auto-Renew Distribution (transactions_merge)",
    )

    # 4.6 is_cancel (transactions_merge)
    compare_feature_ratio(
        con=con,
        table_suffix="transactions_merge",
        column_name="is_cancel",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        value_labels={0: "Active (0)", 1: "Cancelled (1)"},
        chart_title="Cancel Distribution (transactions_merge)",
    )

    # 4.7 payment_plan_days (transactions_merge, Top 8)
    compare_feature_ratio(
        con=con,
        table_suffix="transactions_merge",
        column_name="payment_plan_days",
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
        output_dir=OUTPUT_DIR,
        top_n=8,
        chart_title="Payment Plan Days (transactions_merge, Top 8)",
    )

    # ========================================================================
    # Phase 5: 요약 및 정리
    # ========================================================================

    # 5.1 비교 요약
    print_comparison_summary(
        con=con,
        prefix_a=PREFIX_F3,
        prefix_b=PREFIX_F12,
        label_a=LABEL_F3,
        label_b=LABEL_F12,
    )

    # 5.2 임시 테이블 정리
    cleanup_filter_tables(
        con=con,
        prefix=PREFIX_F3,
    )

    cleanup_filter_tables(
        con=con,
        prefix=PREFIX_F12,
    )

    con.close()
    logger.info("=== Filter Comparison Analysis Complete ===")
