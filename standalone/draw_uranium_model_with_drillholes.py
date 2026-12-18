#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从已保存的 ASPNN 体素预测 CSV 加载概率图并叠加 Sheet9 钻孔分类。

本脚本**不调用** ACAWLR 训练流程 —— 它直接读取已生成的
ASPNN 体素预测结果 CSV 文件，max-over-Z 投影到 2D，叠合
Sheet9 钻孔分类并独立出图：

    docs/figure/uranium/uranium_model_drillholes_1.png
    docs/figure/uranium/uranium_model_drillholes_2.png

源数据约定：

* ASPNN 预测 CSV 位于 ``报告/figure/voxel/area{N}/asppn_predictions.csv``，
  包含 ``x``, ``y``, ``z``, ``asppn_prob_raw`` 列；
* 钻孔 Excel 主表包含 ``hole_id``、``x``、``y``、``mining_area``；
* Sheet9 包含 ``钻孔名``、``hole_class``（异常/工业/无矿化/矿化）。

分类只用于绘图，不参与模型特征和训练。导入本模块不会读取数据或生成图片。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.hole_classification import (
    CLASS_LABELS,
    CLASS_ORDER,
    load_sheet9_hole_classification,
)
from ACAWLR.visual.hole_markers import (
    HOLE_CLASS_COLORS as CLASS_COLORS,
    HOLE_CLASS_MARKERS as CLASS_MARKERS,
)


AREA_IDS = (1, 2)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "docs" / "figure" / "uranium"
DEFAULT_ASPPN_DIR = (
    Path(r"B:\课题组\基于地质约束的人工智能找矿\报告\figure\voxel")
)

# 颜色是业务分类的固定语义，不随模型值或矿区变化。


# ---------------------------------------------------------------------------
# Sheet9 分类与孔口坐标
# ---------------------------------------------------------------------------


def _read_classified_holes(excel_path: str | Path) -> pd.DataFrame:
    """读取主表孔口坐标和 Sheet9 分类，返回每孔一行的表。"""
    return load_sheet9_hole_classification(excel_path, area_ids=AREA_IDS)


# ---------------------------------------------------------------------------
# 从 ASPNN CSV 加载并投影到 2D
# ---------------------------------------------------------------------------


def _load_asppn_projection(
    csv_path: str | Path, fine_grid: int = 200
) -> dict:
    """读取 ASPNN 体素预测 CSV，用 ACAWLR 投影方法生成 2D 概率图。

    1. 将 CSV 重建为 3D 体素 (D,H,W)
    2. 调用 ACAWLR 的 connected_area_weighted 投影（与 uranium_compare 左上角同源）
    3. 通过 RegularGridInterpolator 重采样到 fine_grid×fine_grid

    Returns
    -------
    dict
        ``{'model': (fine_grid,fine_grid) ndarray, 'extent': [xmin,xmax,ymin,ymax], 'vmax': float}``
    """
    from scipy.interpolate import RegularGridInterpolator

    df = pd.read_csv(str(csv_path))
    required = {"x", "y", "z", "asppn_prob_raw"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"ASPNN CSV 缺少必需列: {missing}; 当前列: {list(df.columns)}")

    # ── 重建 3D 体素 (D, H, W) ──
    z_vals = np.sort(df["z"].unique())
    y_vals = np.sort(df["y"].unique())
    x_vals = np.sort(df["x"].unique())
    nz, ny, nx = len(z_vals), len(y_vals), len(x_vals)
    print(
        f"  加载 ASPNN 体素: {csv_path}\n"
        f"    体素网格 ({nz}, {ny}, {nx}), "
        f"X[{x_vals[0]:.0f}..{x_vals[-1]:.0f}] "
        f"Y[{y_vals[0]:.0f}..{y_vals[-1]:.0f}] "
        f"Z[{z_vals[0]:.1f}..{z_vals[-1]:.1f}]"
    )

    # 按 (z, y, x) 排序后 reshape
    df_sorted = df.sort_values(["z", "y", "x"])
    vol_3d = df_sorted["asppn_prob_raw"].values.reshape(nz, ny, nx).astype(float)

    # ── 使用 ACAWLR 投影 → 2D ──
    try:
        from ACAWLR.voxel_prediction import (
            _build_connected_area_depth_weights,
            _project_weighted_depth,
        )
        # 用 CSV 中的 z 值作为深度坐标
        depth_coords = z_vals.astype(np.float32)
        weights, _diag = _build_connected_area_depth_weights(
            depth_coords, vol_3d, valid_mask=None, config=None
        )
        native = _project_weighted_depth(vol_3d, weights, valid_mask=None)
        proj_method = "connected_area_weighted"
    except Exception:
        # 回退到 max-over-Z（等价于 ACAWLR method='max'）
        native = vol_3d.max(axis=0)
        proj_method = "max-over-Z (fallback)"

    native = np.asarray(native, dtype=float)
    gx, gy = x_vals.astype(float), y_vals.astype(float)
    print(f"    投影方法: {proj_method}, 2D 形状 {native.shape}")

    # ── 重采样到细网格（与 ACAWLR uranium_compare 一致） ──
    fine_x = np.linspace(gx[0], gx[-1], fine_grid)
    fine_y = np.linspace(gy[0], gy[-1], fine_grid)
    fxx, fyy = np.meshgrid(fine_x, fine_y)
    points = np.column_stack([fyy.ravel(), fxx.ravel()])

    interp = RegularGridInterpolator(
        (gy, gx), native, bounds_error=False, fill_value=0.0
    )
    model = np.clip(interp(points).reshape(fine_grid, fine_grid), 0.0, 1.0)

    extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]
    vmax = max(float(model.max()), 1e-6)

    print(
        f"    重采样 → {model.shape}, extent={[f'{v:.0f}' for v in extent]}, "
        f"vmax={vmax:.4f}"
    )
    return {"model": model, "extent": extent, "vmax": vmax}


# ---------------------------------------------------------------------------
# 单轴成图
# ---------------------------------------------------------------------------


def _configure_plot_style() -> None:
    warnings.filterwarnings("ignore", message="Glyph.*missing from font")
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _draw_classified_points(
    ax: plt.Axes, holes: pd.DataFrame, area: int, extent: list[float]
) -> None:
    """在固定 extent 内绘制每口钻孔一个点（统一圆形，颜色区分分类）。"""
    x_min, x_max, y_min, y_max = extent
    visible = holes[
        (holes["mining_area"] == area)
        & holes["x"].between(x_min, x_max)
        & holes["y"].between(y_min, y_max)
    ].copy()
    area_holes = holes[holes["mining_area"] == area]
    outside = area_holes.loc[~area_holes.index.isin(visible.index)]
    if len(outside):
        print(f"  矿区{area}: {len(outside)} 孔位于成图范围外，未绘制")

    for class_name in CLASS_ORDER:
        points = visible[visible["hole_class"] == class_name]
        if points.empty:
            continue
        color = CLASS_COLORS[class_name]
        ax.scatter(
            points["x"], points["y"],
            s=72, marker=CLASS_MARKERS[class_name], c=color,
            edgecolors="#111111", linewidths=0.65, alpha=0.97, zorder=5,
        )

    # 图例放在图下方，足够间距避免与坐标轴标签重叠
    handles = [
        Line2D(
            [0], [0], linestyle="none", marker=CLASS_MARKERS[class_name],
            markerfacecolor=CLASS_COLORS[class_name],
            markeredgecolor="#111111", markersize=8,
            label=f"{CLASS_LABELS[class_name]} "
                  f"({int((visible['hole_class'] == class_name).sum())})",
        )
        for class_name in CLASS_ORDER
        if (visible["hole_class"] == class_name).any()
    ]
    if handles:
        ax.legend(
            handles=handles,
            title="钻孔分类",
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            borderaxespad=0.0,
            ncol=min(len(handles), 5),
            fontsize=10,
            title_fontsize=11,
        )


def draw_model_map(
    model_grid: dict,
    holes: pd.DataFrame,
    area: int,
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """绘制并保存一个矿区的 ASPNN 概率图 + 钻孔分类叠加。

    布局与 ACAWLR uranium_compare 左上角一致：
    YlOrRd 色标、vmin=0、make_axes_locatable 对齐色带。
    """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extent = model_grid["extent"]

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(
        model_grid["model"],
        cmap="YlOrRd",
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0.0,
        vmax=model_grid["vmax"],
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title(f"矿区{area} ASPNN 预测及钻孔分类", fontsize=12)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.ticklabel_format(style="plain", axis="both", useOffset=False)

    # 色带使用 make_axes_locatable 对齐，与 ACAWLR 一致
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.05)
    cbar = fig.colorbar(image, cax=cax, label="概率")
    cbar.ax.yaxis.label.set_size(11)

    _draw_classified_points(ax, holes, area, extent)

    # 为底部图例和坐标轴标签留足够空间
    fig.subplots_adjust(bottom=0.14, top=0.95, left=0.08, right=0.92)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def generate_maps(
    excel_path: str | Path = DRILLHOLE_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dpi: int = 150,
    asppn_dir: str | Path | None = None,
) -> list[Path]:
    """从 ASPNN CSV 加载概率图、读取 Sheet9 分类并保存独立图片。"""
    if dpi <= 0:
        raise ValueError(f"dpi 必须为正整数，当前为 {dpi}")
    _configure_plot_style()

    if asppn_dir is None:
        asppn_dir = DEFAULT_ASPPN_DIR
    asppn_dir = Path(asppn_dir)

    holes = _read_classified_holes(excel_path)

    output_dir = Path(output_dir)
    outputs = []
    for area in AREA_IDS:
        csv_path = asppn_dir / f"area{area}" / "asppn_predictions.csv"
        if not csv_path.exists():
            print(f"矿区{area}: ASPNN CSV 不存在 ({csv_path})，跳过")
            continue

        model_grid = _load_asppn_projection(csv_path)
        output_path = output_dir / f"uranium_model_drillholes_{area}.png"
        outputs.append(draw_model_map(model_grid, holes, area, output_path, dpi=dpi))
        counts = holes.loc[holes["mining_area"] == area, "hole_class"].value_counts()
        print(
            f"矿区{area}: "
            + ", ".join(
                f"{CLASS_LABELS[name]}={int(counts.get(name, 0))}"
                for name in CLASS_ORDER
            )
        )
        print(f"图件已保存: {output_path}")
    if not outputs:
        raise RuntimeError("矿区1/2均未生成模型场图")
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DRILLHOLE_PATH, help="源钻孔 Excel 路径")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="独立图片输出目录",
    )
    parser.add_argument(
        "--asppn-dir",
        default=None,
        help=f"ASPNN 预测 CSV 根目录（默认: {DEFAULT_ASPPN_DIR}）",
    )
    parser.add_argument("--dpi", type=int, default=150, help="输出分辨率")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_maps(args.input, args.output_dir, args.dpi, args.asppn_dir)
