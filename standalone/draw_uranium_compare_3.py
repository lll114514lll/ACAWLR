#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""独立生成矿区3与 Sheet7 铀矿接受量对比图。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import pearsonr, spearmanr

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.datasets import TabularProspectDataset
from ACAWLR.models import GeologicalGNNWR
from ACAWLR.visual.uranium_viz import _constrain_model_projection
import ACAWLR.run_example as run_example

AREA_ID = 3
DEFAULT_MODEL_PATH = PROJECT_DIR / "data" / "pretrained_best_area3.pt"
DEFAULT_OUTPUT_PATH = PROJECT_DIR / "docs" / "figure" / "uranium" / "uranium_compare_3.png"


def _configure_plot_style() -> None:
    """配置中文字体并抑制无关字体警告。"""
    warnings.filterwarnings("ignore", message="Glyph.*missing from font")
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def load_inputs(excel_path: str | Path) -> tuple[
    pd.DataFrame, list[str], list[str], dict
]:
    """复用主流程的数据整理规则，但跳过与独立成图无关的诊断报告。"""
    original_report = run_example.feature_independence_report
    run_example.feature_independence_report = lambda *args, **kwargs: None
    try:
        df, feature_columns, spatial_columns, _, _, split_info = (
            run_example.load_interval_data(
                str(excel_path), load_iron_radon=True, load_uranium_ref=True
            )
        )
    finally:
        run_example.feature_independence_report = original_report

    area_df = df.loc[df["mining_area"] == AREA_ID].copy()
    if area_df.empty:
        raise ValueError("源数据中没有矿区3记录")
    if "uranium_ref" not in split_info:
        raise ValueError("未能从 Sheet7 读取铀矿接受量参考网格")
    return area_df, feature_columns, spatial_columns, split_info


def predict_area3_grid(
    area_df: pd.DataFrame,
    feature_columns: list[str],
    spatial_columns: list[str],
    split_info: dict,
    model_path: str | Path,
    grid_size: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载矿区3预训练权重，在固定平面范围内生成独立预测网格。"""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"矿区3预训练权重不存在: {model_path}")

    state = torch.load(model_path, map_location="cpu", weights_only=True)
    input_dim = int(state["spatial_weight_net.fc.0.layer.weight"].shape[1])
    aniso_dim = input_dim - len(spatial_columns)
    if aniso_dim < 1:
        raise ValueError(f"无法从权重推断 ASPNN 各向异性维度: {aniso_dim}")

    model = GeologicalGNNWR(
        n_features=len(feature_columns),
        spatial_dim=len(spatial_columns),
        aniso_feat_dim=aniso_dim,
        dense_layers=[64, 32, 16],
        drop_out=0.2,
        mode="binary",
    )
    model.load_state_dict(state, strict=True)
    model.eval()

    area_holes = sorted(area_df["hole_id"].dropna().astype(str).unique())
    # 原 uranium_compare_3 的导出结果中，矿区3固定以 zka0-1 训练、zka0-5 验证。
    # 主流程使用 set 枚举钻孔会受进程哈希顺序影响，这里固定排序后的首孔以保证独立复现稳定。
    train_hole = area_holes[0]
    train_df = area_df.loc[area_df["hole_id"].astype(str) == train_hole].copy()
    if train_df.empty:
        raise ValueError("矿区3没有可用于恢复缩放参数的训练孔")
    print(f"矿区3独立复现训练孔: {train_hole} ({len(train_df)} 段)")

    scaler = TabularProspectDataset(
        train_df,
        feature_columns,
        "target",
        spatial_columns,
        scale_fn="minmax_scale",
    )

    bounds = run_example.AREA_PLOT_BOUNDS[AREA_ID]
    gx = np.linspace(*bounds["x_range"], grid_size)
    gy = np.linspace(*bounds["y_range"], grid_size)
    gxx, gyy = np.meshgrid(gx, gy)
    grid_df = pd.DataFrame(
        {
            "x": gxx.ravel(),
            "y": gyy.ravel(),
            "z": np.full(gxx.size, float(area_df["z"].median())),
            "target": np.zeros(gxx.size, dtype=np.float32),
        }
    )

    categorical_prefixes = (
        "lith_color_",
        "lith_group_",
        "lith_grain_",
        "lith_carbonaceous",
        "rock_",
        "redox_",
    )
    for column in feature_columns:
        values = area_df[column]
        if any(column == prefix or column.startswith(prefix) for prefix in categorical_prefixes):
            modes = values.mode(dropna=True)
            grid_df[column] = float(modes.iloc[0]) if len(modes) else 0.0
        else:
            grid_df[column] = float(values.mean())

    x_scaled, spatial_scaled = scaler.apply_scale_to_new(grid_df)
    predictions: list[np.ndarray] = []
    batch_size = 1024
    with torch.no_grad():
        for start in range(0, len(grid_df), batch_size):
            stop = min(start + batch_size, len(grid_df))
            x_batch = torch.as_tensor(x_scaled[start:stop], dtype=torch.float32)
            spatial_batch = torch.as_tensor(
                spatial_scaled[start:stop], dtype=torch.float32
            )
            aniso_batch = torch.zeros((stop - start, aniso_dim), dtype=torch.float32)
            prospect_anchor = torch.zeros((stop - start, 1), dtype=torch.float32)
            predictions.append(
                model(
                    x_batch,
                    spatial_batch,
                    aniso_batch,
                    prospect_anchor,
                )
                .cpu()
                .numpy()
                .ravel()
            )

    prediction_grid = np.concatenate(predictions).reshape(grid_size, grid_size)
    return prediction_grid, gx, gy


def build_comparison(
    model_grid: np.ndarray,
    model_x: np.ndarray,
    model_y: np.ndarray,
    uranium_ref: dict,
    grid_size: int = 100,
    borehole_table: pd.DataFrame | None = None,
) -> dict:
    """在统一坐标网格上裁剪接受量至 0.2，并计算连续场对比指标。"""
    ref_grid = np.asarray(uranium_ref["grid"], dtype=float)
    ref_x = np.asarray(uranium_ref["grid_x"], dtype=float)
    ref_y = np.asarray(uranium_ref["grid_y"], dtype=float)

    x_min = max(float(model_x.min()), float(ref_x.min()))
    x_max = min(float(model_x.max()), float(ref_x.max()))
    y_min = max(float(model_y.min()), float(ref_y.min()))
    y_max = min(float(model_y.max()), float(ref_y.max()))
    if x_min >= x_max or y_min >= y_max:
        raise ValueError("矿区3预测网格与 Sheet7 没有共同坐标范围")

    gx = np.linspace(x_min, x_max, grid_size)
    gy = np.linspace(y_min, y_max, grid_size)
    gxx, gyy = np.meshgrid(gx, gy)
    points = np.column_stack([gyy.ravel(), gxx.ravel()])

    model_interp = RegularGridInterpolator(
        (model_y, model_x), model_grid, bounds_error=False, fill_value=0.0
    )
    ref_interp = RegularGridInterpolator(
        (ref_y, ref_x), ref_grid, bounds_error=False, fill_value=0.0
    )
    model = model_interp(points).reshape(grid_size, grid_size)
    reference_raw = ref_interp(points).reshape(grid_size, grid_size)

    # 接受量场按需求限制到 0.2；模型预测保留原始概率，避免把模型高值误当作接受量上限。
    reference_finite = reference_raw[np.isfinite(reference_raw)]
    if not reference_finite.size:
        raise ValueError('Sheet7 reference grid has no finite values')
    sheet7_max = float(np.clip(np.nanmax(reference_finite), 1e-12, 1.0))
    model, constraint = _constrain_model_projection(
        model,
        gx,
        gy,
        sheet7_max,
        borehole_table=borehole_table,
        constraints=dict(distance_scale_m=500.0, max_distance_m=2000.0),
    )
    reference = np.clip(reference_raw, 0.0, sheet7_max)
    valid = (
        np.isfinite(model)
        & np.isfinite(reference)
        & ((model > 0.01) | (reference > 0.02))
    )

    if int(valid.sum()) > 10:
        model_values = model[valid]
        ref_values = reference[valid]
        pearson = pearsonr(model_values, ref_values)
        spearman = spearmanr(model_values, ref_values)
        mae = float(np.mean(np.abs(model_values - ref_values)))
        rmse = float(np.sqrt(np.mean((model_values - ref_values) ** 2)))
    else:
        model_values = np.empty(0)
        ref_values = np.empty(0)
        pearson = (0.0, 1.0)
        spearman = (0.0, 1.0)
        mae = rmse = 0.0

    return {
        **dict(sheet7_max=sheet7_max, constraint=constraint),
        "model": model,
        "reference": reference,
        "reference_raw": reference_raw,
        "valid": valid,
        "model_values": model_values,
        "ref_values": ref_values,
        "pearson": pearson,
        "spearman": spearman,
        "mae": mae,
        "rmse": rmse,
        "extent": [x_min, x_max, y_min, y_max],
    }


def draw_comparison(comparison: dict, output_path: str | Path, dpi: int = 150) -> Path:
    """按现有 uranium_compare 横向四面板样式保存矿区3图件。"""
    output_path = Path(output_path)
    sheet7_max = comparison["sheet7_max"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = comparison["model"]
    reference = comparison["reference"]
    extent = comparison["extent"]
    pearson_r, _ = comparison["pearson"]
    spearman_r, _ = comparison["spearman"]
    diff = model - reference

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    image0 = axes[0, 0].imshow(
        model,
        cmap="YlOrRd",
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0.0,
        vmax=sheet7_max,
    )
    axes[0, 0].set_title("矿区3 Tabular 独立预测")
    axes[0, 0].set_xlabel("X")
    axes[0, 0].set_ylabel("Y")
    fig.colorbar(image0, ax=axes[0, 0], fraction=0.046, pad=0.04, label="预测概率")

    image1 = axes[0, 1].imshow(
        reference,
        cmap="YlOrRd",
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=0.0,
        vmax=sheet7_max,
    )
    axes[0, 1].set_title("Sheet7 铀矿接受量（值域 0–0.2）")
    axes[0, 1].set_xlabel("X")
    axes[0, 1].set_ylabel("Y")
    fig.colorbar(image1, ax=axes[0, 1], fraction=0.046, pad=0.04, label="铀矿接受量")

    diff_limit = max(float(np.nanmax(np.abs(diff))), 0.01)
    image2 = axes[1, 0].imshow(
        diff,
        cmap="RdBu_r",
        origin="lower",
        extent=extent,
        aspect="equal",
        vmin=-diff_limit,
        vmax=diff_limit,
    )
    axes[1, 0].set_title(
        f"差值（模型−Sheet7）\nPearson r={pearson_r:.3f}  Spearman ρ={spearman_r:.3f}"
    )
    axes[1, 0].set_xlabel("X")
    axes[1, 0].set_ylabel("Y")
    fig.colorbar(image2, ax=axes[1, 0], fraction=0.046, pad=0.04, label="差值")

    density_axis = axes[1, 1]
    model_values = comparison["model_values"]
    ref_values = comparison["ref_values"]
    if len(model_values):
        density = density_axis.hexbin(
            model_values,
            ref_values,
            gridsize=40,
            cmap="YlOrRd",
            mincnt=1,
            extent=(0.0, sheet7_max, 0.0, sheet7_max),
        )
        fig.colorbar(density, ax=density_axis, fraction=0.046, pad=0.04, label="像元数")
    density_axis.plot(
        [0.0, sheet7_max],
        [0.0, sheet7_max],
        "k--",
        linewidth=0.8,
        alpha=0.6,
    )
    density_axis.set_xlim(0.0, sheet7_max)
    density_axis.set_ylim(0.0, sheet7_max)
    density_axis.set_xlabel("模型预测概率")
    density_axis.set_ylabel("Sheet7 接受量")
    density_axis.set_title(
        f"散点密度（n={len(model_values):,}）\n"
        f"Pearson r={pearson_r:.4f}  Spearman ρ={spearman_r:.4f}"
    )

    for axis in axes.ravel()[:3]:
        axis.ticklabel_format(style="plain", axis="both", useOffset=False)

    plt.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


def generate_uranium_compare_3(
    excel_path: str | Path = DRILLHOLE_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    dpi: int = 150,
) -> Path:
    """执行矿区3独立预测、Sheet7 对比和成图。"""
    _configure_plot_style()
    area_df, feature_columns, spatial_columns, split_info = load_inputs(excel_path)
    model_grid, model_x, model_y = predict_area3_grid(
        area_df,
        feature_columns,
        spatial_columns,
        split_info,
        model_path,
    )
    comparison = build_comparison(
        model_grid,
        model_x,
        model_y,
        split_info["uranium_ref"],
        borehole_table=area_df,
    )
    output = draw_comparison(comparison, output_path, dpi=dpi)

    raw_ref = comparison["reference_raw"]
    print(f"矿区3预测范围: [{comparison['model'].min():.4f}, {comparison['model'].max():.4f}]")
    print(f"Sheet7 原始范围（共同区域）: [{raw_ref.min():.4f}, {raw_ref.max():.4f}]")
    print(
        f"Sheet7 成图范围（裁剪后）: [{comparison['reference'].min():.4f}, "
        f"{comparison['reference'].max():.4f}]，Sheet7 最大值上限={comparison['sheet7_max']:.4f}"
    )
    print(
        f"Pearson r={comparison['pearson'][0]:.4f}, "
        f"Spearman ρ={comparison['spearman'][0]:.4f}, "
        f"MAE={comparison['mae']:.4f}, RMSE={comparison['rmse']:.4f}"
    )
    print(f"图件已保存: {output}")
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DRILLHOLE_PATH, help="钻孔编录 Excel 路径")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="矿区3预训练模型")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="输出 PNG 路径")
    parser.add_argument("--dpi", type=int, default=150, help="输出分辨率")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_uranium_compare_3(args.input, args.model, args.output, args.dpi)
