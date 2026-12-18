#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""独立生成矿区3的钻孔、岩性点云和实测矿体三维图。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from ACAWLR.data_utils import DRILLHOLE_PATH, read_drillhole_data
from ACAWLR.visual.drillhole_3d_viz import _depth_to_xyz
from ACAWLR.visual.orebody_3d_viz import (
    plot_3d_drillhole_with_orebody,
    plot_lithology_pointcloud_3d,
    plot_orebody_pointcloud_3d,
)

AREA_ID = 3
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "docs" / "figure" / "voxel" / "area3" / "orebody_3d"


def _area_mask(values: pd.Series, area_id: int) -> pd.Series:
    """兼容数值和字符串形式的 mining_area。"""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.eq(float(area_id)) | values.astype(str).str.strip().eq(str(area_id))


def load_area3_data(excel_path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取并整理矿区3的孔口表和岩性区间表。"""
    drillholes = read_drillhole_data(str(excel_path))
    if "mining_area" not in drillholes.columns:
        raise ValueError("钻孔数据缺少 mining_area 列，无法筛选矿区3")

    area = drillholes.loc[_area_mask(drillholes["mining_area"], AREA_ID)].copy()
    if area.empty:
        raise ValueError("钻孔数据中没有矿区3记录")

    for column in ["x", "y", "elevation", "depth_from", "depth_to", "mineralized"]:
        area[column] = pd.to_numeric(area[column], errors="coerce")
    area["mineralized"] = area["mineralized"].fillna(0.0)
    area = area.dropna(subset=["hole_id", "x", "y", "elevation", "depth_from", "depth_to"])

    reverse = area["depth_from"] > area["depth_to"]
    if reverse.any():
        area.loc[reverse, ["depth_from", "depth_to"]] = area.loc[
            reverse, ["depth_to", "depth_from"]
        ].to_numpy()

    lithology_col = "grain_size" if "grain_size" in area.columns else "rock_type"
    intervals = area[
        ["hole_id", "depth_from", "depth_to", lithology_col, "mineralized"]
    ].copy()
    intervals = intervals.rename(columns={lithology_col: "lithology"})
    intervals["lithology"] = intervals["lithology"].fillna("未知").astype(str)

    collar = (
        area.groupby("hole_id", sort=False)
        .agg(
            x=("x", "first"),
            y=("y", "first"),
            elevation=("elevation", "first"),
            total_depth=("depth_to", "max"),
        )
        .reset_index()
    )
    collar["z_top"] = collar["elevation"]
    collar["z_bottom"] = collar["elevation"] - collar["total_depth"]
    return collar, intervals


def build_ore_truth_points(
    collar: pd.DataFrame,
    intervals: pd.DataFrame,
    sample_interval: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """沿每个实测矿化区间采样，避免仅用区间中点丢失矿体厚度信息。"""
    ore_intervals = intervals.loc[intervals["mineralized"] > 0].copy()
    points: list[tuple[float, float, float]] = []
    values: list[float] = []
    collar_by_hole = collar.set_index("hole_id", drop=False)

    for segment in ore_intervals.itertuples(index=False):
        if segment.hole_id not in collar_by_hole.index:
            continue
        hole = collar_by_hole.loc[segment.hole_id]
        length = max(float(segment.depth_to) - float(segment.depth_from), 0.0)
        n_samples = max(1, int(np.ceil(length / sample_interval)))
        depths = np.linspace(segment.depth_from, segment.depth_to, n_samples + 1)
        for depth in depths:
            points.append(_depth_to_xyz(hole, float(depth)))
            values.append(1.0)

    if not points:
        return np.empty((0, 3), dtype=float), np.empty(0, dtype=float)
    return np.asarray(points, dtype=float), np.asarray(values, dtype=float)


def generate_area3_figures(
    excel_path: str | Path = DRILLHOLE_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dpi: int = 150,
) -> dict[str, Path]:
    """生成与现有 area1/area2 同名的三张矿区3图件。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    collar, intervals = load_area3_data(excel_path)

    n_ore_intervals = int((intervals["mineralized"] > 0).sum())
    print(
        f"矿区3: {len(intervals)} 段, {len(collar)} 口钻孔, "
        f"{n_ore_intervals} 个实测矿化段"
    )

    paths = {
        "drillhole_orebody_3d": output_dir / "drillhole_orebody_3d.png",
        "lithology_pointcloud_3d": output_dir / "lithology_pointcloud_3d.png",
        "ore_pointcloud_truth": output_dir / "ore_pointcloud_truth.png",
    }

    plot_3d_drillhole_with_orebody(
        collar=collar,
        intervals=intervals,
        category_col="lithology",
        save_path=str(paths["drillhole_orebody_3d"]),
        figsize=(16, 12),
        dpi=dpi,
        title="area3 钻孔岩性分段 + 实测矿化段",
    )

    plot_lithology_pointcloud_3d(
        collar=collar,
        intervals=intervals,
        sample_interval=2.0,
        save_path=str(paths["lithology_pointcloud_3d"]),
        figsize=(16, 12),
        dpi=dpi,
        title="area3 岩体三维点云 — 按岩性着色",
    )

    ore_points, ore_values = build_ore_truth_points(collar, intervals)
    if len(ore_points) == 0:
        raise ValueError("矿区3没有可绘制的实测矿化段")
    plot_orebody_pointcloud_3d(
        sample_points=ore_points,
        sample_values=ore_values,
        prob_threshold=0.0,
        point_size_base=18,
        show_colorbar=False,
        save_path=str(paths["ore_pointcloud_truth"]),
        figsize=(16, 12),
        dpi=dpi,
        title=f"area3 矿体三维点云 — 实测矿化段 (n={n_ore_intervals})",
    )

    print(f"矿区3三维图件已保存至: {output_dir}")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=DRILLHOLE_PATH, help="钻孔编录 Excel 路径")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="图件输出目录")
    parser.add_argument("--dpi", type=int, default=150, help="原版 PNG 分辨率")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_area3_figures(args.input, args.output_dir, args.dpi)
