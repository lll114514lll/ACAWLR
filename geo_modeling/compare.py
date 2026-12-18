"""逐体素对比指标。

GemPy 的结果被栅格化回 ACAWLR 自己的体素网格，所以这里的对比是逐体素的、
没有重采样误差：同一套体素中心，一边是 GemPy 的地层块，另一边是 ACAWLR 的
真值/预测体素。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .voxel_grid import nearest_voxel_index, z_tolerance_m


def confusion_counts(predicted: np.ndarray, truth: np.ndarray) -> dict[str, int]:
    """二值混淆计数；两输入按 ``!= 0`` 转成布尔。"""
    predicted = np.asarray(predicted).astype(bool)
    truth = np.asarray(truth).astype(bool)
    if predicted.shape != truth.shape:
        raise ValueError(f"形状不一致: {predicted.shape} vs {truth.shape}")
    return {
        "tp": int(np.count_nonzero(predicted & truth)),
        "fp": int(np.count_nonzero(predicted & ~truth)),
        "fn": int(np.count_nonzero(~predicted & truth)),
        "tn": int(np.count_nonzero(~predicted & ~truth)),
        "n_voxels": int(predicted.size),
    }


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binary_metrics(predicted: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    """由混淆计数导出的常用指标。"""
    counts = confusion_counts(predicted, truth)
    tp, fp, fn, tn = counts["tp"], counts["fp"], counts["fn"], counts["tn"]
    union = tp + fp + fn
    return {
        **counts,
        "precision": _safe_div(tp, tp + fp),
        "recall": _safe_div(tp, tp + fn),
        "f1": _safe_div(2 * tp, 2 * tp + fp + fn),
        "iou": _safe_div(tp, union),
        "dice": _safe_div(2 * tp, 2 * tp + fp + fn),
        "accuracy": _safe_div(tp + tn, tp + tn + fp + fn),
    }


def label_overlap_metrics(
    label_a: np.ndarray,
    label_b: np.ndarray,
    *,
    ignore: int = 0,
) -> list[dict[str, Any]]:
    """两组整数标签之间逐标签的 IoU / Dice 重叠表。"""
    label_a = np.asarray(label_a)
    label_b = np.asarray(label_b)
    if label_a.shape != label_b.shape:
        raise ValueError(f"形状不一致: {label_a.shape} vs {label_b.shape}")

    rows: list[dict[str, Any]] = []
    for value in np.unique(label_a):
        if int(value) == ignore:
            continue
        mask_a = label_a == value
        # 与之重叠最多的 b 标签即为配对
        best, best_overlap = None, 0
        for other in np.unique(label_b[mask_a]):
            if int(other) == ignore:
                continue
            overlap = int(np.count_nonzero(mask_a & (label_b == other)))
            if overlap > best_overlap:
                best, best_overlap = int(other), overlap
        if best is None:
            rows.append({
                "label_a": int(value), "label_b": None,
                "n_a": int(mask_a.sum()), "n_b": 0,
                "n_overlap": 0, "iou": 0.0, "dice": 0.0,
            })
            continue
        mask_b = label_b == best
        union = int(np.count_nonzero(mask_a | mask_b))
        rows.append({
            "label_a": int(value), "label_b": best,
            "n_a": int(mask_a.sum()), "n_b": int(mask_b.sum()),
            "n_overlap": best_overlap,
            "iou": _safe_div(best_overlap, union),
            "dice": _safe_div(2 * best_overlap, int(mask_a.sum()) + int(mask_b.sum())),
        })
    return rows


def volume_summary(volume: np.ndarray, voxel_meta: dict) -> dict[str, float]:
    """体素的体积统计（立方米）。"""
    spacing = np.asarray(voxel_meta["spacing"], dtype=np.float64)
    voxel_volume = float(np.prod(spacing))
    masked = np.asarray(volume) != 0
    return {
        "n_voxels": float(np.count_nonzero(masked)),
        "volume_m3": float(np.count_nonzero(masked) * voxel_volume),
        "voxel_volume_m3": voxel_volume,
    }


def interval_hit_rate(
    label_volume: np.ndarray,
    voxel_meta: dict,
    holes: "pd.DataFrame",
    *,
    tolerance_m: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """逐孔检验模型是否在孔位处命中观测矿化区间。

    这是地质建模对钻孔的标准验证方式，也是对体素 IoU 的必要补充：
    ``rasterize_observed_orebody_intersections`` 只在孔的单个体素列上打标记，
    而观测矿体厚度常只有 2~12 m、共享网格 dz 却是 5 m —— 拿这种稀疏"竖棒"
    与连续地质体算 IoU 会系统性偏低，不能反映模型好坏。

    两处必须按量化误差放开，否则会把模型判错：

    * 孔位映射到**最近**体素列（见 ``nearest_voxel_index``），而不是右侧第一列；
    * ``tolerance_m`` 默认一个 ``dz``：观测区间端点本身不落在体素中心上，
      4 m 厚的矿体可能整段落在两个 5 m 体素中心之间，容差为 0 时必然判 miss。

    Args:
        label_volume: 栅格化后的模型标签体 ``(nz, ny, nx)``。
        holes: 需含 ``x`` / ``y`` / ``top_z_m`` / ``bottom_z_m`` 列。
        tolerance_m: 垂向容差；None 表示取一个 ``dz``。

    Returns:
        ``(per_hole_rows, summary)``。
    """
    label_volume = np.asarray(label_volume)
    if label_volume.ndim != 3:
        raise ValueError(f"label_volume 必须是 3 维，得到 {label_volume.shape}")
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    nz, ny, nx = label_volume.shape
    if tolerance_m is None:
        tolerance_m = z_tolerance_m(voxel_meta)
    tolerance_m = float(tolerance_m)

    rows: list[dict[str, Any]] = []
    for _, hole in holes.iterrows():
        x = float(pd.to_numeric(pd.Series([hole.get("x")]), errors="coerce").iloc[0])
        y = float(pd.to_numeric(pd.Series([hole.get("y")]), errors="coerce").iloc[0])
        top = float(pd.to_numeric(pd.Series([hole.get("top_z_m")]), errors="coerce").iloc[0])
        bottom = float(pd.to_numeric(pd.Series([hole.get("bottom_z_m")]), errors="coerce").iloc[0])
        record: dict[str, Any] = {
            "hole_id": hole.get("hole_id_norm", hole.get("hole_id")),
            "x": x, "y": y, "top_z_m": top, "bottom_z_m": bottom,
        }
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(top) and np.isfinite(bottom)):
            record["status"] = "invalid_row"
            rows.append(record)
            continue

        ix = int(nearest_voxel_index(x_coords, np.array([x]))[0])
        iy = int(nearest_voxel_index(y_coords, np.array([y]))[0])
        record["column_offset_m"] = float(
            np.hypot(x_coords[ix] - x, y_coords[iy] - y))
        if not (0 <= ix < nx and 0 <= iy < ny):
            record["status"] = "outside_grid"
            rows.append(record)
            continue

        lo, hi = min(bottom, top) - tolerance_m, max(bottom, top) + tolerance_m
        in_band = (z_coords >= lo) & (z_coords <= hi)
        column = label_volume[:, iy, ix] != 0
        overlap = int(np.count_nonzero(column & in_band))
        record.update({
            "n_band_voxels": int(in_band.sum()),
            "n_hit_voxels": overlap,
            "status": "hit" if overlap > 0 else "miss",
        })
        rows.append(record)

    valid = [r for r in rows if r["status"] in ("hit", "miss")]
    n_hit = sum(1 for r in valid if r["status"] == "hit")
    summary = {
        "n_holes": len(valid),
        "n_hit": n_hit,
        "hit_rate": _safe_div(n_hit, len(valid)),
        "tolerance_m": float(tolerance_m),
    }
    return rows, summary


__all__ = [
    "confusion_counts",
    "binary_metrics",
    "label_overlap_metrics",
    "volume_summary",
    "interval_hit_rate",
]
