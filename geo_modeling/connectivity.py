"""把真实矿体的连通情况引入预测矿体。

规则（用户 2026-10-08 指定）：用仓库既有的
``orebody_continuity.associate_observed_orebodies_to_components`` 关系表，
取**重叠体素最多**的真实矿体给**整个预测分量**打标；只重新分组，不切开几何。

**已知局限，必须随结果一起呈现**：``rasterize_observed_orebody_intersections``
只在每个孔的单个 50x50 m 列上打标记，area1 的观测栅格总共只有 77 个体素，
而单个预测分量有上千体素。因此 (真实矿体, 预测分量) 的重叠通常只有 1~4 个体素，
仓库的关系表把全部关系判为 ``possible_overmerge``。归属因此**由极少量体素决定**，
本模块把每个分量的重叠量、最高/次高比、是否平局都记录下来，供人判断可信度，
绝不把这种归属当成确定结论。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..orebody_continuity import (
    associate_observed_orebodies_to_components,
    rasterize_observed_orebody_intersections,
)
from ..voxel_diagnostics import build_prediction_orebody_components
from .config import DEFAULT_PRODUCTION_THRESHOLD

UNASSIGNED_LABEL = 0

#: 最高重叠 / 次高重叠 低于该值即认为归属接近抛硬币。
AMBIGUITY_RATIO = 1.5


def build_predicted_components(
    probability: np.ndarray,
    voxel_meta: dict,
    *,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    domain_mask: np.ndarray | None = None,
    connectivity: int = 26,
    min_component_voxels: int | None = None,
) -> np.ndarray:
    """预测矿体的 26 邻域连通分量标签。"""
    kwargs: dict[str, Any] = {
        "component_threshold": float(threshold),
        "geometry_mask": domain_mask,
        "connectivity": int(connectivity),
    }
    if min_component_voxels is not None:
        kwargs["min_component_voxels"] = int(min_component_voxels)
    result = build_prediction_orebody_components(
        np.asarray(probability, dtype=np.float32),
        np.asarray(voxel_meta["spacing"], dtype=np.float64),
        float(threshold), **kwargs)
    return np.asarray(result["retained_seed_labels"], dtype=np.int32)


def assign_components_to_orebodies(
    component_labels: np.ndarray,
    observed_raster: dict,
    voxel_meta: dict,
    *,
    area_id: int,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    connectivity: int = 26,
) -> tuple[np.ndarray, pd.DataFrame]:
    """按重叠最多的真实矿体给每个预测分量打标。

    Returns:
        ``(group_labels, assignment_table)``；``group_labels`` 与
        ``component_labels`` 同形，值为真实矿体的栅格编码（``observed_raster``
        的 ``code_to_key``），未归属为 0。``assignment_table`` 逐分量一行，
        含归属依据与可信度指标。
    """
    component_labels = np.asarray(component_labels, dtype=np.int32)
    relation = associate_observed_orebodies_to_components(
        observed_raster, component_labels, voxel_meta,
        area_id=area_id, threshold=threshold, connectivity=connectivity)

    code_to_key = dict(observed_raster.get("code_to_key") or {})
    group_labels = np.zeros_like(component_labels)

    rows: list[dict[str, Any]] = []
    component_ids = [int(c) for c in np.unique(component_labels) if c > 0]
    for component_id in component_ids:
        mask = component_labels == component_id
        n_voxels = int(mask.sum())
        record: dict[str, Any] = {
            "area_id": int(area_id),
            "component_id": component_id,
            "n_voxels": n_voxels,
        }
        if relation is None or relation.empty:
            record.update({"assigned_orebody_key": "", "assigned_code": 0,
                           "n_overlap_voxels": 0, "runner_up_overlap_voxels": 0,
                           "overlap_ratio": 0.0, "assignment_confidence": "no_relation",
                           "overlap_fraction_of_component": 0.0})
            rows.append(record)
            continue

        rows_for_component = relation[relation["component_id_local"] == component_id]
        if rows_for_component.empty:
            record.update({"assigned_orebody_key": "", "assigned_code": 0,
                           "n_overlap_voxels": 0, "runner_up_overlap_voxels": 0,
                           "overlap_ratio": 0.0, "assignment_confidence": "no_overlap",
                           "overlap_fraction_of_component": 0.0})
            rows.append(record)
            continue

        ordered = rows_for_component.sort_values("n_overlap_voxels", ascending=False)
        best = ordered.iloc[0]
        runner_up = int(ordered.iloc[1]["n_overlap_voxels"]) if len(ordered) > 1 else 0
        best_overlap = int(best["n_overlap_voxels"])
        ratio = (best_overlap / runner_up) if runner_up > 0 else float("inf")

        key = str(best["observed_orebody_key"])
        code = next((c for c, k in code_to_key.items() if k == key), 0)
        group_labels[mask] = int(code)

        record.update({
            "assigned_orebody_key": key,
            "assigned_code": int(code),
            "n_overlap_voxels": best_overlap,
            "runner_up_overlap_voxels": runner_up,
            "overlap_ratio": (None if ratio == float("inf") else round(float(ratio), 2)),
            "overlap_fraction_of_component": round(best_overlap / max(n_voxels, 1), 6),
            "n_observed_orebodies_touched": int(len(ordered)),
            "association_status": str(best.get("association_status", "")),
            # 归属由寥寥几个体素决定时，标成低可信度而不是含糊带过。
            "assignment_confidence": (
                "ambiguous" if ratio < AMBIGUITY_RATIO else "dominant"),
        })
        rows.append(record)

    return group_labels, pd.DataFrame(rows)


def apply_observed_connectivity(
    *,
    area_id: int,
    probability: np.ndarray,
    voxel_meta: dict,
    intersections: pd.DataFrame,
    domain_mask: np.ndarray | None = None,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    connectivity: int = 26,
    min_component_voxels: int | None = None,
) -> dict[str, Any]:
    """完整流程：预测分量 -> 观测矿体栅格 -> 关系表 -> 逐分量归属。

    Returns:
        ``{'component_labels', 'group_labels', 'observed_raster',
           'relation', 'assignment', 'summary'}``。
    """
    component_labels = build_predicted_components(
        probability, voxel_meta, threshold=threshold, domain_mask=domain_mask,
        connectivity=connectivity, min_component_voxels=min_component_voxels)

    observed_raster = rasterize_observed_orebody_intersections(intersections, voxel_meta)
    group_labels, assignment = assign_components_to_orebodies(
        component_labels, observed_raster, voxel_meta, area_id=area_id,
        threshold=threshold, connectivity=connectivity)

    total = int((component_labels > 0).sum())
    assigned = int(((group_labels > 0)).sum())
    ambiguous = (
        int((assignment["assignment_confidence"] == "ambiguous").sum())
        if len(assignment) else 0)
    summary = {
        "n_components": int(len(assignment)),
        "n_components_assigned": int((assignment["assigned_code"] > 0).sum()) if len(assignment) else 0,
        "n_components_ambiguous": ambiguous,
        "n_predicted_voxels": total,
        "n_voxels_assigned": assigned,
        "assigned_fraction": round(assigned / max(total, 1), 4),
        "observed_raster_voxels": int((np.asarray(observed_raster["labels"]) > 0).sum()),
        "caveat": (
            "观测矿体栅格只在每个孔的单个体素列上打标，逐分量归属由极少量重叠"
            "体素（常常 1~4 个）决定；overlap_ratio 低于 1.5 的分量标为 ambiguous。"),
    }
    return {
        "component_labels": component_labels,
        "group_labels": group_labels,
        "observed_raster": observed_raster,
        "relation": associate_observed_orebodies_to_components(
            observed_raster, component_labels, voxel_meta, area_id=area_id,
            threshold=threshold, connectivity=connectivity),
        "assignment": assignment,
        "summary": summary,
    }


__all__ = [
    "UNASSIGNED_LABEL",
    "AMBIGUITY_RATIO",
    "build_predicted_components",
    "assign_components_to_orebodies",
    "apply_observed_connectivity",
]
