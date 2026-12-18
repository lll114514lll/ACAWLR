"""从体素体提取矿体的界面点（预测矿体，以及真值体素矿体）。

一个 XY 列上一个连通分量的最高体素中心与最低体素中心，分别作为该处的顶界点
与底界点。矿体的连通分量由仓库既有的
``voxel_diagnostics.build_prediction_orebody_components`` 给出——不重复实现
26 邻域连通、闭运算与高斯平滑。

阈值口径：``threshold`` 同时作为生产阈值与分量种子阈值，从而与 npz 里
``probability_binary``（生产阈值 0.30）一致，避免仓库默认的
自适应 ``component_threshold``（0.40~0.50）把矿体几何改变。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..voxel_diagnostics import build_prediction_orebody_components
from .config import DEFAULT_PRODUCTION_THRESHOLD
from .schema import InterfacePair, SupportPolicy
from .support import assess_support
from .voxel_grid import load_area_volume

PREDICTED_KIND = "predicted_component"
TRUTH_VOXEL_KIND = "observed_voxel_component"


def _column_interfaces(
    mask: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    z_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """把布尔体 ``(nz,ny,nx)`` 压成逐 XY 列的顶/底界面点。"""
    occupied = np.any(mask, axis=0)  # (ny, nx)
    iy, ix = np.nonzero(occupied)
    if not len(iy):
        return np.empty((0, 3)), np.empty((0, 3))

    iz_top = np.empty(len(iy), dtype=np.int64)
    iz_bottom = np.empty(len(iy), dtype=np.int64)
    for k, (j, i) in enumerate(zip(iy, ix)):
        column = np.nonzero(mask[:, j, i])[0]
        iz_bottom[k] = column.min()
        iz_top[k] = column.max()

    top_xyz = np.column_stack([x_coords[ix], y_coords[iy], z_coords[iz_top]])
    bottom_xyz = np.column_stack([x_coords[ix], y_coords[iy], z_coords[iz_bottom]])
    return top_xyz, bottom_xyz


def extract_component_interfaces(
    volume: np.ndarray,
    voxel_meta: dict,
    *,
    kind: str,
    key_prefix: str,
    label_prefix: str,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    domain_mask: np.ndarray | None = None,
    policy: SupportPolicy | None = None,
    min_component_voxels: int | None = None,
    include_unsupported: bool = False,
    component_labels: np.ndarray | None = None,
    extra_provenance: dict[str, Any] | None = None,
) -> tuple[list[InterfacePair], list[dict[str, Any]]]:
    """把体素体切成若干连通分量，每个分量产出一个 ``InterfacePair``。

    Args:
        volume: 矿化概率体 ``(nz, ny, nx)``。
        component_labels: 直接指定分量标签（如真值体素用简单的连通标记）；
            为 None 时按 ``threshold`` 走仓库的
            ``build_prediction_orebody_components``。
    """
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"volume 必须是 3 维，得到 {volume.shape}")
    spacing = np.asarray(voxel_meta["spacing"], dtype=np.float64)
    x_coords, y_coords, z_coords = (
        np.asarray(voxel_meta["x_coords"], dtype=np.float64),
        np.asarray(voxel_meta["y_coords"], dtype=np.float64),
        np.asarray(voxel_meta["z_coords"], dtype=np.float64),
    )

    component_table = None
    if component_labels is None:
        kwargs: dict[str, Any] = {
            "component_threshold": threshold,
            "geometry_mask": domain_mask,
            "connectivity": 26,
        }
        if min_component_voxels is not None:
            kwargs["min_component_voxels"] = int(min_component_voxels)
        result = build_prediction_orebody_components(volume, spacing, threshold, **kwargs)
        labels = np.asarray(result["retained_seed_labels"])
        component_table = result["component_table"]
        component_table = (
            component_table[component_table["retained"]]
            if component_table is not None and len(component_table) else component_table
        )
    else:
        labels = np.asarray(component_labels)

    pairs: list[InterfacePair] = []
    rows: list[dict[str, Any]] = []
    for component_id in np.unique(labels[labels > 0]):
        component_id = int(component_id)
        mask = labels == component_id
        top_xyz, bottom_xyz = _column_interfaces(mask, x_coords, y_coords, z_coords)
        key = f"{key_prefix}:C{component_id}"
        assessment = assess_support(
            np.vstack([top_xyz[:, :2], bottom_xyz[:, :2]]) if len(top_xyz) else np.empty((0, 2)),
            policy=policy,
            thickness_m=(top_xyz[:, 2] - bottom_xyz[:, 2]) if len(top_xyz) else None,
        )
        n_voxels = int(mask.sum())
        row: dict[str, Any] = {
            "kind": kind,
            "object_key": key,
            "component_id": component_id,
            "n_voxels": n_voxels,
            "volume_m3": float(n_voxels * np.prod(spacing)),
            "n_columns": int(len(top_xyz)),
            **assessment.to_dict(),
        }
        rows.append(row)
        if not len(top_xyz):
            continue
        if not assessment.modelable and not include_unsupported:
            continue

        provenance: dict[str, Any] = {
            "source": "voxel connected component",
            "threshold": float(threshold),
            "n_voxels": n_voxels,
        }
        if component_table is not None and len(component_table):
            match = component_table[component_table["original_component_id"] == component_id]
            if len(match):
                for field in ("prob_mean", "prob_max", "n_occupied_layers"):
                    if field in match.columns:
                        provenance[field] = float(match.iloc[0][field])
        if extra_provenance:
            provenance.update(extra_provenance)

        pairs.append(InterfacePair(
            kind=kind,
            object_key=key,
            display_name=f"{label_prefix} 分量{component_id}",
            top_xyz=top_xyz,
            bottom_xyz=bottom_xyz,
            support=assessment,
            provenance=provenance,
        ))

    return pairs, rows


def _resolve_domain(volume_info: dict) -> np.ndarray | None:
    """优先用推理域掩膜，其次验证掩膜；都没有则用有限值域。"""
    for key in ("inference_domain_mask", "valid_mask"):
        mask = volume_info.get(key)
        if mask is not None:
            return np.asarray(mask, dtype=bool)
    probability = volume_info.get("probability_raw")
    if probability is not None:
        return np.isfinite(np.asarray(probability))
    return None


def load_predicted_orebody_pairs(
    area_id: int,
    *,
    threshold: float = DEFAULT_PRODUCTION_THRESHOLD,
    policy: SupportPolicy | None = None,
    min_component_voxels: int | None = None,
    include_unsupported: bool = False,
    volume_info: dict | None = None,
) -> tuple[list[InterfacePair], list[dict[str, Any]]]:
    """某采区预测矿体的界面点（按 26 邻域连通分量逐个产出）。

    Raises:
        VoxelArtifactMissing: 该采区尚无体素产物（训练未完成时的正常情况）。
    """
    if volume_info is None:
        volume_info = load_area_volume(
            area_id,
            fields=("valid_mask", "probability_raw", "probability_binary",
                    "inference_domain_mask"),
        )
    voxel_meta = volume_info["voxel_meta"]
    probability = volume_info.get("probability_raw")
    if probability is None:
        raise ValueError(f"采区 {area_id} 的产物缺少 probability_raw，无法建预测矿体")

    return extract_component_interfaces(
        np.asarray(probability),
        voxel_meta,
        kind=PREDICTED_KIND,
        key_prefix=f"A{int(area_id)}:PRED",
        label_prefix=f"预测矿体 矿区{area_id}",
        threshold=threshold,
        domain_mask=_resolve_domain(volume_info),
        policy=policy,
        min_component_voxels=min_component_voxels,
        include_unsupported=include_unsupported,
        extra_provenance={"area_id": int(area_id)},
    )


def load_truth_voxel_pairs(
    area_id: int,
    *,
    mode: str = "merged",
    policy: SupportPolicy | None = None,
    min_component_voxels: int | None = None,
    include_unsupported: bool = False,
    volume_info: dict | None = None,
) -> tuple[list[InterfacePair], list[dict[str, Any]]]:
    """某采区真值体素（``target_observed_raw``）矿体的界面点。

    真值体本身就是布尔标签，直接做连通分量，不经概率阈值。

    Args:
        mode: ``'merged'``（默认）把全区真值体作为一个体——真值体素实际上
            是"每个见矿孔一列"的垂向串，按 26 邻域切分会得到几十个各占
            1 个 XY 列的分量，全部达不到隐式建模的横向支撑要求；
            ``'components'`` 则保留原始连通分量划分。
    """
    if mode not in ("merged", "components"):
        raise ValueError(f"mode 应为 'merged' 或 'components'，得到 {mode!r}")
    if volume_info is None:
        volume_info = load_area_volume(
            area_id, fields=("valid_mask", "target_observed_raw"),
        )
    target = volume_info.get("target_observed_raw")
    if target is None:
        return [], []
    voxel_meta = volume_info["voxel_meta"]
    valid = volume_info.get("valid_mask")
    mask = np.asarray(target).astype(bool)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    if not mask.any():
        return [], []

    from scipy import ndimage as ndi

    from ..voxel_diagnostics import connectivity_structure

    if mode == "merged":
        labels = mask.astype(np.int32)
    else:
        labels, _ = ndi.label(mask, structure=connectivity_structure(26))
    return extract_component_interfaces(
        mask.astype(np.float32),
        voxel_meta,
        kind=TRUTH_VOXEL_KIND,
        key_prefix=f"A{int(area_id)}:TRUTH",
        label_prefix=f"真值矿体 矿区{area_id}",
        policy=policy,
        min_component_voxels=min_component_voxels,
        include_unsupported=include_unsupported,
        component_labels=labels,
        extra_provenance={"area_id": int(area_id), "source": "target_observed_raw",
                          "mode": mode},
    )


__all__ = [
    "PREDICTED_KIND",
    "TRUTH_VOXEL_KIND",
    "extract_component_interfaces",
    "load_predicted_orebody_pairs",
    "load_truth_voxel_pairs",
]
