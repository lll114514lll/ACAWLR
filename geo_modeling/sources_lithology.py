"""真实钻井岩性：为 5 个岩性组各建一个"指示体"。

数据来源是 Sheet1 的岩性编录（1910 段 / 40 孔）。``rock_type`` 经
``data_utils._compress_lithology`` 压成 5 组，与 ``run_example.py`` 的特征工程
完全同口径（``run_example.py:298-307``）。

同一岩性组在同一孔里可能多次出现（互层），需要聚合：
  - ``dominant_run`` —— 取最厚的一段，避免跨夹层得到虚胖的包络（默认）
  - ``envelope``     —— 取该组在该孔的顶界与底界包络
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..data_utils import (
    VALID_LITHOLOGY_GROUPS,
    _compress_lithology,
    filter_allowed_lithologies,
)
from .config import (
    DEFAULT_LITH_AGGREGATION,
    LITH_AGGREGATION_DOMINANT_RUN,
    LITH_AGGREGATION_ENVELOPE,
    MIN_RUN_THICKNESS_M,
)
from .schema import InterfacePair, SupportPolicy
from .support import assess_support

LITHOLOGY_KIND = "lithology_indicator"

#: 固定顺序，保证输出可复现。按含砂/渗透性从高到低排列。
LITHOLOGY_GROUP_ORDER: tuple[str, ...] = (
    "砂岩类", "粉砂岩类", "泥岩类", "碳质泥岩", "炭",
)


def attach_lith_group(intervals: pd.DataFrame) -> pd.DataFrame:
    """给区间表加上 ``lith_group`` 列（与主流程同口径）。"""
    work = intervals.copy()
    work["lith_group"] = work["rock_type"].apply(_compress_lithology)
    try:
        work = filter_allowed_lithologies(work, group_col="lith_group", verbose=False)
    except Exception:  # noqa: BLE001 - 老版本签名差异时退回显式过滤
        work = work[work["lith_group"].isin(VALID_LITHOLOGY_GROUPS)].copy()
    return work[work["lith_group"].isin(VALID_LITHOLOGY_GROUPS)].copy()


def _aggregate_hole_runs(
    group: pd.DataFrame,
    *,
    aggregation: str,
    min_thickness_m: float,
) -> tuple[float, float] | None:
    """把一个孔内某岩性组的若干段聚合成一个 (top_z, bottom_z)。"""
    top = pd.to_numeric(group["z_top_absolute"], errors="coerce")
    bottom = pd.to_numeric(group["z_bottom_absolute"], errors="coerce")
    thickness = (top - bottom).abs()
    usable = np.isfinite(top.to_numpy(dtype=np.float64)) & np.isfinite(
        bottom.to_numpy(dtype=np.float64)) & (thickness.to_numpy(dtype=np.float64) >= min_thickness_m)
    if not usable.any():
        return None
    top, bottom = top[usable], bottom[usable]

    if aggregation == LITH_AGGREGATION_ENVELOPE:
        return float(top.max()), float(bottom.min())
    if aggregation != LITH_AGGREGATION_DOMINANT_RUN:
        raise ValueError(
            f"未知的聚合口径 {aggregation!r}；"
            f"应为 {LITH_AGGREGATION_DOMINANT_RUN!r} 或 {LITH_AGGREGATION_ENVELOPE!r}")
    thick = (top - bottom).abs()
    index = thick.idxmax()
    return float(top[index]), float(bottom[index])


def load_lithology_indicator_pairs(
    intervals: pd.DataFrame,
    *,
    area_ids: Iterable[int] | None = None,
    groups: Iterable[str] | None = None,
    aggregation: str = DEFAULT_LITH_AGGREGATION,
    min_thickness_m: float = MIN_RUN_THICKNESS_M,
    policy: SupportPolicy | None = None,
    include_unsupported: bool = False,
) -> tuple[list[InterfacePair], pd.DataFrame]:
    """为每个采区的每个岩性组产出一个指示体。

    Args:
        intervals: ``data_utils.read_drillhole_data`` + ``derive_interval_geometry``
            的结果（必须有 ``z_top_absolute`` / ``z_bottom_absolute``）。
        groups: 限定岩性组；None 表示全部 5 组。

    Returns:
        ``(pairs, support_table)``。
    """
    work = attach_lith_group(intervals)
    if "z_top_absolute" not in work.columns or "z_bottom_absolute" not in work.columns:
        raise ValueError("intervals 缺少 z_top_absolute/z_bottom_absolute，请先调 derive_interval_geometry")

    wanted_areas = None if area_ids is None else {int(a) for a in area_ids}
    wanted_groups = [g for g in LITHOLOGY_GROUP_ORDER if g in set(groups)] if groups \
        else list(LITHOLOGY_GROUP_ORDER)

    pairs: list[InterfacePair] = []
    rows: list[dict[str, Any]] = []
    for area_id, area_frame in work.groupby("mining_area", sort=True):
        area_id = int(area_id)
        if wanted_areas is not None and area_id not in wanted_areas:
            continue
        for lith_group in wanted_groups:
            subset = area_frame[area_frame["lith_group"] == lith_group]
            if subset.empty:
                continue

            tops: list[np.ndarray] = []
            bottoms: list[np.ndarray] = []
            n_runs = 0
            for _, hole in subset.groupby("hole_id", sort=True):
                n_runs += int(len(hole))
                aggregated = _aggregate_hole_runs(
                    hole, aggregation=aggregation, min_thickness_m=min_thickness_m)
                if aggregated is None:
                    continue
                top_z, bottom_z = aggregated
                x = float(pd.to_numeric(pd.Series([hole["x"].iloc[0]]), errors="coerce").iloc[0])
                y = float(pd.to_numeric(pd.Series([hole["y"].iloc[0]]), errors="coerce").iloc[0])
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                tops.append(np.array([x, y, top_z]))
                bottoms.append(np.array([x, y, bottom_z]))

            top_xyz = np.asarray(tops, dtype=np.float64).reshape(-1, 3)
            bottom_xyz = np.asarray(bottoms, dtype=np.float64).reshape(-1, 3)
            key = f"A{area_id}:LITH:{lith_group}"
            assessment = assess_support(
                np.vstack([top_xyz[:, :2], bottom_xyz[:, :2]]) if len(top_xyz) else np.empty((0, 2)),
                policy=policy,
                thickness_m=(top_xyz[:, 2] - bottom_xyz[:, 2]) if len(top_xyz) else None,
            )
            rows.append({
                "kind": LITHOLOGY_KIND,
                "object_key": key,
                "area_id": area_id,
                "lith_group": lith_group,
                "n_source_segments": int(len(subset)),
                "n_runs_in_area": n_runs,
                "n_holes_used": int(len(top_xyz)),
                "aggregation": aggregation,
                **assessment.to_dict(),
            })
            if not len(top_xyz):
                continue
            if not assessment.modelable and not include_unsupported:
                continue

            pairs.append(InterfacePair(
                kind=LITHOLOGY_KIND,
                object_key=key,
                display_name=f"岩性指示体 矿区{area_id} {lith_group}",
                top_xyz=top_xyz,
                bottom_xyz=bottom_xyz,
                support=assessment,
                provenance={
                    "source": "Sheet1 lithology intervals",
                    "lith_group": lith_group,
                    "aggregation": aggregation,
                    "n_source_segments": int(len(subset)),
                },
            ))

    return pairs, pd.DataFrame(rows)


__all__ = [
    "LITHOLOGY_KIND",
    "LITHOLOGY_GROUP_ORDER",
    "attach_lith_group",
    "load_lithology_indicator_pairs",
]
