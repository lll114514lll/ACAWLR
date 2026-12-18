"""真实矿体：从源工作簿的矿体区间生成 GemPy 界面点。

数据来源：``grade_data.load_grade_data`` 读出的 ``intersections``，即
Sheet10（矿区1）/ Sheet11（矿区2）的矿体区间 —— 这正是用户设定的**矿体连续性**：
``orebody_id`` 表示"跨孔、跨高程的同一矿体"，因此每个 ``(area_id, orebody_id)``
就是一个独立的待建地质体。

每孔在该矿体上贡献一个顶界点和一个底界点。同一孔有多个不一致区间时，
复用仓库官方的 ``_collapse_hole_intersections`` 做 fail-closed 剔除，
保持与 ``diagnose_observed_orebody_support`` 完全一致的口径。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..data_utils import DRILLHOLE_PATH, derive_interval_geometry, read_drillhole_data
from ..grade_data import load_grade_data
from ..orebody_continuity import (
    _collapse_hole_intersections,
    diagnose_observed_orebody_support,
    observed_orebody_key,
)
from .config import OFFICIAL_MIN_HOLES
from .schema import InterfacePair, SupportPolicy
from .support import assess_support

OBSERVED_KIND = "observed_orebody"


def load_drillhole_frames(
    workbook_path: str | Path = DRILLHOLE_PATH,
) -> tuple[pd.DataFrame, dict]:
    """读取 Sheet1 区间表（含派生几何）与品位/矿体分支。

    Returns:
        ``(intervals, grade_data)``；``intervals`` 带 ``z_top_absolute`` 等派生列，
        ``grade_data`` 是 ``load_grade_data`` 的返回字典。
    """
    intervals = read_drillhole_data(str(workbook_path))
    intervals = derive_interval_geometry(intervals)
    grade = load_grade_data(str(workbook_path), intervals)
    return intervals, grade


def observed_support_table(grade_data: dict, *, min_holes: int = OFFICIAL_MIN_HOLES) -> pd.DataFrame:
    """官方口径的观测矿体支撑度诊断表。"""
    return diagnose_observed_orebody_support(
        grade_data.get("intersections"), grade_data.get("polygons"), min_holes=min_holes,
    )


def _orebody_polygon_ring(polygons: Iterable[dict], area_id: int, orebody_id: int) -> np.ndarray | None:
    """该矿体全部权威块多边形的顶点并集（仅用于 extent 取包围盒）。"""
    rings = [
        np.asarray(poly["vertices"], dtype=np.float64)
        for poly in polygons or []
        if int(poly.get("area_id", -1)) == int(area_id)
        and int(poly.get("orebody_id", -1)) == int(orebody_id)
    ]
    rings = [r for r in rings if r.size]
    return np.vstack(rings) if rings else None


def _collapsed_interface_points(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """把某矿体的孔区间塌缩成每孔一顶一底，返回 ``(top_xyz, bottom_xyz, ambiguous)``。"""
    collapsed, ambiguous = _collapse_hole_intersections(group)
    if collapsed is None or len(collapsed) == 0:
        return np.empty((0, 3)), np.empty((0, 3)), ambiguous

    frame = collapsed[["x", "y", "top_z_m", "bottom_z_m"]].apply(
        pd.to_numeric, errors="coerce")
    finite = np.isfinite(frame.to_numpy(dtype=np.float64)).all(axis=1)
    frame = frame[finite]
    if frame.empty:
        return np.empty((0, 3)), np.empty((0, 3)), ambiguous

    top_xyz = frame[["x", "y", "top_z_m"]].to_numpy(dtype=np.float64)
    bottom_xyz = frame[["x", "y", "bottom_z_m"]].to_numpy(dtype=np.float64)
    return top_xyz, bottom_xyz, ambiguous


def load_observed_orebody_pairs(
    *,
    grade_data: dict | None = None,
    workbook_path: str | Path = DRILLHOLE_PATH,
    area_ids: Iterable[int] | None = None,
    policy: SupportPolicy | None = None,
    include_unsupported: bool = False,
) -> tuple[list[InterfacePair], pd.DataFrame]:
    """按 ``(area_id, orebody_id)`` 生成真实矿体的界面点。

    Args:
        grade_data: 已载入的品位分支；为 None 时自行调用 ``load_drillhole_frames``。
        area_ids: 限定采区；None 表示全部。
        include_unsupported: 为 True 时连支撑度不达标的对象也返回
            （带 ``support.status == 'unsupported'``，由调用方决定是否建模）。

    Returns:
        ``(pairs, support_table)``。``support_table`` 逐对象一行，
        含官方诊断与本模块判据，可直接导出 CSV。
    """
    if grade_data is None:
        _, grade_data = load_drillhole_frames(workbook_path)

    intersections = grade_data.get("intersections")
    polygons = grade_data.get("polygons") or []
    if intersections is None or len(intersections) == 0:
        return [], pd.DataFrame()

    official = observed_support_table(grade_data)
    official_by_key = (
        {row["observed_orebody_key"]: row for _, row in official.iterrows()}
        if len(official) else {}
    )

    valid = intersections[intersections["qc_status"].astype(str).eq("valid")]
    wanted = None if area_ids is None else {int(a) for a in area_ids}

    pairs: list[InterfacePair] = []
    rows: list[dict[str, Any]] = []
    for (area, orebody), group in valid.groupby(["area_id", "orebody_id"], sort=True):
        area, orebody = int(area), int(orebody)
        if wanted is not None and area not in wanted:
            continue

        key = observed_orebody_key(area, orebody)
        top_xyz, bottom_xyz, ambiguous = _collapsed_interface_points(group)
        assessment = assess_support(
            np.vstack([top_xyz[:, :2], bottom_xyz[:, :2]]) if len(top_xyz) else np.empty((0, 2)),
            policy=policy,
            thickness_m=(top_xyz[:, 2] - bottom_xyz[:, 2]) if len(top_xyz) else None,
        )
        official_row = official_by_key.get(key)

        row: dict[str, Any] = {
            "kind": OBSERVED_KIND,
            "object_key": key,
            "area_id": area,
            "orebody_id": orebody,
            "n_source_rows": int(len(group)),
            "n_holes_used": int(len(top_xyz)),
            "n_ambiguous_holes": int(len(ambiguous)),
            "ambiguous_holes": ";".join(ambiguous),
            "n_polygons": int(sum(
                1 for p in polygons
                if int(p.get("area_id", -1)) == area and int(p.get("orebody_id", -1)) == orebody)),
            "official_status": (str(official_row["status"]) if official_row is not None else ""),
            "official_failure_reason": (
                str(official_row["failure_reason"]) if official_row is not None else ""),
            **assessment.to_dict(),
        }
        rows.append(row)

        if not len(top_xyz):
            continue
        if not assessment.modelable and not include_unsupported:
            continue

        pairs.append(InterfacePair(
            kind=OBSERVED_KIND,
            object_key=key,
            display_name=f"真实矿体 矿区{area} #{orebody}",
            top_xyz=top_xyz,
            bottom_xyz=bottom_xyz,
            support=assessment,
            polygon_ring=_orebody_polygon_ring(polygons, area, orebody),
            provenance={
                "source": "Sheet10/Sheet11 orebody intervals",
                "source_sheet": str(group["source_sheet"].iloc[0]) if "source_sheet" in group else "",
                "grade_pct_mean": float(pd.to_numeric(group["grade_pct"], errors="coerce").mean()),
                "ambiguous_holes": ";".join(ambiguous),
                "official_status": row["official_status"],
            },
        ))

    return pairs, pd.DataFrame(rows)


__all__ = [
    "OBSERVED_KIND",
    "load_drillhole_frames",
    "observed_support_table",
    "load_observed_orebody_pairs",
]
