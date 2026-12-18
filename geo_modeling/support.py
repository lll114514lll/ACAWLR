"""fail-closed 支撑度判据。

隐式势场插值在点太少、共线、或展布过窄时会外推出无意义的面。这里把
"能不能建"变成一个显式的、可审计的判据，不达标的对象一律记录并跳过，
绝不静默出图。

判据口径与仓库官方的
``orebody_continuity.diagnose_observed_orebody_support(min_holes=3)`` 保持兼容：
官方要求 ``n_holes >= 3`` 且 ``xy_rank >= 2``，本模块默认把门槛抬到 4 个点。
"""

from __future__ import annotations

import numpy as np

from .config import (
    MAX_BBOX_ASPECT,
    MIN_HULL_AREA_RATIO,
    MIN_POINTS_TO_MODEL,
    MIN_XY_EXTENT_M,
    MIN_XY_RANK,
)
from .schema import SupportAssessment, SupportPolicy

DEFAULT_POLICY = SupportPolicy(
    min_points=MIN_POINTS_TO_MODEL,
    min_xy_rank=MIN_XY_RANK,
    min_xy_extent_m=MIN_XY_EXTENT_M,
    max_bbox_aspect=MAX_BBOX_ASPECT,
    min_hull_area_ratio=MIN_HULL_AREA_RATIO,
)


def _hull_area_ratio(xy: np.ndarray) -> float:
    """凸包面积 / bbox 面积；退化点集返回 0。"""
    from scipy.spatial import ConvexHull, QhullError

    span_x = float(xy[:, 0].ptp())
    span_y = float(xy[:, 1].ptp())
    bbox_area = span_x * span_y
    if bbox_area <= 0:
        return 0.0
    try:
        hull = ConvexHull(xy)
    except (QhullError, ValueError):
        return 0.0
    return float(hull.volume / bbox_area)  # 2-D 时 volume 即面积


def _delaunay_ok(xy: np.ndarray) -> bool:
    from scipy.spatial import Delaunay, QhullError

    try:
        Delaunay(xy)
    except (QhullError, ValueError):
        return False
    return True


def _nearest_neighbour_max(xy: np.ndarray) -> float:
    from scipy.spatial import distance_matrix

    if len(xy) < 2:
        return float("inf")
    distances = distance_matrix(xy, xy)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min(axis=1).max())


def assess_support(
    xy: np.ndarray,
    *,
    policy: SupportPolicy | None = None,
    thickness_m: np.ndarray | None = None,
) -> SupportAssessment:
    """评估一组 XY 支撑点能否支撑隐式地质建模。

    Args:
        xy: ``(N, 2)`` 支撑点平面坐标。
        policy: 门限；默认 ``DEFAULT_POLICY``。
        thickness_m: 可选，每个支撑点的矿体厚度，用于厚度下限判据。

    Returns:
        ``SupportAssessment``，``status`` 为 supported / minimal_support / unsupported。
    """
    policy = policy or DEFAULT_POLICY
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]

    reasons: list[str] = []
    n_points = int(len(xy))

    if n_points == 0:
        return SupportAssessment(
            status="unsupported",
            failure_reasons=("no_support_points",),
            metrics={"n_points": 0.0},
        )

    # 去重后的秩：共线/重合点在 3-D 隐式插值里定不出唯一平面。
    unique_xy = np.unique(np.round(xy, 6), axis=0)
    # 点数门限按**去重 XY** 计：同一孔的顶界点与底界点同 XY 堆叠，
    # 只增加垂向信息，不提供任何横向支撑。
    n_unique = int(len(unique_xy))
    if n_unique < policy.min_points:
        reasons.append("insufficient_points")

    rank = (int(np.linalg.matrix_rank(unique_xy - unique_xy.mean(axis=0)))
            if n_unique >= 2 else 0)
    if rank < policy.min_xy_rank:
        reasons.append("collinear_or_duplicate_xy")

    span_x = float(xy[:, 0].ptp())
    span_y = float(xy[:, 1].ptp())
    max_span = max(span_x, span_y)
    min_span = min(span_x, span_y)
    aspect = float(max_span / min_span) if min_span > 1e-9 else float("inf")

    if max_span < policy.min_xy_extent_m:
        reasons.append("xy_extent_below_minimum")
    if aspect > policy.max_bbox_aspect:
        reasons.append("bbox_aspect_too_large")

    hull_ratio = _hull_area_ratio(unique_xy) if n_unique >= 3 else 0.0
    if n_unique >= 3 and hull_ratio < policy.min_hull_area_ratio:
        reasons.append("degenerate_hull")

    delaunay = _delaunay_ok(unique_xy) if n_unique >= 3 else False
    if policy.require_delaunay and not delaunay:
        reasons.append("delaunay_failed")

    thickness_ok = True
    if thickness_m is not None:
        thickness = np.asarray(thickness_m, dtype=np.float64)
        thickness = thickness[np.isfinite(thickness)]
        if thickness.size and float(thickness.mean()) < policy.min_thickness_m:
            reasons.append("thickness_below_minimum")
            thickness_ok = False

    metrics = {
        "n_points": float(n_points),
        "n_unique_xy": float(n_unique),
        "xy_rank": float(rank),
        "span_x_m": span_x,
        "span_y_m": span_y,
        "bbox_aspect": aspect,
        "hull_area_ratio": hull_ratio,
        "delaunay_ok": float(delaunay),
        "max_nearest_neighbour_m": _nearest_neighbour_max(unique_xy),
    }

    if reasons:
        status = "unsupported"
    elif n_unique < policy.min_points + 2 or not thickness_ok:
        # 刚过线：可建模但打标，便于事后甄别低冗余度的结果。
        status = "minimal_support"
    else:
        status = "supported"

    return SupportAssessment(status=status, failure_reasons=tuple(reasons), metrics=metrics)


__all__ = ["DEFAULT_POLICY", "assess_support"]
