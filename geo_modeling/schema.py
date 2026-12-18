"""地质建模的中间数据结构。

命名约定（由 GemPy 语义决定，见 config.OVERBURDEN_ELEMENT 的注释）：
一个 series 的两个界面自上而下是 ``[overburden, orebody]``，
**目标实体是第二个元素**（其界面 = 目标体底板）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .config import OVERBURDEN_ELEMENT, ORE_ELEMENT


# ---------------------------------------------------------------- 支撑度

@dataclass(frozen=True)
class SupportPolicy:
    """隐式插值的稳健性门限；任一不满足即 fail-closed。"""

    min_points: int = 4
    min_xy_rank: int = 2
    min_xy_extent_m: float = 100.0
    max_bbox_aspect: float = 20.0
    min_hull_area_ratio: float = 0.05
    require_delaunay: bool = True
    min_thickness_m: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_points": self.min_points,
            "min_xy_rank": self.min_xy_rank,
            "min_xy_extent_m": self.min_xy_extent_m,
            "max_bbox_aspect": self.max_bbox_aspect,
            "min_hull_area_ratio": self.min_hull_area_ratio,
            "require_delaunay": self.require_delaunay,
            "min_thickness_m": self.min_thickness_m,
        }


@dataclass
class SupportAssessment:
    """一个待建对象的支撑度诊断结果。"""

    status: str  # 'supported' | 'minimal_support' | 'unsupported'
    failure_reasons: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def modelable(self) -> bool:
        return self.status in ("supported", "minimal_support")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "failure_reasons": list(self.failure_reasons),
            **{f"support_{k}": v for k, v in self.metrics.items()},
        }


def _json_safe(value: Any) -> Any:
    """把 numpy 标量/数组折成可 JSON 序列化的形式。"""
    if isinstance(value, np.ndarray):
        return {"__array__": True, "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


# ---------------------------------------------------------------- 待建对象

@dataclass
class InterfacePair:
    """一个待建地质体：上界面点 + 下界面点 + 支撑度。

    ``top_xyz`` / ``bottom_xyz`` 均为 ``(N, 3)`` 的绝对坐标（x, y, z 高程，米）。
    两个数组长度必须一致（每个 XY 支撑点贡献一个顶界点和一个底界点）。
    """

    kind: str  # 'observed_orebody' | 'predicted_component' | 'lithology_indicator'
    object_key: str
    display_name: str
    top_xyz: np.ndarray
    bottom_xyz: np.ndarray
    support: Optional[SupportAssessment] = None
    polygon_ring: Optional[np.ndarray] = None
    top_element: str = OVERBURDEN_ELEMENT
    bottom_element: str = ORE_ELEMENT
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.top_xyz = np.asarray(self.top_xyz, dtype=np.float64).reshape(-1, 3)
        self.bottom_xyz = np.asarray(self.bottom_xyz, dtype=np.float64).reshape(-1, 3)
        if self.polygon_ring is not None:
            self.polygon_ring = np.asarray(self.polygon_ring, dtype=np.float64).reshape(-1, 2)
        # 约定：顶界点在上、底界点在下；若数据给反了就地纠正而不是静默出错。
        swap = self.bottom_xyz[:, 2] > self.top_xyz[:, 2]
        if np.any(swap):
            top = self.top_xyz[swap].copy()
            self.top_xyz[swap] = self.bottom_xyz[swap]
            self.bottom_xyz[swap] = top

    @property
    def n_points(self) -> int:
        return int(self.top_xyz.shape[0])

    @property
    def series_name(self) -> str:
        """GemPy series 名；保证是合法标识符且全区唯一。"""
        safe = "".join(ch if ch.isalnum() else "_" for ch in self.object_key)
        return f"seq_{safe}"

    def xy(self) -> np.ndarray:
        """上下界面合并后的 XY 支撑点，用于支撑度与 extent 计算。"""
        return np.vstack([self.top_xyz[:, :2], self.bottom_xyz[:, :2]])

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        both = np.vstack([self.top_xyz, self.bottom_xyz])
        return both.min(axis=0), both.max(axis=0)

    def thickness_stats(self) -> dict[str, float]:
        thickness = self.top_xyz[:, 2] - self.bottom_xyz[:, 2]
        thickness = thickness[np.isfinite(thickness)]
        if not thickness.size:
            return {"thickness_mean_m": float("nan"), "thickness_min_m": float("nan")}
        return {
            "thickness_mean_m": float(np.mean(thickness)),
            "thickness_min_m": float(np.min(thickness)),
            "thickness_max_m": float(np.max(thickness)),
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "object_key": self.object_key,
            "display_name": self.display_name,
            "n_points": self.n_points,
            "series_name": self.series_name,
            "top_element": self.top_element,
            "bottom_element": self.bottom_element,
            **self.thickness_stats(),
        }
        if self.support is not None:
            out.update(self.support.to_dict())
        out.update({f"prov_{k}": v for k, v in self.provenance.items()})
        return out


# ---------------------------------------------------------------- 模型计划与结果

@dataclass
class LocalModelPlan:
    """一个局部 GemPy 模型的完整输入。"""

    pair: InterfacePair
    extent: list[float]
    sample_index: np.ndarray  # (N, 3) 的 iz, iy, ix，对应共享体素网格
    sample_xyz: np.ndarray  # (N, 3) 的体素中心坐标
    orientation: dict[str, Any]
    refinement: int
    object_code: int


@dataclass
class ModelOutcome:
    """一个局部模型的执行结果（成功或失败都记录）。"""

    object_key: str
    kind: str
    status: str  # 'computed' | 'skipped' | 'compute_failed'
    reason: str = ""
    n_points: int = 0
    n_sample_points: int = 0
    seconds: float = 0.0
    yield_voxels: int = 0
    orientation_source: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转成可 JSON 序列化的字典。

        ``details`` 里可能挂着体数据数组（如 DENSE 网格的地层块），
        直接 json.dump 会炸；这里把它们换成形状摘要，而不是让整份报告写不出去。
        """
        return {
            "object_key": self.object_key,
            "kind": self.kind,
            "status": self.status,
            "reason": self.reason,
            "n_points": self.n_points,
            "n_sample_points": self.n_sample_points,
            "seconds": round(self.seconds, 3),
            "yield_voxels": self.yield_voxels,
            "orientation_source": self.orientation_source,
            **{k: _json_safe(v) for k, v in self.details.items()},
        }


__all__ = [
    "SupportPolicy",
    "SupportAssessment",
    "InterfacePair",
    "LocalModelPlan",
    "ModelOutcome",
]
