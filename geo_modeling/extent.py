"""局部 extent、采样网格与回栅格化。

这里承担计划里的头号性能闸门：**绝不能把全 npz 体素网格喂给 GemPy**。
area1 单个采区就是 637k 个体素中心，实测直接超时；本模块保证每个模型送进
GemPy 的 custom grid 点数不超过 ``MAX_CUSTOM_GRID_POINTS``。

回栅格化不走插值：直接把共享体素中心当作 GemPy 的采样点，拿回每个体素上的
地层 id，因此对比是逐体素的、无重采样误差。
"""

from __future__ import annotations

import numpy as np

from .config import (
    MAX_CUSTOM_GRID_POINTS,
    MIN_XY_MARGIN_M,
    MIN_Z_MARGIN_M,
    XY_MARGIN_FACTOR,
    Z_MARGIN_FACTOR,
)
from .voxel_grid import nearest_voxel_index


def plan_local_extent(
    top_xyz: np.ndarray,
    bottom_xyz: np.ndarray,
    *,
    polygon_ring: np.ndarray | None = None,
    default_z_span_m: float = 200.0,
) -> dict:
    """按目标体 bbox + 边距给出局部模型的 extent。

    边距是必须的：局部模型只用该对象自己的点，边界处标量场会外推，
    留出余量可让外推发生在目标体之外。
    """
    top = np.asarray(top_xyz, dtype=np.float64).reshape(-1, 3)
    bottom = np.asarray(bottom_xyz, dtype=np.float64).reshape(-1, 3)
    both = np.vstack([top, bottom])
    bbox_min = both.min(axis=0)
    bbox_max = both.max(axis=0)

    if polygon_ring is not None and np.asarray(polygon_ring).size:
        ring = np.asarray(polygon_ring, dtype=np.float64).reshape(-1, 2)
        bbox_min[:2] = np.minimum(bbox_min[:2], ring.min(axis=0))
        bbox_max[:2] = np.maximum(bbox_max[:2], ring.max(axis=0))

    span = bbox_max - bbox_min
    xy_margin = max(MIN_XY_MARGIN_M, XY_MARGIN_FACTOR * float(max(span[0], span[1])))
    z_span = float(span[2]) if span[2] > 0 else float(default_z_span_m)
    z_margin = max(MIN_Z_MARGIN_M, Z_MARGIN_FACTOR * z_span)

    extent = [
        float(bbox_min[0] - xy_margin), float(bbox_max[0] + xy_margin),
        float(bbox_min[1] - xy_margin), float(bbox_max[1] + xy_margin),
        float(bbox_min[2] - z_margin), float(bbox_max[2] + z_margin),
    ]
    return {
        "extent": extent,
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "xy_margin_m": float(xy_margin),
        "z_margin_m": float(z_margin),
    }


def _index_slice(coords: np.ndarray, low: float, high: float) -> tuple[int, int]:
    """返回 ``coords`` 中落在 [low, high] 的半开索引区间。"""
    start = int(np.searchsorted(coords, low, side="left"))
    stop = int(np.searchsorted(coords, high, side="right"))
    return start, max(start, stop)


def select_sample_points(
    voxel_meta: dict,
    extent: list[float] | tuple[float, ...],
    *,
    max_points: int = MAX_CUSTOM_GRID_POINTS,
    required_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """取 extent 内共享体素中心的一个（必要时抽稀到上限的）子集。

    两条硬规则，都来自实测踩过的坑：

    1. **Z 方向永不抽稀**。观测矿体常只有 2~12 m 厚，而共享网格 dz 就是 5 m；
       一旦把 z 按步长抽稀，薄矿体会整层漏掉。
    2. **``required_xy`` 所指的体素列必须完整包含**（通常传该对象的钻孔/支撑点
       XY）。50 m 的网格列未必落在孔位上，不强制包含的话，回栅格化后孔位处
       没有采样点，"模型是否穿过钻孔观测区间"这个验证就无从谈起。

    Returns:
        ``(sample_xyz, sample_index, stats)``；``sample_xyz`` 为 ``(N,3)`` 世界坐标，
        ``sample_index`` 为 ``(N,3)`` 的 ``(iz, iy, ix)``，行序一一对应。
        ``stats`` 记录是否发生抽稀及各项点数，供报告如实呈现。
    """
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    ex0, ex1, ey0, ey1, ez0, ez1 = (float(v) for v in extent)

    ix0, ix1 = _index_slice(x_coords, ex0, ex1)
    iy0, iy1 = _index_slice(y_coords, ey0, ey1)
    iz0, iz1 = _index_slice(z_coords, ez0, ez1)
    nx, ny, nz = ix1 - ix0, iy1 - iy0, iz1 - iz0
    stats: dict[str, float] = {"nz": float(nz), "stride_xy": 1.0, "decimated": 0.0}
    if nx <= 0 or ny <= 0 or nz <= 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), stats

    # 必含列：把 required_xy 映射到**最近的**网格列，再按 (iy, ix) 去重。
    # 必须与 compare.interval_hit_rate 用同一套映射，否则强制包含的列与
    # 验证读取的列会对不上。
    required_pairs = np.empty((0, 2), dtype=np.int64)
    if required_xy is not None and len(np.asarray(required_xy)):
        required = np.asarray(required_xy, dtype=np.float64).reshape(-1, 2)
        rix = nearest_voxel_index(x_coords, required[:, 0])
        riy = nearest_voxel_index(y_coords, required[:, 1])
        keep = ((rix >= ix0) & (rix < ix1) & (riy >= iy0) & (riy < iy1))
        if keep.any():
            required_pairs = np.unique(
                np.column_stack([riy[keep], rix[keep]]), axis=0)
    required_points = int(len(required_pairs) * nz)
    stats["n_required_columns"] = float(len(required_pairs))
    stats["n_required_points"] = float(required_points)

    # XY 步长：在给必含列留出预算后，让格点总数不超过上限。
    base_budget = max(1, int(max_points) - required_points)
    stride = 1
    while (nx // stride + 1) * (ny // stride + 1) * nz > base_budget:
        stride += 1
    stats["stride_xy"] = float(stride)
    stats["decimated"] = float(stride > 1)

    ixs = np.arange(ix0, ix1, stride)
    iys = np.arange(iy0, iy1, stride)
    base_ix, base_iy = np.meshgrid(ixs, iys, indexing="ij")
    cols_ix = base_ix.ravel()
    cols_iy = base_iy.ravel()

    if len(required_pairs):
        # 必含列整列加入：每列贡献完整的 z 采样。
        cols_ix = np.concatenate([cols_ix, required_pairs[:, 1]])
        cols_iy = np.concatenate([cols_iy, required_pairs[:, 0]])

    # 每个 (iy, ix) 列展开成 nz 个 z 采样，三个数组必须严格同长。
    grid_ix = np.repeat(cols_ix, nz)
    grid_iy = np.repeat(cols_iy, nz)
    grid_iz = np.tile(np.arange(iz0, iz1), len(cols_ix))

    order = np.lexsort((grid_ix, grid_iy, grid_iz))
    grid_iz, grid_iy, grid_ix = grid_iz[order], grid_iy[order], grid_ix[order]
    unique_index = np.column_stack([grid_iz, grid_iy, grid_ix])
    _, first = np.unique(unique_index, axis=0, return_index=True)
    unique_index = unique_index[np.sort(first)]

    sample_xyz = np.column_stack([
        x_coords[unique_index[:, 2]],
        y_coords[unique_index[:, 1]],
        z_coords[unique_index[:, 0]],
    ])
    stats["n_points"] = float(len(unique_index))
    return sample_xyz, unique_index, stats


def decimate_surface_points(
    xyz: np.ndarray,
    *,
    max_points: int,
    seed: int = 0,
) -> np.ndarray:
    """均匀抽稀界面点，避免单个元素点数过多拖慢插值。"""
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    if len(xyz) <= max_points:
        return xyz
    order = np.argsort(np.lexsort((xyz[:, 1], xyz[:, 0])))
    picks = np.linspace(0, len(order) - 1, max_points).round().astype(int)
    return xyz[order[picks]]


def rasterize_local_result(
    formation_ids: np.ndarray,
    sample_index: np.ndarray,
    *,
    shared_shape: tuple[int, int, int],
    target_element_ids: set[int] | frozenset[int],
    object_code: int,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """把局部模型的自定义网格结果写回共享体素网格。

    Args:
        formation_ids: ``sol.raw_arrays.custom``，``(N,)`` 地层 id。
        sample_index: ``select_sample_points`` 的 ``(N,3)`` ``(iz,iy,ix)``。
        shared_shape: 共享体素网格 ``(nz, ny, nx)``。
        target_element_ids: 判定为"目标体"的 GemPy 元素 id 集合。
        object_code: 命中时写入的编码（通常是该对象的序号，>=1）。
        out: 可选，累积用的输出数组；为 None 时新建。

    Returns:
        写入后的标签体，未命中的体素保持原值（新建时为 0）。
    """
    label = out if out is not None else np.zeros(shared_shape, dtype=np.int32)
    formation_ids = np.asarray(formation_ids).reshape(-1)
    sample_index = np.asarray(sample_index, dtype=np.int64).reshape(-1, 3)
    if formation_ids.shape[0] != sample_index.shape[0]:
        raise ValueError(
            f"formation_ids 与 sample_index 长度不一致: "
            f"{formation_ids.shape[0]} vs {sample_index.shape[0]}")

    hits = np.isin(formation_ids, np.asarray(sorted(target_element_ids)))
    if not np.any(hits):
        return label
    idx = sample_index[hits]
    label[idx[:, 0], idx[:, 1], idx[:, 2]] = np.int32(object_code)
    return label


__all__ = [
    "plan_local_extent",
    "select_sample_points",
    "decimate_surface_points",
    "rasterize_local_result",
]
