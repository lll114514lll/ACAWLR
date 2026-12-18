"""GemPy 模型构建与求解（局部单矿体模型）。

只在这一层 import ``gempy``；包内其他模块都不依赖它。

关键语义（2026-10-08 实测确认，务必遵守）：

1. **元素名 = 该界面之上的地层体**。series ``[overburden, orebody]`` 中，
   目标实体是**第二个**元素，它的界面是目标体**底板**。
2. **一个 series 只有一个隐式标量场**，按层序叠加（ERODE）。先声明的 series
   其顶界面会外推到整个 extent，把后声明的矿体挤薄 —— 所以高程相近、
   平面上分离的矿体必须各自单独建模，这正是"局部多模型"方案的原因。
3. ``gp.set_custom_grid(geo.grid, xyz, reset=True)`` **内部已激活**自定义网格，
   不要再调 ``set_active_grid``（顺序反了会报 "Custom grid is active but not defined"）。
   结果在 ``sol.raw_arrays.custom``，形状 ``(N,)``。
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Any, Iterable, Sequence

import numpy as np

from .config import MAX_REFINEMENT, MAX_SURFACE_POINTS_PER_ELEMENT, OVERBURDEN_ELEMENT
from .extent import decimate_surface_points
from .orientations import orientation_rows
from .schema import InterfacePair, ModelOutcome


class GemPyUnavailable(RuntimeError):
    """未安装 gempy。"""


def require_gempy():
    """惰性导入 gempy；不可用时给出可执行的修复提示。"""
    try:
        import gempy as gp  # noqa: PLC0415 - 刻意延迟导入
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise GemPyUnavailable(
            "未安装 gempy。请运行: pip install gempy==2026.0.3"
        ) from exc
    return gp


def _surface_points_tables(gp, elements: dict[str, np.ndarray]):
    """把 ``{元素名: (N,3)}`` 拼成 ``SurfacePointsTable``。"""
    names: list[str] = []
    blocks: list[np.ndarray] = []
    for element_name, xyz in elements.items():
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        if not len(xyz):
            continue
        blocks.append(xyz)
        names.extend([element_name] * len(xyz))
    if not blocks:
        raise ValueError("没有任何界面点，无法建帧")
    points = np.vstack(blocks)
    return gp.data.SurfacePointsTable.from_arrays(
        x=points[:, 0], y=points[:, 1], z=points[:, 2], names=np.array(names),
    )


def element_id_map(geo) -> dict[str, int]:
    """元素名 -> ``raw_arrays.custom`` 里的地层 id（1 起，末位是隐式 basement）。"""
    mapping = {
        element.name: index + 1
        for index, element in enumerate(geo.structural_frame.structural_elements)
    }
    mapping.setdefault("basement", len(mapping) + 1)
    return mapping


def build_local_model(
    pair: InterfacePair,
    *,
    extent: Iterable[float],
    sample_xyz: np.ndarray,
    orientation: dict[str, Any],
    refinement: int = 2,
    max_surface_points: int = MAX_SURFACE_POINTS_PER_ELEMENT,
    dense_resolution: Sequence[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """建一个"上覆体 + 目标体"的局部 GemPy 模型并求解。

    Args:
        dense_resolution: 若给出 ``(nx, ny, nz)``，额外挂载一个 DENSE 网格。
            这样一次计算既拿到 ACAWLR 体素上的地层 id（算指标），
            又拿到 GemPy 的**连续标量场**（画精确等值面用）。
            DENSE 网格显著增加耗时，按需开启。

    Returns:
        ``(formation_ids, info)``；``formation_ids`` 是 ``(N,)`` 的地层 id，
        与 ``sample_xyz`` 行序一致。``info`` 含元素名到 id 的映射，
        供 ``rasterize_local_result`` 判定命中；开了 DENSE 时还含
        ``dense_block`` / ``dense_extent`` / ``dense_resolution``。
    """
    gp = require_gempy()
    from gempy.core.data.grid import Grid  # noqa: PLC0415

    extent = [float(v) for v in extent]
    if len(extent) != 6:
        raise ValueError(f"extent 必须是 6 个数，得到 {len(extent)}")

    top = decimate_surface_points(pair.top_xyz, max_points=max_surface_points)
    bottom = decimate_surface_points(pair.bottom_xyz, max_points=max_surface_points)

    # 元素名 = 该界面之上的体：第一个元素的上覆体，第二个才是目标体。
    elements = {pair.top_element: top, pair.bottom_element: bottom}
    surface_points = _surface_points_tables(gp, elements)

    rows = orientation_rows(
        [pair.top_element, pair.bottom_element],
        orientation,
        anchor_xyz={pair.top_element: top, pair.bottom_element: bottom},
    )
    orientations = gp.data.OrientationsTable.from_arrays(
        x=np.asarray(rows["x"]), y=np.asarray(rows["y"]), z=np.asarray(rows["z"]),
        G_x=np.asarray(rows["G_x"]), G_y=np.asarray(rows["G_y"]), G_z=np.asarray(rows["G_z"]),
        names=np.array(rows["names"]),
    )

    # DENSE 网格的分辨率必须在 create_geomodel 时就定下来：事后 set_active_grid
    # 只是把已存在的 dense grid 置为激活，改不了它的分辨率。
    dense = list(dense_resolution) if dense_resolution is not None else None
    if dense is not None and (len(dense) != 3 or min(dense) < 2):
        raise ValueError(f"dense_resolution 必须是三个 >=2 的整数，得到 {dense}")

    frame = gp.data.StructuralFrame.from_data_tables(surface_points, orientations)
    geo = gp.create_geomodel(
        project_name=f"acawlr_{pair.series_name}",
        extent=extent,
        resolution=dense if dense is not None else [32, 32, 32],
        refinement=int(min(refinement, MAX_REFINEMENT)),
        structural_frame=frame,
    )
    # dict 键序即 series 次序；单一 series 内元素顺序决定带的上下关系。
    gp.map_stack_to_surfaces(
        geo, {pair.series_name: [pair.top_element, pair.bottom_element]},
    )

    ids = element_id_map(geo)
    target_ids = {ids[pair.bottom_element]}

    sample_xyz = np.asarray(sample_xyz, dtype=np.float64).reshape(-1, 3)
    gp.set_custom_grid(geo.grid, sample_xyz, reset=True)
    if dense is not None:
        # set_custom_grid 已把 CUSTOM 置为激活；这里叠加 DENSE 而不是重置。
        gp.set_active_grid(geo.grid, grid_type=[Grid.GridTypes.DENSE])
    # gempy 每个模型都会往 stdout 打后端/网格信息，批量建模时刷屏且无信息量。
    with contextlib.redirect_stdout(io.StringIO()):
        solution = gp.compute_model(geo)
    # 引擎在界面附近的点会返回 1.999999999999417 / 2.049... 这类带浮点噪声的
    # 地层 id，先归整成概念上的整数再做命中判定，否则精确比对会漏点。
    formation_ids = np.rint(
        np.asarray(solution.raw_arrays.custom).reshape(-1)).astype(np.int32)

    info = {
        "element_ids": ids,
        "target_element_ids": sorted(target_ids),
        "n_surface_points": int(len(top) + len(bottom)),
        "extent": extent,
    }
    if dense is not None:
        nx, ny, nz = dense
        dense_block = np.rint(
            np.asarray(solution.raw_arrays.lith_block)).astype(np.int32)
        info["dense_resolution"] = dense
        info["dense_extent"] = extent
        info["dense_block"] = dense_block.reshape(nx, ny, nz).transpose(2, 1, 0)
    return formation_ids, info


def run_local_model(
    pair: InterfacePair,
    *,
    extent: Iterable[float],
    sample_index: np.ndarray,
    sample_xyz: np.ndarray,
    orientation: dict[str, Any],
    refinement: int = 2,
    dense_resolution: Sequence[int] | None = None,
) -> tuple[np.ndarray | None, ModelOutcome]:
    """``build_local_model`` 的带异常兜底包装：单个对象的失败不拖垮整批。"""
    outcome = ModelOutcome(
        object_key=pair.object_key,
        kind=pair.kind,
        status="skipped",
        n_points=pair.n_points,
        n_sample_points=int(len(sample_xyz)),
        orientation_source=str(orientation.get("source", "")),
    )
    started = time.perf_counter()
    try:
        formation_ids, info = build_local_model(
            pair, extent=extent, sample_xyz=sample_xyz,
            orientation=orientation, refinement=refinement,
            dense_resolution=dense_resolution,
        )
    except Exception as exc:  # noqa: BLE001 - 引擎在退化配置下会抛各种异常
        outcome.status = "compute_failed"
        outcome.reason = f"{type(exc).__name__}: {exc}"
        outcome.seconds = time.perf_counter() - started
        return None, outcome

    outcome.status = "computed"
    outcome.seconds = time.perf_counter() - started
    outcome.details.update(info)
    target_ids = set(info["target_element_ids"])
    outcome.yield_voxels = int(np.isin(formation_ids, sorted(target_ids)).sum())
    return formation_ids, outcome


def dense_voxel_meta(info: dict) -> dict | None:
    """把 ``build_local_model`` 回来的 DENSE 块包装成体素网格元数据。

    这样它可以直接喂给 ``figures.voxel_boundary_quads`` 复用同一套渲染——
    DENSE 网格比 ACAWLR 的 50x50x5 m 细得多，画出来的形状细腻得多，
    而且**依然没有任何阈值或平滑参数**。
    """
    block = info.get("dense_block")
    if block is None:
        return None
    nx, ny, nz = info["dense_resolution"]
    x0, x1, y0, y1, z0, z1 = info["dense_extent"]
    dx, dy, dz = (x1 - x0) / nx, (y1 - y0) / ny, (z1 - z0) / nz
    return {
        "shape": (nz, ny, nx),
        "spacing": np.array([dx, dy, dz], dtype=np.float64),
        "origin": np.array([x0, y0, z0], dtype=np.float64),
        "x_coords": x0 + dx * (np.arange(nx) + 0.5),
        "y_coords": y0 + dy * (np.arange(ny) + 0.5),
        "z_coords": z0 + dz * (np.arange(nz) + 0.5),
        "synthetic": True,
        "source": "gempy_dense_grid",
    }


def basement_element() -> str:
    return "basement"


__all__ = [
    "GemPyUnavailable",
    "require_gempy",
    "element_id_map",
    "build_local_model",
    "run_local_model",
    "dense_voxel_meta",
    "basement_element",
    "OVERBURDEN_ELEMENT",
]
