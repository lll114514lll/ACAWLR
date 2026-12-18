"""GemPy 建模结果成图。

渲染方式刻意不用等值面：矿体常只有 1~2 个体素厚，``gaussian_filter`` 平滑后
峰值会掉到 0.5 以下，只能把 ``level`` 压得很低，几何随之被放大——那是把渲染
参数伪装成地质结论。这里**直接渲染体素块的暴露面**：几何精确、无膨胀，
体素分辨率作为已知量写进图注。

配色沿用仓库既有的
``visual.style``（主题/中文字体/保存）与 ``visual.drillhole_3d_viz`` 的岩性色。
三个分类色取自经过 all-pairs 色盲校验的固定槽位：真实矿体（暖）↔ 预测矿体
（冷）互为对照，真值体素为第三参照。
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .voxel_grid import nearest_voxel_index
from ..visual.style import (
    THEME,
    apply_acawlr_style,
    displayed_vertical_box_aspect,
    format_axes_utm,
    save_figure,
    style_3d_axes,
)

#: 分类取色：固定槽位，不随对象数量变化（颜色跟随实体，不跟随序号）。
COLOR_ORE_TRUE = "#eb6834"      # 真实矿体（钻孔矿体区间）
COLOR_ORE_PRED = "#2a78d6"      # 预测矿体（体素连通分量）
COLOR_TRUTH_VOXEL = "#1baf7a"   # 真值体素
COLOR_LITH_FALLBACK = "#95a5a6"

#: 每个网格最多几列。
MAX_GRID_COLUMNS = 4


# ---------------------------------------------------------------- 体素表面


def voxel_boundary_quads(mask: np.ndarray, voxel_meta: dict) -> np.ndarray:
    """返回布尔体全部暴露面的四边形角点，形状 ``(N, 4, 3)``。

    与等值面不同，这里不引入任何阈值：面只出现在"体内体素与体外体素之间"，
    所以几何与体素块严格一致。
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError(f"mask 必须是 3 维，得到 {mask.shape}")
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    dx, dy, dz = (float(v) for v in np.asarray(voxel_meta["spacing"], dtype=np.float64))

    quads: list[np.ndarray] = []
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
        shifted = np.roll(mask, -sign, axis=axis)
        interior = [slice(None)] * 3
        # 边缘体素在该方向上没有邻居，按"暴露"处理。
        interior[axis] = slice(0, -1) if sign > 0 else slice(1, None)
        exposed = np.zeros_like(mask)
        exposed[tuple(interior)] = mask[tuple(interior)] & ~shifted[tuple(interior)]
        if not exposed.any():
            continue

        iz, iy, ix = np.nonzero(exposed)
        x0, x1 = x_coords[ix] - dx / 2, x_coords[ix] + dx / 2
        y0, y1 = y_coords[iy] - dy / 2, y_coords[iy] + dy / 2
        z0, z1 = z_coords[iz] - dz / 2, z_coords[iz] + dz / 2

        if axis == 0:
            plane = z1 if sign > 0 else z0
            corners = [(x0, y0, plane), (x1, y0, plane), (x1, y1, plane), (x0, y1, plane)]
        elif axis == 1:
            plane = y1 if sign > 0 else y0
            corners = [(x0, plane, z0), (x1, plane, z0), (x1, plane, z1), (x0, plane, z1)]
        else:
            plane = x1 if sign > 0 else x0
            corners = [(plane, y0, z0), (plane, y1, z0), (plane, y1, z1), (plane, y0, z1)]
        quads.append(np.stack([np.column_stack(c) for c in corners], axis=1))

    if not quads:
        return np.empty((0, 4, 3), dtype=np.float64)
    return np.concatenate(quads, axis=0)


def _object_bbox(volume: np.ndarray, voxel_meta: dict, codes: Sequence[int] | None):
    """一组对象标签的包围盒，用于统一各面板的坐标范围。"""
    selected = np.isin(volume, np.asarray(codes)) if codes is not None else volume != 0
    if not selected.any():
        return None
    iz, iy, ix = np.nonzero(selected)
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    return (
        (float(x_coords[ix].min()), float(x_coords[ix].max())),
        (float(y_coords[iy].min()), float(y_coords[iy].max())),
        (float(z_coords[iz].min()), float(z_coords[iz].max())),
    )


def _grid_shape(count: int, max_columns: int = MAX_GRID_COLUMNS) -> tuple[int, int]:
    if count <= 1:
        return 1, 1
    columns = min(max_columns, count)
    return int(np.ceil(count / columns)), columns


def _draw_quads(ax, quads: np.ndarray, color: str, *, alpha: float, label: str | None = None):
    """把暴露面画成一个 3D 集合。

    体素块需要一点点棱线才读得出"块"，否则同色平面糊成一片；这里用同色系
    极细描边，不是给标记加边框。
    """
    if not len(quads):
        return
    mesh = Poly3DCollection(
        quads, alpha=alpha, facecolor=color,
        edgecolor=(0.0, 0.0, 0.0, 0.10), linewidths=0.15,
    )
    ax.add_collection3d(mesh)


def _apply_axes(
    ax,
    bounds,
    *,
    elev: float,
    azim: float,
    title: str | None = None,
    pad_ratio: float = 0.06,
):
    """按给定世界坐标包围盒设置坐标轴。

    所有面板共用同一套 bounds 才可比；每个面板各自缩放是误导。
    """
    (x0, x1), (y0, y1), (z0, z1) = bounds
    x_pad = max((x1 - x0) * pad_ratio, 1.0)
    y_pad = max((y1 - y0) * pad_ratio, 1.0)
    z_pad = max((z1 - z0) * pad_ratio, 5.0)
    ax.set_xlim(x0 - x_pad, x1 + x_pad)
    ax.set_ylim(y0 - y_pad, y1 + y_pad)
    ax.set_zlim(z0 - z_pad, z1 + z_pad)
    x_span = max((x1 - x0) + 2 * x_pad, 1.0)
    y_span = max((y1 - y0) + 2 * y_pad, 1.0)
    z_span = max((z1 - z0) + 2 * z_pad, 1.0)
    ax.set_box_aspect((x_span, y_span, displayed_vertical_box_aspect(x_span, y_span, z_span)))
    ax.set_xlabel("X", fontsize=9)
    ax.set_ylabel("Y", fontsize=9)
    ax.set_zlabel("高程 Z (m)", fontsize=9)
    format_axes_utm(ax)
    style_3d_axes(ax, panes=False, grid=True)
    ax.view_init(elev=elev, azim=azim)
    if title:
        ax.set_title(title, fontsize=10)


def _resolve_color(colors, code: int, index: int) -> str:
    """取色：``dict`` 按对象码，``str`` 是单一颜色，其余按序号循环取序列。

    单一颜色必须单独判——否则 ``colors[0]`` 会把 ``'#2a78d6'`` 拆成 ``'#'``。
    """
    if isinstance(colors, dict):
        return colors.get(code, COLOR_LITH_FALLBACK)
    if isinstance(colors, str):
        return colors
    sequence = list(colors)
    if not sequence:
        return COLOR_LITH_FALLBACK
    return sequence[(index - 1) % len(sequence)]


def plot_objects_3d(
    volume: np.ndarray | dict[int, np.ndarray],
    voxel_meta: dict | dict[int, dict],
    *,
    object_keys: Sequence[str],
    object_codes: Sequence[int],
    colors: Sequence[str] | dict[int, str],
    title: str,
    subtitle: str = "",
    save_path: str | os.PathLike | None = None,
    figsize: tuple[float, float] = (15.0, 9.5),
    dpi: int = 200,
    alpha: float = 0.95,
    elev: float = 24.0,
    azim: float = -58.0,
    max_panels: int = 12,
) -> "plt.Figure":
    """一个对象一个面板的 3D 小多图（small multiples）。

    刻意用分面而不是把所有对象染成多种颜色塞进一个场景：三维里物体互相遮挡，
    超过三个分类色后读者也无法可靠区分（分类色上限的约束在 3D 里更严）。

    ``volume`` / ``voxel_meta`` 允许是**按对象码索引的字典**：每个对象用自己的
    网格（例如各自 extent 的 GemPy DENSE 网格）时，形状更细、面板范围更贴合。
    """
    apply_acawlr_style()
    codes = [int(c) for c in object_codes]
    keys = list(object_keys)

    def _source(code: int) -> tuple[np.ndarray, dict] | None:
        if isinstance(volume, dict):
            vol = volume.get(code)
            meta = voxel_meta.get(code) if isinstance(voxel_meta, dict) else voxel_meta
        else:
            vol = volume == code
            meta = voxel_meta
        if vol is None or meta is None:
            return None
        return np.asarray(vol), meta

    visible = []
    for code, key in zip(codes, keys):
        source = _source(code)
        if source is None or not np.any(source[0]):
            continue
        visible.append((code, key))
    truncated = len(visible) > max_panels
    visible = visible[:max_panels]

    rows, columns = _grid_shape(max(len(visible), 1))
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(THEME.figure_face)

    if not visible:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "无可成图对象", ha="center", va="center",
                fontsize=14, color=THEME.ink_secondary)
        fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
        if save_path:
            save_figure(fig, save_path, dpi=dpi)
        return fig

    for index, (code, key) in enumerate(visible, start=1):
        mask, meta = _source(code)
        quads = voxel_boundary_quads(mask, meta)
        bounds = _object_bbox(np.asarray(mask), meta, None)
        color = _resolve_color(colors, code, index)

        ax = fig.add_subplot(rows, columns, index, projection="3d")
        _draw_quads(ax, quads, color, alpha=alpha)
        n_voxels = int(np.count_nonzero(mask))
        spacing = np.asarray(meta["spacing"], dtype=np.float64)
        _apply_axes(
            ax, bounds, elev=elev, azim=azim,
            title=f"{key}\n{n_voxels} 格 · {spacing[0]:g}×{spacing[1]:g}×{spacing[2]:g} m",
        )

    for spare in range(len(visible) + 1, rows * columns + 1):
        fig.add_subplot(rows, columns, spare).axis("off")

    caption = subtitle or ""
    if truncated:
        caption = (caption + f"　（仅显示前 {max_panels} 个对象）").strip()
    if caption:
        fig.text(0.5, 0.02, caption, ha="center", fontsize=9, color=THEME.ink_muted)
    fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    if save_path:
        save_figure(fig, save_path, dpi=dpi)
    return fig


def plot_comparison_3d(
    panels: Sequence[dict[str, Any]],
    voxel_meta: dict,
    *,
    title: str,
    save_path: str | os.PathLike | None = None,
    figsize: tuple[float, float] = (16.5, 7.0),
    dpi: int = 200,
    elev: float = 24.0,
    azim: float = -58.0,
    caption: str = "",
) -> "plt.Figure":
    """并排对照：每个 panel 是 ``{'volume','codes','color','label'}``。

    所有面板**共用同一套坐标范围**，否则并排对照毫无意义。
    """
    apply_acawlr_style()
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(THEME.figure_face)

    combined = []
    for panel in panels:
        codes = [int(c) for c in panel.get("codes") or np.unique(panel["volume"])[1:]]
        bounds = _object_bbox(np.asarray(panel["volume"]), voxel_meta, codes)
        if bounds is not None:
            combined.append(bounds)
    if not combined:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "无可成图对象", ha="center", va="center",
                fontsize=14, color=THEME.ink_secondary)
        fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
        if save_path:
            save_figure(fig, save_path, dpi=dpi)
        return fig

    shared = (
        (min(b[0][0] for b in combined), max(b[0][1] for b in combined)),
        (min(b[1][0] for b in combined), max(b[1][1] for b in combined)),
        (min(b[2][0] for b in combined), max(b[2][1] for b in combined)),
    )

    handles = []
    for index, panel in enumerate(panels, start=1):
        volume = np.asarray(panel["volume"])
        codes = [int(c) for c in panel.get("codes") or np.unique(volume)[1:]]
        color = panel["color"]
        mask = np.isin(volume, codes) if codes else volume != 0
        quads = voxel_boundary_quads(mask, voxel_meta)

        ax = fig.add_subplot(1, len(panels), index, projection="3d")
        _draw_quads(ax, quads, color, alpha=0.95)
        _apply_axes(ax, shared, elev=elev, azim=azim, title=panel["label"])
        handles.append(Patch(facecolor=color, edgecolor="none", label=panel["label"]))

    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.035))
    if caption:
        fig.text(0.5, 0.005, caption, ha="center", fontsize=9, color=THEME.ink_muted)
    fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
    fig.tight_layout(rect=(0, 0.085, 1, 0.955))
    if save_path:
        save_figure(fig, save_path, dpi=dpi)
    return fig


def _lithology_colors() -> dict[str, str]:
    """复用仓库既有的岩性配色，不另起一套。"""
    from ..visual.drillhole_3d_viz import DEFAULT_LITH_COLORS
    return dict(DEFAULT_LITH_COLORS)


#: 5 个岩性组 -> 仓库 `DEFAULT_LITH_COLORS` 里的代表色。
#: 必须显式映射：合并组名带"类"后缀（粉砂岩类/砂岩类），
#: 用 `key in name` 的词根匹配会让 `'砂岩' in '粉砂岩类'` 命中，
#: 从而把粉砂岩类错染成砂岩的橙色。
LITH_GROUP_COLORS: dict[str, str] = {
    "砂岩类": "#f39c34",
    "粉砂岩类": "#d4ac0d",
    "泥岩类": "#95a5a6",
    "碳质泥岩": "#2c3e50",
    "炭": "#1a1a1a",
}


def lithology_color(lith_group: str) -> str:
    """按岩性组取色；未知组先回退到仓库调色板的精确名，最后用中性灰。"""
    if lith_group in LITH_GROUP_COLORS:
        return LITH_GROUP_COLORS[lith_group]
    palette = _lithology_colors()
    if lith_group in palette:
        return palette[lith_group]
    return COLOR_LITH_FALLBACK


def plot_hole_validation(
    hit_rows: "Any",
    *,
    title: str,
    save_path: str | os.PathLike | None = None,
    figsize: tuple[float, float] = (13.0, 7.5),
    dpi: int = 200,
    tolerance_m: float | None = None,
    max_holes: int = 40,
) -> "plt.Figure":
    """孔位验证图：每个孔一列，比较观测矿化区间与模型在该列的矿体位置。

    观测区间画实心条，模型命中画空心框；一眼能看出哪些孔命中、偏差多少。
    二维而不是三维——判定要读的是垂向位置对齐，透视只会碍事。
    """
    apply_acawlr_style()
    import pandas as pd

    frame = pd.DataFrame(hit_rows) if not isinstance(hit_rows, pd.DataFrame) else hit_rows
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(THEME.figure_face)

    if frame.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "无孔位验证数据", ha="center", va="center",
                fontsize=13, color=THEME.ink_secondary)
        ax.set_title(title, fontsize=14, fontweight="bold", color=THEME.ink)
        if save_path:
            save_figure(fig, save_path, dpi=dpi)
        return fig

    groups = list(frame.groupby("object_key", sort=True))
    positions, labels, tick_positions = [], [], []
    slot = 0.0
    for key, group in groups:
        group = group.head(max_holes)
        tick_positions.append(slot + (len(group) - 1) / 2)
        labels.append(key)
        for _, row in group.iterrows():
            top, bottom = float(row["top_z_m"]), float(row["bottom_z_m"])
            lo, hi = min(top, bottom), max(top, bottom)
            hit = str(row.get("status")) == "hit"
            ax.bar(slot, hi - lo, bottom=lo, width=0.62,
                   color=COLOR_ORE_TRUE, alpha=0.85 if hit else 0.35,
                   edgecolor="none", zorder=2)
            if tolerance_m:
                ax.plot([slot - 0.31, slot + 0.31], [lo - tolerance_m] * 2,
                        color=THEME.axis, lw=0.6, zorder=1)
                ax.plot([slot - 0.31, slot + 0.31], [hi + tolerance_m] * 2,
                        color=THEME.axis, lw=0.6, zorder=1)
            if not hit:
                ax.plot(slot, (lo + hi) / 2, marker="x", color=THEME.accent_red,
                        markersize=7, markeredgewidth=1.6, zorder=4)
            positions.append(slot)
            slot += 1.0
        slot += 1.2  # 对象之间留空

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("绝对高程 Z (m)", fontsize=10)
    ax.set_xlim(-0.9, slot - 0.2)
    ax.grid(axis="y", color=THEME.grid, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(THEME.axis)
    ax.set_title(title, fontsize=14, fontweight="bold", color=THEME.ink)
    ax.legend(handles=[
        Patch(facecolor=COLOR_ORE_TRUE, alpha=0.85, edgecolor="none", label="命中"),
        Patch(facecolor=COLOR_ORE_TRUE, alpha=0.35, edgecolor="none", label="未命中"),
    ], loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, dpi=dpi)
    return fig


def probability_isosurface_mesh(
    probability: np.ndarray,
    voxel_meta: dict,
    *,
    level: float,
    domain_mask: np.ndarray | None = None,
):
    """在**原始概率场**上取等值面。

    这与"对二值掩膜做等值面"是两回事：``probability_raw`` 本身就是网络输出的
    连续场，``marching_cubes(field, level=阈值)`` 直接就是该模型的等值面——
    **不需要平滑、不需要捏造连续场**，阈值也是既有的生产阈值而非渲染参数。

    Returns:
        ``(vertices, faces)``；顶点已是世界坐标。域外置 0 以保证面被正确截断。
    """
    from skimage.measure import marching_cubes

    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError(f"probability 必须是 3 维，得到 {probability.shape}")
    x_coords = np.asarray(voxel_meta["x_coords"], dtype=np.float64)
    y_coords = np.asarray(voxel_meta["y_coords"], dtype=np.float64)
    z_coords = np.asarray(voxel_meta["z_coords"], dtype=np.float64)
    dx, dy, dz = (float(v) for v in np.asarray(voxel_meta["spacing"], dtype=np.float64))

    field = np.nan_to_num(probability, nan=0.0)
    if domain_mask is not None:
        field = np.where(np.asarray(domain_mask, dtype=bool), field, 0.0)
    field = np.pad(field, 1, constant_values=0.0)
    if float(field.max()) < float(level):
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)

    vertices, faces, _, _ = marching_cubes(field, level=float(level), spacing=(dz, dy, dx))
    world = np.column_stack([
          x_coords[0] - dx + vertices[:, 2],
          y_coords[0] - dy + vertices[:, 1],
          z_coords[0] - dz + vertices[:, 0],
    ])
    return world, np.asarray(faces, dtype=np.int32)


def _face_groups(world: np.ndarray, faces: np.ndarray, group_labels: np.ndarray,
                 voxel_meta: dict) -> np.ndarray:
    """按每个三角面质心所在的体素，把面归到对应分组。"""
    if not len(faces):
        return np.zeros(0, dtype=np.int32)
    centroids = world[faces].mean(axis=1)
    ix = nearest_voxel_index(np.asarray(voxel_meta["x_coords"], dtype=np.float64),
                             centroids[:, 0])
    iy = nearest_voxel_index(np.asarray(voxel_meta["y_coords"], dtype=np.float64),
                             centroids[:, 1])
    iz = nearest_voxel_index(np.asarray(voxel_meta["z_coords"], dtype=np.float64),
                             centroids[:, 2])
    return np.asarray(group_labels)[iz, iy, ix].astype(np.int32)


def plot_probability_isosurface_3d(
    probability: np.ndarray,
    voxel_meta: dict,
    *,
    group_labels: np.ndarray,
    object_keys: Sequence[str],
    object_codes: Sequence[int],
    colors: str | Sequence[str] | dict[int, str],
    title: str,
    level: float,
    domain_mask: np.ndarray | None = None,
    subtitle: str = "",
    save_path: str | os.PathLike | None = None,
    figsize: tuple[float, float] = (15.0, 9.5),
    dpi: int = 200,
    elev: float = 24.0,
    azim: float = -58.0,
    max_panels: int = 12,
) -> "plt.Figure":
    """概率等值面图：在原始概率场上取等值面，按真实矿体分组分面。"""
    apply_acawlr_style()
    world, faces = probability_isosurface_mesh(
        probability, voxel_meta, level=level, domain_mask=domain_mask)
    face_groups = _face_groups(world, faces, group_labels, voxel_meta)

    codes = [int(c) for c in object_codes]
    keys = list(object_keys)
    visible = [(c, k) for c, k in zip(codes, keys) if int((face_groups == c).sum()) > 0]
    truncated = len(visible) > max_panels
    visible = visible[:max_panels]

    rows, columns = _grid_shape(max(len(visible), 1))
    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor(THEME.figure_face)

    if not visible:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "无可成图对象", ha="center", va="center",
                fontsize=14, color=THEME.ink_secondary)
        fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
        if save_path:
            save_figure(fig, save_path, dpi=dpi)
        return fig

    for index, (code, key) in enumerate(visible, start=1):
        subset = faces[face_groups == code]
        color = _resolve_color(colors, code, index)
        ax = fig.add_subplot(rows, columns, index, projection="3d")
        mesh = Poly3DCollection(world[subset], alpha=0.92, facecolor=color,
                                edgecolor="none", antialiased=True)
        ax.add_collection3d(mesh)
        touched = world[subset].reshape(-1, 3)
        bounds = (
            (float(touched[:, 0].min()), float(touched[:, 0].max())),
            (float(touched[:, 1].min()), float(touched[:, 1].max())),
            (float(touched[:, 2].min()), float(touched[:, 2].max())),
        )
        _apply_axes(ax, bounds, elev=elev, azim=azim,
                    title=f"{key}\n{len(subset):,} 个三角面")

    for spare in range(len(visible) + 1, rows * columns + 1):
        fig.add_subplot(rows, columns, spare).axis("off")

    caption = subtitle
    if truncated:
        caption = (caption + f"　（仅显示前 {max_panels} 个）").strip()
    if caption:
        fig.text(0.5, 0.02, caption, ha="center", fontsize=9, color=THEME.ink_muted)
    fig.suptitle(title, fontsize=14, fontweight="bold", color=THEME.ink)
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    if save_path:
        save_figure(fig, save_path, dpi=dpi)
    return fig


__all__ = [
    "COLOR_ORE_TRUE",
    "COLOR_ORE_PRED",
    "COLOR_TRUTH_VOXEL",
    "voxel_boundary_quads",
    "probability_isosurface_mesh",
    "plot_objects_3d",
    "plot_comparison_3d",
    "plot_probability_isosurface_3d",
    "plot_hole_validation",
    "lithology_color",
]
