#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 空间场连续可视化模块

揭示铀矿分布在三维空间中的连续场:
  - 坐标框渲染 (Top/Base, N/S/E/W)
  - 规则网格体渲染 (切片格网 / 等值面)
  - 点云叠加 (原始采样点散射)
  - 色条与注记 (关键阈值标注)

架构:
  IO → Validation → Geometry → Interpolation → Isosurface → Rendering

核心函数:
  - render_spatial_field: 单张3D空间场图
  - render_field_with_isosurfaces: 等值面 + 半透明分层
  - render_pointcloud_field: 点云 + 坐标框
  - generate_spatial_field_dashboard: 综合面板 (多子图)
"""

import numpy as np
import pandas as pd
import os

import matplotlib
matplotlib.use('Agg')
from ._mpl_compat import *  # v0.9.4: matplotlib 3.9.0 兼容
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D


def _add_equal_colorbar(fig, mappable, ax, width='3%', pad=0.05):
    """添加与 axes 等高的色标带."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    try:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size=width, pad=pad)
        return fig.colorbar(mappable, cax=cax)
    except Exception:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + pad, pos.y0, 0.02, pos.height])
        return fig.colorbar(mappable, cax=cax)


def _format_axes_utm(ax):
    """统一 3D 坐标轴格式: UTM 米, 无科学计数法."""
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.collections import PolyCollection
import warnings

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from .interpolation import (
    build_3d_grid,
    grid_coordinates,
    idw_3d,
    rbf_3d,
    kriging_3d,
    interpolate_3d,
    extract_isosurfaces,
)


# ==============================================================================
# 坐标框绘制 (Top/Base, N/S/E/W)
# ==============================================================================

def draw_coordinate_box(ax, bounds, tick_step=None,
                         label_top='Top', label_base='Base',
                         label_north='N', label_south='S',
                         label_east='E', label_west='W',
                         box_color='black', box_lw=1.2,
                         tick_color='gray', tick_length=0.02,
                         fontsize=10):
    """
    绘制带方向标注的三维坐标框 — 显示 Top/Base、N/S/E/W。

    约定:
      X = East (东), Y = North (北), Z = Elevation (高程)
      Top = Z_max, Base = Z_min
      N = Y_max, S = Y_min
      E = X_max, W = X_min

    参数:
      ax: 3D Axes
      bounds: dict {'x_range': (min,max), 'y_range': (min,max), 'z_range': (min,max)}
      tick_step: 刻度步长 (m), None=自动
      label_*: 各方向标签
      box_color, box_lw: 框线样式
    """
    x_min, x_max = bounds['x_range']
    y_min, y_max = bounds['y_range']
    z_min, z_max = bounds['z_range']

    # 12条边
    edges = [
        # 底面 (Base)
        [(x_min, y_min, z_min), (x_max, y_min, z_min)],
        [(x_max, y_min, z_min), (x_max, y_max, z_min)],
        [(x_max, y_max, z_min), (x_min, y_max, z_min)],
        [(x_min, y_max, z_min), (x_min, y_min, z_min)],
        # 顶面 (Top)
        [(x_min, y_min, z_max), (x_max, y_min, z_max)],
        [(x_max, y_min, z_max), (x_max, y_max, z_max)],
        [(x_max, y_max, z_max), (x_min, y_max, z_max)],
        [(x_min, y_max, z_max), (x_min, y_min, z_max)],
        # 竖边
        [(x_min, y_min, z_min), (x_min, y_min, z_max)],
        [(x_max, y_min, z_min), (x_max, y_min, z_max)],
        [(x_max, y_max, z_min), (x_max, y_max, z_max)],
        [(x_min, y_max, z_min), (x_min, y_max, z_max)],
    ]

    # v0.9.4: 用 Line3DCollection 替代 ax.plot, 兼容 matplotlib 3.9+
    try:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        lc = Line3DCollection(edges, colors=box_color, linewidths=box_lw, alpha=0.7)
        ax.add_collection3d(lc)
    except Exception:
        for e in edges:
            ax.plot([e[0][0], e[1][0]],
                    [e[0][1], e[1][1]],
                    [e[0][2], e[1][2]],
                    color=box_color, lw=box_lw, alpha=0.7)

    # 刻度 (底面和侧面)
    if tick_step is None:
        tick_step_x = 10 ** np.floor(np.log10(max(x_max - x_min, 1) * 0.15))
        tick_step_y = 10 ** np.floor(np.log10(max(y_max - y_min, 1) * 0.15))
        tick_step_z = 10 ** np.floor(np.log10(max(z_max - z_min, 1) * 0.15))
    else:
        tick_step_x = tick_step_y = tick_step_z = tick_step

    tick_len = min(x_max - x_min, y_max - y_min, z_max - z_min) * tick_length

    def _add_ticks_along_edge(ax, start, direction, step, length, axis='x'):
        """沿边添加刻度短线。"""
        d = np.array(direction)
        d_norm = d / np.linalg.norm(d)
        total = np.linalg.norm(d)
        n_ticks = int(total / step)
        if n_ticks < 1:
            return
        actual_step = total / n_ticks
        for i in range(n_ticks + 1):
            p0 = np.array(start) + d_norm * i * actual_step
            if axis == 'x':
                p1 = p0 + np.array([0, 0, -tick_len])
            elif axis == 'y':
                p1 = p0 + np.array([0, 0, -tick_len])
            else:
                p1 = p0 + np.array([tick_len, 0, 0])
            try:
                from mpl_toolkits.mplot3d.art3d import Line3DCollection
                lc = Line3DCollection([[tuple(p0), tuple(p1)]], colors=tick_color,
                                       linewidths=0.6, alpha=0.5)
                ax.add_collection3d(lc)
            except Exception:
                ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                        color=tick_color, lw=0.6, alpha=0.5)

    # 底面刻度: X方向
    _add_ticks_along_edge(ax, (x_min, y_min, z_min),
                          (x_max - x_min, 0, 0), tick_step_x, tick_len, 'x')
    # 底面刻度: Y方向
    _add_ticks_along_edge(ax, (x_min, y_min, z_min),
                          (0, y_max - y_min, 0), tick_step_y, tick_len, 'y')
    # 侧面刻度: Z方向
    _add_ticks_along_edge(ax, (x_min, y_min, z_min),
                          (0, 0, z_max - z_min), tick_step_z, tick_len, 'z')

    # ── 方向标签 ──
    label_offset = max(x_max - x_min, y_max - y_min, z_max - z_min) * 0.06

    # Top / Base (Z方向)
    ax.text(x_min, y_min, z_max + label_offset, label_top,
            fontsize=fontsize + 1, fontweight='bold', ha='center', color='darkred')
    ax.text(x_min, y_min, z_min - label_offset, label_base,
            fontsize=fontsize + 1, fontweight='bold', ha='center', color='darkblue')

    # N / S (Y方向)
    ax.text(x_min, y_max + label_offset, z_min, label_north,
            fontsize=fontsize, fontweight='bold', ha='center', color='darkgreen')
    ax.text(x_min, y_min - label_offset, z_min, label_south,
            fontsize=fontsize, fontweight='bold', ha='center', color='darkgreen')

    # E / W (X方向)
    ax.text(x_max + label_offset, y_min, z_min, label_east,
            fontsize=fontsize, fontweight='bold', ha='center', color='darkorange')
    ax.text(x_min - label_offset, y_min, z_min, label_west,
            fontsize=fontsize, fontweight='bold', ha='center', color='darkorange')


# ==============================================================================
# 体积切片渲染 (3D 中的 2D 切片网格)
# ==============================================================================

def draw_volume_slices(ax, grid_vals, grid_spec, n_slices=5,
                        axis='z', cmap='plasma', alpha=0.4,
                        vmin=None, vmax=None):
    """
    在3D空间中绘制体积切片 (正交切片网格)。

    参数:
      ax: 3D Axes
      grid_vals: (ny, nx, nz) ndarray
      grid_spec: 网格规格
      n_slices: 切片数
      axis: 'x', 'y', 'z' — 切片方向
      cmap: colormap
      alpha: 切片透明度
      vmin, vmax: 颜色范围

    返回:
      slice_collections: list of Poly3DCollection
    """
    gx = grid_spec['grid_x']
    gy = grid_spec['grid_y']
    gz = grid_spec['grid_z']
    ny, nx, nz = grid_spec['shape']
    bounds = grid_spec['bounds']

    norm = Normalize(vmin=(vmin if vmin is not None else np.nanmin(grid_vals)),
                     vmax=(vmax if vmax is not None else np.nanmax(grid_vals)))
    cmap_obj = compat_get_cmap(cmap)
    collections = []

    if axis == 'z':
        # 在 Z 方向切 XY 平面
        z_indices = np.linspace(0, nz - 1, min(n_slices, nz), dtype=int)
        for zi in z_indices:
            slice_2d = grid_vals[:, :, zi]  # (ny, nx)
            # 用 pcolormesh 方式渲染在 3D 中
            X, Y = np.meshgrid(gx, gy)
            Z = np.full_like(X, gz[zi])
            colors = cmap_obj(norm(slice_2d))
            # 构建四边形面
            for iy in range(ny - 1):
                for ix in range(nx - 1):
                    verts = [
                        [X[iy, ix], Y[iy, ix], Z[iy, ix]],
                        [X[iy, ix + 1], Y[iy, ix + 1], Z[iy, ix + 1]],
                        [X[iy + 1, ix + 1], Y[iy + 1, ix + 1], Z[iy + 1, ix + 1]],
                        [X[iy + 1, ix], Y[iy + 1, ix], Z[iy + 1, ix]],
                    ]
                    fc = colors[iy, ix]
                    if np.isfinite(slice_2d[iy, ix]):
                        poly = Poly3DCollection([verts], alpha=alpha,
                                                 facecolor=fc,
                                                 edgecolor='none')
                        ax.add_collection3d(poly)
                        collections.append(poly)

    elif axis == 'x':
        x_indices = np.linspace(0, nx - 1, min(n_slices, nx), dtype=int)
        for xi in x_indices:
            slice_2d = grid_vals[:, xi, :]  # (ny, nz)
            Y, Z = np.meshgrid(gy, gz)
            X = np.full_like(Y, gx[xi])
            colors = cmap_obj(norm(slice_2d))
            for iy in range(ny - 1):
                for iz in range(nz - 1):
                    verts = [
                        [X[iy, iz], Y[iy, iz], Z[iy, iz]],
                        [X[iy, iz + 1], Y[iy, iz + 1], Z[iy, iz + 1]],
                        [X[iy + 1, iz + 1], Y[iy + 1, iz + 1], Z[iy + 1, iz + 1]],
                        [X[iy + 1, iz], Y[iy + 1, iz], Z[iy + 1, iz]],
                    ]
                    fc = colors[iy, iz]
                    if np.isfinite(slice_2d[iy, iz]):
                        poly = Poly3DCollection([verts], alpha=alpha,
                                                 facecolor=fc, edgecolor='none')
                        ax.add_collection3d(poly)
                        collections.append(poly)

    elif axis == 'y':
        y_indices = np.linspace(0, ny - 1, min(n_slices, ny), dtype=int)
        for yi in y_indices:
            slice_2d = grid_vals[yi, :, :]  # (nx, nz)
            X, Z = np.meshgrid(gx, gz)
            Y = np.full_like(X, gy[yi])
            colors = cmap_obj(norm(slice_2d))
            for ix in range(nx - 1):
                for iz in range(nz - 1):
                    verts = [
                        [X[ix, iz], Y[ix, iz], Z[ix, iz]],
                        [X[ix, iz + 1], Y[ix, iz + 1], Z[ix, iz + 1]],
                        [X[ix + 1, iz + 1], Y[ix + 1, iz + 1], Z[ix + 1, iz + 1]],
                        [X[ix + 1, iz], Y[ix + 1, iz], Z[ix + 1, iz]],
                    ]
                    fc = colors[ix, iz]
                    if np.isfinite(slice_2d[ix, iz]):
                        poly = Poly3DCollection([verts], alpha=alpha,
                                                 facecolor=fc, edgecolor='none')
                        ax.add_collection3d(poly)
                        collections.append(poly)

    return collections


# ==============================================================================
# 等值面渲染
# ==============================================================================

def draw_isosurfaces(ax, surfaces, cmap='plasma', alpha_base=0.3,
                      alpha_step=0.10, vmin=None, vmax=None,
                      edge_color='none', show_legend=True):
    """
    在3D轴中绘制等值面。

    参数:
      ax: 3D Axes
      surfaces: list of dict, extract_isosurfaces 的输出
      cmap: colormap
      alpha_base: 最低等值面的透明度
      alpha_step: 每层增加的透明度
      vmin, vmax: 颜色范围
      edge_color: 边颜色 ('none'=不绘制)
      show_legend: 是否显示等值面图例

    返回:
      list of Poly3DCollection
    """
    n = len(surfaces)
    if n == 0:
        return []

    iso_vals = [s['value'] for s in surfaces]
    vmin = vmin if vmin is not None else min(iso_vals)
    vmax = vmax if vmax is not None else max(iso_vals)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = compat_get_cmap(cmap)

    collections = []
    for i, surf in enumerate(surfaces):
        verts = surf['vertices']
        faces = surf['faces']
        iso_val = surf['value']

        # 颜色和透明度
        color = cmap_obj(norm(iso_val))
        alpha = min(alpha_base + i * alpha_step, 0.85)

        # 构建三角形列表
        triangles = []
        for f in faces:
            if f[0] < len(verts) and f[1] < len(verts) and f[2] < len(verts):
                triangles.append([verts[f[0]], verts[f[1]], verts[f[2]]])

        if len(triangles) == 0:
            continue

        poly = Poly3DCollection(triangles, alpha=alpha,
                                 facecolor=color, edgecolor=edge_color,
                                 linewidth=0.1 if edge_color != 'none' else 0,
                                 label=f'{iso_val:.2f}')
        ax.add_collection3d(poly)
        collections.append(poly)

    return collections


# ==============================================================================
# 主渲染函数
# ==============================================================================

def render_spatial_field(points, values,
                          grid_vals=None, grid_spec=None,
                          collar=None,
                          interp_method='idw',
                          grid_spacing=15.0,
                          isovalues=None,
                          n_slices=3,
                          cmap='plasma',
                          slice_alpha=0.35,
                          iso_alpha_base=0.30,
                          point_size=3,
                          point_alpha=0.6,
                          vmin=None, vmax=None,
                          show_box=True,
                          show_slices=True,
                          show_isosurfaces=False,
                          show_points=True,
                          show_colorbar=True,
                          colorbar_label=None,
                          elev=25, azim=-55,
                          title=None, save_path=None,
                          figsize=(16, 12), dpi=150):
    """
    核心渲染: 3D 空间连续场 — 揭示铀矿分布。

    渲染层次 (从底到顶):
      1. 坐标框 (Top/Base, N/S/E/W)
      2. 体积切片 (正交网格)
      3. 等值面 (多层半透明)
      4. 点云叠加 (原始样点)
      5. 色条与注记

    参数:
      points: (N, 3) ndarray — 样点世界坐标
      values: (N,) ndarray — 样点值 (如 U% 铀品位)
      grid_vals, grid_spec: 预计算的插值网格
      collar: DataFrame, 可选钻孔口用于参考
      interp_method: 'idw', 'rbf', 'kriging'
      grid_spacing: 网格分辨率 (m)
      isovalues: list — 等值面阈值; None=auto
      n_slices: 体积切片数
      cmap: colormap 名称
      slice_alpha, iso_alpha_base: 透明度
      point_size, point_alpha: 样点参数
      vmin, vmax: 颜色范围
      show_*: 各层开关
      colorbar_label: 色条标签
      elev, azim: 3D视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率

    返回:
      fig, ax
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)

    # ── 剔除 NaN ──
    valid = ~np.isnan(values)
    points = points[valid]
    values = values[valid]

    # ── 自动 vmin/vmax ──
    if vmin is None:
        vmin = np.percentile(values, 2)
    if vmax is None:
        vmax = np.percentile(values, 98)

    # ── 插值 (若未提供预计算网格) ──
    if grid_vals is None or grid_spec is None:
        grid_spec = build_3d_grid(points=points, spacing=grid_spacing)
        grid_vals, _ = interpolate_3d(points, values, grid_spec,
                                       method=interp_method,
                                       k_nearest=8, power=2)
    else:
        # 确保 grid_spec 完整
        if 'shape' not in grid_spec:
            grid_spec['shape'] = (len(grid_spec['grid_y']),
                                   len(grid_spec['grid_x']),
                                   len(grid_spec['grid_z']))

    # ── 等值面提取 ──
    surfaces = []
    if show_isosurfaces:
        if isovalues is None:
            iso_min = np.nanpercentile(grid_vals, 30)
            iso_max = np.nanpercentile(grid_vals, 95)
            isovalues = np.linspace(iso_min, iso_max, 5)
        surfaces = extract_isosurfaces(grid_vals, grid_spec, isovalues)

    # ── 创建图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ── Layer 1: 坐标框 ──
    if show_box:
        draw_coordinate_box(ax, grid_spec['bounds'],
                             label_top='Top', label_base='Base',
                             fontsize=11)

    # ── Layer 2: 体积切片 ──
    if show_slices and grid_vals is not None:
        try:
            draw_volume_slices(ax, grid_vals, grid_spec,
                               n_slices=n_slices, axis='z',
                               cmap=cmap, alpha=slice_alpha,
                               vmin=vmin, vmax=vmax)
        except Exception as e:
            warnings.warn(f"切片渲染失败 (降级): {e}")

    # ── Layer 3: 等值面 ──
    if show_isosurfaces and surfaces:
        draw_isosurfaces(ax, surfaces, cmap=cmap,
                          alpha_base=iso_alpha_base,
                          vmin=vmin, vmax=vmax)

    # ── Layer 4: 样点点云 ──
    if show_points and len(points) > 0:
        norm = Normalize(vmin=vmin, vmax=vmax)
        # 降采样避免过密 (性能)
        n_display = min(len(points), 5000)
        if len(points) > n_display:
            idx = np.random.RandomState(42).choice(len(points), n_display, replace=False)
        else:
            idx = slice(None)
        sc = ax.scatter(points[idx, 0], points[idx, 1], points[idx, 2],
                        c=values[idx], cmap=cmap,
                        s=point_size, alpha=point_alpha,
                        norm=norm, edgecolors='none', zorder=10,
                        label='采样点')

    # ── Layer 5: 色条 ──
    if show_colorbar:
        sm = plt.cm.ScalarMappable(
            cmap=cmap,
            norm=Normalize(vmin=vmin, vmax=vmax)
        )
        sm.set_array([])
        cbar = _add_equal_colorbar(fig, sm, ax, pad=0.12)
        cbar.set_label(colorbar_label or 'Value', fontsize=12)
        cbar.ax.tick_params(labelsize=9)

        # 标注关键阈值
        if isovalues:
            for iso in isovalues:
                cbar.ax.axhline(y=iso, color='white', lw=1.2, linestyle='--', alpha=0.6)

    # ── 轴标签 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    _format_axes_utm(ax)

    if title:
        ax.set_title(title, fontweight='bold', fontsize=14)

    ax.view_init(elev=elev, azim=azim)

    # ── 等值面图例 ──
    if show_isosurfaces and surfaces:
        iso_norm = Normalize(vmin=vmin, vmax=vmax)
        handles = []
        for s in surfaces:
            iso_color = compat_get_cmap(cmap)(iso_norm(s['value']))
            iso_val = s['value']
            handles.append(plt.Line2D([0], [0], color=iso_color,
                           lw=4, label=f'Iso={iso_val:.2f}'))
        ax.legend(handles=handles, fontsize=8, loc='upper left',
                  bbox_to_anchor=(1.02, 1), title='Isosurfaces')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  空间场图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 等值面 + 半透明分层 专用渲染
# ==============================================================================

def render_field_with_isosurfaces(points, values,
                                    grid_spacing=10.0,
                                    isovalues=None,
                                    interp_method='idw',
                                    cmap='plasma',
                                    alpha_base=0.30,
                                    alpha_step=0.08,
                                    edge_visible=True,
                                    show_points=True,
                                    point_size=2,
                                    point_alpha=0.5,
                                    elev=20, azim=-50,
                                    title=None, save_path=None,
                                    figsize=(16, 12), dpi=150):
    """
    等值面专用渲染 — 多层半透明分层显示, 突出富集体。

    类似医疗 CT 的三维重建效果, 通过多层等值面展示浓度梯度。
    高值层更不透明 (富集体), 低值层更透明 (边界区)。
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    points, values = points[valid], values[valid]

    vmin = np.percentile(values, 2)
    vmax = np.percentile(values, 98)

    # 插值
    grid_spec = build_3d_grid(points=points, spacing=grid_spacing)
    grid_vals, _ = interpolate_3d(points, values, grid_spec,
                                   method=interp_method)

    # 等值面阈值
    if isovalues is None:
        pcts = [30, 50, 70, 85, 95]
        isovalues = [np.percentile(grid_vals[~np.isnan(grid_vals)], p) for p in pcts]
        isovalues = sorted(set(round(v, 3) for v in isovalues))

    surfaces = extract_isosurfaces(grid_vals, grid_spec, isovalues)

    # 图形
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # 坐标框
    draw_coordinate_box(ax, grid_spec['bounds'], fontsize=10)

    # 等值面
    if surfaces:
        draw_isosurfaces(ax, surfaces, cmap=cmap,
                          alpha_base=alpha_base, alpha_step=alpha_step,
                          vmin=vmin, vmax=vmax,
                          edge_color='white' if edge_visible else 'none')

    # 样点 (少量, 半透明用于参考)
    if show_points and len(points) > 0:
        n_disp = min(len(points), 3000)
        if len(points) > n_disp:
            idx = np.random.RandomState(42).choice(len(points), n_disp, replace=False)
        else:
            idx = slice(None)
        ax.scatter(points[idx, 0], points[idx, 1], points[idx, 2],
                   c=values[idx], cmap=cmap, s=point_size,
                   alpha=point_alpha, edgecolors='none', zorder=10)

    # 色条
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = _add_equal_colorbar(fig, sm, ax, pad=0.12)
    cbar.set_label('Value', fontsize=12)
    for iso in isovalues:
        cbar.ax.axhline(y=iso, color='white', lw=1.5, linestyle='--', alpha=0.7)
        cbar.ax.text(1.5, iso, f'{iso:.2f}', fontsize=8,
                     color='white', va='center', fontweight='bold')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    _format_axes_utm(ax)
    ax.set_title(title or '3D Isosurfaces — 铀矿分布等值面',
                 fontweight='bold', fontsize=14)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  等值面图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 点云+坐标框 专用渲染
# ==============================================================================

def render_pointcloud_field(points, values,
                              collar=None,
                              cmap='plasma',
                              vmin=None, vmax=None,
                              point_size=8,
                              point_alpha=0.85,
                              show_collar=True,
                              show_grid_floor=True,
                              elev=25, azim=-55,
                              title=None, save_path=None,
                              figsize=(16, 12), dpi=150):
    """
    点云 + 坐标框 — 最轻量的空间分布可视化。

    直接绘制每个样点的空间位置并按值着色，
    不进行插值, 适合快速预览和数据质控。
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = ~np.isnan(values)
    points, values = points[valid], values[valid]

    if vmin is None:
        vmin = np.percentile(values, 2)
    if vmax is None:
        vmax = np.percentile(values, 98)

    # 边界
    bounds = {
        'x_range': (points[:, 0].min(), points[:, 0].max()),
        'y_range': (points[:, 1].min(), points[:, 1].max()),
        'z_range': (points[:, 2].min(), points[:, 2].max()),
    }

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # 坐标框
    draw_coordinate_box(ax, bounds, fontsize=10)

    # 底面网格参考线
    if show_grid_floor:
        x_min, x_max = bounds['x_range']
        y_min, y_max = bounds['y_range']
        z_min = bounds['z_range'][0]
        xi = np.linspace(x_min, x_max, 8)
        yi = np.linspace(y_min, y_max, 8)
        for xx in xi:
            ax.plot([xx, xx], [y_min, y_max], [z_min, z_min],
                    color='lightgray', lw=0.3, alpha=0.3, zorder=1)
        for yy in yi:
            ax.plot([x_min, x_max], [yy, yy], [z_min, z_min],
                    color='lightgray', lw=0.3, alpha=0.3, zorder=1)

    # 点云
    sc = ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                    c=values, cmap=cmap, s=point_size,
                    alpha=point_alpha, edgecolors='none',
                    norm=Normalize(vmin=vmin, vmax=vmax),
                    zorder=5)

    # 可选: 钻孔口位置
    if show_collar and collar is not None and len(collar) > 0:
        for _, h in collar.iterrows():
            cx = h.get('x', 0)
            cy = h.get('y', 0)
            cz = h.get('elevation', h.get('z_top', 0))
            ax.scatter([cx], [cy], [cz], c='red', s=40, marker='^',
                       edgecolors='darkred', linewidth=0.5, zorder=8)
            if 'hole_id' in h:
                ax.text(cx, cy, cz, f"  {h['hole_id']}", fontsize=7, zorder=9)

    # 色条
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = _add_equal_colorbar(fig, sm, ax, pad=0.12)
    cbar.set_label('Value', fontsize=12)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    _format_axes_utm(ax)
    ax.set_title(title or '3D Point Cloud — 采样点空间分布',
                 fontweight='bold', fontsize=14)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  点云图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 综合面板
# ==============================================================================

def generate_spatial_field_dashboard(points, values,
                                       collar=None,
                                       grid_spacing=15.0,
                                       isovalues=None,
                                       interp_method='idw',
                                       cmap='plasma',
                                       output_dir=None,
                                       prefix='spatial_field',
                                       figsize=(16, 12), dpi=150):
    """
    综合面板: 生成4种空间场视图。

    Panel 1: 点云 + 坐标框 (基础层)
    Panel 2: 体积切片 + 点云 (中间层)
    Panel 3: 等值面 + 半透明分层 (高级层)
    Panel 4: 完整组合 (坐标框 + 切片 + 等值面 + 点云 + 色条)

    参数:
      points: (N,3) 样点坐标
      values: (N,) 样点值
      collar: DataFrame, 钻孔口参考
      grid_spacing: 插值网格间距
      isovalues: 等值面阈值
      interp_method: 插值方法
      cmap: colormap
      output_dir: 输出目录
      prefix: 文件名前缀
      figsize, dpi: 图形参数

    返回:
      dict: {'panel_1': fig, ...}
    """
    results = {}

    # ── 预先插值 ──
    grid_spec = build_3d_grid(points=points, spacing=grid_spacing)
    grid_vals, _ = interpolate_3d(points, values, grid_spec,
                                   method=interp_method)

    # Panel 1: 点云 + 坐标框
    print("Panel 1: 点云 + 坐标框...")
    save1 = os.path.join(output_dir, f'{prefix}_panel1_pointcloud.png') if output_dir else None
    fig1, ax1 = render_pointcloud_field(
        points, values, collar=collar,
        cmap=cmap,
        save_path=save1, figsize=figsize, dpi=dpi,
        title='Panel 1: 3D Point Cloud + Coordinate Box'
    )
    results['panel1_pointcloud'] = (fig1, ax1)

    # Panel 2: 体积切片 + 点云
    print("Panel 2: 体积切片 + 点云...")
    save2 = os.path.join(output_dir, f'{prefix}_panel2_slices.png') if output_dir else None
    fig2, ax2 = render_spatial_field(
        points, values,
        grid_vals=grid_vals, grid_spec=grid_spec,
        cmap=cmap, show_slices=True, show_isosurfaces=False,
        show_points=True,
        save_path=save2, figsize=figsize, dpi=dpi,
        title='Panel 2: Volume Slices + Point Cloud'
    )
    results['panel2_slices'] = (fig2, ax2)

    # Panel 3: 等值面 + 半透明分层
    print("Panel 3: 等值面...")
    save3 = os.path.join(output_dir, f'{prefix}_panel3_isosurfaces.png') if output_dir else None
    fig3, ax3 = render_field_with_isosurfaces(
        points, values,
        grid_spacing=grid_spacing,
        isovalues=isovalues,
        interp_method=interp_method,
        cmap=cmap,
        save_path=save3, figsize=figsize, dpi=dpi,
        title='Panel 3: Isosurfaces — 多层半透明分层'
    )
    results['panel3_isosurfaces'] = (fig3, ax3)

    # Panel 4: 完整组合
    print("Panel 4: 完整组合...")
    save4 = os.path.join(output_dir, f'{prefix}_panel4_full.png') if output_dir else None
    fig4, ax4 = render_spatial_field(
        points, values,
        grid_vals=grid_vals, grid_spec=grid_spec,
        cmap=cmap, isovalues=isovalues,
        show_slices=True, show_isosurfaces=True,
        show_points=True, show_box=True, show_colorbar=True,
        slice_alpha=0.25, iso_alpha_base=0.25,
        save_path=save4, figsize=figsize, dpi=dpi,
        title='Panel 4: Full Composite — 坐标框 + 切片 + 等值面 + 点云'
    )
    results['panel4_full'] = (fig4, ax4)

    print(f"空间场面板完成 — 共 {len(results)} 张图")
    return results


# ==============================================================================
# 从 DataFrame 快速生成
# ==============================================================================

def depth_to_xyz(collar_df, assays_df, depth_col='depth_m',
                  azimuth=0.0, dip=90.0):
    """
    将化验数据从深度域转换为三维世界坐标。

    参数:
      collar_df: DataFrame, 含 hole_id, x, y, z_top (或 elevation)
      assays_df: DataFrame, 含 hole_id, 深度列, value 列
      depth_col: 深度列名
      azimuth, dip: 默认方位角/倾角

    返回:
      points: (N, 3) ndarray
      values: (N,) ndarray
      merged_df: DataFrame (含 x, y, z, value 列)
    """
    assays = assays_df.copy()
    collar = collar_df.copy()

    z_col = 'elevation' if 'elevation' in collar.columns else 'z_top'
    top_map = collar.set_index('hole_id')[z_col].to_dict()

    assays['z'] = assays.apply(
        lambda r: top_map.get(r['hole_id'], np.nan) - r[depth_col],
        axis=1
    )
    assays = assays.merge(collar[['hole_id', 'x', 'y']],
                           on='hole_id', how='left')

    # 倾斜钻孔修正
    if not np.isclose(dip, 90.0):
        dip_rad = np.radians(90.0 - dip)
        az_rad = np.radians(azimuth)
        for i, row in assays.iterrows():
            d = row[depth_col]
            dz = d * np.cos(dip_rad)
            hd = d * np.sin(dip_rad)
            dx = hd * np.sin(az_rad)
            dy = hd * np.cos(az_rad)
            assays.at[i, 'x'] += dx
            assays.at[i, 'y'] += dy
            assays.at[i, 'z'] = top_map.get(row['hole_id'], 0) - dz

    # 提取 value 列
    val_col = None
    for c in ['value', 'U', 'U_pct', 'grade', 'cu', 'Cu', 'cu_pct']:
        if c in assays.columns:
            val_col = c
            break
    if val_col is None:
        val_col = assays.columns[-1]

    valid = assays[val_col].notna() & assays['x'].notna() & assays['z'].notna()
    assays_valid = assays[valid]

    points = assays_valid[['x', 'y', 'z']].values.astype(np.float64)
    values = assays_valid[val_col].values.astype(np.float64)

    return points, values, assays_valid


def render_from_collar_assays(collar_df, assays_df,
                                depth_col='depth_m',
                                value_col='value',
                                azimuth=0.0, dip=90.0,
                                **kwargs):
    """
    便捷函数: 从 collar + assays DataFrame 直接生成空间场可视化。

    使用方法:
      >>> render_from_collar_assays(collar, assays,
      ...      depth_col='depth_m', value_col='U',
      ...      save_path='output.png', show_isosurfaces=True)
    """
    points, values, _ = depth_to_xyz(
        collar_df, assays_df, depth_col=depth_col,
        azimuth=azimuth, dip=dip
    )

    return render_spatial_field(points, values, collar=collar_df, **kwargs)
