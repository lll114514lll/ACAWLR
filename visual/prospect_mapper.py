#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
矿产前景图可视化模块

功能:
  - 2D 前景切片图 (不同深度平面)
  - 2D 前景图 + 钻孔轨迹叠加
  - 3D 前景体渲染 (体素模式)
  - 3D 前景等值面 (isosurface)
  - 训练点真值 vs 预测值空间分布对比
  - 综合前景图面板
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
from ._mpl_compat import *  # v0.9.4: matplotlib 3.9.0 兼容
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import os
import json
import json

import pandas as pd
from .volume_axes import canonicalize_volume_3d, volume_dhw_to_hwd
from ..voxel_prediction_config import ENVELOPE_THRESHOLDS, PRODUCTION_THRESHOLD
from .style import (
    THEME, apply_acawlr_style, displayed_vertical_box_aspect,
    get_probability_cmap,
    save_figure, style_colorbar, style_map_axes,
)
from .hole_markers import (
    combined_map_limits, draw_classified_holes_2d,
    draw_industrial_hole_overlay, industrial_display_domain_mask,
)


def _format_axes_utm(ax):
    """统一 3D 坐标轴格式: UTM 米, 无科学计数法."""
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)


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

def _vertical_axis_info(voxel_meta=None, prefer='z'):
    """Return Z-axis label and inversion policy from voxel metadata."""
    mode = str((voxel_meta or {}).get('z_axis_mode', '')).lower()
    if mode in ('depth_positive_down', 'legacy_z_coords_as_depth') or prefer == 'depth':
        return 'Depth from reference elevation (m)\n(基准深度)', True, 'depth_positive_down'
    return 'Z absolute elevation (m)\n(绝对高程)', False, 'absolute_elevation'


def _coords_from_meta(voxel_meta, nx, ny, nz, step=1):
    if voxel_meta is None:
        return (np.arange(nx)[::step], np.arange(ny)[::step], np.arange(nz)[::step])
    xc = np.asarray(voxel_meta.get('x_coords', np.arange(nx)))[:nx:step]
    yc = np.asarray(voxel_meta.get('y_coords', np.arange(ny)))[:ny:step]
    zc = np.asarray(voxel_meta.get('z_coords', np.arange(nz)))[:nz:step]
    return xc, yc, zc


# ── 字体设置统一在 lithology_mapper.py ──

# ============================================================================
# 自定义colormap: 0=白色, 高值=对应颜色 (矿产前景图、厚度图)
#   统一从 lithology_mapper 导入, 避免重复定义
# ============================================================================
from .lithology_mapper import _CMAP_PATH1_DEFAULT as _CMAP_PROSPECT

def _ceil_to_5(x):
    """
    向上取到 5 的整数倍
    20.1 -> 25
    25 -> 25
    26 -> 30
    """
    return int(np.ceil(x / 5.0) * 5)

# ============================================================================
# Part 1: 2D Prospectivity Maps
# ============================================================================

def plot_component_id_map(grid_x, grid_y, component_id, valid_mask_2d,
                          title='Orebody component ID', save_path=None):
    """Draw a discrete component-provenance map without probability colors."""
    from matplotlib.colors import BoundaryNorm
    apply_acawlr_style()
    ids = np.asarray(component_id, dtype=np.int32)
    valid = np.asarray(valid_mask_2d, dtype=bool)
    if ids.shape != valid.shape:
        raise ValueError('component_id and valid_mask_2d shapes must match')
    n_components = int(ids[ids > 0].max()) if np.any(ids > 0) else 0
    cmap = plt.get_cmap('tab20', max(n_components, 1)).copy()
    cmap.set_bad('#E5E7EB')
    display = np.ma.array(ids, mask=(~valid | (ids <= 0)))
    fig, ax = plt.subplots(figsize=(13, 9))
    mesh_kwargs = {'cmap': cmap, 'shading': 'auto'}
    if n_components:
        mesh_kwargs['norm'] = BoundaryNorm(
            np.arange(0.5, n_components + 1.5), cmap.N)
    im = ax.pcolormesh(grid_x, grid_y, display, **mesh_kwargs)
    if n_components:
        cbar = _add_equal_colorbar(fig, im, ax, pad=0.02)
        cbar.set_ticks(np.arange(1, n_components + 1))
        style_colorbar(cbar, label='三维矿体组件 ID（6邻域）')
    style_map_axes(ax)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_peak_depth_map(grid_x, grid_y, peak_depth_m, valid_mask_2d,
                        title='Component peak depth', save_path=None):
    """Draw depth of each component-local probability peak."""
    apply_acawlr_style()
    depth = np.asarray(peak_depth_m, dtype=np.float32)
    valid = np.asarray(valid_mask_2d, dtype=bool)
    if depth.shape != valid.shape:
        raise ValueError('peak_depth_m and valid_mask_2d shapes must match')
    display = np.ma.array(depth, mask=(~valid | ~np.isfinite(depth)))
    fig, ax = plt.subplots(figsize=(13, 9))
    cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('#E5E7EB')
    im = ax.pcolormesh(grid_x, grid_y, display, cmap=cmap, shading='auto')
    cbar = _add_equal_colorbar(fig, im, ax, pad=0.02)
    style_colorbar(cbar, label='组件峰值深度 (m)')
    style_map_axes(ax)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_aspect('equal')
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_2d_prospect_slice(grid_x, grid_y, prospect_2d,
                            train_points=None,
                            industrial_holes=None,
                            title='Mineral Prospectivity Map', save_path=None,
                            figsize=None, marker_size=None,
                            show_colorbar=True, valid_mask_2d=None,
                            display_domain_2d=None,
                            reference_threshold=0.50,
                            high_confidence_threshold=None,
                            true_footprint_2d=None,
                            true_footprint_label='实测矿化(真值)投影'):
    """
    绘制二维矿产前景概率图 [0, 1] — 纯色块, 无等值线/斜线。

    参数:
      grid_x: (nx,) X坐标网格
      grid_y: (ny,) Y坐标网格
      prospect_2d: (ny, nx) 前景概率值 [0, 1]
      train_points: DataFrame 训练点坐标 (可选)
      title: 图标题
      save_path: 保存路径
      figsize: (w, h) 图形尺寸
      marker_size: 钻孔点标记大小
      show_colorbar: 是否显示右侧量化色条
    """
    if figsize is None:
        x_span = max(float(np.ptp(grid_x)), 1.0)
        y_span = max(float(np.ptp(grid_y)), 1.0)
        ratio = np.clip(x_span / y_span, 1.0, 2.8)
        figsize = (12.5 + 2.0 * (ratio - 1.0), 8.8)
    if marker_size is None:
        marker_size = 15

    apply_acawlr_style()
    fig, ax = plt.subplots(figsize=figsize)

    # 网格边缘 (用于 pcolormesh)
    if grid_x.ndim == 1 and grid_y.ndim == 1:
        dx_half = (grid_x[1] - grid_x[0]) / 2.0 if len(grid_x) >= 2 else 0.5
        dy_half = (grid_y[1] - grid_y[0]) / 2.0 if len(grid_y) >= 2 else 0.5
        x_edges = np.linspace(grid_x[0] - dx_half, grid_x[-1] + dx_half, len(grid_x) + 1)
        y_edges = np.linspace(grid_y[0] - dy_half, grid_y[-1] + dy_half, len(grid_y) + 1)
    else:
        x_edges, y_edges = grid_x, grid_y

    # 概率固定 [0, 1]；no-data 单独 mask，不与有效 P=0 混淆。
    probability = np.asarray(prospect_2d, dtype=np.float32)
    if valid_mask_2d is None:
        valid_mask_2d = np.isfinite(probability)
    else:
        valid_mask_2d = np.asarray(valid_mask_2d, dtype=bool)
        if valid_mask_2d.shape != probability.shape:
            raise ValueError(
                f'valid_mask_2d shape {valid_mask_2d.shape} != probability {probability.shape}')
    display = np.ma.array(probability, mask=(~valid_mask_2d | ~np.isfinite(probability)))
    probability_cmap = get_probability_cmap().copy()
    probability_cmap.set_bad('#E5E7EB', alpha=1.0)
    im = ax.pcolormesh(
        x_edges, y_edges, display, vmin=0, vmax=1,
        cmap=probability_cmap, shading='auto', alpha=1.0)

    if display_domain_2d is not None:
        display_domain_2d = np.asarray(display_domain_2d, dtype=bool)
        if display_domain_2d.shape != probability.shape:
            raise ValueError(
                f'display_domain_2d shape {display_domain_2d.shape} != probability {probability.shape}')
        if display_domain_2d.any() and not display_domain_2d.all():
            ax.contour(
                grid_x, grid_y, display_domain_2d.astype(float), levels=[0.5],
                colors=['#d62728'], linewidths=1.0, linestyles=':',
            )

    if np.any(valid_mask_2d & (probability >= float(reference_threshold))):
        ax.contour(
            grid_x, grid_y, np.where(valid_mask_2d, probability, np.nan),
            levels=[float(reference_threshold)], colors=[THEME.ink],
            linewidths=1.1, linestyles='--')
    if (high_confidence_threshold is not None and
            float(high_confidence_threshold) > float(reference_threshold)):
        high_conf = float(high_confidence_threshold)
        if np.any(valid_mask_2d & (probability >= high_conf)):
            ax.contour(
                grid_x, grid_y, np.where(valid_mask_2d, probability, np.nan),
                levels=[high_conf], colors=['#1d4ed8'],
                linewidths=0.9, linestyles='--')
    if valid_mask_2d.any() and not valid_mask_2d.all():
        ax.contour(
            grid_x, grid_y, valid_mask_2d.astype(float), levels=[0.5],
            colors=[THEME.ink_muted], linewidths=0.65)

    if true_footprint_2d is not None:
        true_footprint_2d = np.asarray(true_footprint_2d, dtype=bool)
        if true_footprint_2d.shape != probability.shape:
            raise ValueError(
                f'true_footprint_2d shape {true_footprint_2d.shape} != '
                f'probability {probability.shape}')
        if true_footprint_2d.any():
            _true_color = '#0e7a3d'
            ax.contourf(
                grid_x, grid_y, true_footprint_2d.astype(float),
                levels=[0.5, 1.5], colors=[_true_color], alpha=0.10)
            ax.contour(
                grid_x, grid_y, true_footprint_2d.astype(float), levels=[0.5],
                colors=[_true_color], linewidths=1.0)

    if show_colorbar:
        cbar = _add_equal_colorbar(fig, im, ax, pad=0.02)
        cbar.set_ticks(np.linspace(0, 1, 6))
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        style_colorbar(cbar, label='成矿前景概率（固定 0–1）')

    has_train_points = train_points is not None and len(train_points) > 0
    industrial_points = (industrial_holes if industrial_holes is not None
                         else (train_points if has_train_points and
                               'hole_class' in train_points.columns else None))
    legend_elements = []
    if has_train_points and 'hole_class' in train_points.columns:
        legend_elements = draw_classified_holes_2d(
            ax, train_points, marker_size=max(marker_size * 2.8, 42))
    elif has_train_points:
        # Legacy target=0/1 compatibility for callers without Sheet9 classes.
        ax.scatter(train_points['x'], train_points['y'],
                   c=train_points['target'] if 'target' in train_points.columns else THEME.ink,
                   cmap='coolwarm',
                   s=marker_size, edgecolors=THEME.ink, linewidth=0.45, alpha=0.92,
                   vmin=0, vmax=1,
                   label='钻孔样本')
        if 'hole_id' in train_points.columns:
            for _, pt in train_points.iterrows():
                ax.annotate(str(pt['hole_id']),
                           (pt['x'], pt['y']),
                           fontsize=5, alpha=0.7,
                           xytext=(4, 4), textcoords='offset points')
        legend_elements = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                       markeredgecolor=THEME.ink, markeredgewidth=0.45,
                       markersize=8, label='矿化 (target=1)'),
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
                       markeredgecolor=THEME.ink, markeredgewidth=0.45,
                       markersize=8, label='非矿化 (target=0)'),
        ]

    if industrial_points is not None and len(industrial_points):
        legend_elements.extend(draw_industrial_hole_overlay(ax, industrial_points))

    xlim = combined_map_limits(
        [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        train_points if has_train_points else industrial_points)
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(xlim[2], xlim[3])

    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    _title_note = f'虚线=P≥{float(reference_threshold):.2f}(生产阈值)，浅灰=无有效体素'
    if (high_confidence_threshold is not None and
            float(high_confidence_threshold) > float(reference_threshold)):
        _title_note += f'，蓝虚线=P≥{float(high_confidence_threshold):.2f}'
    if true_footprint_2d is not None and np.asarray(true_footprint_2d).any():
        _title_note += f'，绿线/浅绿={true_footprint_label}'
    ax.set_title(
        f'{title}\n{_title_note}',
        fontsize=14, fontweight='bold')
    style_map_axes(ax, equal=True, grid=True)

    if legend_elements:
        ax.legend(
            handles=legend_elements, title='Sheet9 钻孔分类',
            loc='upper center', bbox_to_anchor=(0.5, -0.12),
            ncol=min(len(legend_elements), 5), fontsize=9,
            title_fontsize=10, borderaxespad=0.0)
        fig.subplots_adjust(bottom=0.18)

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/prospect_map_2d.png'
    save_figure(fig, save_path, dpi=200)
    plt.close(fig)
    print(f"  [mapper] 2D 前景图已保存: {save_path}")
    return save_path


def plot_mineralization_numeric_summary(
        occupancy_row=None, range_row=None, orebody_range_row=None,
        title='矿体比例与预测成矿范围摘要', save_path=None,
        figsize=(13, 7)):
    """
    将矿体占据比例、2D 预测成矿范围和 3D Z 向范围统计绘制为数字摘要图。

    occupancy_row: compute_orebody_occupancy_stats 的单行记录 (threshold=0.50)
    range_row: compute_prospect_2d_range_stats 的单行记录
    orebody_range_row: extract_asppn_orebody_range_and_depth_gaps 的整体范围单行记录
    """
    def _to_dict(row):
        if row is None:
            return {}
        if hasattr(row, 'to_dict'):
            return row.to_dict()
        if isinstance(row, dict):
            return row
        return {}

    def _num(row, key, default=np.nan):
        try:
            val = _to_dict(row).get(key, default)
            val = float(val)
            return val if np.isfinite(val) else default
        except Exception:
            return default

    def _fmt_percent(v):
        return 'N/A' if not np.isfinite(v) else f'{v:.1f}%'

    def _fmt_area(v):
        if not np.isfinite(v):
            return 'N/A'
        if abs(v) >= 1_000_000:
            return f'{v / 1_000_000:.2f} km²'
        return f'{v:,.0f} m²'

    def _fmt_volume(v):
        if not np.isfinite(v):
            return 'N/A'
        if abs(v) >= 100_000_000:
            return f'{v / 100_000_000:.2f} 亿 m³'
        if abs(v) >= 10_000:
            return f'{v / 10_000:.2f} 万 m³'
        return f'{v:,.0f} m³'

    def _fmt_span(lo, hi):
        if not (np.isfinite(lo) and np.isfinite(hi)):
            return 'N/A', ''
        span = hi - lo
        return f'{span:,.0f} m', f'{lo:,.0f} ~ {hi:,.0f} m'

    occ = _to_dict(occupancy_row)
    rng = _to_dict(range_row)
    ore_rng = _to_dict(orebody_range_row)

    occ_pct = _num(occ, 'occupancy_percent')
    if not np.isfinite(occ_pct):
        occ_ratio = _num(occ, 'occupancy_ratio')
        if np.isfinite(occ_ratio):
            occ_pct = occ_ratio * 100.0
    ore_volume = _num(occ, 'orebody_volume_m3')
    study_volume = _num(occ, 'study_volume_m3')

    area_ratio = _num(rng, 'high_area_ratio')
    area_pct = area_ratio * 100.0 if np.isfinite(area_ratio) else np.nan
    high_area = _num(rng, 'high_area_m2')
    x_span, x_detail = _fmt_span(_num(rng, 'x_min_m'), _num(rng, 'x_max_m'))
    y_span, y_detail = _fmt_span(_num(rng, 'y_min_m'), _num(rng, 'y_max_m'))
    z_span, z_detail = _fmt_span(_num(ore_rng, 'z_min_m'), _num(ore_rng, 'z_max_m'))
    depth_span, depth_detail = _fmt_span(_num(ore_rng, 'depth_min_m'), _num(ore_rng, 'depth_max_m'))
    if z_detail and depth_detail:
        z_detail = f'{z_detail}; 埋深 {depth_detail}'
    elif depth_detail:
        z_detail = f'埋深 {depth_detail}'

    threshold = _num(occ, 'threshold')
    if not np.isfinite(threshold):
        threshold = _num(rng, 'threshold_2d')
    threshold_text = f'阈值: probability > {threshold:g}' if np.isfinite(threshold) else '阈值: N/A'

    cards = [
        ('预测矿体所占比例', _fmt_percent(occ_pct), '三维有效体素占比'),
        ('预测矿体体积', _fmt_volume(ore_volume),
         f'研究体积 {_fmt_volume(study_volume)}' if np.isfinite(study_volume) else '三维阈值矿体体积'),
        ('二维预测范围占比', _fmt_percent(area_pct), 'prospect_2d_voxel 中高值网格占比'),
        ('二维预测成矿面积', _fmt_area(high_area), '平面网格面积合计'),
        ('预测范围 X 向跨度', x_span, x_detail or '无高值范围'),
        ('预测范围 Y 向跨度', y_span, y_detail or '无高值范围'),
        ('预测范围 Z 向跨度', z_span, z_detail or '无高值范围'),
    ]

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    ax.axis('off')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.5, 0.95, title, ha='center', va='top',
            fontsize=18, fontweight='bold', color='#1f2933')
    ax.text(0.5, 0.90, threshold_text, ha='center', va='top',
            fontsize=11, color='#5b6770')

    positions = [
        (0.17, 0.72), (0.50, 0.72), (0.83, 0.72),
        (0.17, 0.44), (0.50, 0.44), (0.83, 0.44),
        (0.50, 0.22),
    ]
    for (label, value, detail), (x, y) in zip(cards, positions):
        ax.text(x, y + 0.09, label, ha='center', va='center',
                fontsize=11, color='#46505a',
                bbox=dict(boxstyle='round,pad=0.7', facecolor='#f6f8fa',
                          edgecolor='#d0d7de', linewidth=1.0))
        ax.text(x, y, value, ha='center', va='center',
                fontsize=24, fontweight='bold', color='#0b5cad')
        ax.text(x, y - 0.08, detail, ha='center', va='center',
                fontsize=9, color='#687782')

    note = ('说明: 矿体所占比例和 Z 向跨度来自三维有效研究区体素统计; '
            '二维预测范围来自 prospect_2d_voxel 最大连续面面积加权投影图中超过阈值的网格。')
    ax.text(0.5, 0.07, note, ha='center', va='center',
            fontsize=10, color='#5b6770', wrap=True)

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/mineralization_numeric_summary_gt08.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  [mapper] 矿体比例与预测范围数字摘要图已保存: {save_path}")
    return save_path


def _is_binary_like_volume(values):
    """判断体数据是否近似二值 (0/1), 用于切片面积掩膜阈值选择。"""
    arr = np.asarray(values)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return True
    return bool(np.all(np.isclose(finite, 0.0) | np.isclose(finite, 1.0)))


def _largest_connected_area_per_slice(prospect_3d, threshold=None):
    """
    计算 (ny, nx, nz) 体数据每个 Z 切片的最大 2D 连通域面积。

    返回:
      largest_areas: (nz,) 每层最大连通域像元数
      total_areas: (nz,) 每层掩膜总像元数
      threshold_used: 实际使用阈值
      used_connected_label: 是否使用 scipy 连通域标记
    """
    vol = np.asarray(prospect_3d)
    if vol.ndim != 3:
        raise ValueError(f"prospect_3d 必须为 3D 数组 (ny,nx,nz), 当前 ndim={vol.ndim}")

    binary_like = _is_binary_like_volume(vol)
    threshold_used = 0.0 if threshold is None and binary_like else (0.5 if threshold is None else threshold)
    nz = vol.shape[2]
    largest_areas = np.zeros(nz, dtype=int)
    total_areas = np.zeros(nz, dtype=int)

    try:
        from scipy.ndimage import label as ndi_label
        structure = np.ones((3, 3), dtype=bool)  # 8 邻域
        used_connected_label = True
    except Exception:
        ndi_label = None
        structure = None
        used_connected_label = False

    for si in range(nz):
        layer = vol[:, :, si]
        finite = np.isfinite(layer)
        if binary_like:
            mask = finite & (layer > 0)
        else:
            mask = finite & (layer >= threshold_used)

        total = int(mask.sum())
        total_areas[si] = total
        if total == 0:
            continue

        if ndi_label is None:
            largest_areas[si] = total
            continue

        labels, n_labels = ndi_label(mask, structure=structure)
        if n_labels <= 0:
            continue
        counts = np.bincount(labels.ravel())
        largest_areas[si] = int(counts[1:].max()) if counts.size > 1 else 0

    return largest_areas, total_areas, threshold_used, used_connected_label


def _select_depth_slice_indices(nz, n_slices=4, max_area_idx=None,
                                has_area=False, occupied_indices=None,
                                area_weights=None):
    """选择深度切片索引; 若有最大面积层, 将其放到 2×2 四方格左下角 (axes[2])。"""
    nz = int(nz)
    if nz <= 0:
        return np.array([], dtype=int)
    try:
        display_count = int(n_slices)
    except Exception:
        display_count = 4
    display_count = min(max(display_count, 0), 4, nz)
    if display_count <= 0:
        return np.array([], dtype=int)

    if occupied_indices is None:
        occupied = np.arange(nz, dtype=int)
    else:
        occupied = np.asarray(occupied_indices, dtype=int).ravel()
        occupied = occupied[(occupied >= 0) & (occupied < nz)]
        occupied = np.unique(occupied)
        if occupied.size == 0:
            occupied = np.arange(nz, dtype=int)

    lo, hi = int(occupied.min()), int(occupied.max())
    if area_weights is not None:
        weights = np.asarray(area_weights, dtype=float).ravel()
        if weights.size >= nz:
            support_cutoff = max(1.0, 0.10 * float(np.nanmax(weights[occupied])))
            supported = occupied[weights[occupied] >= support_cutoff]
            if supported.size:
                lo, hi = int(supported.min()), int(supported.max())
    base = np.linspace(lo, hi, display_count).astype(int).tolist()
    selected = []
    seen = set()
    for si in base:
        si = int(np.clip(si, 0, nz - 1))
        if si not in seen:
            selected.append(si)
            seen.add(si)

    # 补齐唯一切片, 避免小 nz 或取整导致重复显示。
    for si in occupied:
        if len(selected) >= display_count:
            break
        if si not in seen:
            selected.append(si)
            seen.add(si)

    # axes.flatten() 行优先: 0=左上, 1=右上, 2=左下, 3=右下。
    if has_area and max_area_idx is not None and display_count >= 3:
        max_area_idx = int(np.clip(max_area_idx, 0, nz - 1))
        target_pos = 2
        if max_area_idx in selected:
            src_pos = selected.index(max_area_idx)
            selected[src_pos], selected[target_pos] = selected[target_pos], selected[src_pos]
        else:
            selected[target_pos] = max_area_idx

    return np.asarray(selected, dtype=int)


def plot_depth_slices(grid_x, grid_y, z_levels, prospect_3d,
                      n_slices=4, save_dir='./figures',
                      depth_levels=None, z_axis_mode='absolute_elevation',
                      input_order='HWD', threshold=None, voxel_meta=None,
                      borehole_table=None, figure_title=None):
    """
    绘制多 Z 层切片面板 (2×2 四方格, 图外底部共享色标)。

    轴约定:
      - input_order='HWD': 输入为绘图切片顺序 (ny,nx,nz), 兼容旧调用。
      - input_order='DHW': 输入为 ACAWLR 标准体素顺序 (D,H,W)=(z,y,x)。

    参数:
      grid_x: (nx,) X坐标
      grid_y: (ny,) Y坐标
      z_levels: (nz,) 与三维图件一致的 Z 坐标/绝对高程
      prospect_3d: 三维前景体
      n_slices: 显示的切片数 (默认 4, 2×2 布局)
      save_dir: 保存目录
      depth_levels: 保留兼容旧调用; 图题统一只显示 z_levels 对应的 Z 值
    """
    os.makedirs(save_dir, exist_ok=True)
    if _norm := str(input_order).upper().replace(' ', ''):
        if _norm in ('DHW', 'ZYX', 'Z,Y,X'):
            prospect_3d = volume_dhw_to_hwd(prospect_3d, caller='plot_depth_slices')
        elif _norm not in ('HWD', 'YXD', 'Y,X,Z'):
            raise ValueError(f"plot_depth_slices: unsupported input_order={input_order!r}")
    prospect_3d = np.asarray(prospect_3d)
    if prospect_3d.ndim != 3:
        raise ValueError(f"prospect_3d 必须为 3D 数组 (ny,nx,nz), 当前 ndim={prospect_3d.ndim}")
    grid_x = np.asarray(grid_x)
    grid_y = np.asarray(grid_y)
    z_levels = np.asarray(depth_levels if depth_levels is not None else z_levels)
    nz = min(len(z_levels), prospect_3d.shape[2])
    if nz <= 0:
        raise ValueError('plot_depth_slices: z_levels and prospect_3d must be non-empty')
    prospect_3d = prospect_3d[:, :, :nz]

    finite = np.isfinite(prospect_3d)
    if threshold is None:
        threshold_used = 0.0 if _is_binary_like_volume(prospect_3d) else 0.5
        threshold_mask = finite & (prospect_3d > 0 if threshold_used == 0.0
                                   else prospect_3d >= threshold_used)
    else:
        threshold_used = float(threshold)
        threshold_mask = finite & (prospect_3d >= threshold_used)

    largest_areas, total_areas, _, used_label = _largest_connected_area_per_slice(
        prospect_3d, threshold=threshold_used)
    has_area = bool(largest_areas.size > 0 and largest_areas.max() > 0)
    if has_area:
        # 先按最大连通域面积排序, 并列时按该层总掩膜面积排序。
        max_area_idx = int(np.lexsort((np.arange(nz), -total_areas, -largest_areas))[0])
        method = '连通域' if used_label else '总面积'
        print(f"  [mapper] 最大{method}切片: z_index={max_area_idx}, "
              f"area={largest_areas[max_area_idx]} px")
    else:
        max_area_idx = None

    occupied_indices = np.flatnonzero(total_areas > 0)
    slice_indices = _select_depth_slice_indices(
        nz, n_slices=n_slices, max_area_idx=max_area_idx, has_area=has_area,
        occupied_indices=occupied_indices, area_weights=total_areas)
    placed_max_area = bool(has_area and len(slice_indices) >= 3 and slice_indices[2] == max_area_idx)

    # 固定 2×2 四方格布局
    ncols, nrows = 2, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 12))
    axes = axes.flatten()

    # pcolormesh with cell-center coordinates requires edge arrays with one
    # extra coordinate; shading='auto' also handles legacy callers that pass
    # already-edge coordinates without producing a shape error.
    if grid_x.ndim == 1 and grid_y.ndim == 1:
        dx_h = (grid_x[1] - grid_x[0]) / 2.0 if len(grid_x) >= 2 else 0.5
        dy_h = (grid_y[1] - grid_y[0]) / 2.0 if len(grid_y) >= 2 else 0.5
        x_edges = np.linspace(grid_x[0] - dx_h, grid_x[-1] + dx_h, len(grid_x) + 1)
        y_edges = np.linspace(grid_y[0] - dy_h, grid_y[-1] + dy_h, len(grid_y) + 1)
    else:
        x_edges, y_edges = grid_x, grid_y

    mappable = None
    selected_audit = []
    for idx, si in enumerate(slice_indices):
        ax = axes[idx]
        layer = np.asarray(prospect_3d[:, :, si])
        layer_mask = np.asarray(threshold_mask[:, :, si], dtype=bool)
        display_layer = np.ma.masked_where(~layer_mask, layer)
        mappable = ax.pcolormesh(x_edges, y_edges, display_layer,
                                 cmap=_CMAP_PROSPECT, vmin=0, vmax=1,
                                 shading='auto')
        selected_audit.append({
            'index': int(si),
            'z': float(z_levels[si]),
            'threshold_voxels': int(total_areas[si]),
            'largest_connected_voxels': int(largest_areas[si]),
        })
        title = f'Z = {z_levels[si]:.0f} m'
        if placed_max_area and idx == 2:
            title += f'\n最大连通区 = {largest_areas[si]} 像元'
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax.set_aspect('equal')

    # 隐藏多余子图 (n_slices < 4 时)
    for idx in range(len(slice_indices), 4):
        axes[idx].set_visible(False)

    # 共享色标 (仅在图下方)
    suptitle = '成矿前景深度切片（左下：最大连通区）' if placed_max_area else '成矿前景深度切片'
    fig.suptitle(figure_title if figure_title is not None else suptitle, fontsize=14, fontweight='bold', y=0.98)
    colorbar_bounds = [0.22, 0.045, 0.56, 0.018]
    if mappable is not None:
        colorbar_axis = fig.add_axes(colorbar_bounds)
        fig.colorbar(mappable, cax=colorbar_axis, orientation='horizontal',
                     label='Probability')
    fig.subplots_adjust(top=0.90, bottom=0.16, left=0.07, right=0.96,
                        wspace=0.25, hspace=0.30)
    fname = os.path.join(save_dir, 'depth_slices.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    audit = {
        'threshold': threshold_used,
        'threshold_voxel_count': int(threshold_mask.sum()),
        'no_threshold_voxels': bool(int(threshold_mask.sum()) == 0),
        'selected': selected_audit,
        'z_axis_mode': z_axis_mode,
        'input_order': input_order,
        'voxel_meta_present': bool(voxel_meta is not None),
        'borehole_overlay_present': bool(borehole_table is not None),
        'colorbar_layout': 'dedicated_bottom_axis_outside_panels',
        'colorbar_bounds_figure_fraction': colorbar_bounds,
    }
    with open(os.path.join(save_dir, 'depth_slices_audit.json'), 'w', encoding='utf-8') as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    print(f"  [mapper] 深度切片图已保存: {fname}")
    return fname


# ============================================================================
# Part 2: 3D Prospectivity Volume
# ============================================================================

def plot_3d_prospect_volume(prospect_3d, threshold=0.5, step=2,
                             save_path=None, elev=25, azim=-60,
                             alpha=0.3, view_name=None, voxel_meta=None,
                             input_order='DHW'):
    """
    三维矿产前景体渲染 (体素散点 + 高前景等值面)。

    参数:
      prospect_3d: canonical (D,H,W)=(z,y,x) 前景概率体, unless input_order declares otherwise
      threshold: 只显示高于此阈值的体素
      step: 体素下采样步长
      save_path: 保存路径
      elev, azim: 视角参数
      alpha: 体素透明度
      view_name: 视角名称 ('top'/'front'/'side')
      voxel_meta: dict {x_coords, y_coords, z_coords} 实测坐标 (可选)
    """
    prospect_3d = canonicalize_volume_3d(
        prospect_3d, input_order=input_order, voxel_meta=voxel_meta,
        caller='plot_3d_prospect_volume')
    nz, ny, nx = prospect_3d.shape

    vol_ds = prospect_3d[::step, ::step, ::step]
    nz_ds, ny_ds, nx_ds = vol_ds.shape

    zz, yy, xx = np.meshgrid(np.arange(nz_ds), np.arange(ny_ds), np.arange(nx_ds), indexing='ij')

    mask = vol_ds > threshold

    # ── 坐标转换: 体素索引 → 实测坐标 (米) ──
    z_label_meta, invert_z, _ = _vertical_axis_info(voxel_meta)
    if voxel_meta is not None:
        xc = np.asarray(voxel_meta.get('x_coords', np.arange(nx)))
        yc = np.asarray(voxel_meta.get('y_coords', np.arange(ny)))
        zc = np.asarray(voxel_meta.get('z_coords', np.arange(nz)))
        ix = np.clip((xx[mask].flatten() * step).astype(int), 0, len(xc) - 1)
        iy = np.clip((yy[mask].flatten() * step).astype(int), 0, len(yc) - 1)
        iz = np.clip((zz[mask].flatten() * step).astype(int), 0, len(zc) - 1)
        x_valid = xc[ix]
        y_valid = yc[iy]
        z_valid = zc[iz]
        x_label, y_label, z_label = 'X', 'Y', z_label_meta
    else:
        x_valid = xx[mask].flatten() * step
        y_valid = yy[mask].flatten() * step
        z_valid = zz[mask].flatten() * step
        x_label, y_label, z_label = 'X (voxel index)', 'Y (voxel index)', 'Z (voxel index)'
    colors = vol_ds[mask].flatten()

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    if len(x_valid) > 0:
    # LinearSegmentedColormap imported at module level
        red_white = LinearSegmentedColormap.from_list(
            'red_white', ['#ffffff', '#ffaaaa', '#ff4444', '#cc0000', '#660000'])
        scatter = ax.scatter(x_valid, y_valid, z_valid,
                             c=colors, cmap=red_white, alpha=alpha,
                             s=10 * step, edgecolors='none',
                             vmin=threshold, vmax=1.0)
        cbar = _add_equal_colorbar(fig, scatter, ax, pad=0.1)
        cbar.set_label('成矿前景', fontsize=11)

    if (vol_ds > 0.7).sum() > 10:
        try:
            _plot_isosurface_fast(ax, vol_ds, level=0.7, step=step,
                                  color='red', alpha=0.4)
        except Exception:
            pass

    # ── v0.5.1: 所有视角统一关闭科学计数法 ──
    _format_axes_utm(ax)

    # 根据视角隐藏垂直轴
    if view_name == 'top':
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_zlabel('')
        ax.set_zticklabels([])
    elif view_name == 'front':
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel('')
        ax.set_yticklabels([])
        ax.set_zlabel(z_label, fontsize=11)
    elif view_name == 'side':
        ax.set_xlabel('')
        ax.set_xticklabels([])
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_zlabel(z_label, fontsize=11)
    else:
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_zlabel(z_label, fontsize=11)

    view_labels = {'top': '(XY平面俯视)', 'front': '(XZ平面正视)', 'side': '(YZ平面侧视)'}
    title_suffix = view_labels.get(view_name, '')
    ax.set_title(f'3D成矿前景体 {title_suffix}\n(阈值 > {threshold}, '
                 f'高前景体素: {mask.mean()*100:.1f}%)',
                 fontsize=13, fontweight='bold')
    ax.view_init(elev=elev, azim=azim)
    if invert_z:
        ax.invert_zaxis()

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/prospect_volume_3d.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  [mapper] 3D 前景体已保存: {save_path}")
    return save_path


def _plot_isosurface_fast(ax, vol, level=0.7, step=1, color='red', alpha=0.4):
    """
    简易等值面绘制 (使用行进立方体思想的手动实现)。

    对于小体素数据，使用简单的面元近似。
    """
    nz, ny, nx = vol.shape
    faces = []

    for z in range(0, nz - 1):
        for y in range(0, ny - 1):
            for x in range(0, nx - 1):
                # 检查 8 个顶点 (vol shape = (nz, ny, nx) → 索引 [z, y, x])
                corners = [
                    vol[z, y, x],     vol[z, y, x + 1],     vol[z, y + 1, x + 1], vol[z, y + 1, x],
                    vol[z + 1, y, x], vol[z + 1, y, x + 1], vol[z + 1, y + 1, x + 1], vol[z + 1, y + 1, x],
                ]
                above = [c > level for c in corners]
                if all(above) or not any(above):
                    continue  # 全部在上或全部在下，跳过

                # 简化：只绘制立方体面
                xs = np.array([x, x + 1, x + 1, x]) * step
                ys = np.array([y, y, y + 1, y + 1]) * step
                zs = np.array([z, z, z, z]) * step
                verts = [list(zip(xs, ys, zs))]
                faces.append(verts[0])

    if faces:
        poly = Poly3DCollection(faces, alpha=alpha, facecolor=color,
                                edgecolor='none', linewidth=0)
        ax.add_collection3d(poly)


# ============================================================================
# Part 2b: 矿化体素 3D 红白渲染 (红色=含矿段, 白色=无矿段)
# ============================================================================

def plot_mineralized_voxel_3d(voxel_grid, threshold=0.9, step=3,
                               save_path=None, elev=25, azim=-60,
                               title='3D矿化体素',
                               voxel_meta=None, input_order='DHW'):
    """
    三维体素渲染: 用 ax.voxels() 绘制实心立方体。

    参数:
      voxel_grid: (D, H, W) 概率体 [0,1]
      threshold: >=threshold 视为含矿
      step: 下采样步长 (值越大体素越少, 渲染越快)
      save_path/elev/azim: 视角参数
      voxel_meta: dict {x_coords, y_coords, z_coords}
    """
    vol = canonicalize_volume_3d(
        voxel_grid, input_order=input_order, voxel_meta=voxel_meta,
        caller='plot_mineralized_voxel_3d')

    nz, ny, nx = vol.shape
    # 下采样
    vol_ds = vol[::step, ::step, ::step]
    nz_ds, ny_ds, nx_ds = vol_ds.shape

    # 二值掩膜
    ore_mask = np.isfinite(vol_ds) & (vol_ds >= threshold)
    if voxel_meta is not None:
        from ACAWLR.voxel_output_contract import output_domains
        valid = output_domains(vol, voxel_meta)['prediction']
        explicit = voxel_meta.get('display_valid_mask')
        if explicit is None and voxel_meta.get('output_domain') is not None:
            explicit = voxel_meta.get('valid_mask')
        if explicit is not None:
            valid &= np.asarray(explicit, dtype=bool)
        if valid.shape != vol.shape:
            raise ValueError(
                f'display mask shape {valid.shape} != voxel volume shape {vol.shape}')
        ore_mask &= valid[::step, ::step, ::step]
    n_ore = int(ore_mask.sum())
    n_total = ore_mask.size

    if n_ore == 0:
        print(f"  [mapper] 无体素超过阈值 {threshold}, 跳过3D体素图")
        return None

    # ── 坐标 ──
    z_label_meta, invert_z, _ = _vertical_axis_info(voxel_meta)
    if voxel_meta is not None:
        xc = np.asarray(voxel_meta.get('x_coords', np.arange(nx)))[::step]
        yc = np.asarray(voxel_meta.get('y_coords', np.arange(ny)))[::step]
        zc = np.asarray(voxel_meta.get('z_coords', np.arange(nz)))[::step]
        x_lab, y_lab, z_lab = 'X', 'Y', z_label_meta
    else:
        xc = np.arange(nx_ds)
        yc = np.arange(ny_ds)
        zc = np.arange(nz_ds)
        x_lab, y_lab, z_lab = 'X (voxel index)', 'Y (voxel index)', 'Z (voxel index)'

    # 体素颜色: 按概率着色 (红=高, 橙=中)
    prob_vals = vol_ds[ore_mask]
    norm = plt.Normalize(threshold, 1.0)
    cmap = plt.cm.YlOrRd
    face_colors = np.zeros(ore_mask.shape + (4,))
    face_colors[ore_mask] = cmap(norm(prob_vals))
    # 填充区域外的颜色设为透明
    face_colors[~ore_mask] = [0, 0, 0, 0]

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Matplotlib uses XYZ; arrays above use ZYX. Supply physical cell edges,
    # including a short final downsample block, instead of plotting indices.
    edges = []
    for index, (name, size) in enumerate(zip('xyz', (nx, ny, nz))):
        centers = (np.asarray(voxel_meta[f'{name}_coords'], float)
                   if voxel_meta is not None else np.arange(size, dtype=float)+.5)
        spacing = (float(voxel_meta['spacing'][index]) if voxel_meta is not None
                   and 'spacing' in voxel_meta else
                   float(np.median(np.diff(centers))) if size > 1 else 1.)
        edges.append(np.r_[centers[::step]-spacing/2, centers[-1]+spacing/2])
    x_edges, y_edges, z_edges = np.meshgrid(*edges, indexing='ij')
    ax.voxels(x_edges, y_edges, z_edges, ore_mask.transpose(2, 1, 0),
              facecolors=face_colors.transpose(2, 1, 0, 3), edgecolor='k', linewidth=0.15, alpha=0.85)
    ax.set_box_aspect([np.ptp(e) for e in edges])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.6,
                 label='Probability')

    ax.set_xlabel(x_lab, fontsize=11)
    ax.set_ylabel(y_lab, fontsize=11)
    ax.set_zlabel(z_lab, fontsize=11)
    _format_axes_utm(ax)
    ax.set_title(f'{title}\n(含矿={n_ore}/{n_total} = {100*n_ore/max(n_total,1):.1f}%, 阈值≥{threshold})',
                 fontsize=13, fontweight='bold')
    ax.view_init(elev=elev, azim=azim)
    if invert_z:
        ax.invert_zaxis()

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/mineralized_voxel_3d.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  [mapper] 3D体素图已保存: {save_path} (n={n_ore})")
    return save_path


# ============================================================================
# Part 2c: 3D 体素红绿连续概率渲染 — 高概率=红色, 低概率=绿色
# ============================================================================

def plot_3d_voxel_red_green(prospect_3d, threshold=0.1, step=2,
                             save_path=None, elev=25, azim=-60,
                             alpha=0.35, voxel_meta=None,
                             title=None, input_order='DHW'):
    """
    三维体素连续概率渲染 — 红绿色标 (高值=红色, 低值=绿色)。

    与 plot_3d_prospect_volume (红白色标) 和 plot_mineralized_voxel_3d
    (二值红/白) 不同, 本函数使用红→黄→绿的连续色标, 直观区分
    高概率矿化区 (红/橙) 与低概率背景区 (绿)。

    色标设计:
      - 低值 (~0.0): 深绿色 (#006600)
      - 中值 (~0.5): 黄色    (#ffff00)
      - 高值 (~1.0): 深红色 (#cc0000)
      过渡自然, 覆盖整个概率值域。

    参数:
      prospect_3d: (D, H, W) 或 (B, 1, D, H, W) 前景概率体 [0, 1]
      threshold: 只显示高于此阈值的体素 (默认 0.1, 保留低值绿色背景)
      step: 体素下采样步长 (默认 2, 减少点密度)
      save_path: 保存路径; None 则自动生成
      elev, azim: 3D 视角俯仰角和方位角
      alpha: 体素透明度 (默认 0.35)
      voxel_meta: dict {x_coords, y_coords, z_coords} 实测坐标 (可选)
      title: 自定义标题; None 则自动生成

    返回:
      save_path: str — 图片保存路径
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import ScalarFormatter

    vol = canonicalize_volume_3d(
        prospect_3d, input_order=input_order, voxel_meta=voxel_meta,
        caller='plot_3d_voxel_red_green')
    nz, ny, nx = vol.shape

    # ── 下采样 ──
    vol_ds = vol[::step, ::step, ::step]
    nz_ds, ny_ds, nx_ds = vol_ds.shape

    zz, yy, xx = np.meshgrid(
        np.arange(nz_ds), np.arange(ny_ds), np.arange(nx_ds), indexing='ij')

    # ── 坐标标签 ──
    z_label_meta, invert_z, _ = _vertical_axis_info(voxel_meta)
    if voxel_meta is not None:
        x_label, y_label, z_label = 'X', 'Y', z_label_meta
    else:
        x_label, y_label, z_label = 'X (voxel index)', 'Y (voxel index)', 'Z (voxel index)'

    # ── 显示掩膜: 仅高于阈值的体素 ──
    display_mask = vol_ds > threshold
    if not display_mask.any():
        print(f"  [mapper] 红绿体素: 无体素超过阈值 {threshold}, 全部体素参与渲染")
        display_mask = np.ones_like(vol_ds, dtype=bool)

    # ── 体素颜色: 红绿色标 (向量化) ──
    red_green_cmap = LinearSegmentedColormap.from_list(
        'red_yellow_green',
        ['#006600', '#33aa33', '#88cc44', '#ffdd00', '#ff8800', '#ee4400', '#cc0000'], N=256)
    norm = plt.Normalize(0, 1)
    face_colors = red_green_cmap(norm(vol_ds))  # 直接向量化映射 (ny,nz,nx) → (ny,nz,nx,4)

    # ── 渲染: 实心立方体 ──
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    display_mask = vol_ds > threshold
    ax.voxels(display_mask, facecolors=face_colors, edgecolor='k', linewidth=0.1, alpha=0.8)

    # ── Colorbar ──
    sm = plt.cm.ScalarMappable(cmap=red_green_cmap, norm=norm)
    sm.set_array([])
    cbar = _add_equal_colorbar(fig, sm, ax, pad=0.1)
    cbar.set_label('成矿前景概率', fontsize=11)
    cbar.set_ticks(np.linspace(0, 1, 6))

    # ── 坐标轴 ──
    _format_axes_utm(ax)
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_zlabel(z_label, fontsize=11)

    # ── 标题 ──
    if title is None:
        n_vis = int(display_mask.sum())
        pct_vis = 100 * n_vis / max(display_mask.size, 1)
        title = (f'3D成矿前景体\n'
                 f'(绿=低概率 → 黄=中概率 → 红=高概率, '
                 f'阈值 > {threshold:.2f}, 显示 {pct_vis:.1f}%)')
    ax.set_title(title, fontsize=13, fontweight='bold')

    ax.view_init(elev=elev, azim=azim)
    if invert_z:
        ax.invert_zaxis()

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/prospect_volume_3d_red_green.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    n_vis = int(display_mask.sum())
    print(f"  [mapper] 3D红绿体素图已保存: {save_path} "
          f"(n={n_vis}/{display_mask.size}, threshold>{threshold})")
    return save_path


# ============================================================================
# Part 2d: Marching Cubes 等值面 — 连续三维地质体
# ============================================================================

def plot_orebody_isosurface(prospect_volume, voxel_meta=None,
                             levels=ENVELOPE_THRESHOLDS,
                             colors=None,
                             alphas=None,
                             step=1,
                             save_path=None, elev=25, azim=-60,
                             figsize=(14, 10), dpi=200,
                             title='矿体三维等值面', input_order='DHW',
                             valid_mask=None, return_details=False):
    """Render raw-probability isosurfaces; levels are shown in the legend."""
    from skimage.measure import marching_cubes

    requested_levels = [float(level) for level in levels]
    if not requested_levels or not all(np.isfinite(requested_levels)):
        raise ValueError('levels must contain finite values')
    if any(level < 0.0 or level > 1.0 for level in requested_levels):
        raise ValueError('levels must be in the raw probability range [0, 1]')
    if len(set(requested_levels)) != len(requested_levels):
        raise ValueError('levels must be unique')
    if colors is None:
        if len(requested_levels) == 3:
            colors = ('#4caf50', '#ffeb3b', '#f44336')
        else:
            colors = tuple(plt.cm.viridis(
                i / max(len(requested_levels) - 1, 1))
                for i in range(len(requested_levels)))
    if alphas is None:
        if len(requested_levels) == 3:
            alphas = (0.4, 0.6, 1.0)
        else:
            alphas = tuple(0.35 + 0.55 * i /
                           max(len(requested_levels) - 1, 1)
                           for i in range(len(requested_levels)))
    if len(colors) != len(requested_levels):
        raise ValueError('colors must have one entry per level')
    if len(alphas) != len(requested_levels):
        raise ValueError('alphas must have one entry per level')
    vol = canonicalize_volume_3d(
        prospect_volume, input_order=input_order, voxel_meta=voxel_meta,
        caller='plot_orebody_isosurface')
    if not np.issubdtype(vol.dtype, np.number):
        raise ValueError('plot_orebody_isosurface: volume must be numeric')
    nz, ny, nx = vol.shape

    if voxel_meta is not None:
        coords = {
            'x': np.asarray(voxel_meta.get('x_coords', np.arange(nx))),
            'y': np.asarray(voxel_meta.get('y_coords', np.arange(ny))),
            'z': np.asarray(voxel_meta.get('z_coords', np.arange(nz))),
        }
        expected_lengths = {'x': nx, 'y': ny, 'z': nz}
        for axis, values in coords.items():
            if values.ndim != 1 or len(values) != expected_lengths[axis]:
                raise ValueError(
                    f'plot_orebody_isosurface: {axis}_coords length '
                    f'{len(values)} != volume axis {expected_lengths[axis]}')
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f'plot_orebody_isosurface: {axis}_coords must be finite')
    else:
        coords = {'x': np.arange(nx), 'y': np.arange(ny), 'z': np.arange(nz)}

    finite_mask = np.isfinite(vol)
    if valid_mask is None:
        mask = finite_mask
        mask_source = 'finite_volume'
    else:
        mask = canonicalize_volume_3d(
            np.asarray(valid_mask, dtype=bool), input_order=input_order,
            voxel_meta=voxel_meta, caller='plot_orebody_isosurface.valid_mask')
        if mask.shape != vol.shape:
            raise ValueError(f'valid_mask shape {mask.shape} != volume {vol.shape}')
        mask &= finite_mask
        mask_source = 'provided_mask_and_finite_volume'

    step = max(int(step), 1)
    vol_ds = np.where(finite_mask, vol, 0.0)[::step, ::step, ::step]
    mask_ds = mask[::step, ::step, ::step]
    coords_ds = {axis: values[::step] for axis, values in coords.items()}
    z_label_meta, invert_z, z_axis_mode = _vertical_axis_info(voxel_meta)
    details = {
        'status': 'skipped',
        'reason': None,
        'requested_levels': requested_levels,
        'rendered_levels': [],
        'skipped_levels': [],
        'level_reasons': {},
        'step': step,
        'shape_zyx': [int(value) for value in vol.shape],
        'mask_voxels': int(mask.sum()),
        'mask_source': mask_source,
        'boundary_policy': 'marching_cubes_mask',
        'z_axis_mode': z_axis_mode,
    }
    if not np.any(mask_ds):
        details['reason'] = 'empty_valid_mask'
        return details if return_details else None
    finite_values = vol[mask]
    if finite_values.size == 0:
        details['reason'] = 'no_finite_values_in_mask'
        return details if return_details else None
    data_min = float(np.min(finite_values))
    data_max = float(np.max(finite_values))

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    legend_handles = []
    for lv, clr, alp in zip(requested_levels, colors, alphas):
        if lv < data_min or lv > data_max or data_min == data_max:
            details['skipped_levels'].append(lv)
            details['level_reasons'][str(lv)] = 'level_outside_data_range'
            continue
        try:
            vertices, faces, _, _ = marching_cubes(
                vol_ds.astype(np.float32), level=lv, mask=mask_ds)
            if len(vertices) == 0 or len(faces) == 0:
                details['skipped_levels'].append(lv)
                details['level_reasons'][str(lv)] = 'no_surface'
                continue
            # skimage vertices are (z, y, x); map them to world (x, y, z).
            z_idx = np.clip(vertices[:, 0], 0, max(len(coords_ds['z']) - 1, 0))
            y_idx = np.clip(vertices[:, 1], 0, max(len(coords_ds['y']) - 1, 0))
            x_idx = np.clip(vertices[:, 2], 0, max(len(coords_ds['x']) - 1, 0))
            x_world = np.interp(x_idx, np.arange(len(coords_ds['x'])), coords_ds['x'])
            y_world = np.interp(y_idx, np.arange(len(coords_ds['y'])), coords_ds['y'])
            z_world = np.interp(z_idx, np.arange(len(coords_ds['z'])), coords_ds['z'])
            verts_world = np.column_stack([x_world, y_world, z_world])
            mesh = Poly3DCollection(verts_world[faces], alpha=alp,
                                    facecolor=clr, edgecolor='none')
            ax.add_collection3d(mesh)
            legend_handles.append(Patch(
                facecolor=clr, edgecolor='none', alpha=alp,
                label=f'成矿概率 ≥ {lv:g}'))
            details['rendered_levels'].append(lv)
        except Exception as exc:
            details['skipped_levels'].append(lv)
            details['level_reasons'][str(lv)] = 'marching_cubes_error'
            print(f'  等值面 lv={lv}: {exc}')

    if not details['rendered_levels']:
        details['reason'] = 'no_surface_in_range'
        plt.close(fig)
        return details if return_details else None

    details['status'] = 'generated'
    details['data_range'] = [data_min, data_max]
    ax.set_xlabel('X', fontsize=11)
    ax.set_ylabel('Y', fontsize=11)
    ax.set_zlabel(z_label_meta, fontsize=11)
    _format_axes_utm(ax)
    _xr = max(float(np.ptp(coords_ds['x'])), 1.0)
    _yr = max(float(np.ptp(coords_ds['y'])), 1.0)
    _zr = max(float(np.ptp(coords_ds['z'])), 1.0)
    ax.set_box_aspect((_xr, _yr, displayed_vertical_box_aspect(_xr, _yr, _zr)))
    ax.set_xlim(float(coords_ds['x'][0]), float(coords_ds['x'][-1]))
    ax.set_ylim(float(coords_ds['y'][0]), float(coords_ds['y'][-1]))
    ax.set_zlim(float(coords_ds['z'][0]), float(coords_ds['z'][-1]))
    from matplotlib.ticker import MaxNLocator
    for _axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        _axis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_title(
        f'{title}\n坐标数值为真实 X/Y/Z；Z 显示按统一比例增强',
        fontsize=13, fontweight='bold')
    ax.view_init(elev=elev, azim=azim)
    if invert_z:
        ax.invert_zaxis()
    legend_linear_scale = np.sqrt(1.5)
    ax.legend(handles=legend_handles, title='等值面阈值', loc='upper left',
              frameon=True, fontsize=9 * legend_linear_scale,
              title_fontsize=10 * legend_linear_scale,
              borderpad=0.4 * legend_linear_scale,
              labelspacing=0.5 * legend_linear_scale,
              handlelength=2.0 * legend_linear_scale,
              handleheight=0.7 * legend_linear_scale,
              handletextpad=0.8 * legend_linear_scale)

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/orebody_isosurface.png'
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    details['path'] = str(save_path)
    print(f'  [isosurface] 等值面已保存: {save_path} '
          f'(levels={tuple(details["rendered_levels"])}, step={step})')
    return details if return_details else save_path



# ============================================================================
# Part 3: Prediction vs Ground Truth Spatial Comparison
# ============================================================================

def plot_spatial_comparison(df, save_dir='./figures'):
    """
    训练/测试点的预测值 vs 真值空间对比。

    参数:
      df: DataFrame, 必须含 x, y, z, target, prediction 列
      save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # ── 左: 真值分布 ──
    sc1 = axes[0].scatter(df['x'], df['y'], c=df['target'],
                          cmap='coolwarm', s=12, edgecolors='none',
                          vmin=0, vmax=1)
    axes[0].set_title('真实矿化分布', fontsize=12)
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    axes[0].ticklabel_format(style='plain', axis='both', useOffset=False)
    axes[0].set_aspect('equal')
    _add_equal_colorbar(fig, sc1, axes[0])

    # ── 中: 预测值分布 ──
    sc2 = axes[1].scatter(df['x'], df['y'], c=df['prediction'],
                          cmap='RdYlGn', s=12, edgecolors='none',
                          vmin=0, vmax=1)
    axes[1].set_title('预测成矿前景', fontsize=12)
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    axes[1].ticklabel_format(style='plain', axis='both', useOffset=False)
    axes[1].set_aspect('equal')
    _add_equal_colorbar(fig, sc2, axes[1])

    # ── 右: 误差分布 ──
    error = df['prediction'] - df['target']
    sc3 = axes[2].scatter(df['x'], df['y'], c=error,
                          cmap='RdBu_r', s=12, edgecolors='none',
                          vmin=-1, vmax=1)
    axes[2].set_title('预测误差 (预测-真实)', fontsize=12)
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    axes[2].ticklabel_format(style='plain', axis='both', useOffset=False)
    axes[2].set_aspect('equal')
    _add_equal_colorbar(fig, sc3, axes[2])

    plt.tight_layout()
    fname = os.path.join(save_dir, 'spatial_comparison.png')
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [mapper] 空间对比图已保存: {fname}")
    return fname


def plot_3d_drillhole_comparison(drillhole_df, save_path=None,
                                  elev=20, azim=-45):
    """
    钻孔轨迹上的真值 vs 预测值三维对比 (v0.5.1: 高前景阈值0.60, 去黑边, 添加量化标注)。

    参数:
      drillhole_df: DataFrame, 含 hole_id, x, y, z/z_absolute, target, prediction
      save_path: 保存路径
      elev, azim: 3D视角
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    # ── 自动检测 Z 列 (兼容 interval 数据的 z_absolute) ──
    z_col = 'z_absolute' if 'z_absolute' in drillhole_df.columns else 'z'

    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_subplot(111, projection='3d')

    holes = drillhole_df['hole_id'].unique()
    cmap = plt.cm.tab20

    # ── 量化指标计算 ──
    yt = drillhole_df['target'].values.astype(float)
    yp = drillhole_df['prediction'].values.astype(float)
    rmse_val = np.sqrt(mean_squared_error(yt, yp))
    r2_val = r2_score(yt, yp)
    mae_val = mean_absolute_error(yt, yp)
    # 二分类指标
    yp_bin = (yp >= 0.6).astype(int)
    tp = ((yt == 1) & (yp_bin == 1)).sum()
    fp = ((yt == 0) & (yp_bin == 1)).sum()
    fn = ((yt == 1) & (yp_bin == 0)).sum()
    tn = ((yt == 0) & (yp_bin == 0)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(yt) if len(yt) > 0 else 0

    for i, hole_id in enumerate(holes):
        hole_data = drillhole_df[drillhole_df['hole_id'] == hole_id].sort_values(z_col)
        color = cmap(i % 20)

        # 钻孔轨迹
        ax.plot(hole_data['x'], hole_data['y'], hole_data[z_col],
                color=color, linewidth=2, alpha=0.5, label=f'{hole_id}')

        # 真值标记 (无黑边)
        mineralized = hole_data[hole_data['target'] == 1]
        if len(mineralized) > 0:
            ax.scatter(mineralized['x'], mineralized['y'], mineralized[z_col],
                       color='red', s=40, marker='^', edgecolors='none',
                       alpha=0.9, label='_nolegend_')

        # 高预测标记 (阈值=0.60, 无黑边)
        high_pred = hole_data[hole_data['prediction'] >= 0.6]
        if len(high_pred) > 0:
            ax.scatter(high_pred['x'], high_pred['y'], high_pred[z_col],
                       color='yellow', s=25, marker='o', edgecolors='none',
                       alpha=0.6, label='_nolegend_')

    # 图例
    legend_elements = [
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor='red',
                   markersize=10, label='Known Mineralization'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='yellow',
                    markersize=8, label='预测高前景 (≥0.60)'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

    ax.set_xlabel('X', fontsize=11)
    ax.set_ylabel('Y', fontsize=11)
    _format_axes_utm(ax)
    ax.set_zlabel('Z absolute elevation (m)\n(绝对高程)', fontsize=11)

    # ── 量化标注 (左上角文本框) ──
    stats_text = (
        f'量化评估 (阈值=0.60):\n'
        f'RMSE = {rmse_val:.4f}\n'
        f'R²   = {r2_val:.4f}\n'
        f'MAE  = {mae_val:.4f}\n'
        f'F1   = {f1:.4f}\n'
        f'Prec = {precision:.4f}\n'
        f'Rec  = {recall:.4f}\n'
        f'Acc  = {accuracy:.4f}\n'
        f'TP={tp} FP={fp}\n'
        f'FN={fn} TN={tn}'
    )
    ax.text2D(0.02, 0.98, stats_text, transform=ax.transAxes,
              fontsize=8, verticalalignment='top',
              fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))

    ax.set_title('3D钻井: 真实矿化 vs 预测', fontsize=13, fontweight='bold')
    ax.view_init(elev=elev, azim=azim)

    if save_path is None:
        os.makedirs('./figures', exist_ok=True)
        save_path = './figures/3d_drillhole_comparison.png'
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  [mapper] 3D 钻孔对比图已保存: {save_path}")
    return save_path


# ============================================================================
# Part 4: Comprehensive Dashboard
# ============================================================================

def generate_full_dashboard(trainer, test_loader, feature_cols,
                             spatial_cols, train_df, test_df,
                             prospect_map=None, prospect_volume=None,
                             save_dir='./figures'):
    """
    生成完整可视化的综合面板。

    一键生成所有图表:
      - 量化评估图 (ROC, PR, 混淆矩阵, 分布, 阈值分析)
      - 2D 前景图 + 钻孔叠加
      - 空间预测 vs 真值对比
      - 3D 钻孔轨迹对比 (若数据包含 hole_id)
      - 3D 前景体 (若提供体素数据)

    参数:
      trainer: ACAWLR_TabularTrainer (已加载最佳模型)
      test_loader: DataLoader
      feature_cols: 特征列
      spatial_cols: 空间坐标列
      train_df: 训练集 DataFrame (含原始坐标和 target)
      test_df: 测试集 DataFrame
      prospect_map: (nx, ny) 或 None
      prospect_volume: (nx, ny, nz) 或 None
      save_dir: 输出目录

    返回:
      metrics: dict, 量化指标汇总
    """
    os.makedirs(save_dir, exist_ok=True)
    print("  ACAWLR 综合可视化面板")

    # ── 1. 获取测试集预测结果 ──
    print("\n[1/5] 计算预测结果...")
    test_preds = trainer.predict(test_loader)
    y_true = test_df['target'].values.astype(float)
    y_pred = test_preds.flatten()
    test_df = test_df.copy()
    test_df['prediction'] = y_pred

    # ── 2. 量化评估图表 ──
    print("\n[2/5] 生成量化评估图表...")
    from .metrics_viz import plot_all_quantitative
    quant_metrics = plot_all_quantitative(y_true, y_pred, save_dir, prefix='acawlr_')

    # ── 3. 2D/3D 前景图 ──
    print("\n[3/5] 生成空间前景图...")
    if prospect_map is not None:
        # 构建坐标网格
        x_min, x_max = train_df['x'].min(), train_df['x'].max()
        y_min, y_max = train_df['y'].min(), train_df['y'].max()
        grid_x = np.linspace(x_min, x_max, prospect_map.shape[0])
        grid_y = np.linspace(y_min, y_max, prospect_map.shape[1])

        # 合并训练和测试集的空间位置
        all_points = pd.concat([train_df, test_df])

        plot_2d_prospect_slice(
            grid_x, grid_y, prospect_map,
            train_points=all_points,
            title='Mineral Prospectivity Map with Drillholes',
            save_path=os.path.join(save_dir, 'prospect_map_2d.png'),
        )

        # 空间对比
        plot_spatial_comparison(
            test_df,
            save_dir=save_dir,
        )

    if prospect_volume is not None:
        plot_3d_prospect_volume(
            prospect_volume, threshold=PRODUCTION_THRESHOLD, step=2,
            save_path=os.path.join(save_dir, 'prospect_volume_3d.png'),
        )

    # ── 4. 3D 钻孔轨迹对比 ──
    print("\n[4/5] 生成钻孔对比图...")
    if 'hole_id' in test_df.columns:
        plot_3d_drillhole_comparison(
            test_df,
            save_path=os.path.join(save_dir, '3d_drillhole_comparison.png'),
        )

    # ── 5. 保存完整评估结果 ──
    print("\n[5/5] 保存评估结果...")
    results = {
        **quant_metrics,
        'n_test_samples': len(y_true),
        'positive_ratio': y_true.mean(),
        'predicted_positive_ratio': (y_pred >= 0.6).mean(),
    }

    import json
    results_path = os.path.join(save_dir, 'evaluation_summary.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump({k: (v.tolist() if isinstance(v, np.ndarray) else
                        float(v) if isinstance(v, (np.floating, np.integer)) else v)
                   for k, v in results.items()}, f, indent=2, ensure_ascii=False)

    print(f"\n  所有图表已保存到: {save_dir}/")
    print(f"    - roc_pr_curve.png")
    print(f"    - confusion_matrix.png")
    print(f"    - prediction_distribution.png")
    print(f"    - threshold_analysis.png")
    if prospect_map is not None:
        print(f"    - prospect_map_2d.png")
        print(f"    - spatial_comparison.png")
    if prospect_volume is not None:
        print(f"    - prospect_volume_3d.png")
    if 'hole_id' in test_df.columns:
        print(f"    - 3d_drillhole_comparison.png")
    print(f"    - evaluation_summary.json")
    print(f"\n  定量评估汇总:")
    for k, v in results.items():
        if isinstance(v, (float, np.floating)):
            print(f"    {k}: {v:.4f}")

    return results
