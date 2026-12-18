#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 矿体/岩体三维可视化模块

提供三种核心三维地质可视化:
  1. plot_3d_drillhole_with_orebody  — 钻井岩性分段 + ACAWLR预测矿体叠加
  2. plot_orebody_pointcloud_3d       — 矿体点云 (各向异性建模结果)
  3. plot_lithology_pointcloud_3d     — 岩体点云 (按岩性着色)

几何约定:
  - z_absolute = elevation - depth (标高感知, ACAWLR 全局约定)
  - 坐标系统: 投影/地图坐标 (X, Y, Z 均为米)
  - 各向异性建模结果: 通过 ASPNN 体素预测或表格预测提供
"""

import numpy as np
import pandas as pd
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from ._mpl_compat import *  # v0.9.4: matplotlib 3.9.0 兼容
from ..cli_logging import vprint


def _add_equal_colorbar(fig, mappable, ax, width='3%', pad=0.05):
    """添加与 axes 等高的色标带."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    try:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes(
            "right", size=width, pad=pad, axes_class=plt.Axes)
        return fig.colorbar(mappable, cax=cax)
    except Exception:
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + pad, pos.y0, 0.02, pos.height])
        return fig.colorbar(mappable, cax=cax)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.default'] = 'regular'


def _format_axes_utm(ax):
    """统一 3D 坐标轴格式: UTM 米, 无科学计数法."""
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)


from .drillhole_3d_viz import (
    _depth_to_xyz,
    _build_hole_points,
    _resolve_color_map,
    DEFAULT_LITH_COLORS,
    DEFAULT_ALTERATION_COLORS,
    DEFAULT_ROCK_TYPE_COLORS,
)
from .spatial_field_viz import draw_coordinate_box
from .volume_axes import canonicalize_volume_3d


# ==============================================================================
# 矿体概率 colormap: 白 → 黄 → 橙 → 深红 (用于矿化概率)
# ==============================================================================

_CMAP_ORE_PROB = LinearSegmentedColormap.from_list(
    'ore_probability',
    ['#ffffff', '#fff7bc', '#fec44f', '#f39c34', '#d95f0e', '#993404', '#662506'],
    N=256)

# 矿体点云分层色 (低 → 高概率)
_CMAP_ORE_LAYER = LinearSegmentedColormap.from_list(
    'ore_layered',
    ['#ffe0b2', '#ffcc80', '#ff9800', '#f57c00', '#e65100', '#bf360c'],
    N=256)


# ==============================================================================
# 内部辅助: 岩性→保留大类映射
# ==============================================================================

_LITH_CLASS_MAP = {
    '砾岩': 'sandstone', '砂砾岩': 'sandstone', '粗砾岩': 'sandstone',
    '粗砂岩': 'sandstone', '中砂岩': 'sandstone', '砂岩': 'sandstone',
    '细砂岩': 'sandstone', '粉砂岩': 'siltstone',
    '泥岩': 'mudstone', '炭质泥岩': 'mudstone', '碳质泥岩': 'mudstone',
    '炭': 'carbon',
}

_LITH_CLASS_STYLES = {
    'sandstone': {'marker': 'o', 'size_mult': 1.0, 'zorder': 3},
    'siltstone': {'marker': 'o', 'size_mult': 0.85, 'zorder': 2},
    'mudstone':  {'marker': 's', 'size_mult': 0.9, 'zorder': 2},
    'carbon':    {'marker': 's', 'size_mult': 1.1, 'zorder': 4},
}


def _classify_lith(lith_str):
    """将允许的岩性字符串映射到大类键；其余返回 None。"""
    if not isinstance(lith_str, str):
        return None
    for key, cls_name in _LITH_CLASS_MAP.items():
        if key in lith_str:
            return cls_name
    return None


# ==============================================================================
# 函数1: 钻井岩性分段 + ACAWLR 预测矿体
# ==============================================================================

def plot_3d_drillhole_with_orebody(
        collar=None, intervals=None, strat_model=None,
        category_col='lithology', cat_colors=None,
        asppn_volume=None, voxel_meta=None,
        pred_df=None, prob_threshold=0.3,
        azimuth=0.0, dip=90.0,
        segment_lw=6, ore_highlight_lw=12,
        collar_lw=1.2,
        elev=25, azim=-55,
        title=None, save_path=None,
        figsize=(16, 12), dpi=150,
        show_legend=True, legend_ncol=2):
    """
    三维钻孔绘制: 岩性分段着色 + ACAWLR 各向异性建模预测矿体高亮叠加。

    三层渲染:
      Layer 1 — 灰色钻孔中心线 (骨架)
      Layer 2 — 彩色岩性分段 (lithology/grain_size 着色)
      Layer 3 — ACAWLR 预测矿体高亮 (半透明粗线标记, 概率越高越不透明)

    参数:
      collar: DataFrame, 钻孔口信息 (hole_id, x, y, elevation)
      intervals: DataFrame, 区间表 (hole_id, depth_from, depth_to, lithology, ...)
      strat_model: StratigraphicModel 或 MiningAreaManager (替代 collar+intervals)
      category_col: 着色类别列名, 默认 'lithology'
      cat_colors: dict {category: '#hex'}
      asppn_volume: (D,H,W) ndarray — ASPNN 预测概率体, 需 voxel_meta
      voxel_meta: dict {x_coords, y_coords, z_coords, origin, spacing}
      pred_df: DataFrame — 预测结果表 (hole_id, depth_from, depth_to, probability)
      prob_threshold: 矿体显示最低概率阈值
      azimuth, dip: 默认方位角/倾角
      segment_lw: 岩性分段线宽
      ore_highlight_lw: 矿体高亮线宽
      collar_lw: 钻孔中心线宽
      elev, azim: 3D 视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率
      show_legend: 是否显示图例
      legend_ncol: 图例列数

    返回:
      fig, ax
    """
    # ── 从 strat_model 提取 ──
    if strat_model is not None:
        from ..stratigraphy import StratigraphicModel, MiningAreaManager
        if isinstance(strat_model, MiningAreaManager):
            all_segs, all_collars = [], []
            for area_name, model in strat_model:
                seg_df = model.get_all_segments_df()
                if not seg_df.empty:
                    seg_df['mining_area'] = area_name
                    all_segs.append(seg_df)
                for hid, col in model.columns.items():
                    all_collars.append({
                        'hole_id': hid, 'x': col.x, 'y': col.y,
                        'elevation': col.elevation,
                        'z_top': col.elevation,
                        'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                        'total_depth': col.total_depth,
                    })
            intervals = pd.concat(all_segs, ignore_index=True) if all_segs else pd.DataFrame()
            collar = pd.DataFrame(all_collars) if all_collars else pd.DataFrame()
        elif isinstance(strat_model, StratigraphicModel):
            intervals = strat_model.get_all_segments_df()
            c_rows = []
            for hid, col in strat_model.columns.items():
                c_rows.append({
                    'hole_id': hid, 'x': col.x, 'y': col.y,
                    'elevation': col.elevation,
                    'z_top': col.elevation,
                    'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                    'total_depth': col.total_depth,
                })
            collar = pd.DataFrame(c_rows)

    if collar is None or len(collar) == 0:
        raise ValueError("collar 数据为空, 无法绘制")

    # ── 规范化 intervals ──
    if intervals is not None and not intervals.empty:
        intervals = intervals.copy()
        for src, dst in [('depth_from', 'depth_from'), ('from_m', 'depth_from'),
                          ('from', 'depth_from'), ('depth_to', 'depth_to'),
                          ('to_m', 'depth_to'), ('to', 'depth_to')]:
            if src != dst and src in intervals.columns and dst not in intervals.columns:
                intervals[dst] = intervals[src]

    # ── 颜色映射 ──
    if cat_colors is None and intervals is not None and not intervals.empty:
        if category_col in intervals.columns:
            if category_col == 'lithology' or category_col == 'grain_size':
                cat_colors = DEFAULT_LITH_COLORS
            elif category_col == 'alteration':
                cat_colors = DEFAULT_ALTERATION_COLORS
            elif category_col == 'rock_type':
                cat_colors = DEFAULT_ROCK_TYPE_COLORS
    if cat_colors is None:
        cat_colors = _resolve_color_map(
            cat_colors,
            intervals[category_col].values
            if intervals is not None and not intervals.empty
               and category_col in intervals.columns
            else None)

    # ── 验证 cat_colors ──
    if cat_colors is None:
        cat_colors = {}

    # ── 处理 ASPNN 体素: 反查每个钻孔区间的平均预测概率 ──
    ore_probs_by_hole = {}
    if asppn_volume is not None and voxel_meta is not None:
        vol = np.asarray(asppn_volume).squeeze()
        xc = np.asarray(voxel_meta['x_coords'])
        yc = np.asarray(voxel_meta['y_coords'])
        zc = np.asarray(voxel_meta['z_coords'])
        dx = float(voxel_meta.get('spacing', [1,1,1])[0])
        dy = float(voxel_meta.get('spacing', [1,1,1])[1])
        dz = float(voxel_meta.get('spacing', [1,1,1])[2])
        origin = np.asarray(voxel_meta.get('origin', [xc[0], yc[0], zc[0]]))

        # 预计算每个钻孔每个深度的最近体素概率
        for _, h in collar.iterrows():
            hid = h['hole_id']
            ore_probs_by_hole[hid] = {}
            z_top = h.get('elevation', h.get('z_top', 0))
            z_bot = h.get('z_bottom', z_top - h.get('total_depth', 100))
            # 沿深度采样
            z_samples = np.arange(z_bot, z_top, 5.0)
            for zs in z_samples:
                ix = int(np.floor((h['x'] - origin[0]) / dx))
                iy = int(np.floor((h['y'] - origin[1]) / dy))
                iz = int(np.floor((zs - origin[2]) / dz))
                ix_c = min(max(ix, 0), vol.shape[2] - 1) if vol.ndim == 3 else 0
                iy_c = min(max(iy, 0), vol.shape[1] - 1) if vol.ndim >= 2 else 0
                iz_c = min(max(iz, 0), vol.shape[0] - 1)
                if vol.ndim == 3:
                    prob = float(vol[iz_c, iy_c, ix_c])
                elif vol.ndim == 2:
                    prob = float(vol[iy_c, ix_c])
                else:
                    prob = 0.0
                ore_probs_by_hole[hid][zs] = prob

    # ── 处理 pred_df: 构建钻孔→深度→概率映射 ──
    if pred_df is not None and not pred_df.empty:
        pdf = pred_df.copy()
        if 'hole_id' not in pdf.columns:
            raise ValueError("pred_df 必须包含 'hole_id' 列")
        if 'depth_from' not in pdf.columns:
            if 'from_m' in pdf.columns:
                pdf['depth_from'] = pdf['from_m']
            elif 'depth' in pdf.columns:
                pdf['depth_from'] = pdf['depth']
        if 'depth_to' not in pdf.columns:
            if 'to_m' in pdf.columns:
                pdf['depth_to'] = pdf['to_m']
            elif 'depth' in pdf.columns:
                pdf['depth_to'] = pdf['depth'] + 1.0
        if 'probability' not in pdf.columns:
            if 'prob' in pdf.columns:
                pdf['probability'] = pdf['prob']
            elif 'target' in pdf.columns:
                pdf['probability'] = pdf['target'].astype(float)

        for _, row in pdf.iterrows():
            hid = row['hole_id']
            if hid not in ore_probs_by_hole:
                ore_probs_by_hole[hid] = {}
            d_mid = (row.get('depth_from', 0) + row.get('depth_to', 0)) / 2.0
            prob = float(row.get('probability', 0))
            ore_probs_by_hole[hid][d_mid] = max(
                ore_probs_by_hole[hid].get(d_mid, 0), prob)

    # ── 创建图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ═══════════════════════════════════════════════════════════════
    # Layer 1: 钻孔灰色中心线
    # ═══════════════════════════════════════════════════════════════
    for _, h in collar.iterrows():
        hole_az = h.get('azimuth', azimuth)
        hole_dip = h.get('dip', dip)
        pts = _build_hole_points(h, azimuth=hole_az, dip=hole_dip)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                color='gray', lw=collar_lw, alpha=0.5, zorder=1)

    # ═══════════════════════════════════════════════════════════════
    # Layer 2: 岩性分段着色
    # ═══════════════════════════════════════════════════════════════
    plotted_cats = set()
    ore_segments_drawn = []  # 记录矿体段用于图例

    if intervals is not None and not intervals.empty:
        for _, seg in intervals.iterrows():
            hid = seg['hole_id']
            h_match = collar[collar['hole_id'] == hid]
            if len(h_match) == 0:
                continue
            h = h_match.iloc[0]
            hole_az = h.get('azimuth', azimuth)
            hole_dip = h.get('dip', dip)

            d_from = seg.get('depth_from', 0)
            d_to = seg.get('depth_to', 0)
            cat = seg.get(category_col, 'unknown')

            x1, y1, z1 = _depth_to_xyz(h, d_from, azimuth=hole_az, dip=hole_dip)
            x2, y2, z2 = _depth_to_xyz(h, d_to, azimuth=hole_az, dip=hole_dip)

            # ── v0.9.3: 使用实测矿化段着色 (mineralized 列 > 0 即为矿体) ──
            is_ore = False
            ore_val = 0.0
            if 'mineralized' in seg.index and seg.get('mineralized', 0) > 0:
                is_ore = True
                ore_val = float(seg['mineralized'])
            elif 'target' in seg.index and seg.get('target', 0) > 0:
                is_ore = True
                ore_val = 1.0

            if is_ore:
                # ── 矿体高亮: 粗半透明红色管 (实测真值) ──
                ax.plot([x1, x2], [y1, y2], [z1, z2],
                        color='#e74c3c', lw=ore_highlight_lw,
                        alpha=0.7, solid_capstyle='round', zorder=10)
                ore_segments_drawn.append(1.0)

            # ── 岩性颜色 (所有段都画) ──
            color = cat_colors.get(str(cat), '#cccccc')
            label = str(cat) if str(cat) not in plotted_cats else None
            if label is not None:
                plotted_cats.add(str(cat))

            ax.plot([x1, x2], [y1, y2], [z1, z2],
                    color=color, lw=segment_lw, solid_capstyle='butt',
                    label=label, zorder=2 if not is_ore else 9,
                    alpha=0.85)

    # ── 矿体图例条 (单独添加) ──
    if ore_segments_drawn:
        ax.plot([], [], [], color='#e74c3c', lw=ore_highlight_lw,
                alpha=0.7, label=f'实测矿化段 (n={len(ore_segments_drawn)})',
                solid_capstyle='round')

    # ═══════════════════════════════════════════════════════════════
    # 坐标轴 & 视角
    # ═══════════════════════════════════════════════════════════════
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知)')
    _format_axes_utm(ax)

    ore_count = len(ore_segments_drawn)
    mean_ore = np.mean(ore_segments_drawn) if ore_segments_drawn else 0
    ax.set_title(
        title or f'3D钻孔岩性分段 + ACAWLR预测矿体\n'
                 f'(矿化段: {ore_count}, 平均概率: {mean_ore:.3f})',
        fontweight='bold', fontsize=13)
    ax.view_init(elev=elev, azim=azim)

    if show_legend and plotted_cats:
        ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1),
                  ncol=legend_ncol, title=category_col)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        vprint(f"  3D钻孔+矿体图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 函数2: 矿体点云 — 各向异性建模结果
# ==============================================================================

def plot_orebody_pointcloud_3d(
        asppn_volume=None, voxel_meta=None,
        sample_points=None, sample_values=None,
        prob_threshold=0.3,
        cmap=None,
        point_size_base=12,
        max_display_points=12000,
        show_coord_box=True,
        show_colorbar=True,
        colorbar_label='矿化概率',
        elev=25, azim=-55,
        title=None, save_path=None,
        figsize=(16, 12), dpi=150,
        input_order='DHW'):
    """
    矿体点云三维渲染 — 体现各向异性建模后矿体在三维空间中的形态与展布。

    数据源优先级:
      1. asppn_volume + voxel_meta (ASPNN 预测体素)
      2. sample_points + sample_values (直接提供点云)

    渲染策略:
      - 按预测概率着色 (白→黄→橙→深红)
      - 高概率体素全量绘制, 低概率体素随机降采样
      - 叠加坐标框 (Top/Base, N/S/E/W)
      - 点大小与概率正相关

    参数:
      asppn_volume: (D,H,W) ndarray — ASPNN 预测概率体
      voxel_meta: dict {x_coords, y_coords, z_coords, origin, spacing}
      sample_points: (N,3) ndarray — 直接提供点云坐标
      sample_values: (N,) ndarray — 直接提供点云值
      prob_threshold: 最低显示概率
      cmap: colormap, None=白→黄→橙→红
      point_size_base: 基准点大小
      max_display_points: 最大显示点数 (自动降采样)
      show_coord_box: 是否显示坐标框
      show_colorbar: 是否显示色条
      colorbar_label: 色条标签
      elev, azim: 3D 视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率

    返回:
      fig, ax
    """
    if cmap is None:
        cmap = _CMAP_ORE_PROB

    # ── 数据准备 ──
    if asppn_volume is not None and voxel_meta is not None:
        vol = canonicalize_volume_3d(
            asppn_volume, input_order=input_order, voxel_meta=voxel_meta,
            caller='plot_orebody_pointcloud_3d')
        xc = np.asarray(voxel_meta.get('x_coords', np.arange(vol.shape[2])))
        yc = np.asarray(voxel_meta.get('y_coords', np.arange(vol.shape[1])))
        zc = np.asarray(voxel_meta.get('z_coords', np.arange(vol.shape[0])))

        nz, ny, nx = vol.shape
        zz, yy, xx = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
        mask = (vol > prob_threshold) & np.isfinite(vol)
        probs = vol[mask]
        ix = np.clip(xx[mask], 0, len(xc) - 1)
        iy = np.clip(yy[mask], 0, len(yc) - 1)
        iz = np.clip(zz[mask], 0, len(zc) - 1)
        x_vals = xc[ix]
        y_vals = yc[iy]
        z_vals = zc[iz]

    elif sample_points is not None and sample_values is not None:
        pts = np.asarray(sample_points)
        vals = np.asarray(sample_values)
        valid = np.isfinite(vals) & (vals > prob_threshold)
        x_vals = pts[valid, 0]
        y_vals = pts[valid, 1]
        z_vals = pts[valid, 2] if pts.shape[1] >= 3 else np.zeros(valid.sum())
        probs = vals[valid]
    else:
        raise ValueError("必须提供 asppn_volume+voxel_meta 或 sample_points+sample_values")

    n_total = len(probs)
    if n_total == 0:
        print("  矿体点云: 无超过阈值的体素/采样点, 生成空白图")
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': '3d'})
        ax.set_title(title or '矿体点云 (无数据)')
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
            plt.close(fig)
        return fig, ax

    # ── 降采样: 高概率全量, 低概率降采样 ──
    if n_total > max_display_points:
        # 分层采样: 高概率层保留更多
        p_high = probs >= 0.7
        p_mid = (probs >= 0.5) & (probs < 0.7)
        p_low = probs < 0.5

        n_high = min(int(p_high.sum()), max_display_points // 2)
        n_mid = min(int(p_mid.sum()), max_display_points // 3)
        n_low = min(int(p_low.sum()), max_display_points - n_high - n_mid)

        rng = np.random.RandomState(42)
        keep_idx = []
        for mask, n_keep in [(p_high, n_high), (p_mid, n_mid), (p_low, n_low)]:
            idx = np.where(mask)[0]
            if len(idx) > n_keep:
                idx = rng.choice(idx, n_keep, replace=False)
            keep_idx.extend(idx.tolist())

        keep_idx = np.array(sorted(keep_idx))
        x_vals = x_vals[keep_idx]
        y_vals = y_vals[keep_idx]
        z_vals = z_vals[keep_idx]
        probs = probs[keep_idx]
        vprint(f"  矿体点云降采样: {n_total} → {len(probs)} 点 "
              f"(高={n_high} 中={n_mid} 低={n_low})")

    # ── 颜色和大小映射 ──
    vmin, vmax = prob_threshold, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    sizes = point_size_base * (0.3 + 0.7 * norm(probs))  # 概率越高越大

    # ── 图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ── 坐标框 (matplotlib 3.9+ 兼容: 失败时静默跳过) ──
    if show_coord_box:
        try:
            bounds = {
                'x_range': (x_vals.min(), x_vals.max()),
                'y_range': (y_vals.min(), y_vals.max()),
                'z_range': (z_vals.min(), z_vals.max()),
            }
            draw_coordinate_box(ax, bounds,
                                label_top='Top', label_base='Base',
                                fontsize=10)
        except Exception:
            pass

    # ── 分层渲染: 从低概率到高概率 (高概率在上面) ──
    thresholds = [0.3, 0.5, 0.7, 0.9]
    alphas = [0.25, 0.45, 0.65, 0.85]
    for t_low, t_high, alpha in zip(thresholds[:-1], thresholds[1:], alphas[:-1]):
        mask = (probs >= t_low) & (probs < t_high)
        if mask.any():
            ax.scatter(x_vals[mask], y_vals[mask], z_vals[mask],
                       c=probs[mask], cmap=cmap, norm=norm,
                       s=sizes[mask], alpha=alpha, edgecolors='none',
                       zorder=4)

    # 最高层 (>0.9)
    mask_high = probs >= thresholds[-1]
    if mask_high.any():
        ax.scatter(x_vals[mask_high], y_vals[mask_high], z_vals[mask_high],
                   c=probs[mask_high], cmap=cmap, norm=norm,
                   s=sizes[mask_high] * 1.3, alpha=0.9, edgecolors='none',
                   zorder=6, label=f'高概率矿体 (p≥{thresholds[-1]})')

    # ── 色条 ──
    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = _add_equal_colorbar(fig, sm, ax, pad=0.12)
        cbar.set_label(colorbar_label, fontsize=12)
        cbar.ax.tick_params(labelsize=9)

        # 阈值线
        for t in thresholds[1:]:
            cbar.ax.axhline(y=t, color='white', lw=1.0, linestyle='--', alpha=0.5)

    # ── 轴标签 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知)')
    _format_axes_utm(ax)

    ax.set_title(title or f'矿体三维点云 — ACAWLR各向异性建模结果\n'
                          f'(n={len(probs)}, p≥{prob_threshold})',
                 fontweight='bold', fontsize=14)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        vprint(f"  矿体点云图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 函数3: 岩体点云 — 按岩性着色
# ==============================================================================

def plot_lithology_pointcloud_3d(
        collar=None, intervals=None, strat_model=None,
        cat_colors=None,
        sample_interval=2.0,
        azimuth=0.0, dip=90.0,
        highlight_ore=True,
        target_column='mineralized',
        point_size=10,
        point_alpha=0.7,
        max_display_points=15000,
        show_coord_box=True,
        show_legend=True, legend_ncol=3,
        elev=25, azim=-55,
        title=None, save_path=None,
        figsize=(16, 12), dpi=150):
    """
    岩体点云三维渲染 — 按岩性着色, 体现不同岩性在空间的形态与展布。

    对每个钻孔的岩性区间沿深度采样 → 转换为3D点云坐标 → 按岩性分类着色。

    分层策略:
      - 砂岩类 (粗砂岩/中砂岩/砂砾岩/砾岩) → 暖色系 (渗透性好的主岩)
      - 泥岩类 (泥岩/炭质泥岩) → 冷灰色系 (隔水/盖层)
      - 矿化点 → 红色星标突出

    参数:
      collar: DataFrame, 钻孔口信息 (hole_id, x, y, elevation)
      intervals: DataFrame, 区间表 (hole_id, depth_from, depth_to, lithology, ...)
      strat_model: StratigraphicModel 或 MiningAreaManager (替代 collar+intervals)
      cat_colors: dict {岩性名: '#hex'} — 颜色映射, None=DEFAULT_LITH_COLORS
      sample_interval: 沿深度采样间距 (米), 默认2m
      azimuth, dip: 默认方位角/倾角
      highlight_ore: 是否高亮矿化点
      target_column: 矿化标记列名
      point_size: 基准点大小
      point_alpha: 点透明度
      max_display_points: 最大显示点数 (自动降采样)
      show_coord_box: 是否显示坐标框
      show_legend: 是否显示图例
      legend_ncol: 图例列数
      elev, azim: 3D 视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率

    返回:
      fig, ax
    """
    # ── 从 strat_model 提取 ──
    if strat_model is not None:
        from ..stratigraphy import StratigraphicModel, MiningAreaManager
        if isinstance(strat_model, MiningAreaManager):
            all_segs, all_collars = [], []
            for area_name, model in strat_model:
                seg_df = model.get_all_segments_df()
                if not seg_df.empty:
                    seg_df['mining_area'] = area_name
                    all_segs.append(seg_df)
                for hid, col in model.columns.items():
                    all_collars.append({
                        'hole_id': hid, 'x': col.x, 'y': col.y,
                        'elevation': col.elevation, 'z_top': col.elevation,
                        'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                        'total_depth': col.total_depth,
                    })
            intervals = pd.concat(all_segs, ignore_index=True) if all_segs else pd.DataFrame()
            collar = pd.DataFrame(all_collars) if all_collars else pd.DataFrame()
        elif isinstance(strat_model, StratigraphicModel):
            intervals = strat_model.get_all_segments_df()
            c_rows = []
            for hid, col in strat_model.columns.items():
                c_rows.append({
                    'hole_id': hid, 'x': col.x, 'y': col.y,
                    'elevation': col.elevation, 'z_top': col.elevation,
                    'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                    'total_depth': col.total_depth,
                })
            collar = pd.DataFrame(c_rows)

    if collar is None or len(collar) == 0:
        raise ValueError("collar 数据为空")

    # ── 规范化 intervals ──
    if intervals is not None and not intervals.empty:
        intervals = intervals.copy()
        for src, dst in [('depth_from', 'depth_from'), ('from_m', 'depth_from'),
                          ('from', 'depth_from'), ('depth_to', 'depth_to'),
                          ('to_m', 'depth_to'), ('to', 'depth_to')]:
            if src != dst and src in intervals.columns and dst not in intervals.columns:
                intervals[dst] = intervals[src]

        # 确定岩性列
        for col in ['lithology', 'grain_size', 'rock_type']:
            if col in intervals.columns:
                lith_col = col
                break
        else:
            lith_col = intervals.columns[0]
    else:
        lith_col = 'lithology'

    # ── 颜色映射 ──
    if cat_colors is None:
        cat_colors = DEFAULT_LITH_COLORS

    # ── 沿钻孔深度采样 → 3D 点云 ──
    all_x, all_y, all_z = [], [], []
    all_lith, all_is_ore = [], []
    ore_x, ore_y, ore_z = [], [], []

    if intervals is not None and not intervals.empty:
        for hid, group in intervals.groupby('hole_id'):
            h_match = collar[collar['hole_id'] == hid]
            if len(h_match) == 0:
                continue
            h = h_match.iloc[0]
            hole_az = h.get('azimuth', azimuth)
            hole_dip = h.get('dip', dip)
            group = group.sort_values('depth_from')

            for _, seg in group.iterrows():
                d_from = seg.get('depth_from', 0)
                d_to = seg.get('depth_to', 0)
                lith = seg.get(lith_col, 'unknown')
                is_ore = int(seg.get(target_column, 0) or 0) > 0

                n_samples = max(1, int(np.ceil((d_to - d_from) / sample_interval)))
                depths = np.linspace(d_from, d_to, n_samples + 1)[:-1]

                for d in depths:
                    x, y, z = _depth_to_xyz(h, d, azimuth=hole_az, dip=hole_dip)
                    all_x.append(x)
                    all_y.append(y)
                    all_z.append(z)
                    all_lith.append(str(lith))
                    all_is_ore.append(is_ore)
                    if is_ore and highlight_ore:
                        ore_x.append(x)
                        ore_y.append(y)
                        ore_z.append(z)

    if len(all_x) == 0:
        print("  岩体点云: 无有效采样点")
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': '3d'})
        ax.set_title(title or '岩体点云 (无数据)')
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
            plt.close(fig)
        return fig, ax

    all_x = np.array(all_x)
    all_y = np.array(all_y)
    all_z = np.array(all_z)
    all_lith = np.array(all_lith)

    # ── 降采样 ──
    n_total = len(all_x)
    if n_total > max_display_points:
        rng = np.random.RandomState(42)
        keep_idx = rng.choice(n_total, max_display_points, replace=False)
        all_x = all_x[keep_idx]
        all_y = all_y[keep_idx]
        all_z = all_z[keep_idx]
        all_lith = all_lith[keep_idx]
        # 也更新矿化点
        if ore_x:
            ore_mask = np.array(all_is_ore)[keep_idx]
            ore_x = all_x[ore_mask].tolist()
            ore_y = all_y[ore_mask].tolist()
            ore_z = all_z[ore_mask].tolist()
        vprint(f"  岩体点云降采样: {n_total} → {len(all_x)} 点")

    # ── 按岩性大类分组 ──
    unique_liths = sorted(set(all_lith))
    # 排序: 砂岩类在前, 泥岩类在后, 其他在最后
    lith_order = []
    for pref in ['砾岩', '砂砾岩', '粗砂岩', '中砂岩', '砂岩', '细砂岩',
                  '粉砂岩', '泥岩', '炭质泥岩', '碳质泥岩', '炭']:
        for ul in unique_liths:
            if pref in ul and ul not in lith_order:
                lith_order.append(ul)
    for ul in unique_liths:
        if ul not in lith_order:
            lith_order.append(ul)

    # ── 图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ── 坐标框 ──
    if show_coord_box:
        bounds = {
            'x_range': (all_x.min(), all_x.max()),
            'y_range': (all_y.min(), all_y.max()),
            'z_range': (all_z.min(), all_z.max()),
        }
        draw_coordinate_box(ax, bounds,
                            label_top='Top', label_base='Base',
                            fontsize=10)

    # ── 按岩性逐类绘制 ──
    plotted_labels = set()
    for lith_name in lith_order:
        mask = all_lith == lith_name
        if not mask.any():
            continue

        lith_class = _classify_lith(lith_name)
        if lith_class is None:
            continue
        style = _LITH_CLASS_STYLES[lith_class]
        color = cat_colors.get(lith_name, '#cccccc')
        sz = point_size * style['size_mult']

        # 确保 label 唯一
        label = lith_name if lith_name not in plotted_labels else None
        if label is not None:
            plotted_labels.add(lith_name)

        ax.scatter(all_x[mask], all_y[mask], all_z[mask],
                   c=color, s=sz, alpha=point_alpha,
                   marker=style['marker'],
                   edgecolors='none',
                   label=label,
                   zorder=style['zorder'])

    # ── 矿化点高亮 ──
    if highlight_ore and ore_x and len(ore_x) > 0:
        ore_x_arr = np.array(ore_x)
        ore_y_arr = np.array(ore_y)
        ore_z_arr = np.array(ore_z)
        ax.scatter(ore_x_arr, ore_y_arr, ore_z_arr,
                   c='#e74c3c', s=point_size * 2.0, alpha=0.95,
                   marker='*', edgecolors='darkred',
                   linewidth=0.3, zorder=10,
                   label='矿化点 ★')

    # ── 钻孔口标注 ──
    for _, h in collar.iterrows():
        cx = h.get('x', 0)
        cy = h.get('y', 0)
        cz = h.get('elevation', h.get('z_top', 0))
        ax.scatter([cx], [cy], [cz], c='black', s=30, marker='^',
                   edgecolors='gray', linewidth=0.5, zorder=8, alpha=0.7)
        if 'hole_id' in h:
            ax.text(cx, cy, cz, f"  {h['hole_id']}", fontsize=7, zorder=9, alpha=0.8)

    # ── 轴标签 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知)')
    _format_axes_utm(ax)

    ax.set_title(title or f'岩体三维点云 — {len(lith_order)} 种岩性\n'
                          f'(采样间距={sample_interval}m, n={len(all_x)})',
                 fontweight='bold', fontsize=14)
    ax.view_init(elev=elev, azim=azim)

    if show_legend and plotted_labels:
        ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1),
                  ncol=legend_ncol, title='岩性')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        vprint(f"  岩体点云图已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 综合面板: 三合一
# ==============================================================================

def generate_orebody_dashboard(
        collar=None, intervals=None, strat_model=None,
        asppn_volume=None, voxel_meta=None,
        pred_df=None,
        category_col='lithology', cat_colors=None,
        sample_interval=2.0,
        prob_threshold=0.3,
        azimuth=0.0, dip=90.0,
        output_dir=None, prefix='orebody',
        figsize=(16, 12), dpi=150):
    """
    矿体/岩体三维可视化综合面板 — 生成全部三张图。

    1. 3D钻孔岩性分段 + ACAWLR预测矿体叠加
    2. 矿体三维点云 (各向异性建模结果)
    3. 岩体三维点云 (按岩性着色)

    参数:
      collar, intervals, strat_model: 钻孔数据
      asppn_volume, voxel_meta: ASPNN 预测结果
      pred_df: 预测结果表
      category_col, cat_colors: 岩性着色配置
      sample_interval: 点云采样间距
      prob_threshold: 矿体概率阈值
      azimuth, dip: 钻孔方位角/倾角
      output_dir: 输出目录, None 则不保存
      prefix: 文件名前缀
      figsize: 图形尺寸
      dpi: 输出分辨率

    返回:
      dict: {view_key: (fig, ax), ...}
    """
    results = {}

    # ── 图1: 钻孔岩性 + 矿体 ──
    vprint("  图1: 3D钻孔岩性分段 + ACAWLR矿体叠加")
    save1 = os.path.join(output_dir, f'{prefix}_drillhole_orebody.png') if output_dir else None
    fig1, ax1 = plot_3d_drillhole_with_orebody(
        collar=collar, intervals=intervals, strat_model=strat_model,
        category_col=category_col, cat_colors=cat_colors,
        asppn_volume=asppn_volume, voxel_meta=voxel_meta,
        pred_df=pred_df, prob_threshold=prob_threshold,
        azimuth=azimuth, dip=dip,
        save_path=save1, figsize=figsize, dpi=dpi,
        title='图1: 3D钻孔岩性分段 + ACAWLR预测矿体'
    )
    results['drillhole_orebody'] = (fig1, ax1)

    # ── 图2: 矿体点云 ──
    vprint("  图2: 矿体三维点云")
    save2 = os.path.join(output_dir, f'{prefix}_ore_pointcloud.png') if output_dir else None
    fig2, ax2 = plot_orebody_pointcloud_3d(
        asppn_volume=asppn_volume, voxel_meta=voxel_meta,
        prob_threshold=prob_threshold,
        save_path=save2, figsize=figsize, dpi=dpi,
        title='图2: 矿体三维点云 — ACAWLR各向异性建模结果'
    )
    results['ore_pointcloud'] = (fig2, ax2)

    # ── 图3: 岩体点云 ──
    vprint("  图3: 岩体三维点云")
    save3 = os.path.join(output_dir, f'{prefix}_lithology_pointcloud.png') if output_dir else None
    fig3, ax3 = plot_lithology_pointcloud_3d(
        collar=collar, intervals=intervals, strat_model=strat_model,
        cat_colors=cat_colors,
        sample_interval=sample_interval,
        azimuth=azimuth, dip=dip,
        save_path=save3, figsize=figsize, dpi=dpi,
        title='图3: 岩体三维点云 — 按岩性着色'
    )
    results['lithology_pointcloud'] = (fig3, ax3)

    print(f"  综合面板完成 — 共生成 {len(results)} 张图")
    return results


def plot_orebody_pointcloud_box(prospect_volume=None, voxel_meta=None,
                                 sample_points=None, sample_values=None,
                                 threshold=0.6, max_points=8000,
                                 save_path=None, title='矿体 3D 点云',
                                 figsize=(14, 10), dpi=200,
                                 input_order='DHW'):
    """
    矿体高值体素 3D 点云 — 仿论文风格的边框箱型图。
    支持: prospect_volume+voxel_meta (ASPNN) 或 sample_points+sample_values (实测).
    """
    # v0.9.3: 支持直接传入点云 (实测矿化段)
    # v0.9.4: 修复缩进错误 — 两条数据路径完全分离, 避免变量跨作用域泄漏
    if sample_points is not None and sample_values is not None:
        # ── 路径A: 直接点云 (实测矿化段) ──
        pts = np.asarray(sample_points)
        vals = np.asarray(sample_values)
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        probs = np.asarray(vals, dtype=float)
        n_high = len(probs)
        if n_high < 5:
            vprint(f"  [box] 实测点不足 ({n_high}<5)")
            return None
        # 下采样
        if n_high > max_points:
            rng = np.random.default_rng(42)
            keep = rng.choice(n_high, max_points, replace=False)
            x, y, z = x[keep], y[keep], z[keep]
            probs = probs[keep]
            vprint(f"  [box] 实测点下采样: {n_high}→{max_points} 点")
        _use_aspnn_ticks = False
    else:
        # ── 路径B: ASPNN 体素场 ──
        if voxel_meta is None:
            vprint("  [box] 无 voxel_meta, 跳过")
            return None
        vol = canonicalize_volume_3d(
            prospect_volume, input_order=input_order, voxel_meta=voxel_meta,
            caller='plot_orebody_pointcloud_box')
        xc = voxel_meta.get('x_coords')
        yc = voxel_meta.get('y_coords')
        if xc is None or yc is None:
            vprint("  [box] 缺坐标, 跳过")
            return None

        # 获取高值体素索引
        if vol.ndim == 3:
            mask = vol >= threshold
            nz, ny, nx = vol.shape
            z_idx, y_idx, x_idx = np.where(mask)
            probs = vol[mask]
        else:
            nz, ny, nx = 1, vol.shape[0], 1 if vol.ndim == 1 else vol.shape[1]
            mask = vol >= threshold
            idx = np.where(mask)[0]
            z_idx = np.zeros_like(idx)
            y_idx = idx // nx if nx > 1 else idx
            x_idx = idx % nx if nx > 1 else np.zeros_like(idx)
            probs = vol[mask]

        n_high = len(probs)
        if n_high < 5:
            vprint(f"  [box] 高值体素不足 ({n_high}<5)")
            return None

        # 下采样
        if n_high > max_points:
            rng = np.random.default_rng(42)
            keep = rng.choice(n_high, max_points, replace=False)
            x_idx, y_idx, z_idx = x_idx[keep], y_idx[keep], z_idx[keep]
            probs = probs[keep]
            vprint(f"  [box] 下采样: {n_high}→{max_points} 点")

        # 转为实际坐标 (UTM 米)
        x = xc[np.clip(x_idx, 0, len(xc)-1)]
        y = yc[np.clip(y_idx, 0, len(yc)-1)]
        zc_arr = voxel_meta.get('z_coords', np.arange(nz))
        z = zc_arr[np.clip(z_idx, 0, len(zc_arr)-1)]
        _use_aspnn_ticks = True

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    norm = Normalize(vmin=0, vmax=1)
    sc = ax.scatter(x, y, z, c=probs, cmap='YlOrRd',
                    norm=norm, s=12, alpha=0.9, depthshade=False,
                    edgecolors='white', linewidths=0.25)

    # 边框 — 使用实际 UTM 坐标范围；退化轴增加最小物理 padding。
    x0, x1 = float(x.min()), float(x.max())
    y0, y1 = float(y.min()), float(y.max())
    z0, z1 = float(z.min()), float(z.max())
    def _pad_degenerate(lo, hi):
        if hi > lo:
            return lo, hi
        pad = max(abs(lo) * 1e-6, 0.5)
        return lo - pad, hi + pad
    x0, x1 = _pad_degenerate(x0, x1)
    y0, y1 = _pad_degenerate(y0, y1)
    z0, z1 = _pad_degenerate(z0, z1)
    # v0.9.4: 使用 Line3DCollection 绘制边框, 兼容 matplotlib 3.9+
    box_edges = []
    for yv in [y0, y1]:
        box_edges.append([(x0, yv, z0), (x1, yv, z0)])
        box_edges.append([(x0, yv, z1), (x1, yv, z1)])
    for xv in [x0, x1]:
        box_edges.append([(xv, y0, z0), (xv, y1, z0)])
        box_edges.append([(xv, y0, z1), (xv, y1, z1)])
    for xv in [x0, x1]:
        for yv in [y0, y1]:
            box_edges.append([(xv, yv, z0), (xv, yv, z1)])
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    ax.add_collection3d(Line3DCollection(box_edges, colors='0.45', linewidths=0.6))

    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
    _format_axes_utm(ax)
    ax.view_init(elev=28, azim=-42)
    ax.grid(False)
    ax.set_xlabel('X'); ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知)')
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_alpha(0.0)
            axis.pane.set_edgecolor('0.8')
        except Exception: pass

    # 方位标注
    ax.text2D(0.02, 0.88, 'W', transform=ax.transAxes,
              fontsize=11, fontweight='bold')
    ax.text2D(0.94, 0.88, 'N', transform=ax.transAxes,
              fontsize=11, fontweight='bold')
    ax.text2D(0.94, 0.08, 'E', transform=ax.transAxes,
              fontsize=11, fontweight='bold')
    ax.text2D(0.02, 0.08, 'S', transform=ax.transAxes,
              fontsize=11, fontweight='bold')
    ax.text2D(0.50, 0.96, 'Top', transform=ax.transAxes,
              fontsize=11, fontweight='bold', ha='center')
    ax.text2D(0.50, 0.04, 'Base', transform=ax.transAxes,
              fontsize=11, fontweight='bold', ha='center')

    # 坐标标签 — 仅 ASPNN 路径设置 (实测点云使用实际坐标)
    if _use_aspnn_ticks:
        fractions = np.array([0.2, 0.5, 0.8])
        xticks = x0 + fractions * (x1 - x0)
        yticks = y0 + fractions * (y1 - y0)
        zticks = z0 + fractions * (z1 - z0)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f'{value:.0f}' for value in xticks], fontsize=7)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f'{value:.0f}' for value in yticks], fontsize=7)
        ax.set_zticks(zticks)
        ax.set_zticklabels([f'{value:.0f}' for value in zticks], fontsize=7)

    cbar = _add_equal_colorbar(fig, sc, ax, pad=0.08)
    cbar.set_label('ASPnn probability', rotation=90, labelpad=10)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    if title:
        ax.set_title(title, fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.90, bottom=0.04, top=0.92)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        vprint(f"  [box] 矿体箱型点云: {save_path} ({n_high} points)")
    plt.close(fig)
    return fig
