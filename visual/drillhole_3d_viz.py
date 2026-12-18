#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 钻孔三维可视化模块

提供四种核心地质可视化图:
  - 图06: 3D钻孔"彩色分段柱" — 垂直/倾斜钻孔按类别着色
  - 图07: 3D钻孔 + 化验值点云 — 钻孔中心线 + 采样点按连续变量着色
  - 图08: 3D剖面板/地质解释面 — 二维多边形挂在三维剖面平面上
  - 图09: 2D剖面图 + 钻孔日志 + 解释包络 — 高信息密度综合剖面

几何约定:
  - z_absolute = elevation - depth (标高感知, ACAWLR 全局约定)
  - 倾斜钻孔支持: 通过 azimuth (方位角) + dip (倾角) 指定
  - 坐标系统: 投影/地图坐标 (X, Y, Z 均为米)
"""

import numpy as np
import pandas as pd
import os

import matplotlib
matplotlib.use('Agg')
from ._mpl_compat import *  # v0.9.4: matplotlib 3.9.0 兼容 (必须在 use('Agg') 之后)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize, LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection, Path3DCollection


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

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
# 将 Unicode 减号替换为 ASCII 连字符, 避免 SimHei 字体缺 glyph 警告
plt.rcParams['mathtext.default'] = 'regular'


# ==============================================================================
# 默认分类颜色映射 — 岩性/蚀变/岩型通用
# ==============================================================================

DEFAULT_LITH_COLORS = {
    '砂岩': '#f39c34', '粗砂岩': '#e67e22', '中砂岩': '#f1c40f',
    '细砂岩': '#f9e79f', '粉砂岩': '#d4ac0d', '泥岩': '#95a5a6',
    '砾岩': '#c0392b', '砂砾岩': '#a04000', '粗砾岩': '#7b241c',
    '炭质泥岩': '#2c3e50', '碳质泥岩': '#34495e', '炭': '#1a1a1a',
}

DEFAULT_ALTERATION_COLORS = {}

DEFAULT_ROCK_TYPE_COLORS = {
    '沉积岩': '#f39c34',
}


# ==============================================================================
# 内部辅助函数
# ==============================================================================

def _resolve_color_map(cat_colors=None, categories=None, cmap_name='tab20'):
    """
    统一颜色解析: 输入可以是 dict 或 colormap 名称。

    返回:
      cat_color: dict {category_name: '#hexcolor'}
    """
    if cat_colors is not None:
        return cat_colors

    if categories is None:
        return {}

    unique_cats = sorted(set(str(c) for c in categories if c is not None and str(c) != 'nan'))
    if len(unique_cats) <= 10:
        base_cmap = plt.cm.tab10
    elif len(unique_cats) <= 20:
        base_cmap = plt.cm.tab20
    else:
        base_cmap = compat_get_cmap(cmap_name, len(unique_cats))

    return {cat: matplotlib.colors.to_hex(base_cmap(i)) for i, cat in enumerate(unique_cats)}


def _depth_to_xyz(hole_row, depth, azimuth=0.0, dip=90.0):
    """
    将钻孔深度转换为三维坐标。

    参数:
      hole_row: Series/row, 包含 x, y, elevation
      depth: 从孔口向下的深度 (m)
      azimuth: 方位角 (度, 从正北顺时针); 0=正北, 90=正东
      dip: 倾角 (度, 从水平面向下); 90=竖直

    返回:
      (x, y, z_absolute)
    """
    x0 = hole_row['x']
    y0 = hole_row['y']
    z_top = hole_row.get('elevation', hole_row.get('z_top', 0))

    if np.isclose(dip, 90.0):
        # 竖直孔
        return x0, y0, z_top - depth

    # 倾斜孔: 沿 azimuth 方向偏移, dip 为水平夹角
    dip_rad = np.radians(90.0 - dip)  # 转为与竖直方向夹角
    az_rad = np.radians(azimuth)
    dz = depth * np.cos(dip_rad)
    horizontal_dist = depth * np.sin(dip_rad)
    dx = horizontal_dist * np.sin(az_rad)
    dy = horizontal_dist * np.cos(az_rad)
    return x0 + dx, y0 + dy, z_top - dz


def _build_hole_points(hole_row, n_pts=2, azimuth=0.0, dip=90.0):
    """
    构建钻孔端点坐标数组。

    返回:
      ndarray (n_pts, 3)
    """
    x0 = hole_row['x']
    y0 = hole_row['y']
    z_top = hole_row.get('elevation', hole_row.get('z_top', 0))
    z_bottom = hole_row.get('z_bottom', z_top - hole_row.get('total_depth', 100))

    if np.isclose(dip, 90.0):
        return np.array([
            [x0, y0, z_top],
            [x0, y0, z_bottom],
        ])

    dip_rad = np.radians(90.0 - dip)
    az_rad = np.radians(azimuth)
    total_depth_val = hole_row.get('total_depth', (z_top - z_bottom))
    dz = total_depth_val * np.cos(dip_rad)
    hd = total_depth_val * np.sin(dip_rad)
    dx = hd * np.sin(az_rad)
    dy = hd * np.cos(az_rad)
    return np.array([
        [x0, y0, z_top],
        [x0 + dx, y0 + dy, z_top - dz],
    ])


# ==============================================================================
# 图 06: 3D 钻孔"彩色分段柱"
# ==============================================================================

def plot_3d_drillhole_segments(collar, intervals=None, strat_model=None,
                                 category_col='lithology',
                                 cat_colors=None,
                                 azimuth=0.0, dip=90.0,
                                 linewidth=8, collar_lw=1.5,
                                 elev=25, azim=-55,
                                 title=None, save_path=None,
                                 figsize=(14, 10), dpi=150,
                                 show_legend=True, legend_ncol=2):
    """
    图06: 3D 钻孔"彩色分段柱" — 最典型的钻孔日志三维表达。

    每个钻孔是一个固定 X,Y 位置上的竖直线段 (或倾斜线段),
    按深度被切成多个区间, 每个区间按类别着色。

    参数:
      collar: DataFrame, 钻孔口信息。
              必需列: hole_id, x, y, elevation (或 z_top)
              可选列: z_bottom, total_depth, azimuth, dip
      intervals: DataFrame, 区间表 (可选, 也可通过 strat_model 提供)。
                 必需列: hole_id, depth_from (或 from_m), depth_to (或 to_m), 及 category_col
      strat_model: StratigraphicModel 或 MiningAreaManager 实例 (替代 intervals/collar)
      category_col: 着色类别列名, 默认 'lithology'
      cat_colors: dict {category: color}, None 则自动分配
      azimuth, dip: 默认方位角/倾角 (当 collar 中未指定时使用)
      linewidth: 分段线宽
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
    # ── 从 strat_model 提取数据 ──
    if strat_model is not None:
        from ..stratigraphy import StratigraphicModel, MiningAreaManager
        if isinstance(strat_model, MiningAreaManager):
            all_segs = []
            all_collars = []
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
            collar_rows = []
            for hid, col in strat_model.columns.items():
                collar_rows.append({
                    'hole_id': hid, 'x': col.x, 'y': col.y,
                    'elevation': col.elevation,
                    'z_top': col.elevation,
                    'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                    'total_depth': col.total_depth,
                })
            collar = pd.DataFrame(collar_rows)

    if collar is None or len(collar) == 0:
        raise ValueError("collar 数据为空, 无法绘制")

    # ── 规范化列名 ──
    intervals = intervals.copy() if intervals is not None else pd.DataFrame()
    if not intervals.empty:
        if 'depth_from' not in intervals.columns:
            if 'from_m' in intervals.columns:
                intervals['depth_from'] = intervals['from_m']
            elif 'from' in intervals.columns:
                intervals['depth_from'] = intervals['from']
        if 'depth_to' not in intervals.columns:
            if 'to_m' in intervals.columns:
                intervals['depth_to'] = intervals['to_m']
            elif 'to' in intervals.columns:
                intervals['depth_to'] = intervals['to']

    # ── 颜色映射 ──
    if cat_colors is None and not intervals.empty and category_col in intervals.columns:
        # 尝试匹配预定义调色板
        if category_col == 'lithology':
            cat_colors = DEFAULT_LITH_COLORS
        elif category_col == 'alteration':
            cat_colors = DEFAULT_ALTERATION_COLORS
        elif category_col == 'rock_type':
            cat_colors = DEFAULT_ROCK_TYPE_COLORS
    cat_colors = _resolve_color_map(cat_colors, intervals[category_col].values
                                     if not intervals.empty and category_col in intervals.columns
                                     else None)

    # ── 创建图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ── 钻孔中心线 ──
    for _, h in collar.iterrows():
        hole_az = h.get('azimuth', azimuth)
        hole_dip = h.get('dip', dip)
        pts = _build_hole_points(h, azimuth=hole_az, dip=hole_dip)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                color='gray', lw=collar_lw, alpha=0.6, zorder=1)

    # ── 区间着色分段 ──
    plotted_cats = set()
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

        color = cat_colors.get(cat, '#cccccc')
        label = str(cat) if str(cat) not in plotted_cats else None
        if label is not None:
            plotted_cats.add(str(cat))

        ax.plot([x1, x2], [y1, y2], [z1, z2],
                color=color, lw=linewidth, solid_capstyle='butt',
                label=label, zorder=2)

    # ── 标签和视角 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')

    _format_axes_utm(ax)

    ax.set_title(title or '图06: 3D钻孔彩色分段柱',
                 fontweight='bold', fontsize=13)
    ax.view_init(elev=elev, azim=azim)

    if show_legend and plotted_cats:
        ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1),
                  ncol=legend_ncol, title=category_col)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  图06 已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 图 07: 3D 钻孔 + 化验值点云
# ==============================================================================

def plot_3d_drillhole_assays(collar, assays,
                               value_col='U',
                               cmap='rainbow',
                               azimuth=0.0, dip=90.0,
                               marker_size=18, marker_alpha=0.85,
                               collar_lw=1.0, collar_color='lightgray',
                               elev=25, azim=-55,
                               title=None, save_path=None,
                               figsize=(14, 10), dpi=150,
                               colorbar_label=None,
                               vmin=None, vmax=None):
    """
    图07: 3D 钻孔 + 化验值点云 — 钻孔中心线上叠加按连续变量着色的采样点。

    参数:
      collar: DataFrame, 钻孔口信息。
              必需列: hole_id, x, y, elevation (或 z_top)
      assays: DataFrame, 采样点数据。
              必需列: hole_id, depth_m (或 depth, z), 以及 value_col
      value_col: 连续变量列名, 默认 'U' (铀品位)
      cmap: colormap 名称或实例
      azimuth, dip: 默认方位角/倾角
      marker_size: 散点大小
      marker_alpha: 散点透明度
      collar_lw: 钻孔中心线宽
      collar_color: 钻孔中心线颜色
      elev, azim: 3D 视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率
      colorbar_label: colorbar 标签, None 则使用 value_col
      vmin, vmax: 颜色范围, None 则自动

    返回:
      fig, ax
    """
    if collar is None or len(collar) == 0:
        raise ValueError("collar 数据为空")

    if assays is None or len(assays) == 0:
        raise ValueError("assays 数据为空")

    assays = assays.copy()

    # ── 规范化深度列名 ──
    depth_col = None
    for col_name in ['depth_m', 'depth', 'z', 'sample_depth']:
        if col_name in assays.columns:
            depth_col = col_name
            break
    if depth_col is None:
        raise ValueError(f"assays 中找不到深度列, 可用列: {list(assays.columns)}")

    # ── 图形 ──
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # ── 钻孔中心线 ──
    for _, h in collar.iterrows():
        hole_az = h.get('azimuth', azimuth)
        hole_dip = h.get('dip', dip)
        pts = _build_hole_points(h, azimuth=hole_az, dip=hole_dip)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                color=collar_color, lw=collar_lw, alpha=0.7, zorder=1)

    # ── 收集采样点坐标 ──
    xs, ys, zs, vs = [], [], [], []
    for _, row in assays.iterrows():
        hid = row['hole_id']
        h_match = collar[collar['hole_id'] == hid]
        if len(h_match) == 0:
            continue
        h = h_match.iloc[0]
        hole_az = h.get('azimuth', azimuth)
        hole_dip = h.get('dip', dip)
        depth_val = row[depth_col]
        x, y, z = _depth_to_xyz(h, depth_val, azimuth=hole_az, dip=hole_dip)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        vs.append(row[value_col])

    if len(xs) == 0:
        print("  警告: 没有有效的采样点坐标")
        return fig, ax

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    zs_arr = np.array(zs)
    vs_arr = np.array(vs)

    # ── 散点图 ──
    sc = ax.scatter(xs_arr, ys_arr, zs_arr, c=vs_arr, cmap=cmap,
                    s=marker_size, alpha=marker_alpha, edgecolors='none',
                    vmin=vmin, vmax=vmax, zorder=5)

    # ── Colorbar ──
    cbar = _add_equal_colorbar(fig, sc, ax, pad=0.1)
    cbar.set_label(colorbar_label or value_col, fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # ── 标签和视角 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='y', useOffset=False)
    ax.set_title(title or f'图07: 3D钻孔 + 化验值点云 ({value_col})',
                 fontweight='bold', fontsize=13)
    ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  图07 已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 图 08: 3D 剖面板 / 地质解释面
# ==============================================================================

def plot_3d_section_panels(section_panels, collar=None,
                             panel_alpha=0.55, panel_edge_color='black',
                             panel_edge_width=0.5,
                             elev=20, azim=-50,
                             title=None, save_path=None,
                             figsize=(14, 10), dpi=150,
                             show_legend=True):
    """
    图08: 3D 剖面板 / 地质解释面 — 将二维地质解释多边形挂在三维剖面平面上。

    每个剖面板是一个二维平面, 平面上填充不同保留地质单元的多边形。

    参数:
      section_panels: list of dict, 每个剖面定义:
        {
          'name': str,              # 剖面名称, 如 "C-C'"
          'origin': (x0, y0, z0),   # 剖面平面原点 (世界坐标)
          'u_vec': (ux, uy, uz),    # 剖面水平方向向量 (沿剖面线方向)
          'v_vec': (vx, vy, vz),    # 剖面垂直方向向量 (通常为 (0,0,1))
          'polygons': list of dict,  # 多边形列表:
            {
              'vertices': [(u1,v1), (u2,v2), ...],  # 剖面局部坐标 (u,v), 单位米
              'label': str,          # 地质单元名称
              'color': str,          # 填充颜色
              'alpha': float or None, # 可选透明度覆盖
              'edge_color': str or None,
            },
          'width': float or None,    # 面板 U 方向尺寸 (None=自动)
          'height': float or None,   # 面板 V 方向尺寸 (None=自动)
        }
      collar: DataFrame, 可选钻孔口数据, 用于在3D空间中显示钻孔位置
      panel_alpha: 面板多边形默认透明度
      panel_edge_color: 面板多边形默认边颜色
      panel_edge_width: 面板多边形边宽
      elev, azim: 3D 视角
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率
      show_legend: 是否显示图例

    返回:
      fig, ax

    示例:
      panels = [{
          'name': "C-C'",
          'origin': (100, 200, 800),
          'u_vec': (1, 0, 0),
          'v_vec': (0, 0, 1),
          'polygons': [
              {'vertices': [(0,0), (50,0), (50,30), (0,30)],
               'label': '低品位矿体', 'color': '#e74c3c'},
              {'vertices': [(0,30), (50,30), (50,80), (0,80)],
               'label': '砂岩', 'color': '#f39c34'},
          ],
      }]
    """
    if not section_panels:
        raise ValueError("section_panels 为空, 无剖面可绘制")

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    plotted_labels = set()

    # ── 遍历每个剖面面板 ──
    for panel in section_panels:
        name = panel.get('name', 'Section')
        origin = np.array(panel['origin'], dtype=float)
        u_vec = np.array(panel['u_vec'], dtype=float)
        v_vec = np.array(panel['v_vec'], dtype=float)

        # 单位向量
        u_norm = u_vec / np.linalg.norm(u_vec)
        v_norm = v_vec / np.linalg.norm(v_vec)

        for poly in panel.get('polygons', []):
            local_verts = np.array(poly['vertices'], dtype=float)  # (N, 2) in (u, v)
            world_verts = origin + (local_verts[:, 0:1] * u_norm +
                                     local_verts[:, 1:2] * v_norm)

            color = poly.get('color', '#cccccc')
            alpha = poly.get('alpha', panel_alpha)
            edge_c = poly.get('edge_color', panel_edge_color)
            label = poly.get('label', None)
            if label is not None and label in plotted_labels:
                label = None
            elif label is not None:
                plotted_labels.add(label)

            poly3d = Poly3DCollection([world_verts], alpha=alpha,
                                       facecolor=color, edgecolor=edge_c,
                                       linewidth=panel_edge_width,
                                       label=label, zorder=2)
            ax.add_collection3d(poly3d)

        # ── 面板边框 (矩形框) ──
        if 'width' in panel and 'height' in panel and panel['width'] and panel['height']:
            w, h = panel['width'], panel['height']
            corners = np.array([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], dtype=float)
        else:
            # 自动计算包围盒
            all_vs = np.vstack([np.array(p['vertices']) for p in panel.get('polygons', [])])
            if len(all_vs) == 0:
                continue
            u_vals, v_vals = all_vs[:, 0], all_vs[:, 1]
            u_min, u_max = u_vals.min(), u_vals.max()
            v_min, v_max = v_vals.min(), v_vals.max()
            corners = np.array([
                [u_min, v_min], [u_max, v_min],
                [u_max, v_max], [u_min, v_max], [u_min, v_min]
            ], dtype=float)

        world_corners = origin + (corners[:, 0:1] * u_norm + corners[:, 1:2] * v_norm)
        ax.plot(world_corners[:, 0], world_corners[:, 1], world_corners[:, 2],
                color='black', lw=1.2, zorder=3)

        # 剖面标签
        mid_pt = world_corners[:4].mean(axis=0)
        ax.text(mid_pt[0], mid_pt[1], mid_pt[2], name,
                fontsize=10, fontweight='bold', ha='center', zorder=10)

    # ── 可选: 叠加钻孔 ──
    if collar is not None and len(collar) > 0:
        for _, h in collar.iterrows():
            pts = _build_hole_points(h)
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                    color='gray', lw=0.8, alpha=0.5, zorder=1)

    # ── 标签和视角 ──
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z (m)')
    ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax.ticklabel_format(style='plain', axis='y', useOffset=False)
    ax.set_title(title or '图08: 3D剖面板 / 地质解释面',
                 fontweight='bold', fontsize=13)
    ax.view_init(elev=elev, azim=azim)

    if show_legend and plotted_labels:
        ax.legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1),
                  ncol=1)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  图08 已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 辅助: 剖面坐标系投影
# ==============================================================================

def project_drillholes_to_section(collar, intervals=None,
                                    section_origin=(0, 0),
                                    section_azimuth=0.0):
    """
    将钻孔投影到剖面坐标系, 返回每个钻孔在剖面中的位置。

    剖面坐标系:
      - section_x: 沿剖面线方向的链距 (m)
      - section_z: 绝对高程 (m)
      - offset: 钻孔到剖面平面的垂直距离 (m)

    参数:
      collar: DataFrame, 钻孔口信息
      intervals: DataFrame, 区间数据 (可选); 若提供, 返回带区间投影的完整数据
      section_origin: (x0, y0) 剖面线起点
      section_azimuth: 剖面线方位角 (度, 从正北顺时针)

    返回:
      projected: DataFrame, 含 section_x, section_z, offset 列
    """
    collar = collar.copy()
    x0, y0 = section_origin
    az_rad = np.radians(section_azimuth)
    dx_sec = np.sin(az_rad)  # 剖面线方向单位向量 X 分量
    dy_sec = np.cos(az_rad)  # 剖面线方向单位向量 Y 分量

    # 链距: 沿剖面线方向投影
    collar['section_x'] = ((collar['x'] - x0) * dx_sec +
                            (collar['y'] - y0) * dy_sec)
    # 垂直偏移: 垂直于剖面线方向的距离
    collar['offset'] = ((collar['x'] - x0) * dy_sec -
                         (collar['y'] - y0) * (-dx_sec))
    collar['section_z_top'] = collar.get('elevation', collar.get('z_top', 0))
    z_bot_col = 'z_bottom' if 'z_bottom' in collar.columns else None
    if z_bot_col is None and 'total_depth' in collar.columns:
        collar['section_z_bottom'] = (collar['section_z_top'] -
                                       collar['total_depth'])
    elif z_bot_col:
        collar['section_z_bottom'] = collar[z_bot_col]
    else:
        collar['section_z_bottom'] = collar['section_z_top'] - 100

    if intervals is not None and len(intervals) > 0:
        intervals = intervals.copy()
        intervals = intervals.merge(
            collar[['hole_id', 'section_x', 'offset', 'section_z_top']],
            on='hole_id', how='left'
        )
        if 'depth_from' not in intervals.columns:
            intervals['depth_from'] = intervals.get('from_m', intervals.get('from', 0))
        if 'depth_to' not in intervals.columns:
            intervals['depth_to'] = intervals.get('to_m', intervals.get('to', 0))
        intervals['section_z_from'] = intervals['section_z_top'] - intervals['depth_from']
        intervals['section_z_to'] = intervals['section_z_top'] - intervals['depth_to']
        return collar, intervals

    return collar


# ==============================================================================
# 图 09: 2D 剖面图 + 钻孔日志 + 解释包络
# ==============================================================================

def plot_2d_section_log(collar, intervals=None,
                          category_col='lithology',
                          cat_colors=None,
                          section_origin=(0, 0),
                          section_azimuth=0.0,
                          max_offset=50.0,
                          envelope_polygons=None,
                          envelope_alpha=0.25,
                          envelope_color='purple',
                          envelope_label='矿体边界',
                          column_width=8,
                          azimuth=0.0, dip=90.0,
                          invert_yaxis=True,
                          title=None, save_path=None,
                          figsize=(16, 10), dpi=150,
                          show_legend=True,
                          add_scale_bar=True,
                          add_colorbar=False):
    """
    图09: 2D 剖面图 + 钻孔日志 + 解释包络 — 信息密度最高的综合图。

    由三层组成:
      1. 钻孔日志柱 — 按深度显示岩性/蚀变/岩型等区间 (矩形块)
      2. 解释包络线/体边界 — 紫色插值矿体边界 (多边形填充)
      3. 辅助标尺 — 比例尺、图例、坐标轴标签

    剖面投影:
      钻孔先投影到剖面坐标系 (沿剖面线方向), 再绘制。

    参数:
      collar: DataFrame, 钻孔口信息
      intervals: DataFrame, 区间数据 (可选)
      category_col: 着色类别列名
      cat_colors: dict {category: color}
      section_origin: (x0, y0) 剖面线起点
      section_azimuth: 剖面线方位角 (度)
      max_offset: 距剖面线最大偏移距离; 超过此距离的钻孔不显示
      envelope_polygons: list of dict, 解释包络多边形:
        [{'vertices': [(x1,z1), (x2,z2), ...], 'color': str, 'label': str, 'alpha': float}, ...]
        坐标在剖面坐标系中 (section_x, section_z)
      envelope_alpha: 包络多边形默认透明度
      envelope_color: 包络多边形默认颜色
      envelope_label: 包络图例标签
      column_width: 钻孔柱水平宽度 (剖面坐标单位)
      azimuth, dip: 钻孔方位角/倾角 (倾斜钻孔支持)
      invert_yaxis: 是否反转 Y 轴 (地质惯例: 高程向下)
      title: 图标题
      save_path: 保存路径
      figsize: 图形尺寸
      dpi: 输出分辨率
      show_legend: 是否显示图例
      add_scale_bar: 是否添加比例尺
      add_colorbar: 是否添加颜色条 (用于连续分类)

    返回:
      fig, ax
    """
    # ── 剖面投影 ──
    if section_origin is not None and section_azimuth is not None:
        collar_proj, intervals_proj = project_drillholes_to_section(
            collar, intervals, section_origin, section_azimuth
        )
    else:
        # 不使用投影, 直接用 X 坐标
        collar_proj = collar.copy()
        collar_proj['section_x'] = collar_proj['x']
        collar_proj['section_z_top'] = collar_proj.get('elevation', collar_proj.get('z_top', 0))
        if 'z_bottom' in collar_proj.columns:
            collar_proj['section_z_bottom'] = collar_proj['z_bottom']
        elif 'total_depth' in collar_proj.columns:
            collar_proj['section_z_bottom'] = (collar_proj['section_z_top'] -
                                                collar_proj['total_depth'])
        else:
            collar_proj['section_z_bottom'] = collar_proj['section_z_top'] - 100
        intervals_proj = intervals.copy() if intervals is not None else None
        if intervals_proj is not None:
            intervals_proj['section_x'] = intervals_proj.get('x', 0)
            if 'depth_from' not in intervals_proj.columns:
                intervals_proj['depth_from'] = intervals_proj.get('from_m', 0)
            if 'depth_to' not in intervals_proj.columns:
                intervals_proj['depth_to'] = intervals_proj.get('to_m', 0)
            # 需要 z_top 每行 — 从 collar merge
            intervals_proj = intervals_proj.merge(
                collar_proj[['hole_id', 'section_z_top']],
                on='hole_id', how='left'
            )
            intervals_proj['section_z_from'] = (intervals_proj['section_z_top'] -
                                                 intervals_proj['depth_from'])
            intervals_proj['section_z_to'] = (intervals_proj['section_z_top'] -
                                               intervals_proj['depth_to'])

    # ── 按偏移距离筛选 ──
    if 'offset' in collar_proj.columns and max_offset is not None:
        collar_proj = collar_proj[np.abs(collar_proj['offset']) <= max_offset].copy()
        if intervals_proj is not None and not intervals_proj.empty:
            valid_hids = set(collar_proj['hole_id'])
            intervals_proj = intervals_proj[intervals_proj['hole_id'].isin(valid_hids)]

    # ── 颜色映射 ──
    if cat_colors is None and intervals_proj is not None and not intervals_proj.empty:
        if category_col == 'lithology':
            cat_colors = DEFAULT_LITH_COLORS
        elif category_col == 'alteration':
            cat_colors = DEFAULT_ALTERATION_COLORS
        elif category_col == 'rock_type':
            cat_colors = DEFAULT_ROCK_TYPE_COLORS
    cat_colors = _resolve_color_map(
        cat_colors,
        intervals_proj[category_col].values if intervals_proj is not None
        and not intervals_proj.empty and category_col in intervals_proj.columns
        else None
    )

    # ── 图形 ──
    fig, ax = plt.subplots(figsize=figsize)

    # ── Layer 1: 解释包络 (最底层) ──
    if envelope_polygons:
        for env in envelope_polygons:
            verts = np.array(env['vertices'])
            color = env.get('color', envelope_color)
            alpha = env.get('alpha', envelope_alpha)
            label = env.get('label', envelope_label)
            poly = Polygon(verts, facecolor=color, edgecolor=color,
                          alpha=alpha, linewidth=1.5, linestyle='--',
                          label=label, zorder=1)
            ax.add_patch(poly)

    # ── Layer 2: 钻孔日志柱 ──
    plotted_cats = set()
    for _, h in collar_proj.iterrows():
        sx = h['section_x']
        z_top = h['section_z_top']
        z_bot = h['section_z_bottom']

        # 钻孔中心线
        ax.plot([sx, sx], [z_top, z_bot], color='black', lw=0.8, zorder=3)

        # 区间块
        if intervals_proj is not None and not intervals_proj.empty:
            sub = intervals_proj[intervals_proj['hole_id'] == h['hole_id']]
            for _, seg in sub.iterrows():
                z_from = seg.get('section_z_from', z_top - seg.get('depth_from', 0))
                z_to = seg.get('section_z_to', z_top - seg.get('depth_to', 0))
                cat = seg.get(category_col, 'unknown')
                facecolor = cat_colors.get(cat, '#eeeeee')
                label = str(cat) if str(cat) not in plotted_cats else None
                if label is not None:
                    plotted_cats.add(str(cat))

                rect = Rectangle(
                    (sx - column_width / 2, min(z_from, z_to)),
                    column_width, abs(z_to - z_from),
                    facecolor=facecolor, edgecolor='black',
                    linewidth=0.3, zorder=4, label=label
                )
                ax.add_patch(rect)

        # 孔口标签
        ax.text(sx, z_top + abs(z_top - z_bot) * 0.02,
                f"{h['hole_id']}\n({z_top:.0f}m)",
                fontsize=7, ha='center', va='bottom', zorder=10)

    # ── 比例尺 ──
    if add_scale_bar:
        x_range = collar_proj['section_x'].max() - collar_proj['section_x'].min()
        if x_range > 0:
            bar_length = 10 ** np.floor(np.log10(max(x_range * 0.2, 1e-6)))
        else:
            bar_length = 10.0
        x_bar_pos = collar_proj['section_x'].min()
        z_range = (collar_proj['section_z_top'].max() -
                    collar_proj['section_z_bottom'].min())
        y_bar_pos = collar_proj['section_z_bottom'].min() - abs(z_range) * 0.05
        ax.plot([x_bar_pos, x_bar_pos + bar_length], [y_bar_pos, y_bar_pos],
                'k-', lw=2, zorder=10)
        ax.text(x_bar_pos + bar_length / 2, y_bar_pos - abs(z_range) * 0.02,
                f'{int(bar_length)} m', ha='center', fontsize=9, zorder=10)

    # ── 坐标轴 ──
    ax.set_xlabel('Section distance (m)' if section_origin else 'X')
    ax.set_ylabel('Z absolute (m)\n(标高感知: z_absolute = elevation - depth)')
    if invert_yaxis:
        ax.invert_yaxis()
    ax.set_title(title or '图09: 2D剖面图 + 钻孔日志 + 解释包络',
                 fontweight='bold', fontsize=13)
    ax.grid(True, alpha=0.25, axis='both')

    if show_legend and plotted_cats:
        legend_handles = []
        for cat in plotted_cats:
            legend_handles.append(
                PatchCollection(
                    [Rectangle((0, 0), 1, 1)],
                    facecolor=cat_colors.get(cat, '#cccccc'),
                    edgecolor='black', linewidth=0.3,
                    label=cat
                )
            )
        # 直接用 matplotlib 的 legend handles
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=cat_colors.get(c, '#cccccc'),
                                  edgecolor='black', linewidth=0.3, label=c)
                   for c in plotted_cats]
        if envelope_polygons:
            handles.insert(0, plt.Rectangle((0, 0), 1, 1,
                            facecolor=envelope_color, alpha=envelope_alpha,
                            edgecolor=envelope_color, linestyle='--',
                            linewidth=1.5, label=envelope_label))
        ax.legend(handles=handles, fontsize=8, loc='upper left',
                  bbox_to_anchor=(1.01, 1), title=category_col)

    # ── 添加颜色条 (连续变量时) ──
    if add_colorbar:
        # 为分类颜色添加离散 colorbar
        if cat_colors:
            n_cats = len(cat_colors)
            cmap_list = ListedColormap(list(cat_colors.values()), name='categories')
            norm = Normalize(vmin=0, vmax=n_cats - 1)
            sm = plt.cm.ScalarMappable(cmap=cmap_list, norm=norm)
            sm.set_array([])
            # 映射到类别索引
            cbar = _add_equal_colorbar(fig, sm, ax, pad=0.02)
            cbar.set_ticks(np.arange(n_cats))
            cbar.set_ticklabels(list(cat_colors.keys()))
            cbar.set_label(category_col, fontsize=10)
            cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"  图09 已保存: {save_path}")

    return fig, ax


# ==============================================================================
# 综合面板: 四图合一
# ==============================================================================

def generate_drillhole_dashboard(collar, intervals=None, assays=None,
                                   strat_model=None,
                                   section_panels=None,
                                   envelope_polygons=None,
                                   category_col='lithology',
                                   cat_colors=None,
                                   value_col='U',
                                   section_origin=(0, 0),
                                   section_azimuth=0.0,
                                   azimuth=0.0, dip=90.0,
                                   output_dir=None, prefix='drillhole',
                                   figsize_3d=(12, 9), figsize_2d=(14, 8),
                                   dpi=150):
    """
    综合面板: 生成所有四张钻孔可视化图 (图06-09)。

    参数:
      collar, intervals, assays, strat_model: 数据源
      section_panels: 图08 的剖面面板定义
      envelope_polygons: 图09 的包络多边形
      category_col, cat_colors: 类别着色配置
      value_col: 化验值列名
      section_origin, section_azimuth: 剖面投影参数
      azimuth, dip: 钻孔方位角/倾角
      output_dir: 输出目录, None 则不保存
      prefix: 文件名前缀
      figsize_3d, figsize_2d: 图形尺寸
      dpi: 输出分辨率

    返回:
      dict: {fig_key: (fig, ax), ...}
    """
    results = {}

    # ── 图06: 3D 彩色分段柱 ──
    print("生成图06: 3D钻孔彩色分段柱...")
    save06 = os.path.join(output_dir, f'{prefix}_fig06_3d_segments.png') if output_dir else None
    fig06, ax06 = plot_3d_drillhole_segments(
        collar=collar, intervals=intervals, strat_model=strat_model,
        category_col=category_col, cat_colors=cat_colors,
        azimuth=azimuth, dip=dip,
        save_path=save06, figsize=figsize_3d, dpi=dpi,
        title='图06: 3D钻孔彩色分段柱'
    )
    results['fig06_3d_segments'] = (fig06, ax06)

    # ── 图07: 3D 化验值点云 ──
    if assays is not None and len(assays) > 0:
        print("生成图07: 3D钻孔 + 化验值点云...")
        save07 = os.path.join(output_dir, f'{prefix}_fig07_3d_assays.png') if output_dir else None
        fig07, ax07 = plot_3d_drillhole_assays(
            collar=collar, assays=assays,
            value_col=value_col,
            azimuth=azimuth, dip=dip,
            save_path=save07, figsize=figsize_3d, dpi=dpi,
            title='图07: 3D钻孔 + 化验值点云'
        )
        results['fig07_3d_assays'] = (fig07, ax07)
    else:
        print("跳过图07: 无化验数据")

    # ── 图08: 3D 剖面板 ──
    if section_panels:
        print("生成图08: 3D剖面板...")
        save08 = os.path.join(output_dir, f'{prefix}_fig08_3d_sections.png') if output_dir else None
        fig08, ax08 = plot_3d_section_panels(
            section_panels=section_panels,
            collar=collar,
            save_path=save08, figsize=figsize_3d, dpi=dpi,
            title='图08: 3D剖面板 / 地质解释面'
        )
        results['fig08_3d_sections'] = (fig08, ax08)
    else:
        print("跳过图08: 无剖面面板定义")

    # ── 图09: 2D 剖面图 ──
    print("生成图09: 2D剖面日志图...")
    save09 = os.path.join(output_dir, f'{prefix}_fig09_2d_section.png') if output_dir else None
    fig09, ax09 = plot_2d_section_log(
        collar=collar, intervals=intervals,
        category_col=category_col, cat_colors=cat_colors,
        section_origin=section_origin, section_azimuth=section_azimuth,
        envelope_polygons=envelope_polygons,
        azimuth=azimuth, dip=dip,
        save_path=save09, figsize=figsize_2d, dpi=dpi,
        title='图09: 2D剖面图 + 钻孔日志 + 解释包络'
    )
    results['fig09_2d_section'] = (fig09, ax09)

    print(f"综合面板完成 — 共生成 {len(results)} 张图")
    return results


# ==============================================================================
# 便捷函数: 从 StratigraphicModel 直接出图
# ==============================================================================

def plot_from_strat_model(strat_model, output_dir=None,
                            category_col='lithology',
                            cat_colors=None,
                            assays=None,
                            value_col='U',
                            prefix='drillhole',
                            **kwargs):
    """
    便捷函数: 从 StratigraphicModel 或 MiningAreaManager 直接生成所有钻孔可视化。

    参数:
      strat_model: StratigraphicModel 或 MiningAreaManager 实例
      output_dir: 输出目录
      category_col: 类别列名
      cat_colors: 颜色映射
      assays: DataFrame, 化验数据 (可选, 用于图07)
      value_col: 化验值列名
      prefix: 文件名前缀
      **kwargs: 传递给 generate_drillhole_dashboard 的额外参数

    返回:
      dict: 图形结果
    """
    from ..stratigraphy import StratigraphicModel, MiningAreaManager

    # ── 提取 collar 和 intervals ──
    if isinstance(strat_model, MiningAreaManager):
        all_segs = []
        all_collars = []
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
        collar = pd.DataFrame(all_collars) if all_collars else pd.DataFrame()
        intervals = pd.concat(all_segs, ignore_index=True) if all_segs else pd.DataFrame()
    elif isinstance(strat_model, StratigraphicModel):
        intervals = strat_model.get_all_segments_df()
        collars_list = []
        for hid, col in strat_model.columns.items():
            collars_list.append({
                'hole_id': hid, 'x': col.x, 'y': col.y,
                'elevation': col.elevation,
                'z_top': col.elevation,
                'z_bottom': col.z_range[0] if col.z_range else col.elevation,
                'total_depth': col.total_depth,
            })
        collar = pd.DataFrame(collars_list)
    else:
        raise TypeError(f"strat_model 应为 StratigraphicModel 或 MiningAreaManager, "
                        f"得到 {type(strat_model)}")

    return generate_drillhole_dashboard(
        collar=collar,
        intervals=intervals if not intervals.empty else None,
        assays=assays,
        strat_model=None,  # 已提取, 不再传入
        category_col=category_col,
        cat_colors=cat_colors,
        value_col=value_col,
        output_dir=output_dir,
        prefix=prefix,
        **kwargs
    )
