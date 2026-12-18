#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 统一可视化样式工具。

本模块只处理 matplotlib 的视觉呈现: 字体、坐标轴、色条、保存参数、
常用色图和 3D 坐标轴外观。不得在这里放入任何数据计算、阈值或模型逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter


@dataclass(frozen=True)
class VisualTheme:
    """ACAWLR 默认浅色主题 token。"""

    figure_face: str = '#FFFFFF'
    axes_face: str = '#FFFFFF'
    canvas: str = '#F8FAFC'
    ink: str = '#111827'
    ink_secondary: str = '#4B5563'
    ink_muted: str = '#6B7280'
    grid: str = '#E5E7EB'
    axis: str = '#CBD5E1'
    accent_blue: str = '#2563EB'
    accent_green: str = '#16A34A'
    accent_orange: str = '#EA580C'
    accent_red: str = '#DC2626'


THEME = VisualTheme()

# 统一概率/矿体色图: 白 → 黄 → 橙 → 深红。
CMAP_ORE_PROB = LinearSegmentedColormap.from_list(
    'ore_probability',
    ['#ffffff', '#fff7bc', '#fec44f', '#f39c34', '#d95f0e', '#993404', '#662506'],
    N=256,
)

# ACAWLR 曲线/类别辅助色。类别型地质颜色仍优先使用各模块已有 DEFAULT_*_COLORS。
LINE_COLORS = {
    'model': THEME.accent_blue,
    'comparison': THEME.accent_orange,
    'positive': THEME.accent_red,
    'negative': THEME.accent_blue,
    'success': THEME.accent_green,
    'baseline': THEME.ink_muted,
    'neutral': THEME.ink_secondary,
}


def apply_acawlr_style() -> None:
    """应用 ACAWLR 浅色出版风格 rcParams。"""
    plt.rcParams.update({
        'font.sans-serif': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'mathtext.default': 'regular',
        'figure.facecolor': THEME.figure_face,
        'axes.facecolor': THEME.axes_face,
        'axes.edgecolor': THEME.axis,
        'axes.labelcolor': THEME.ink_secondary,
        'axes.titlecolor': THEME.ink,
        'xtick.color': THEME.ink_secondary,
        'ytick.color': THEME.ink_secondary,
        'grid.color': THEME.grid,
        'grid.linewidth': 0.7,
        'grid.alpha': 0.38,
        'legend.frameon': True,
        'legend.framealpha': 0.92,
        'legend.facecolor': THEME.figure_face,
        'legend.edgecolor': THEME.axis,
        'savefig.facecolor': THEME.figure_face,
        'savefig.edgecolor': 'none',
    })


def _style_spines(ax) -> None:
    for spine in getattr(ax, 'spines', {}).values():
        spine.set_color(THEME.axis)
        spine.set_linewidth(0.8)


def style_axes(ax, *, grid: bool = True, equal: bool = False) -> None:
    """统一 2D 坐标轴外观, 不改变坐标范围或数据。"""
    _style_spines(ax)
    ax.tick_params(colors=THEME.ink_secondary, labelsize=9, width=0.8)
    ax.xaxis.label.set_color(THEME.ink_secondary)
    ax.yaxis.label.set_color(THEME.ink_secondary)
    ax.title.set_color(THEME.ink)
    if grid:
        ax.grid(True, color=THEME.grid, alpha=0.38, linewidth=0.7)
    if equal:
        ax.set_aspect('equal')


def format_axes_utm(ax) -> None:
    """UTM 米坐标显示: 禁用科学计数法/offset, 兼容 2D 与 3D。"""
    axes = [ax.xaxis, ax.yaxis]
    if hasattr(ax, 'zaxis'):
        axes.append(ax.zaxis)
    for axis in axes:
        axis.set_major_formatter(ScalarFormatter(useOffset=False))
    try:
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    except Exception:
        pass


def displayed_vertical_box_aspect(x_span, y_span, z_span, *,
                                  exaggeration=3.0, min_floor=0.5):
    """Box-aspect Z for legible 3-D proportions without altering real coordinates.

    Axis limits keep the true meters; only the on-screen vertical proportion is
    enhanced when the real vertical span is far smaller than the horizontal
    extent (a common cause of degenerate 'flat' ore-body views).
    """
    x_span = float(x_span)
    y_span = float(y_span)
    z_span = float(z_span)
    max_horizontal = max(x_span, y_span)
    enhanced = max(z_span * float(exaggeration),
                   float(min_floor) * max_horizontal)
    return max(enhanced, z_span)


def style_map_axes(ax, *, equal: bool = True, grid: bool = True) -> None:
    """地图/平面图坐标轴样式。"""
    format_axes_utm(ax)
    style_axes(ax, grid=grid, equal=equal)


def style_colorbar(cbar, *, label: str | None = None) -> None:
    """统一色条外观, 不改 norm/ticks/数据范围。"""
    if label is not None:
        cbar.set_label(label, fontsize=11, color=THEME.ink_secondary)
    cbar.ax.tick_params(labelsize=9, colors=THEME.ink_secondary, width=0.7)
    cbar.outline.set_edgecolor(THEME.axis)
    cbar.outline.set_linewidth(0.7)
    if hasattr(cbar, 'solids') and cbar.solids:
        cbar.solids.set_edgecolor('face')


def save_figure(fig, path, *, dpi: int = 300, bbox_inches: str = 'tight', pad_inches: float = 0.06) -> None:
    """统一保存图片: 白底、紧凑边距、无外框。"""
    import os
    os.makedirs(os.path.dirname(os.fspath(path)) or '.', exist_ok=True)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches=bbox_inches,
        pad_inches=pad_inches,
        facecolor=THEME.figure_face,
        edgecolor='none',
    )


def get_probability_cmap():
    """返回统一成矿概率/前景概率色图。"""
    return CMAP_ORE_PROB.copy()


def get_sequential_cmap(name: str = 'cividis'):
    """返回连续强度变量的感知友好顺序色图。"""
    return plt.get_cmap(name).copy()


def get_diverging_cmap(name: str = 'RdBu_r'):
    """返回 signed value 的发散色图。"""
    return plt.get_cmap(name).copy()


def get_centered_norm(values, *, center: float = 0.0, symmetric: bool = True):
    """为 SHAP/残差/误差等 signed values 创建以 center 为中心的 norm。"""
    vals = np.asarray(values, dtype=float)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return TwoSlopeNorm(vmin=-1.0, vcenter=center, vmax=1.0)
    vmin = float(np.nanmin(finite))
    vmax = float(np.nanmax(finite))
    if symmetric:
        span = max(abs(vmin - center), abs(vmax - center), 1e-9)
        vmin = center - span
        vmax = center + span
    elif not (vmin < center < vmax):
        span = max(abs(vmin - center), abs(vmax - center), 1e-9)
        vmin = min(vmin, center - span)
        vmax = max(vmax, center + span)
    return TwoSlopeNorm(vmin=vmin, vcenter=center, vmax=vmax)


def style_3d_axes(ax, *, panes: bool = False, grid: bool = True) -> None:
    """统一 3D 坐标轴外观, 保留坐标刻度和数据位置。"""
    format_axes_utm(ax)
    ax.tick_params(colors=THEME.ink_secondary, labelsize=8, pad=2)
    ax.xaxis.label.set_color(THEME.ink_secondary)
    ax.yaxis.label.set_color(THEME.ink_secondary)
    ax.zaxis.label.set_color(THEME.ink_secondary)
    ax.title.set_color(THEME.ink)

    pane_color = (1.0, 1.0, 1.0, 0.0 if not panes else 0.92)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        try:
            axis.pane.set_facecolor(pane_color)
            axis.pane.set_edgecolor(THEME.axis)
        except Exception:
            pass
        try:
            axis._axinfo['grid']['color'] = matplotlib.colors.to_rgba(THEME.grid, 0.45 if grid else 0.0)
            axis._axinfo['grid']['linewidth'] = 0.6
            axis._axinfo['axisline']['color'] = matplotlib.colors.to_rgba(THEME.axis, 0.75)
        except Exception:
            pass
