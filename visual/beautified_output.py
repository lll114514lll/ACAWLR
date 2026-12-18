#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
Legacy compatibility module for removed dual-output figure saving.

Active ACAWLR paths now call ordinary ``Figure.savefig`` directly. The
helpers remain importable for external scripts, but are not used by the
production runner and no longer create a second ``beautified/`` artifact.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
import numpy as np

try:
    from .style import (
        THEME,
        apply_acawlr_style,
        style_axes,
        style_3d_axes,
        get_probability_cmap,
        get_sequential_cmap,
    )
except ImportError:  # 兼容直接从 visual/ 目录运行脚本
    from style import (
        THEME,
        apply_acawlr_style,
        style_axes,
        style_3d_axes,
        get_probability_cmap,
        get_sequential_cmap,
    )


_HIGH_RISK_CMAPS = {'rainbow', 'jet', 'nipy_spectral', 'gist_rainbow'}


def get_beautified_path(path) -> str:
    """返回美化版图片路径: 原目录/beautified/原文件名_beautified.ext。"""
    p = Path(path)
    suffix = p.suffix or '.png'
    out_dir = p.parent / 'beautified'
    return str(out_dir / f'{p.stem}_beautified{suffix}')


def _style_legend(legend) -> None:
    if legend is None:
        return
    frame = legend.get_frame()
    frame.set_facecolor(THEME.figure_face)
    frame.set_edgecolor(THEME.axis)
    frame.set_alpha(0.92)
    frame.set_linewidth(0.7)
    for text in legend.get_texts():
        text.set_color(THEME.ink_secondary)
        text.set_fontsize(max(text.get_fontsize(), 8))
    title = legend.get_title()
    if title is not None:
        title.set_color(THEME.ink)
        title.set_fontweight('bold')


def _style_text_boxes(ax) -> None:
    for text in ax.texts:
        text.set_color(THEME.ink if text.get_color() in ('black', 'k') else text.get_color())
        patch = text.get_bbox_patch()
        if patch is not None:
            patch.set_facecolor(THEME.figure_face)
            patch.set_edgecolor(THEME.axis)
            patch.set_alpha(0.92)
            patch.set_linewidth(0.7)


def _beautify_mappables(ax) -> None:
    """替换彩虹/jet 等高风险色图；其他语义色图保持原状。"""
    for artist in list(ax.images) + list(ax.collections):
        get_cmap = getattr(artist, 'get_cmap', None)
        set_cmap = getattr(artist, 'set_cmap', None)
        if get_cmap is None or set_cmap is None:
            continue
        cmap = get_cmap()
        name = getattr(cmap, 'name', '')
        if name not in _HIGH_RISK_CMAPS:
            continue

        # 若数据范围看起来是概率 [0,1], 使用 ACAWLR 概率色图；否则使用 cividis 顺序色图。
        values = None
        try:
            values = artist.get_array()
        except Exception:
            pass
        use_probability = False
        if values is not None:
            vals = np.asarray(values, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size and vals.min() >= -1e-9 and vals.max() <= 1.0 + 1e-9:
                use_probability = True
        set_cmap(get_probability_cmap() if use_probability else get_sequential_cmap('cividis'))


def beautify_figure(fig) -> None:
    """对已绘制的 matplotlib Figure 做非破坏性美化。"""
    apply_acawlr_style()
    fig.patch.set_facecolor(THEME.figure_face)

    for ax in fig.axes:
        is_3d = getattr(ax, 'name', '') == '3d'
        if is_3d:
            style_3d_axes(ax, panes=False, grid=True)
        else:
            style_axes(ax, grid=True, equal=False)

        ax.title.set_fontweight('bold')
        ax.title.set_color(THEME.ink)
        ax.xaxis.label.set_color(THEME.ink_secondary)
        ax.yaxis.label.set_color(THEME.ink_secondary)
        if hasattr(ax, 'zaxis'):
            ax.zaxis.label.set_color(THEME.ink_secondary)

        _style_legend(ax.get_legend())
        _style_text_boxes(ax)
        _beautify_mappables(ax)

        # 对疑似 colorbar 轴做额外收口: 窄轴或无数据轴也只淡化外观。
        if len(ax.images) == 0 and len(ax.lines) == 0 and len(ax.collections) <= 2:
            for spine in getattr(ax, 'spines', {}).values():
                spine.set_edgecolor(THEME.axis)
                spine.set_linewidth(0.7)


def save_dual_figure(fig, path, *, dpi=150, beautified_dpi=None, **savefig_kwargs) -> str:
    """
    同时保存原版和美化版图片。

    返回美化版路径。原版保存路径仍是 path。调用方无需改变原返回值。
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    original_kwargs = dict(savefig_kwargs)
    fig.savefig(path, dpi=dpi, **original_kwargs)

    pretty_path = get_beautified_path(path)
    os.makedirs(os.path.dirname(pretty_path) or '.', exist_ok=True)

    try:
        beautify_figure(fig)
        pretty_kwargs = dict(savefig_kwargs)
        pretty_kwargs.setdefault('bbox_inches', 'tight')
        pretty_kwargs.setdefault('facecolor', THEME.figure_face)
        pretty_kwargs.setdefault('edgecolor', 'none')
        pretty_kwargs.setdefault('pad_inches', 0.06)
        fig.savefig(pretty_path, dpi=beautified_dpi or max(int(dpi or 150), 300), **pretty_kwargs)
        print(f"  [beautified] 美化版已保存: {pretty_path}")
    except Exception as exc:
        print(f"  [beautified] 警告: 美化版保存失败 ({path}): {exc}")

    return pretty_path
