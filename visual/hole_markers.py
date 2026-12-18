#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Shared Sheet9 drillhole markers for ACAWLR maps."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ACAWLR.hole_classification import CLASS_LABELS, CLASS_ORDER, normalize_hole_class


HOLE_CLASS_COLORS = {
    '工业': '#e34948',
    '矿化': '#2a78d6',
    '异常': '#eda100',
    '无矿化': '#4a3aa7',
    '未分类': '#898781',
}
HOLE_CLASS_MARKERS = {
    '工业': 'D',
    '矿化': 'o',
    '异常': '^',
    '无矿化': 'X',
    '未分类': 's',
}
INDUSTRIAL_OVERLAY_COLOR = '#d62728'
INDUSTRIAL_OVERLAY_LABEL = '工业井显示标记（display-only，非模型概率）'


def prepare_classified_holes(holes):
    """Normalize missing classes without inferring them from model probabilities."""
    if holes is None or len(holes) == 0:
        return pd.DataFrame(columns=['x', 'y', 'hole_class'])
    points = holes.copy()
    for coordinate in ('x', 'y'):
        points[coordinate] = pd.to_numeric(points[coordinate], errors='coerce')
    points = points[np.isfinite(points[['x', 'y']].to_numpy(float)).all(axis=1)].copy()
    classes = points.get('hole_class', pd.Series('未分类', index=points.index))
    classes = classes.map(normalize_hole_class)
    points['hole_class'] = classes.where(classes.isin(CLASS_ORDER), '未分类')
    identity = [name for name in ('mining_area', 'hole_id', 'x', 'y') if name in points]
    return points.drop_duplicates(identity)


def classified_hole_legend_handles(holes, marker_size=7.5):
    """Build fixed-order legend handles with per-class counts."""
    if holes is None or len(holes) == 0:
        return []
    holes = prepare_classified_holes(holes)
    handles = []
    for class_name in CLASS_ORDER:
        count = int((holes['hole_class'] == class_name).sum())
        if count == 0:
            continue
        handles.append(Line2D(
            [0], [0], linestyle='none', marker=HOLE_CLASS_MARKERS[class_name],
            markerfacecolor=HOLE_CLASS_COLORS[class_name],
            markeredgecolor='#111827', markeredgewidth=0.75,
            markersize=marker_size,
            label=f'{CLASS_LABELS[class_name]} ({count})'))
    return handles


def draw_classified_holes_2d(ax, holes, marker_size=48, zorder=7):
    """Draw each classified hole once using color and marker shape."""
    if holes is None or len(holes) == 0:
        return []
    holes = prepare_classified_holes(holes)
    for class_name in CLASS_ORDER:
        points = holes[holes['hole_class'] == class_name]
        if points.empty:
            continue
        ax.scatter(
            points['x'], points['y'], s=marker_size,
            marker=HOLE_CLASS_MARKERS[class_name],
            c=HOLE_CLASS_COLORS[class_name], edgecolors='#111827',
            linewidths=0.65, alpha=0.98, zorder=zorder,
            label=CLASS_LABELS[class_name])
    return classified_hole_legend_handles(holes)


def build_industrial_hole_overlay(holes, grid_x, grid_y, probability_2d,
                                  model_support_2d=None,
                                  display_domain_2d=None):
    """Build display-only industrial-hole coverage records.

    ``overlay_probability`` is intentionally NaN: the overlay marks a display
    candidate and never fabricates or changes a model probability.
    """
    columns = [
        'hole_id', 'mining_area', 'x', 'y', 'hole_class',
        'nearest_x', 'nearest_y', 'raw_probability',
        'model_support', 'display_domain', 'coverage_status',
        'display_candidate', 'display_only', 'source', 'overlay_probability',
    ]
    if holes is None or len(holes) == 0:
        return pd.DataFrame(columns=columns)
    industrial = holes[holes['hole_class'].astype(str).eq('工业')].copy()
    if industrial.empty:
        return pd.DataFrame(columns=columns)
    gx = np.asarray(grid_x, dtype=float).reshape(-1)
    gy = np.asarray(grid_y, dtype=float).reshape(-1)
    p2d = np.asarray(probability_2d, dtype=float)
    if p2d.shape != (len(gy), len(gx)):
        raise ValueError('probability_2d shape must equal (len(grid_y), len(grid_x))')
    support = (np.asarray(model_support_2d, dtype=bool)
               if model_support_2d is not None else np.isfinite(p2d))
    display = (np.asarray(display_domain_2d, dtype=bool)
               if display_domain_2d is not None else np.ones_like(p2d, dtype=bool))
    if support.shape != p2d.shape or display.shape != p2d.shape:
        raise ValueError('industrial overlay masks must match probability_2d')
    rows = []
    for _, row in industrial.iterrows():
        x, y = float(row['x']), float(row['y'])
        ix = int(np.argmin(np.abs(gx - x)))
        iy = int(np.argmin(np.abs(gy - y)))
        in_model = bool(support[iy, ix] and np.isfinite(p2d[iy, ix]))
        in_display = bool(display[iy, ix])
        if in_model:
            status = 'model_supported'
        elif in_display:
            status = 'outside_model_support_display_only'
        else:
            status = 'outside_display_domain'
        rows.append({
            'hole_id': row.get('hole_id'),
            'mining_area': row.get('mining_area'), 'x': x, 'y': y,
            'hole_class': '工业', 'nearest_x': float(gx[ix]),
            'nearest_y': float(gy[iy]),
            'raw_probability': (float(p2d[iy, ix]) if in_model else np.nan),
            'model_support': in_model, 'display_domain': in_display,
            'coverage_status': status, 'display_candidate': True,
            'display_only': True, 'source': 'Sheet9:工业',
            'overlay_probability': np.nan,
        })
    return pd.DataFrame(rows, columns=columns)


def draw_industrial_hole_overlay(ax, holes, marker_size=130, zorder=10,
                                 draw_center=True):
    """Draw display-only industrial-hole halos without changing map data."""
    if holes is None or len(holes) == 0:
        return []
    industrial = holes[holes['hole_class'].astype(str).eq('工业')]
    if industrial.empty:
        return []
    ax.scatter(industrial['x'], industrial['y'], s=marker_size,
               facecolors='none', edgecolors=INDUSTRIAL_OVERLAY_COLOR,
               linewidths=1.8, marker='o', zorder=zorder,
               label=INDUSTRIAL_OVERLAY_LABEL)
    if draw_center:
        ax.scatter(industrial['x'], industrial['y'], s=42,
                   facecolors=INDUSTRIAL_OVERLAY_COLOR,
                   edgecolors='#111827', linewidths=0.7,
                   marker='D', zorder=zorder + 1)
    return [Line2D([0], [0], linestyle='none', marker='o',
                    markerfacecolor='none', markeredgecolor=INDUSTRIAL_OVERLAY_COLOR,
                    markeredgewidth=1.8, markersize=9,
                    label=INDUSTRIAL_OVERLAY_LABEL)]


def industrial_display_domain_mask(grid_x, grid_y, holes, buffer_cells=2):
    """Return a conservative display-only mask around Sheet9 industrial holes."""
    if holes is None or len(holes) == 0:
        return None
    industrial = holes[holes['hole_class'].astype(str).eq('工业')]
    if industrial.empty:
        return None
    gx = np.asarray(grid_x, dtype=float).reshape(-1)
    gy = np.asarray(grid_y, dtype=float).reshape(-1)
    if gx.ndim != 1 or gy.ndim != 1 or len(gx) == 0 or len(gy) == 0:
        return None
    points = industrial[['x', 'y']].to_numpy(dtype=float)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) == 0:
        return None
    yy, xx = np.meshgrid(gy, gx, indexing='ij')
    query = np.column_stack([xx.ravel(), yy.ravel()])
    if len(points) >= 3:
        from matplotlib.path import Path
        from scipy.spatial import ConvexHull
        centered = points - points.mean(axis=0)
        if np.linalg.matrix_rank(centered) >= 2:
            hull = ConvexHull(points)
            mask = Path(points[hull.vertices], closed=True).contains_points(query)
            return mask.reshape(len(gy), len(gx))
    # One/two points or collinear points: conservative grid-cell buffers.
    dx = float(np.median(np.diff(np.sort(np.unique(gx))))) if len(gx) > 1 else 1.0
    dy = float(np.median(np.diff(np.sort(np.unique(gy))))) if len(gy) > 1 else 1.0
    radius_x = abs(dx) * max(int(buffer_cells), 1)
    radius_y = abs(dy) * max(int(buffer_cells), 1)
    return np.any(
        ((xx[..., None] - points[:, 0]) / max(radius_x, 1e-8)) ** 2 +
        ((yy[..., None] - points[:, 1]) / max(radius_y, 1e-8)) ** 2 <= 1.0,
        axis=2)


def combined_map_limits(extent, holes=None, pad_fraction=0.025):
    """Return map limits covering both the grid extent and every supplied hole."""
    xmin, xmax, ymin, ymax = map(float, extent)
    if holes is not None and len(holes):
        x = np.asarray(holes['x'], dtype=float)
        y = np.asarray(holes['y'], dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        if finite.any():
            xmin = min(xmin, float(x[finite].min()))
            xmax = max(xmax, float(x[finite].max()))
            ymin = min(ymin, float(y[finite].min()))
            ymax = max(ymax, float(y[finite].max()))
    xpad = max((xmax - xmin) * float(pad_fraction), 1.0)
    ypad = max((ymax - ymin) * float(pad_fraction), 1.0)
    return xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad
