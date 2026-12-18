#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Three-dimensional orebody grade visualizations."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from .style import (
    THEME,
    apply_acawlr_style,
    displayed_vertical_box_aspect,
    format_axes_utm,
    get_probability_cmap,
    save_figure,
    style_3d_axes,
    style_colorbar,
)


def _robust_nonnegative_norm(values):
    """Return a finite grade color scale with a nonnegative lower bound."""
    finite = np.asarray(values, dtype=float).ravel()
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return Normalize(0.0, 1.0)
    vmin = max(0.0, float(np.percentile(finite, 2)))
    vmax = float(np.percentile(finite, 98))
    if not np.isfinite(vmax):
        return Normalize(0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1e-9
    return Normalize(vmin=vmin, vmax=vmax)


def build_shared_grade_norm(grade_result, envelopes, observed_intersections=None,
                            grade_support_mask=None):
    """Build one robust grade scale shared by supported predicted/observed figures."""
    grade = np.asarray(grade_result['conditional_grade_pct'], dtype=float)
    support_value = grade_support_mask
    if support_value is None:
        support_value = grade_result.get(
            'grade_valid_mask', grade_result.get('grade_observed_mask'))
    support_mask = (None if support_value is None else
                    np.asarray(support_value, dtype=bool))
    if support_mask is not None and support_mask.shape != grade.shape:
        raise ValueError('grade support mask shape must match grade field')
    values = []
    masks = []
    for threshold, payload in (envelopes.get('components') or {}).items():
        envelope_mask = np.asarray(payload['mask'], dtype=bool)
        if envelope_mask.shape != grade.shape:
            raise ValueError(
                f'envelope mask at threshold {threshold} shape '
                f'{envelope_mask.shape} != grade field {grade.shape}')
        masks.append(envelope_mask)
    if masks:
        envelope_mask = np.logical_or.reduce(masks)
        selection = envelope_mask & np.isfinite(grade)
        if support_mask is not None:
            selection &= support_mask
        else:
            selection[:] = False
        predicted = grade[selection]
    else:
        predicted = np.empty(0, dtype=float)
    if predicted.size:
        values.append(predicted)
    if observed_intersections is not None and len(observed_intersections):
        observed_frame = observed_intersections
        if 'qc_status' in observed_frame.columns:
            observed_frame = observed_frame[
                observed_frame['qc_status'].eq('valid')]
        observed = np.asarray(observed_frame['grade_pct'], dtype=float)
        observed = observed[np.isfinite(observed)]
        if observed.size:
            values.append(observed)
    if not values:
        return Normalize(0.0, 1.0)
    return _robust_nonnegative_norm(np.concatenate(values))


def _grade_3d_canvas(voxel_meta, norm, area_label, subtitle,
                     figsize=(16.5, 10.2)):
    """Create the common 3D axes used by predicted and observed grade figures."""
    apply_acawlr_style()
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes([0.055, 0.09, 0.72, 0.82], projection='3d')
    x = np.asarray(voxel_meta['x_coords'], dtype=float)
    y = np.asarray(voxel_meta['y_coords'], dtype=float)
    z = np.asarray(voxel_meta['z_coords'], dtype=float)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.set_zlim(z.min(), z.max())
    x_range = max(float(np.ptp(x)), 1.0)
    y_range = max(float(np.ptp(y)), 1.0)
    z_range = max(float(np.ptp(z)), 1.0)
    z_display = displayed_vertical_box_aspect(x_range, y_range, z_range)
    ax.set_box_aspect((x_range, y_range, z_display))
    ax.set_xlabel('X', labelpad=9)
    ax.set_ylabel('Y', labelpad=9)
    ax.set_zlabel('Z absolute (m)', labelpad=11)
    ax.set_title(
        f'{area_label} {subtitle}\n'
        '坐标数值为真实 X/Y/Z；Z 显示按统一比例增强'.strip(),
        pad=15, fontsize=14, fontweight='bold')
    ax.view_init(elev=24, azim=-58)
    format_axes_utm(ax)
    style_3d_axes(ax, panes=False, grid=True)
    return fig, ax, x, y, z


def _add_z_matched_grade_colorbar(fig, ax, norm, cmap,
                                  label='条件品位 (%)（预测/实测共用显示范围）'):
    """Place a colorbar whose screen length matches the projected Z-axis length."""
    from mpl_toolkits.mplot3d import proj3d

    fig.canvas.draw()
    xlim, ylim, zlim = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    endpoints = []
    for z_value in zlim:
        projected = proj3d.proj_transform(
            xlim[1], ylim[1], z_value, ax.get_proj())[:2]
        endpoints.append(ax.transData.transform(projected))
    z_axis_pixels = max(float(np.linalg.norm(endpoints[1] - endpoints[0])), 70.0)
    fig_height_pixels = fig.get_figheight() * fig.dpi
    cbar_height = min(z_axis_pixels / fig_height_pixels, 0.72)
    midpoint = (endpoints[0][1] + endpoints[1][1]) / 2.0 / fig_height_pixels
    cbar_y = np.clip(midpoint - cbar_height / 2.0, 0.12, 0.88 - cbar_height)
    ax_pos = ax.get_position()
    cbar_x = min(ax_pos.x1 + 0.105, 0.90)
    cax = fig.add_axes([cbar_x, cbar_y, 0.022, cbar_height])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, extend='both')
    style_colorbar(cbar, label=label)
    fig._acawlr_grade_layout = {
        'z_axis_pixels': z_axis_pixels,
        'colorbar_pixels': cbar_height * fig_height_pixels,
        'axes_bbox': tuple(ax_pos.bounds),
        'colorbar_bbox': tuple(cax.get_position().bounds),
        'norm': (float(norm.vmin), float(norm.vmax)),
    }
    return cbar


def _sample_supported_grade_on_surface(grade, support, body, indices, spacing):
    from scipy.ndimage import distance_transform_edt, label
    from scipy.spatial import cKDTree

    sampled = np.full(len(indices), np.nan, dtype=float)
    support = np.asarray(support, dtype=bool) & body & np.isfinite(grade) & (grade >= 0)
    if not support.any():
        return sampled
    labels, _ = label(body)
    nearest_body = distance_transform_edt(~body, return_distances=False, return_indices=True)
    anchor_indices = nearest_body[:, indices[:, 0], indices[:, 1], indices[:, 2]]
    vertex_labels = labels[tuple(anchor_indices)]
    scale = np.asarray(spacing, dtype=float)[::-1]
    support_indices = np.argwhere(support)
    support_labels = labels[tuple(support_indices.T)]
    for component in np.unique(support_labels):
        sources = support_indices[support_labels == component]
        selected = np.flatnonzero(vertex_labels == component)
        if not len(selected):
            continue
        _, nearest = cKDTree(sources * scale).query(indices[selected] * scale)
        source_indices = sources[nearest]
        delta = np.abs(source_indices - indices[selected])
        local = (delta[:, 0] <= 1) & (delta[:, 1] <= 2) & (delta[:, 2] <= 2)
        sampled[selected[local]] = grade[tuple(source_indices[local].T)]
    return sampled


def plot_orebody_grade_3d(probability, voxel_meta, *, body_mask,
                          grade_result=None, grade_support_mask=None,
                          norm=None, area_label='', title_suffix='',
                          save_path=None, compatibility_save_path=None,
                          dpi=180, exploratory=False):
    """Render a closed, smoothed orebody surface shaded by grade.

    Geometry: the supplied boolean ``body_mask`` (predicted probability >= the
    production-threshold envelope) is padded with a zero border, gaussian
    smoothed, and run through marching cubes so the resulting surface is closed
    and smooth.  When ``grade_result`` is provided the faces are coloured by the
    conditional grade only where measured-grade support exists and the rest of
    the body is drawn as a translucent neutral shell; otherwise the surface is
    coloured by the raw probability (fixed 0-1 scale).  No probability-envelope
    contours or threshold legends are drawn.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes

    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError('probability must be a 3-D (Z,Y,X) array')
    body = np.asarray(body_mask, dtype=bool).copy()
    if body.shape != probability.shape:
        raise ValueError(
            f'body_mask shape {body.shape} != probability shape {probability.shape}')
    body &= np.isfinite(probability)
    if not body.any():
        return None

    grade_ok = bool(
        grade_result is not None and
        np.asarray(grade_result.get('conditional_grade_pct')).ndim == 3 and
        np.asarray(grade_result.get('conditional_grade_pct')).shape == probability.shape)
    support = None
    if grade_ok:
        grade = np.asarray(grade_result['conditional_grade_pct'], dtype=np.float32)
        support_value = grade_support_mask
        if support_value is None:
            support_value = grade_result.get(
                'grade_valid_mask', grade_result.get('grade_observed_mask'))
        support = (np.asarray(support_value, dtype=bool).copy()
                   if support_value is not None
                   else np.zeros_like(probability, dtype=bool))
        if support.shape != probability.shape:
            raise ValueError('grade support mask shape must match probability')
        support &= body & np.isfinite(grade) & (grade >= 0)
        if norm is None:
            supported_grade = grade[body & support]
            norm = _robust_nonnegative_norm(
                supported_grade if supported_grade.size else grade)

    dx, dy, dz = map(float, voxel_meta['spacing'])
    origin = np.asarray(voxel_meta['origin'], dtype=float)
    pad = 4
    padded = np.pad(body.astype(np.float32), pad, constant_values=0.0)
    smooth = gaussian_filter(padded, sigma=1.0)
    smooth_max = float(smooth.max())
    if smooth_max <= 0.0:
        return None
    # Thin bodies smooth below 0.5; adapt the iso-level to half the peak so the
    # resulting surface stays closed for arbitrarily thin ore shells.
    level = min(0.5, 0.5 * smooth_max)
    verts, faces, _, _ = marching_cubes(
        smooth, level=level, spacing=(dz, dy, dx))
    if len(verts) == 0 or len(faces) == 0:
        return None
    world = np.column_stack([
        origin[0] + verts[:, 2] - pad * dx + dx / 2,
        origin[1] + verts[:, 1] - pad * dy + dy / 2,
        origin[2] + verts[:, 0] - pad * dz + dz / 2])
    indices = np.clip(
        np.round(verts / np.array([dz, dy, dx]) - pad).astype(int),
        0, np.array(probability.shape) - 1)
    exclusion = voxel_meta.get('production_exclusion_mask')
    if exclusion is not None:
        exclusion = np.asarray(exclusion, dtype=bool)
        if exclusion.shape != body.shape:
            raise ValueError('Production exclusion shape mismatch')
        faces = faces[~exclusion[tuple(indices.T)][faces].any(axis=1)]
        if not len(faces):
            return None

    if grade_ok:
        vertex_value = _sample_supported_grade_on_surface(
            grade, support, body, indices, (dx, dy, dz))
        cmap = plt.get_cmap('YlOrRd')
        face_values = vertex_value[faces]
        finite_values = np.isfinite(face_values)
        face_value = np.divide(
            np.nansum(face_values, axis=1), finite_values.sum(axis=1),
            out=np.full(finite_values.shape[0], np.nan, dtype=float),
            where=finite_values.sum(axis=1) > 0)
        face_is_supported = finite_values.any(axis=1)
        face_colors = np.empty((len(faces), 4), dtype=float)
        face_colors[face_is_supported] = cmap(norm(face_value[face_is_supported]))
        face_colors[~face_is_supported] = (0.58, 0.63, 0.69, 0.30)
        face_colors[:, 3] = np.where(face_is_supported, 0.92, 0.30)
        n_grade_faces = int(face_is_supported.sum())
    else:
        vertex_value = probability[indices[:, 0], indices[:, 1], indices[:, 2]]
        face_value = np.nanmean(vertex_value[faces], axis=1)
        cmap = get_probability_cmap()
        norm = Normalize(0.0, 1.0)
        face_colors = cmap(np.clip(face_value, 0.0, 1.0))
        face_colors[:, 3] = 0.90
        n_grade_faces = 0

    predicted_grade = bool(grade_ok and grade_result.get('grade_semantics') ==
                           'model_prediction_including_unvalidated_extrapolation')
    subtitle = ('矿体品位图 · 模型预测品位（含未验证外推）' if predicted_grade else
                '矿体品位图 · 实测支持区模型品位' if grade_ok
                else '矿体概率体 · 平滑封闭')
    if exploratory:
        subtitle = f'exploratory 全域 · {subtitle}'
    if title_suffix:
        subtitle = f'{subtitle} · {title_suffix}'
    fig, ax, _, _, _ = _grade_3d_canvas(
        voxel_meta, norm, area_label, subtitle)
    poly = Poly3DCollection(
        world[faces], facecolors=face_colors, edgecolors='none',
        antialiased=True)
    ax.add_collection3d(poly)
    if grade_ok:
        _add_z_matched_grade_colorbar(fig, ax, norm, cmap)
    else:
        _add_z_matched_grade_colorbar(
            fig, ax, norm, cmap, label='成矿概率 P(ore)（固定 0–1）')
    fig._acawlr_orebody = {
        'status': 'generated',
        'n_vertices': int(len(world)),
        'n_faces': int(len(faces)),
        'n_grade_faces': n_grade_faces,
        'body_voxels': int(body.sum()),
        'grade_semantics': ('model_prediction_including_unvalidated_extrapolation' if predicted_grade else
                            'support_only' if grade_ok else 'probability_fallback'),
        'grade_surface_sampling': 'nearest_3d_same_body_component_bounded_xyz',
        'source_excel': (grade_result or {}).get('source_excel'),
        'source_sheet': (grade_result or {}).get('source_sheet'),
        'exploratory': bool(exploratory),
        'uses_targets': False,
    }
    for path in (save_path, compatibility_save_path):
        if path:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            save_figure(fig, path, dpi=dpi, bbox_inches=None, pad_inches=0.04)
            fig._acawlr_orebody['path'] = str(path)
    return fig


def plot_observed_grade_intersections_3d(observed_intersections, voxel_meta,
                                        norm, area_label='', save_path=None,
                                        dpi=180):
    """Render valid measured grade intervals without interpolating between holes."""
    cmap = plt.get_cmap('YlOrRd')
    fig, ax, _, _, _ = _grade_3d_canvas(
        voxel_meta, norm, area_label,
        '实测钻孔品位区间（无孔间插值或空间外推）')
    valid = observed_intersections
    if valid is not None and len(valid):
        if 'qc_status' in valid.columns:
            valid = valid[valid['qc_status'] == 'valid']
        for _, row in valid.iterrows():
            values = [row.get(key, np.nan) for key in (
                'x', 'y', 'top_z_m', 'bottom_z_m', 'grade_pct')]
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                continue
            x, y, top, bottom, grade = map(float, values)
            ax.plot(
                [x, x], [y, y], [bottom, top],
                color=cmap(norm(grade)), linewidth=7.0,
                solid_capstyle='round', alpha=0.96, zorder=8)
            ax.scatter(
                [x], [y], [(top + bottom) / 2.0],
                c=[grade], cmap=cmap, norm=norm, s=20,
                edgecolors='#111827', linewidths=0.35,
                depthshade=False, zorder=9)
    ax.legend(handles=[Line2D(
        [0], [0], color=THEME.ink_secondary, linewidth=6,
        label='实测品位区间')], loc='upper left',
        bbox_to_anchor=(-0.01, 0.98), fontsize=9)
    _add_z_matched_grade_colorbar(fig, ax, norm, cmap)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        save_figure(fig, save_path, dpi=dpi, bbox_inches=None, pad_inches=0.04)
    return fig
