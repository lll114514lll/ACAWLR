"""Render authoritative observed-orebody interpretation meshes.

The geometry is source-ID constrained interpolation, not an ASPNN prediction.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def plot_observed_orebody_layer_meshes(mesh_records, *, intersections=None,
                                       polygons=None, save_path=None,
                                       title=None, figsize=(14, 10), dpi=180,
                                       elev=25, azim=-60):
    """Plot source-ID layer meshes with a categorical legend.

    Records with ``status != 'ok'`` are reported but not rendered.  The title
    explicitly states that the layers are an interpretation artifact.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    palette = plt.get_cmap('tab20').colors
    handles = []
    rendered = 0
    id_color = {}
    legend_keys = set()
    for record in (mesh_records or []):
        key = str(record.get('observed_orebody_key', 'unknown'))
        if key not in id_color:
            id_color[key] = palette[len(id_color) % len(palette)]
    for index, record in enumerate(mesh_records or []):
        if record.get('status') != 'ok':
            continue
        vertices = np.asarray(record.get('vertices'), dtype=float)
        faces = np.asarray(record.get('faces'), dtype=np.int32)
        if vertices.ndim != 2 or faces.ndim != 2 or not len(faces):
            continue
        key = str(record.get('observed_orebody_key', 'unknown'))
        color = id_color[key]
        triangles = vertices[faces]
        ax.add_collection3d(Poly3DCollection(
            triangles, facecolor=color, edgecolor='none', alpha=0.62))
        if key not in legend_keys:
            handles.append(Patch(facecolor=color, alpha=0.62, label=key))
            legend_keys.add(key)
        rendered += 1
    if intersections is not None and len(intersections):
        valid_points = intersections.copy()
        if 'qc_status' in valid_points.columns:
            valid_points = valid_points[
                valid_points['qc_status'].astype(str).eq('valid')]
        for _, row in valid_points.iterrows():
            key = str(row.get('observed_orebody_key',
                              f"A{int(row['area_id'])}:O{int(row['orebody_id'])}"))
            color = id_color.get(key, '#333333')
            ax.scatter([row['x']], [row['y']], [row['top_z_m']],
                       color=color, marker='^', s=24, edgecolors='black')
            ax.scatter([row['x']], [row['y']], [row['bottom_z_m']],
                       color=color, marker='v', s=24, edgecolors='black')
    for polygon in polygons or []:
        ring = np.asarray(polygon.get('vertices'), dtype=float)
        if ring.ndim != 2 or len(ring) < 3:
            continue
        key = f"A{int(polygon['area_id'])}:O{int(polygon['orebody_id'])}"
        color = id_color.get(key, '#555555')
        closed = np.vstack([ring, ring[0]])
        # Authoritative boundary is 2-D; place it at the lowest rendered Z.
        z_level = min((np.nanmin(np.asarray(r['vertices'])[:, 2])
                       for r in mesh_records or []
                       if r.get('status') == 'ok'), default=0.0)
        ax.plot(closed[:, 0], closed[:, 1], np.full(len(closed), z_level),
                color=color, linewidth=1.0, linestyle='--', alpha=0.8)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z absolute (m)')
    ax.set_title(title or '同矿体 ID 约束的孔间解释性层状体\n非模型预测连通性',
                 fontsize=13, fontweight='bold')
    if handles:
        ax.legend(handles=handles, title='观测矿体 ID', loc='upper left')
    ax.view_init(elev=elev, azim=azim)
    if rendered:
        all_vertices = np.vstack([
            np.asarray(r['vertices'], dtype=float)
            for r in (mesh_records or []) if r.get('status') == 'ok'])
        ax.set_xlim(float(np.nanmin(all_vertices[:, 0])), float(np.nanmax(all_vertices[:, 0])))
        ax.set_ylim(float(np.nanmin(all_vertices[:, 1])), float(np.nanmax(all_vertices[:, 1])))
        ax.set_zlim(float(np.nanmin(all_vertices[:, 2])), float(np.nanmax(all_vertices[:, 2])))
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return fig, ax


def plot_orebody_grade_mesh(product, *, save_path=None, title=None,
                             figsize=(15, 10), dpi=180, elev=25, azim=-60):
    """Render one closed observed-orebody mesh colored by estimated grade.

    Grade is a sequential magnitude and unsupported vertices are shown in a
    neutral gray.  The title and legend preserve the interpretation-only
    provenance so this figure cannot be confused with an ASPNN probability
    envelope.
    """
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    mesh = (product or {}).get('mesh') or {}
    vertices = np.asarray(mesh.get('vertices', np.empty((0, 3))), dtype=float)
    faces = np.asarray(mesh.get('faces', np.empty((0, 3))), dtype=np.int32)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(faces):
        raise ValueError('closed orebody mesh has no renderable faces')
    from ACAWLR.orebody_grade import grade_mesh_vertex_values

    values = grade_mesh_vertex_values(product)
    grades = values['grade_estimate'].to_numpy(float)
    finite = grades[np.isfinite(grades)]
    if len(finite):
        vmin = max(0.0, float(np.percentile(finite, 2)))
        vmax = float(np.percentile(finite, 98))
        if vmax <= vmin:
            vmax = vmin + 1e-9
    else:
        vmin, vmax = 0.0, 1.0
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap('YlOrRd').copy()
    cmap.set_bad('#CBD5E1', alpha=0.72)
    face_grades = np.nanmean(grades[faces], axis=1)
    face_colors = cmap(norm(np.nan_to_num(face_grades, nan=vmin)))
    face_colors[~np.isfinite(face_grades)] = cmap(np.nan)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    collection = Poly3DCollection(
        vertices[faces], facecolors=face_colors, edgecolors='#7C2D12',
        linewidths=0.18, alpha=0.82, antialiased=True)
    ax.add_collection3d(collection)
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2],
               c=np.where(np.isfinite(grades), grades, np.nan), cmap=cmap,
               norm=norm, s=5, alpha=0.35, depthshade=False)
    ax.set_xlim(float(vertices[:, 0].min()), float(vertices[:, 0].max()))
    ax.set_ylim(float(vertices[:, 1].min()), float(vertices[:, 1].max()))
    ax.set_zlim(float(vertices[:, 2].min()), float(vertices[:, 2].max()))
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z absolute (m)')
    key = product.get('observed_orebody_key', 'unknown')
    boundary = product.get('boundary_status', 'complete')
    title_suffix = '（边界部分缺失，仅显示有效块）' if boundary != 'complete' else ''
    ax.set_title(title or f'{key} 闭合解释性矿体与品位{title_suffix}\n'
                 'per-orebody IDW；非 ASPNN 概率体',
                 fontsize=13, fontweight='bold')
    ax.view_init(elev=elev, azim=azim)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array(finite if len(finite) else np.array([vmin, vmax]))
    fig.colorbar(scalar, ax=ax, shrink=0.62, pad=0.08,
                 label='估计品位 (%)')
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    return fig, ax
