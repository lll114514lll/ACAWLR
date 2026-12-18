"""Compare solid voxel displays of ONE source geometry, without predictions.

Uses the archived blue-fine/red-coarse layout and existing exposed-face renderer.
Blocks intersect the same source solid and keep its per-orebody bounding box.
The stair-step approximation is for display, never a resource volume estimator.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from ACAWLR.grade_data import load_grade_data
from ACAWLR.orebody_grade import build_closed_orebody_mesh
from ACAWLR.geo_modeling.figures import voxel_boundary_quads, _draw_quads


def split_polygon(points, axis, level):
    """Split a convex surface polygon at an axis-aligned cell plane."""
    pieces = []
    for sign in (1., -1.):
        result = []
        for first, second in zip(points, np.roll(points, -1, axis=0)):
            a, b = sign*(first[axis]-level), sign*(second[axis]-level)
            if a >= -1e-9:
                result.append(first)
            if (a > 1e-9 and b < -1e-9) or (a < -1e-9 and b > 1e-9):
                result.append(first + a/(a-b)*(second-first))
        if len(result) >= 3:
            pieces.append(np.asarray(result))
    return pieces


def partition_shell(vertices, faces, spacing, origin):
    """Partition exterior faces exactly; never threshold, move or inflate shell."""
    vertices = np.asarray(vertices, float)
    spacing, origin = np.asarray(spacing, float), np.asarray(origin, float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('positive XYZ spacing required')
    polygons, lines, keys = [], [], set()
    for face in faces:
        triangle = vertices[face]
        pieces = [triangle]
        for axis in range(3):
            first = int(np.floor((triangle[:, axis].min()-origin[axis])/spacing[axis]))+1
            stop = int(np.ceil((triangle[:, axis].max()-origin[axis])/spacing[axis]))
            for index in range(first, stop):
                level = origin[axis]+index*spacing[axis]
                updated = []
                for piece in pieces:
                    if piece[:, axis].min()+1e-8 < level < piece[:, axis].max()-1e-8:
                        updated.extend(split_polygon(piece, axis, level))
                    else:
                        updated.append(piece)
                pieces = updated
        for piece in pieces:
            key = tuple(np.floor((piece.mean(axis=0)-origin)/spacing+1e-9).astype(int))
            keys.add(key)
            polygons.append((piece, key))
            # Draw only grid-plane cuts, not the source triangulation diagonals.
            for a, b in zip(piece, np.roll(piece, -1, axis=0)):
                q = (a-origin)/spacing
                r = (b-origin)/spacing
                if np.any((np.abs(q-r) < 1e-7) & (np.abs(q-np.round(q)) < 1e-7)):
                    lines.append([a, b])
    return polygons, lines, keys


def source_block_cells(part, spacing, origin):
    """Select cells intersecting paired source triangles, including thin layers.

    Clip each triangular prism in XY before finding its Z interval. A centre
    test would lose a thin source layer at coarse resolution. These occupied
    display blocks are NOT a volume estimator for the source orebody.
    """
    spacing, origin = np.asarray(spacing, float), np.asarray(origin, float)
    vertices = np.asarray(part['vertices'], float)
    n = len(vertices) // 2
    cells = set()
    for face in part['top_faces']:
        triangle = np.column_stack((vertices[face, :3], vertices[np.asarray(face)+n, 2]))
        pieces = [triangle]
        for axis in (0, 1):
            first = int(np.floor((triangle[:, axis].min()-origin[axis])/spacing[axis]))+1
            stop = int(np.ceil((triangle[:, axis].max()-origin[axis])/spacing[axis]))
            for index in range(first, stop):
                level = origin[axis]+index*spacing[axis]
                updated = []
                for piece in pieces:
                    if piece[:, axis].min()+1e-8 < level < piece[:, axis].max()-1e-8:
                        updated.extend(split_polygon(piece, axis, level))
                    else:
                        updated.append(piece)
                pieces = updated
        for piece in pieces:
            ix, iy = np.floor((piece[:, :2].mean(0)-origin[:2])/spacing[:2]).astype(int)
            zmin, zmax = piece[:, 3].min(), piece[:, 2].max()
            start = int(np.floor((zmin-origin[2])/spacing[2]+1e-9))
            stop = int(np.ceil((zmax-origin[2])/spacing[2]-1e-9))
            cells.update((ix, iy, iz) for iz in range(start, stop))
    return cells


def source_block_quads(parts, spacing, origin):
    """Reuse the project exposed-voxel renderer, trimming outer bounding cells.

    Each orebody retains its exact source bounding box at both resolutions;
    local stair steps are the conservative block approximation to its surface.
    """
    spacing, origin = np.asarray(spacing, float), np.asarray(origin, float)
    all_quads, audit = [], []
    for body in sorted({body for body, _ in parts}):
        body_parts = [part for number, part in parts if number == body]
        cells = set().union(*(source_block_cells(part, spacing, origin) for part in body_parts))
        if not cells:
            continue
        indices = np.asarray(sorted(cells), dtype=int)
        first, last = indices.min(0)-1, indices.max(0)+1
        shape = last-first+1
        mask = np.zeros(tuple(shape[::-1]), dtype=bool)
        local = indices-first
        mask[local[:, 2], local[:, 1], local[:, 0]] = True
        meta = {name+'_coords': origin[i]+(np.arange(first[i], last[i]+1)+.5)*spacing[i]
                for i, name in enumerate('xyz')}
        meta['spacing'] = spacing
        quads = voxel_boundary_quads(mask, meta)
        points = np.vstack([part['vertices'] for part in body_parts])
        low, high = points.min(0), points.max(0)
        quads = np.clip(quads, low, high)
        area = np.linalg.norm(np.cross(quads[:, 1]-quads[:, 0], quads[:, 3]-quads[:, 0]), axis=1)
        quads = quads[area > 1e-8]
        np.testing.assert_allclose(quads.min((0, 1)), low, atol=1e-7, rtol=0)
        np.testing.assert_allclose(quads.max((0, 1)), high, atol=1e-7, rtol=0)
        all_quads.append(quads)
        audit.append({'orebody': body, 'display_block_count': len(cells),
                      'geometry_bounds_xyz': [low.tolist(), high.tolist()]})
    return np.concatenate(all_quads), audit


def render_area(grade_data, area, output, workbook, fine=(50., 50., 5.), coarse=(150., 150., 50.)):
    records, parts = [], []
    summary = grade_data['support_summary']
    for body in summary.loc[summary.area_id.eq(area), 'orebody_id']:
        mesh = build_closed_orebody_mesh(grade_data, area, int(body))
        records.append({'orebody': int(body), 'status': mesh['status']})
        for part in mesh.get('parts', []):
            if part.get('status') == 'ok':
                parts.append((int(body), part))
    if not parts:
        raise ValueError(f'Area {area}: no supported closed source surface')
    all_points = np.vstack([p['vertices'] for _, p in parts])
    low, high = all_points.min(0), all_points.max(0)
    origin = np.floor(low / np.asarray(coarse)) * coarse
    fig = plt.figure(figsize=(20, 10.5), facecolor='white')
    panel_audits = []
    for panel, spacing in enumerate((fine, coarse), 1):
        ax = fig.add_subplot(1, 2, panel, projection='3d')
        quads, bodies = source_block_quads(parts, spacing, origin)
        _draw_quads(ax, quads, '#348abd' if panel == 1 else '#e45a56', alpha=1.)
        count = sum(body['display_block_count'] for body in bodies)
        ext = quads.reshape(-1, 3)
        np.testing.assert_allclose(ext.min(0), low, rtol=0, atol=1e-7)
        np.testing.assert_allclose(ext.max(0), high, rtol=0, atol=1e-7)
        span = np.maximum(high-low, 1.)
        for index, name in enumerate('xyz'):
            getattr(ax, f'set_{name}lim')(low[index]-.04*span[index], high[index]+.04*span[index])
            getattr(ax, f'set_{name}label')('Elevation Z (m)' if name == 'z' else name.upper())
            getattr(ax, f'{name}axis').set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.tick_params(labelsize=8)
        ax.set_box_aspect((span[0], span[1], span[2]*2.5))
        ax.view_init(elev=24, azim=-58)
        ax.set_title(f'{"Source-data fine grid" if panel == 1 else "Changed voxel size"}\n'
                     f'{spacing[0]:g} x {spacing[1]:g} x {spacing[2]:g} m | '
                     f'{count:,} display voxels | {len(bodies)} source orebodies', fontsize=12, pad=30)
        panel_audits.append({'spacing_xyz_m': list(spacing), 'display_block_count': count,
                             'geometry_bounds_xyz': [low.tolist(), high.tolist()], 'bodies': bodies})
    fig.suptitle(f'Area {area} voxel-size comparison | Source-data orebodies | Same physical extent',
                 fontsize=19, fontweight='bold', y=.97)
    fig.text(.5, .035, 'Both grids use the same source geometry and shared physical axes; '
             'boundary blocks are trimmed to each orebody extent.\n'
             'Display blocks illustrate resolution; resource calculations use the source surfaces.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.025, right=.975, bottom=.10, top=.83, wspace=.16)
    output = Path(output) / f'area{area}'
    output.mkdir(parents=True, exist_ok=True)
    stem = f'voxel_size_change_gempy_comparison_area{area}'
    fig.savefig(output / (stem+'.png'), dpi=180)
    plt.close(fig)
    audit = {'area': area, 'source_workbook': str(Path(workbook).resolve()),
             'source_sha256': hashlib.sha256(Path(workbook).read_bytes()).hexdigest(),
             'method': 'source_triangle_prism_intersection_with_cartesian_display_blocks',
             'legacy_filename_only_not_GemPy_probability_reconstruction': True,
             'uses_predictions': False, 'same_source_geometry': True, 'same_physical_extent': True,
             'rendered_surface_is_resolution_dependent': True,
             'display_block_volume_is_not_resource_volume': True,
             'count_unit': 'unique_body_and_cell_intersecting_source_volume',
             'boundary_cells': 'clipped_to_per_orebody_source_bounding_box',
             'render_style': 'archive_fine_blue_left_coarse_red_right_exposed_voxel_faces',
             'renderer': 'ACAWLR.geo_modeling.figures.voxel_boundary_quads/_draw_quads',
             'body_support': records, 'panels': panel_audits}
    (output / (stem+'.json')).write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--areas', nargs='+', type=int, default=[1, 2])
    args = parser.parse_args()
    data = load_grade_data(args.workbook, pd.read_excel(args.workbook, sheet_name=0))
    for area in args.areas:
        print(json.dumps(render_area(data, area, args.out, args.workbook)))


if __name__ == '__main__':
    main()
