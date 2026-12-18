#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Area 3 (unknown area) thickness maps from boundary virtual wells.

Virtual wells are placed every ``--spacing`` metres along the edges of the
area-3 rectangle that face area 1 and area 2.  Each one carries the thickness
that the area-1 / area-2 conservation fields (asppn_conservation_2d.npz)
predict on their own facing edge, i.e. the neighbour predictions are moved
across the gap onto the area-3 boundary.  Together with the real area-3
drillholes (Sheet1) they are interpolated by IDW onto a 100 m grid.

Usage (repo root):  python -m ACAWLR.area3_virtual_wells [--archive DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ACAWLR.thickness_conservation import LITHOLOGY_KEYS, classify_lithology_grain
from ACAWLR.visual.lithology_mapper import (
    _add_equal_colorbar, _format_axes_utm, _make_contour_levels, make_thickness_cmap_and_norm)

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = Path(r'B:\课题组\基于地质约束的人工智能找矿\归档中\figure\voxel')
DEFAULT_OUTPUT = PACKAGE_DIR / 'figure' / 'area3_extrapolation'
DRILLHOLE_XLSX = PACKAGE_DIR / 'drillhole.xlsx'
# Same rectangles as run_example.AREA_PLOT_BOUNDS (kept local: importing
# run_example pulls in the whole training stack).
AREA_BOUNDS = {
    1: ((698000., 704500.), (4664400., 4666250.)),
    2: ((707000., 709000.), (4671000., 4672500.)),
    3: ((706000., 710000.), (4664400., 4668000.)),
}
FIELDS = ['total_thickness'] + [f'thickness_{key}' for key in LITHOLOGY_KEYS]
FIELD_LABELS = {'total_thickness': '总厚度', 'thickness_sandstone': '砂体厚度',
                'thickness_mudstone': '泥岩厚度', 'thickness_siltstone': '粉砂岩厚度'}
LITHOLOGY_COLUMNS = ('grain_size', 'lithology', 'rock_type', '岩性')


def load_conservation_fields(archive, area):
    """Read one area's 2-D thickness fields as {name: (ny, nx)} plus coords."""
    path = Path(archive) / f'area{area}' / 'asppn_conservation_2d.npz'
    data = np.load(path, allow_pickle=True)
    x, y = np.asarray(data['x_coords'], float), np.asarray(data['y_coords'], float)
    fields = {}
    for name in FIELDS:
        value = np.asarray(data[name], float).squeeze()
        if value.shape == (x.size, y.size) and x.size != y.size:
            value = value.T
        # Grids may carry trailing padding rows/columns beyond the coordinates.
        if value.shape[0] < y.size or value.shape[1] < x.size:
            raise ValueError(f'{path.name}:{name} shape {value.shape} vs coords {(y.size, x.size)}')
        fields[name] = value[:y.size, :x.size]
    valid = np.asarray(data['valid_mask_2d'], bool).squeeze()
    if valid.shape == (x.size, y.size) and x.size != y.size:
        valid = valid.T
    valid = valid[:y.size, :x.size]
    return {'x': x, 'y': y, 'fields': fields, 'valid': valid, 'path': str(path)}


def facing_edge(source_bounds, target_bounds):
    """Return the target edge facing the source rectangle.

    ``axis`` is the coordinate that is constant along the edge, ``target_value``
    and ``source_value`` are that coordinate on each rectangle, and ``span`` is
    the overlap of the two rectangles along the edge.
    """
    (sx, sy), (tx, ty) = source_bounds, target_bounds
    gap_x = max(tx[0] - sx[1], sx[0] - tx[1])
    gap_y = max(ty[0] - sy[1], sy[0] - ty[1])
    if gap_x >= gap_y:
        west = sx[1] <= tx[0]
        axis, source_value, target_value = 'x', sx[1] if west else sx[0], tx[0] if west else tx[1]
        span = (max(sy[0], ty[0]), min(sy[1], ty[1]))
    else:
        south = sy[1] <= ty[0]
        axis, source_value, target_value = 'y', sy[1] if south else sy[0], ty[0] if south else ty[1]
        span = (max(sx[0], tx[0]), min(sx[1], tx[1]))
    if span[1] <= span[0]:
        raise ValueError(f'rectangles {source_bounds} and {target_bounds} do not overlap along an edge')
    return {'axis': axis, 'source_value': float(source_value),
            'target_value': float(target_value), 'span': tuple(map(float, span)),
            'gap_m': float(abs(target_value - source_value))}


def edge_profile(area_fields, edge, along, band_m=500., sigma_m=300.):
    """Thickness on the source side facing area 3, from drillhole support only.

    The outermost grid line is padding far from any hole and the conservation
    field decays there (area 2: ~168 m on the edge vs >=232 m in every hole),
    so values are taken from valid-support cells within ``band_m`` of the
    support front facing the target, averaged along the edge with a Gaussian
    of ``sigma_m``.  Weights are shared by all fields, so Σ lithology = total.
    """
    x, y, valid = area_fields['x'], area_fields['y'], area_fields['valid']
    yy, xx = np.meshgrid(y, x, indexing='ij')
    if edge['axis'] == 'x':
        across, parallel = xx, yy
    else:
        across, parallel = yy, xx
    towards = 1. if edge['target_value'] > edge['source_value'] else -1.
    usable = valid & np.all([np.isfinite(f) for f in area_fields['fields'].values()], axis=0)
    if not usable.any():
        raise ValueError(f"{area_fields['path']}: no valid-support cells")
    front = float((towards * across[usable]).max() * towards)
    band = usable & (towards * (front - across) <= band_m)
    weight = np.exp(-0.5 * ((along[:, None] - parallel[band][None, :]) / sigma_m) ** 2)
    weight /= np.maximum(weight.sum(1, keepdims=True), 1e-300)
    profile = {field: weight @ values[band] for field, values in area_fields['fields'].items()}
    return profile, {'support_front': front, 'band_m': float(band_m),
                     'sigma_m': float(sigma_m), 'band_cells': int(band.sum())}


def virtual_wells(area_fields, source_area, target_bounds, spacing, band_m=500., sigma_m=300.):
    """Virtual wells on the target edge carrying the source edge thicknesses."""
    edge = facing_edge(AREA_BOUNDS[source_area], target_bounds)
    start, stop = edge['span']
    along = np.arange(start, stop + 1e-6, spacing)
    profile, sampling = edge_profile(area_fields, edge, along, band_m, sigma_m)
    rows = {'source_area': source_area, 'along': along}
    rows.update({field: profile[field] for field in FIELDS})
    frame = pd.DataFrame(rows)
    if edge['axis'] == 'x':
        frame['x'], frame['y'] = edge['target_value'], frame['along']
    else:
        frame['x'], frame['y'] = frame['along'], edge['target_value']
    frame['hole_id'] = [f'V{source_area}_{i:02d}' for i in range(len(frame))]
    frame['type'] = 'virtual'
    edge.update(n_wells=int(len(frame)), sampling=sampling)
    return frame.drop(columns='along'), edge


def real_wells(area, xlsx=DRILLHOLE_XLSX):
    """Per-hole total and lithology thickness from Sheet1 intervals.

    Unclassified intervals count toward the total; lithology thicknesses are
    rescaled to sum to the total, matching the conservation fields (Σp = 1).
    """
    frame = pd.read_excel(xlsx, sheet_name='Sheet1')
    frame = frame[pd.to_numeric(frame['mining_area'], errors='coerce') == area].copy()
    if frame.empty:
        raise ValueError(f'Sheet1 has no intervals for mining_area={area}')
    column = next((c for c in LITHOLOGY_COLUMNS if c in frame.columns and
                   frame[c].map(classify_lithology_grain).notna().any()), None)
    if column is None:
        raise ValueError(f'no classifiable lithology column among {LITHOLOGY_COLUMNS}')
    frame = frame.drop_duplicates(subset=['hole_id', 'depth_from', 'depth_to'])
    frame['length'] = (pd.to_numeric(frame['depth_to'], errors='coerce') -
                       pd.to_numeric(frame['depth_from'], errors='coerce')).abs()
    frame['lith'] = frame[column].map(classify_lithology_grain)
    records = []
    for hole, group in frame.groupby('hole_id'):
        total = float(group['length'].sum())
        by_lith = {key: float(group.loc[group['lith'] == key, 'length'].sum())
                   for key in LITHOLOGY_KEYS}
        classified = sum(by_lith.values())
        scale = total / classified if classified > 0 else 0.
        record = {'hole_id': str(hole), 'source_area': area, 'type': 'real',
                  'x': float(group['x'].median()), 'y': float(group['y'].median()),
                  'total_thickness': total, 'classified_fraction': classified / total if total else 0.}
        record.update({f'thickness_{key}': by_lith[key] * scale for key in LITHOLOGY_KEYS})
        records.append(record)
    return pd.DataFrame(records), column


def idw(points, values, targets, k=8, power=2., min_distance=1.):
    tree = cKDTree(points)
    k = min(int(k), len(points))
    distance, index = tree.query(targets, k=k)
    distance = np.asarray(distance).reshape(len(targets), k)
    index = np.asarray(index).reshape(len(targets), k)
    weight = 1. / np.maximum(distance, min_distance) ** power
    return (weight * values[index]).sum(1) / weight.sum(1)


def leave_one_out(controls, k, power, exclusion_m=50.):
    """Predict each real well from all controls farther than ``exclusion_m``."""
    rows = []
    points = controls[['x', 'y']].to_numpy(float)
    for index, well in controls[controls['type'] == 'real'].iterrows():
        far = np.hypot(points[:, 0] - well['x'], points[:, 1] - well['y']) > exclusion_m
        if far.sum() < 2:
            continue
        row = {'hole_id': well['hole_id']}
        for field in FIELDS:
            predicted = idw(points[far], controls[field].to_numpy(float)[far],
                            np.array([[well['x'], well['y']]]), k, power)[0]
            row[f'{field}_observed'] = float(well[field])
            row[f'{field}_predicted'] = float(predicted)
        rows.append(row)
    return pd.DataFrame(rows)


def plot_maps(grid_x, grid_y, grids, controls, edges, output):
    """2x2 panel in the ACAWLR conserved-thickness style (lithology_mapper).

    Same colour maps, 0..ceil(max/5)*5+5 range, gouraud shading, black labelled
    contours and 6-tick colorbar as render_conserved_thickness_maps.
    """
    gx, gy = np.meshgrid(grid_x, grid_y)
    figure, axes = plt.subplots(2, 2, figsize=(2 * max(7., len(grid_x) / 5.),
                                               2 * max(6., len(grid_y) / 5.)))
    real = controls[controls['type'] == 'real']
    virtual = controls[controls['type'] == 'virtual']
    for axis, field in zip(axes.ravel(), FIELDS):
        values = np.asarray(grids[field], dtype=np.float64)
        kind = 'conserved_total' if field == 'total_thickness' else 'conserved_lith'
        peak = float(np.nanmax(values))
        vmax = int(np.ceil(peak / 5) * 5) + 5 if peak > 0 else 5
        cmap, vmin, vmax, label = make_thickness_cmap_and_norm(kind, values=values, vmax=vmax)
        mesh = axis.pcolormesh(gx, gy, values, cmap=cmap, vmin=vmin, vmax=vmax,
                               shading='gouraud', alpha=0.90)
        levels = _make_contour_levels(values, vmin, vmax, n_levels=18)
        if len(levels):
            contours = axis.contour(gx, gy, values, levels=levels, colors='black',
                                    linewidths=0.4, alpha=0.55)
            axis.clabel(contours, inline=True, fontsize=7, fmt='%d' if vmax >= 10 else '%.1f')
        axis.scatter(virtual['x'], virtual['y'], c='white', s=22, marker='^', edgecolors='black',
                     linewidth=0.5, alpha=0.85, label='虚拟井（邻区边界外推）', zorder=6)
        axis.scatter(real['x'], real['y'], c='black', s=36, marker='o', edgecolors='white',
                     linewidth=0.3, alpha=0.9, label='钻孔样本（area3）', zorder=7)
        for _, well in real.iterrows():
            axis.annotate(f"{well['hole_id']} {well[field]:.1f} m", (well['x'], well['y']),
                          textcoords='offset points', xytext=(5, 5), fontsize=7)
        colorbar = _add_equal_colorbar(figure, mesh, axis, pad=0.02)
        if getattr(colorbar, 'solids', None) is not None:
            colorbar.solids.set_edgecolor('face')
        colorbar.set_label(label, fontsize=11)
        colorbar.set_ticks(np.linspace(vmin, vmax, 6))
        colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        colorbar.ax.tick_params(labelsize=9)
        axis.set_title(f'{FIELD_LABELS[field]} [m]', fontsize=14, fontweight='bold')
        axis.set_xlabel('X', fontsize=12)
        axis.set_ylabel('Y', fontsize=12)
        _format_axes_utm(axis)
        axis.set_aspect('equal')
        axis.grid(True, alpha=0.2)
        axis.legend(fontsize=8, loc='upper right')
    gaps = '，'.join(f"area{a} 间隔 {e['gap_m']:.0f} m" for a, e in edges.items())
    figure.suptitle(f'未知区 area3 厚度图（{grid_x[1] - grid_x[0]:.0f} m 网格，IDW + 高斯平滑；'
                    f'虚拟井来自邻区边界：{gaps}）', fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--spacing', type=float, default=100.)
    # More neighbours + lower power soften IDW bull's-eyes around single wells.
    parser.add_argument('--idw-k', type=int, default=12)
    parser.add_argument('--idw-power', type=float, default=1.5)
    # Gaussian smoothing of the gridded field (metres, 0 disables).  Linear, so
    # Σ lithology thickness = total thickness still holds after smoothing.
    parser.add_argument('--smooth-sigma-m', type=float, default=200.)
    # Neighbour values come from drillhole-supported cells this deep behind the
    # support front, averaged along the edge with this Gaussian width.
    parser.add_argument('--edge-band-m', type=float, default=500.)
    parser.add_argument('--edge-sigma-m', type=float, default=300.)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    target = AREA_BOUNDS[3]

    controls, edges, sources = [], {}, {}
    for area in (1, 2):
        fields = load_conservation_fields(args.archive, area)
        wells, edge = virtual_wells(fields, area, target, args.spacing,
                                    args.edge_band_m, args.edge_sigma_m)
        controls.append(wells)
        edges[area], sources[area] = edge, fields['path']
        print(f"area{area} -> area3 {edge['axis']}={edge['target_value']:.0f} "
              f"gap={edge['gap_m']:.0f} m wells={edge['n_wells']} "
              f"total={wells['total_thickness'].min():.1f}~{wells['total_thickness'].max():.1f} m")
    real, lith_column = real_wells(3)
    print(f'area3 real wells ({lith_column}):')
    print(real.round(2).to_string(index=False))
    controls = pd.concat(controls + [real], ignore_index=True)

    grid_x = np.arange(target[0][0], target[0][1] + 1e-6, args.spacing)
    grid_y = np.arange(target[1][0], target[1][1] + 1e-6, args.spacing)
    xx, yy = np.meshgrid(grid_x, grid_y)
    nodes = np.column_stack([xx.ravel(), yy.ravel()])
    points = controls[['x', 'y']].to_numpy(float)
    grids = {field: idw(points, controls[field].to_numpy(float), nodes,
                        args.idw_k, args.idw_power).reshape(xx.shape)
             for field in FIELDS}
    sigma_cells = args.smooth_sigma_m / args.spacing
    if sigma_cells > 0:
        grids = {field: np.maximum(gaussian_filter(grid, sigma=sigma_cells, mode='nearest'), 0.)
                 for field, grid in grids.items()}
    # How far the smoothed map departs from each real well's observed value.
    real_rows = controls[controls['type'] == 'real']
    col = np.clip(np.rint((real_rows['x'].to_numpy() - grid_x[0]) / args.spacing).astype(int),
                  0, len(grid_x) - 1)
    row = np.clip(np.rint((real_rows['y'].to_numpy() - grid_y[0]) / args.spacing).astype(int),
                  0, len(grid_y) - 1)
    well_residuals = [{'hole_id': hole, **{f'{field}_map_minus_observed':
                                            float(grids[field][r, c] - real_rows.iloc[i][field])
                                            for field in FIELDS}}
                      for i, (hole, r, c) in enumerate(zip(real_rows['hole_id'], row, col))]
    lith_sum = sum(grids[f'thickness_{key}'] for key in LITHOLOGY_KEYS)
    closure = float(np.nanmax(np.abs(lith_sum - grids['total_thickness'])))
    loo = leave_one_out(controls, args.idw_k, args.idw_power)

    controls.to_csv(args.output / 'area3_control_wells.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(args.output / 'area3_thickness_grid_100m.npz', x_coords=grid_x,
                        y_coords=grid_y, **grids)
    plot_maps(grid_x, grid_y, grids, controls, edges, args.output / 'area3_thickness_maps.png')
    audit = {
        'archive_sources': sources, 'drillhole_xlsx': str(DRILLHOLE_XLSX),
        'lithology_column': lith_column, 'grid_spacing_m': args.spacing,
        'grid_shape': list(xx.shape), 'idw': {'k': args.idw_k, 'power': args.idw_power},
        'gaussian_smooth_sigma_m': args.smooth_sigma_m,
        'real_well_map_residuals_after_smoothing': well_residuals,
        'edges': {f'area{a}': e for a, e in edges.items()},
        'n_real_wells': int((controls['type'] == 'real').sum()),
        'n_virtual_wells': int((controls['type'] == 'virtual').sum()),
        'lithology_sum_vs_total_max_abs_m': closure,
        'field_ranges_m': {f: [float(np.nanmin(g)), float(np.nanmax(g))] for f, g in grids.items()},
        'leave_one_out_real_wells': loo.to_dict('records'),
    }
    with open(args.output / 'area3_extrapolation_audit.json', 'w', encoding='utf-8') as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2)
    print(f'grid {xx.shape} lith-sum closure {closure:.2e} m')
    if not loo.empty:
        print('leave-one-out (real wells):')
        print(loo.round(1).to_string(index=False))
    print(f'outputs -> {args.output}')
    return audit


if __name__ == '__main__':
    main()
