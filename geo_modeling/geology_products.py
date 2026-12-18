"""Shared main-map geometry and explicitly source-separated prediction products."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ..voxel_output_contract import (
    DISPLAY_LEVELS, LEVEL_COLORS, interpretation_domains, interpretation_audit,
    masked_max_projection, output_domains, range_by_domain,
    volume_by_domain,
)
from ..visual.prospect_mapper import plot_depth_slices
from ..visual.hole_markers import draw_classified_holes_2d
from .figures import probability_isosurface_mesh
from .figure_cleanup import archive_superseded_figures
from .mask_policy import resolve_interpretation_mask_policy
from .connectivity_audit import audit_hole_connectivity
from ..visual.probability_display import (
    projection_view, resample_masked_xy, smooth_probability_display,
)
from ..visual.style import get_probability_cmap
from .render_excel_gempy_thresholds import _plot_isosurfaces, _plot_voxels, _axis, _all_bounds


CANDIDATE_COLOR = '#2a78d6'


def _plot_threshold_ranges(area, probability, meta, domain, output):
    ranges = range_by_domain(probability, meta, area, domain)
    figure, axes = plt.subplots(1, len(DISPLAY_LEVELS), figsize=(17, 5.5),
                                 constrained_layout=True)
    axes = np.atleast_1d(axes)
    x = np.asarray(meta['x_coords'], dtype=float)
    y = np.asarray(meta['y_coords'], dtype=float)
    dx, dy = np.asarray(meta['spacing'], dtype=float)[:2]
    for axis, level in zip(axes, DISPLAY_LEVELS):
        mask = domain & (probability >= level)
        values = masked_max_projection(probability, mask)
        image = np.ma.masked_invalid(values)
        axis.imshow(image, origin='lower', extent=(x.min() - dx / 2, x.max() + dx / 2,
                   y.min() - dy / 2, y.max() + dy / 2), cmap=get_probability_cmap(), vmin=0, vmax=1,
                   interpolation='nearest', aspect='equal')
        row = ranges[ranges.threshold.eq(float(level))].iloc[0]
        axis.set_title(f'P ≥ {level:.2f}\n{int(row.voxel_count):,} voxels | {row.volume_m3:,.0f} m³')
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        if np.isfinite(row.x_min):
            axis.text(.02, .02,
                      f'X {row.x_min:.0f}–{row.x_max:.0f}\nY {row.y_min:.0f}–{row.y_max:.0f}\n'
                      f'Z {row.z_min:.1f}–{row.z_max:.1f} m',
                      transform=axis.transAxes, fontsize=8, va='bottom',
                      bbox={'facecolor': 'white', 'alpha': .78, 'edgecolor': 'none'})
    figure.suptitle(f'Area {area} | orebody range and diagnostic volume', fontsize=14)
    figure.savefig(output, dpi=180, bbox_inches='tight')
    plt.close(figure)
    return ranges


def plot_geology_projection(values, voxel_meta, output, title, candidate_values=None, borehole_table=None,
                            inferred_columns=None, display_values=None, display_audit=None):
    render_values = np.asarray(values if display_values is None else display_values, dtype=float)
    if render_values.shape != np.asarray(values).shape or not np.array_equal(
            np.isfinite(render_values), np.isfinite(values)):
        raise ValueError('Projection display must preserve the raw finite domain')
    x_values, y_values = voxel_meta['x_coords'], voxel_meta['y_coords']
    dx, dy = np.asarray(voxel_meta['spacing'])[:2]
    render_x, render_y = x_values, y_values
    if display_values is not None:
        render_x = x_values[0] - dx / 2 + (np.arange(len(x_values) * 4) + .5) * dx / 4
        render_y = y_values[0] - dy / 2 + (np.arange(len(y_values) * 4) + .5) * dy / 4
        render_values = resample_masked_xy(render_values, x_values, y_values,
            np.clip(render_x, x_values[0], x_values[-1]),
            np.clip(render_y, y_values[0], y_values[-1]))
    handles = []
    if candidate_values is not None:
        handles.append(Patch(color=CANDIDATE_COLOR, label='Outside-geology supported candidates'))
    bounds, figure_size = projection_view(values, x_values, y_values, borehole_table)
    figure, axis = plt.subplots(figsize=figure_size, layout='constrained')
    axis.set_facecolor('#f2f3f5')
    probability_cmap = get_probability_cmap()
    continuous = axis.imshow(np.ma.masked_invalid(render_values), origin='lower', aspect='equal',
                extent=(x_values[0]-dx/2, x_values[-1]+dx/2,
                        y_values[0]-dy/2, y_values[-1]+dy/2),
                cmap=probability_cmap, vmin=0, vmax=1, interpolation='none')
    colorbar = figure.colorbar(continuous, ax=axis,
                    label='Model probability (fixed 0-1)' if display_values is None else
                          'Display-smoothed probability (raw data unchanged)', shrink=.8)
    colorbar.set_ticks([0., .2, .4, .6, .7, .8, 1.])
    if candidate_values is not None:
        candidate_domain = (np.asarray(candidate_values) >= DISPLAY_LEVELS[0]) & ~np.isfinite(values)
        axis.imshow(np.ma.masked_where(~candidate_domain, candidate_values), origin='lower', aspect='equal',
                    extent=(x_values[0]-dx/2, x_values[-1]+dx/2,
                            y_values[0]-dy/2, y_values[-1]+dy/2),
                    cmap=ListedColormap([CANDIDATE_COLOR]), vmin=0, vmax=1,
                    interpolation='none')
    if borehole_table is not None:
        if ('hole_class' in borehole_table.columns and
                borehole_table['hole_class'].notna().any()):
            handles.extend(draw_classified_holes_2d(axis, borehole_table, marker_size=52))
        else:
            valid = borehole_table['probability'].notna()
            points = borehole_table[valid]
            axis.scatter(points.x, points.y, c=points.probability, cmap=probability_cmap,
                         vmin=0, vmax=1, marker='o', s=38, edgecolors='#182c40', linewidths=.6)
            handles.append(Patch(color='#182c40', label='Drillhole model probabilities'))
            missing = borehole_table[~valid]
            if len(missing):
                axis.scatter(missing.x, missing.y, facecolors='none', edgecolors='#182c40',
                             marker='o', s=38, linewidths=.8)
                handles.append(Patch(facecolor='none', edgecolor='#182c40',
                                     label='Drillholes without supported probability'))
        if 'probability' in borehole_table.columns:
            points = borehole_table[borehole_table['probability'].notna()]
            for point in points.itertuples(index=False):
                axis.annotate(f'{point.probability:.2f}', (point.x, point.y),
                              xytext=(3, 3), textcoords='offset points', fontsize=6)
    axis.set_xlabel('X (m)')
    axis.set_ylabel('Y (m)')
    axis.ticklabel_format(style='plain', useOffset=False)
    axis.grid(alpha=.16)
    axis.set_xlim(bounds[:2])
    axis.set_ylim(bounds[2:])
    note = ('\nCore has XY display priority; blue candidates are not observed truth'
            if candidate_values is not None else '\nZ maximum in the same threshold domain as 3D')
    if display_values is not None:
        note = '\nDisplay-only XY smoothing; raw Z-max / 3D thresholds remain unchanged'
        if display_audit and display_audit.get('sigma_m') is not None:
            note += f'; sigma={display_audit["sigma_m"]:g} m'
    axis.set_title(title + note, fontsize=9, pad=8, wrap=True)
    if inferred_columns is not None and np.asarray(inferred_columns).any():
        from scipy.ndimage import gaussian_filter
        corridor_display = gaussian_filter(np.asarray(inferred_columns, dtype=float), sigma=.8)
        axis.contour(x_values, y_values, corridor_display,
                     levels=[.35], colors='#596775', linewidths=.65, linestyles='dashed', alpha=.65)
        handles.append(Patch(facecolor='none', edgecolor='#596775', linestyle='--',
                             label='Inferred Sheet1 lateral corridor (not observed truth)'))
    if handles:
        figure.legend(handles=handles, loc='outside lower center', ncol=1, fontsize=8)
    figure.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(figure)
    return str(output)


def plot_prediction_sources(area, probability, meta, domains, output, candidates_only=False):
    figure = plt.figure(figsize=(18, 6.8), facecolor='white')
    bounds = _all_bounds(meta, probability, domains['geology_with_candidates'])
    for index, (level, color) in enumerate(zip(DISPLAY_LEVELS, LEVEL_COLORS), start=1):
        axis = figure.add_subplot(1, 3, index, projection='3d')
        parts = [(domains['prediction_candidates'], CANDIDATE_COLOR, .55)]
        if not candidates_only:
            parts.insert(0, (domains['geology'], color, .9))
        for domain, face_color, alpha in parts:
            world, faces = probability_isosurface_mesh(probability, meta, level=level,
                                                        domain_mask=domain)
            if len(faces):
                axis.add_collection3d(Poly3DCollection(world[faces], facecolor=face_color,
                                                       edgecolor='none', alpha=alpha))
        core_count = int((domains['geology'] & (probability >= level)).sum())
        candidate_count = int((domains['prediction_candidates'] & (probability >= level)).sum())
        _axis(axis, bounds, f'P >= {level:.2f} | core {core_count:,} | candidates {candidate_count:,}')
        if not candidate_count and (candidates_only or not core_count):
            axis.text2D(.1, .5, 'No voxels at this probability level', transform=axis.transAxes)
    handles = ([] if candidates_only else
               [Patch(color=color, label=f'Geology core P >= {level:.2f}')
                for level, color in zip(DISPLAY_LEVELS, LEVEL_COLORS)])
    handles.append(Patch(color=CANDIDATE_COLOR, label='Supported prediction candidates (not truth)'))
    figure.suptitle(f'Area {area} | source-separated predictions | diagnostic, not reserves', fontsize=15)
    figure.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
    figure.tight_layout(rect=(0, .1, 1, .94))
    figure.savefig(output, dpi=200)
    plt.close(figure)
    return str(output)


def write_geology_products(area, probability, meta, geo_mask, directory, source_excel,
                           source_sheet, boundary_m=None, include_slices=True, borehole_points=None,
                           geometry_evidence=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    mask_policy = resolve_interpretation_mask_policy(area, meta)
    boundary_m = mask_policy['boundary_m'] if boundary_m is None else boundary_m
    hole_table = None
    control_columns = None
    if borehole_points is not None and len(borehole_points):
        columns = ['hole_id', 'x', 'y'] if 'hole_id' in borehole_points else ['x', 'y']
        if 'hole_class' in borehole_points.columns:
            columns.append('hole_class')
        hole_table = borehole_points[columns].dropna(subset=['x', 'y']).drop_duplicates().copy()
        control_columns = np.zeros(probability.shape[1:], dtype=bool)
        observed_max = masked_max_projection(probability, interpretation_domains(
            probability, meta, geo_mask, 0.)['support'])
        inference_max = masked_max_projection(probability, output_domains(probability, meta)['prediction'])
        records = []
        for point in hole_table.itertuples(index=False):
            column = int(np.abs(np.asarray(meta['x_coords']) - point.x).argmin())
            row = int(np.abs(np.asarray(meta['y_coords']) - point.y).argmin())
            inside = (abs(meta['x_coords'][column] - point.x) <= meta['spacing'][0] / 2 + 1e-6 and
                      abs(meta['y_coords'][row] - point.y) <= meta['spacing'][1] / 2 + 1e-6)
            if inside:
                control_columns[row, column] = True
            value = observed_max[row, column] if inside else np.nan
            if inside and not np.isfinite(value):
                value = inference_max[row, column]
            records.append({'hole_id': getattr(point, 'hole_id', None),
                            'x': point.x, 'y': point.y, 'probability': float(value),
                            'hole_class': getattr(point, 'hole_class', None),
                            'source': 'support_Z_max' if inside and np.isfinite(observed_max[row,column])
                            else 'inference_Z_max_diagnostic' if inside else 'outside_inference_domain'})
        hole_table = pd.DataFrame(records)
        hole_table.to_excel(directory / 'drillhole_projection_probability.xlsx', index=False)
    domains = interpretation_domains(probability, meta, geo_mask, boundary_m, control_columns)
    maps = {name: masked_max_projection(probability, domains[name])
            for name in ('geology', 'prediction_candidates', 'geology_with_candidates')}
    display_sigma_m = 1.5 * float(min(np.asarray(meta['spacing'], dtype=float)[:2]))
    geology_display, display_audit = smooth_probability_display(
        maps['geology'], meta['x_coords'], meta['y_coords'], display_sigma_m)
    display_audit['render_resampling'] = '4x_masked_bilinear_nearest_domain'
    display_audit['palette'] = 'orebody_probability_orange_red'
    display_audit['view_bounds'], display_audit['figure_size_inches'] = projection_view(
        maps['geology'], meta['x_coords'], meta['y_coords'], hole_table)
    inferred_columns = np.zeros(probability.shape[1:], dtype=bool)
    lateral_evidence = (geometry_evidence or {}).get('observed_lateral_connection', {})
    for point_x, point_y in lateral_evidence.get('inferred_columns_xy', []):
        column = int(np.abs(np.asarray(meta['x_coords']) - point_x).argmin())
        row = int(np.abs(np.asarray(meta['y_coords']) - point_y).argmin())
        inferred_columns[row, column] = True
    inferred_columns &= domains['geology'].any(axis=0)
    rows = {}

    def register(name, domain, role, aggregation='none', levels='.50,.70,.90'):
        rows[name] = {'path': str(directory / name), 'domain': domain,
                      'artifact_role': role, 'aggregation': aggregation, 'display_levels': levels}

    for name, domain, title, role in (
            ('prospect_2d_voxel_component_constrained_max.png', 'geology', 'geology-constrained main projection', 'main'),):
        plot_geology_projection(maps[domain], meta, directory / name, f'Area {area} | {title}',
                                borehole_table=hole_table, inferred_columns=inferred_columns,
                                display_values=geology_display, display_audit=display_audit)
        register(name, domain, role, 'masked_Z_max')
    records = {level: {} for level in DISPLAY_LEVELS}
    iso = 'orebody_isosurface_geology_constrained.png'
    _plot_isosurfaces(area, probability, meta, domains['geology'], records,
                      directory / iso, role='geology-constrained main body')
    register(iso, 'geology', 'main')
    voxel = 'voxel_red_white_3d.png'
    _plot_voxels(area, probability, meta, domains['geology'], records,
                 directory / voxel, role='geology-constrained main body', single_color=True)
    register(voxel, 'geology', 'main')
    for name, only in (('orebody_isosurface_geology_prediction_overlay.png', False),):
        plot_prediction_sources(area, probability, meta, domains, directory / name, only)
        register(name, 'prediction_candidates' if only else 'geology_with_candidates', 'diagnostic')
    if include_slices:
        plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'],
                          np.where(domains['geology'], probability, np.nan),
                          input_order='DHW', save_dir=str(directory))
        register('depth_slices.png', 'geology', 'main', levels='.50')
    grid_x, grid_y = np.meshgrid(meta['x_coords'], meta['y_coords'])
    table = pd.DataFrame({'x': grid_x.ravel(), 'y': grid_y.ravel()})
    for name, values in maps.items():
        table[f'{name}_max_probability'] = values.ravel()
        for level in DISPLAY_LEVELS:
            footprint = (domains[name] & (probability >= level)).any(axis=0)
            if not np.array_equal(values >= level, footprint):
                raise RuntimeError(f'Projection/3D threshold domain mismatch: {name} {level}')
            table[f'{name}_footprint_{level:.2f}'] = footprint.ravel()
    table.to_excel(directory / 'geology_projection_values.xlsx', index=False)
    display_frame = table[['x', 'y']].copy()
    display_frame['geology_display_probability'] = geology_display.ravel()
    display_frame.to_excel(directory / 'geology_projection_display_values.xlsx', index=False)
    hole_audit, connectivity = audit_hole_connectivity(probability, meta, domains['geology'], borehole_points)
    hole_audit.to_excel(directory / 'drillhole_connectivity_audit.xlsx', index=False)
    hole_audit.to_csv(directory / 'drillhole_connectivity_audit.csv', index=False, encoding='utf-8-sig')
    quantities = volume_by_domain(probability, meta, area, domains['geology'])
    quantities['geology_domain_policy'] = 'same_post_boundary_mask_as_main_figures'
    quantities.to_csv(directory / 'orebody_volume_by_domain.csv', index=False, encoding='utf-8-sig')
    quantities.to_excel(directory / 'orebody_volume_by_domain.xlsx', index=False)
    ranges = _plot_threshold_ranges(area, probability, meta, domains['geology'],
                                    directory / 'orebody_range_by_threshold.png')
    register('orebody_range_by_threshold.png', 'geology', 'quantity', 'masked_Z_max',
             levels='.50,.70,.90')
    ranges.to_csv(directory / 'orebody_range_by_threshold.csv', index=False,
                  encoding='utf-8-sig')
    ranges.to_excel(directory / 'orebody_range_by_threshold.xlsx', index=False)
    # Keep the legacy range CSV as an explicit compatibility alias, but make its
    # threshold provenance current rather than leaving a stale gte060 artifact.
    ranges.to_csv(directory / 'prospect_2d_voxel_range_gte050.csv', index=False,
                  encoding='utf-8-sig')
    summary = interpretation_audit(probability, meta, geo_mask, area, boundary_m, control_columns)
    summary.to_csv(directory / 'geology_domain_audit.csv', index=False, encoding='utf-8-sig')
    summary.to_excel(directory / 'geology_domain_audit.xlsx', index=False)
    report = {'source_excel': str(source_excel), 'source_sheet': source_sheet,
              'hole_connectivity': connectivity,
              'hole_connectivity_audit': str(directory / 'drillhole_connectivity_audit.xlsx'),
              'inferred_lateral_columns': int(inferred_columns.sum()),
              'main_domain': 'geology', 'projection': 'masked_Z_max',
              'candidate_domain': 'support AND NOT geology; not true mineralization',
              'boundary_band_m': boundary_m,
              'mask_policy': mask_policy,
              'boundary_distance': 'physical XY distance to nearest excluded/padded cell centre',
              'cleanup_policy': 'main=geology; diagnostic overlay=geology OR support; no lateral expansion',
              'protected_edges': 'actual drillhole columns and bounded shortest 3D paths within existing geology to the interior; other edge voxels clipped',
              'boundary_control_connection_voxels': int(domains['boundary_control_connections'].sum()),
              'boundary_control_connection_columns': int(domains['boundary_control_connections'].any(axis=0).sum()),
              'boundary_control_connection_max_path_m': boundary_m + float(np.linalg.norm(np.asarray(meta['spacing'])[:2])),
              'control_columns_available': control_columns is not None or meta.get('classification_observation_mask') is not None,
              'borehole_marker_semantics': 'actual raw model max at hole; does not promote labels or force high probabilities',
              'borehole_controls': int(len(hole_table)) if hole_table is not None else 0,
              'borehole_finite_probabilities': (int(hole_table.probability.notna().sum())
                                                if hole_table is not None else 0),
              'raw_probabilities_unchanged': True,
              'projection_display': display_audit,
              'uses_targets': bool((geometry_evidence or {}).get('uses_targets', False)),
              'geometry_evidence': geometry_evidence,
              'geological_projection_role': 'observation_conditioned_post_inference_not_independent_evaluation'
                  if (geometry_evidence or {}).get('uses_targets') else 'geological_post_inference',
              'candidate_vertical_gaps_not_validated': True,
              'archived_superseded_figures': archive_superseded_figures(directory),
              'summary': summary.to_dict(orient='records'), 'figures': rows}
    audit = directory / 'geology_product_audit.json'
    audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    overall = connectivity[0]
    print(f'[INFO] area{area}: geological XY connectivity '
          f'{overall["holes_in_largest_xy_component"]}/{overall["total_holes"]} holes in largest component; '
          f'{overall["xy_components"]} XY / {overall["three_dimensional_components"]} 3D components')
    pd.DataFrame([{'figure': name, **record, 'source_excel': str(source_excel),
                   'source_sheet': source_sheet} for name, record in rows.items()]).to_csv(
                       directory / 'geology_figure_manifest.csv', index=False, encoding='utf-8-sig')
    return {'domains': domains, 'projections': maps, 'figures': rows, 'audit_path': str(audit),
              'projection_values_path': str(directory / 'geology_projection_values.xlsx'),
            'volume_values_path': str(directory / 'orebody_volume_by_domain.xlsx'),
            'range_values_path': str(directory / 'orebody_range_by_threshold.xlsx'),
            'display_contract': 'main image uses display-only XY smoothing; raw Excel, 3D thresholds, metrics and volumes unchanged'}

