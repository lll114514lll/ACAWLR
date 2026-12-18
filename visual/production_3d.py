import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from .grade_viz import plot_orebody_grade_3d
from .style import apply_acawlr_style, get_probability_cmap
from ..geo_modeling.production_evidence import production_evidence, constrain_production_geometry
from ..voxel_output_contract import output_domains
from ..voxel_prediction_config import AREA_VOXEL_CONFIG, PRODUCTION_THRESHOLD


def _surface(axis, mask, meta, probability=None, color='#a8b2c0', alpha=.35):
    if not mask.any():
        return 0
    smooth = gaussian_filter(np.pad(mask.astype(np.float32), 2), sigma=.65)
    peak = float(smooth.max())
    if peak <= 0:
        return 0
    vertices, faces, _, _ = marching_cubes(smooth, level=min(.5, peak * .5),
                                          spacing=tuple(meta['spacing'][::-1]))
    indices = np.clip(np.rint(vertices / np.asarray(meta['spacing'][::-1]) - 2).astype(int),
                      0, np.asarray(mask.shape) - 1)
    base = np.asarray([meta[name][0] for name in ('x_coords', 'y_coords', 'z_coords')])
    world = vertices[:, ::-1] + base - 2 * np.asarray(meta['spacing'])
    selected_faces = ~np.asarray(meta.get('production_exclusion_mask', np.zeros(mask.shape, bool)))[tuple(indices.T)][faces].any(axis=1)
    faces = faces[selected_faces]
    if not faces.size:
        return 0
    if probability is not None:
        values = probability[tuple(indices.T)]
        colors = get_probability_cmap()(np.nanmean(values[faces], axis=1))
        colors[:, 3] = alpha
    else:
        colors = color
    mesh = Poly3DCollection(world[faces], facecolors=colors, edgecolor='none', alpha=alpha)
    axis.add_collection3d(mesh)
    return int(len(faces))


def _axes(axis, meta, title, azimuth=-65):
    for name in ('x', 'y', 'z'):
        values = meta[name + '_coords']
        getattr(axis, 'set_' + name + 'lim')(float(values[0]), float(values[-1]))
        getattr(axis, 'set_' + name + 'label')(name.upper() + ' (m)')
    spans = [float(np.ptp(meta[name + '_coords'])) for name in ('x', 'y', 'z')]
    axis.set_box_aspect([max(spans[0], 1), max(spans[1], 1), max(spans[2] * 3, 1)])
    axis.view_init(elev=22, azim=azimuth)
    axis.ticklabel_format(style='plain', useOffset=False)
    axis.set_title(title, fontsize=11)


def _holes(axis, evidence, meta):
    for point in evidence['controls']:
        if not point['inside_grid']:
            continue
        column = int(np.abs(np.asarray(meta['x_coords']) - point['x']).argmin())
        row = int(np.abs(np.asarray(meta['y_coords']) - point['y']).argmin())
        source = evidence['positive'][:, row, column] | evidence['negative'][:, row, column]
        depth = np.asarray(meta['z_coords'])[source]
        if depth.size:
            axis.plot([point['x']] * 2, [point['y']] * 2, [depth.min(), depth.max()],
                      color='#475569', linewidth=.65, alpha=.6)
        top = float(depth.max()) if depth.size else float(meta['z_coords'][-1])
        axis.scatter(point['x'], point['y'], top, marker='*' if point['source_positive'] else 'o',
                     color='#0078b8' if point['source_positive'] else '#111827', s=25)
    ordered = sorted(evidence['controls'], key=lambda point: point['x'])
    for point in ordered[:4] + ordered[-1:]:
        if point['inside_grid']:
            column = int(np.abs(np.asarray(meta['x_coords']) - point['x']).argmin())
            row = int(np.abs(np.asarray(meta['y_coords']) - point['y']).argmin())
            selected = evidence['positive'][:, row, column]
            depth = float(np.asarray(meta['z_coords'])[selected].max()) if selected.any() else float(meta['z_coords'][-1])
            axis.text(point['x'], point['y'], depth, point['hole_id'], fontsize=7)


def write_production_3d_suite(area, probability, meta, geometry, intervals, directory, grade_result=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    apply_acawlr_style()
    evidence = production_evidence(intervals, meta, area)
    meta = dict(meta, production_exclusion_mask=evidence['excluded'])
    geometry, audit = constrain_production_geometry(geometry, evidence)
    geometry &= output_domains(probability, meta)['prediction']
    probability = np.asarray(probability)
    area_config = AREA_VOXEL_CONFIG.get(area) or {}
    policy = area_config.get('resource_policy') or {}
    threshold = float(area_config.get('production_display_threshold', PRODUCTION_THRESHOLD))
    thresholds = sorted({.5, threshold, .7})
    records = {}

    def save(figure, name):
        figure.savefig(directory / name, dpi=160, bbox_inches='tight')
        plt.close(figure)
        records[name] = {'status': 'generated', 'path': str(directory / name)}

    figure = plt.figure(figsize=(18, 7))
    for index, azimuth in enumerate((-65, -110, 30)):
        axis = figure.add_subplot(1, 3, index + 1, projection='3d')
        _surface(axis, geometry & (probability >= threshold), meta, probability, alpha=.95)
        _holes(axis, evidence, meta)
        _axes(axis, meta, 'Production P >= {:.3f} | view {}'.format(threshold, index + 1), azimuth)
    figure.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=get_probability_cmap()),
                    ax=figure.axes, shrink=.45, label='Raw model probability')
    figure.suptitle('Area {} | observation-conditioned production, not independent validation'.format(area))
    save(figure, 'production_probability_3d_views.png')

    figure = plt.figure(figsize=(18, 7))
    for index, comparison_threshold in enumerate(thresholds):
        axis = figure.add_subplot(1, 3, index + 1, projection='3d')
        body = geometry & (probability >= comparison_threshold)
        _surface(axis, body, meta, probability, alpha=.95)
        _holes(axis, evidence, meta)
        _axes(axis, meta, 'P >= {:.3f} | {} voxels'.format(comparison_threshold, int(body.sum())))
    save(figure, 'production_probability_3d_thresholds.png')

    figure = plt.figure(figsize=(14, 8))
    axis = figure.add_subplot(projection='3d')
    _surface(axis, geometry, meta)
    _surface(axis, evidence['positive'] & geometry, meta, color='#d97706', alpha=.95)
    _holes(axis, evidence, meta)
    _axes(axis, meta, 'Implicit interpreted band (grey) + source positives (orange); not predicted ore')
    save(figure, 'production_implicit_shape_3d.png')

    figure, axes = plt.subplots(2, 1, figsize=(14, 8), layout='constrained')
    ordered = sorted(evidence['controls'], key=lambda point: point['x'])
    for axis, point in zip(axes, [ordered[0], ordered[-1]] if ordered else []):
        row = int(np.abs(np.asarray(meta['y_coords']) - point['y']).argmin())
        axis.imshow(np.ma.masked_where(~geometry[:, row], probability[:, row]), origin='lower',
                    extent=(meta['x_coords'][0], meta['x_coords'][-1], meta['z_coords'][0], meta['z_coords'][-1]),
                    cmap=get_probability_cmap(), vmin=0, vmax=1, aspect='auto')
        axis.set_title('X-Z section at Y={:.1f} m | {}'.format(meta['y_coords'][row], point['hole_id']))
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Absolute Z (m)')
        axis.axvline(point['x'], color='#0078b8', linewidth=1)
    save(figure, 'production_edge_hole_sections.png')

    grade_result = grade_result or {}
    for field, support_name, name, semantics in (
            ('predicted_conditional_grade_pct', 'grade_prediction_valid_mask', 'probability_grade_3d_predicted.png',
             'model_prediction_including_unvalidated_extrapolation'),
            ('conditional_grade_pct', 'grade_valid_mask', 'probability_grade_3d_observed_support.png', 'support_only_observed_assay')):
        values, support = grade_result.get(field), grade_result.get(support_name)
        if values is None or support is None:
            records[name] = {'status': 'skipped', 'reason': 'missing_own_model_grade_or_support_no_historical_substitution'}
            continue
        own_grade = dict(grade_result, conditional_grade_pct=values, grade_semantics=semantics)
        figure = plot_orebody_grade_3d(probability, meta, body_mask=geometry & (probability >= threshold),
                                       grade_result=own_grade, grade_support_mask=support,
                                       area_label='area{}'.format(area), save_path=str(directory / name))
        records[name] = {'status': 'generated' if figure is not None else 'empty_no_predicted_ore',
                         'path': str(directory / name)}
        if figure is not None:
            plt.close(figure)
    manifest = {'area': int(area), 'role': 'production_interpretation_not_independent_evaluation',
                'production_threshold': threshold, 'comparison_thresholds': list(thresholds),
                'display_body_threshold': threshold,
                'resource_calculation_threshold': float(policy.get('threshold', PRODUCTION_THRESHOLD)),
                'display_body_is_resource_body': threshold == float(policy.get('threshold', PRODUCTION_THRESHOLD)),
                'raw_probability_modified': False, 'labels_modified': False, 'resources_recomputed': False,
                'reference_image_used_as_target': False, 'z_display_exaggeration': 3.,
                'negative_evidence': audit, 'figures': records}
    (directory / 'production_3d_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest
