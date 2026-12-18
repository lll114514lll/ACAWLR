"""Compare two displays of one GemPy reconstruction of archived predictions.

Fit the native grid once. Coarse blocks intersect that same reconstructed solid;
they are not a second probability average, model fit, or resource estimate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from ACAWLR.geo_modeling.figures import _draw_quads, voxel_boundary_quads
from ACAWLR.geo_modeling.run_gempy_modeling import _attach_voxel_meta, _model_family
from ACAWLR.geo_modeling.sources_voxel import extract_component_interfaces, PREDICTED_KIND
from ACAWLR.geo_modeling.voxel_grid import load_voxel_meta_from_npz


def grid_factor(native_spacing, display_spacing):
    native = np.asarray(native_spacing, dtype=float)
    display = np.asarray(display_spacing, dtype=float)
    if (native.shape != (3,) or display.shape != (3,)
            or not np.isfinite(native).all() or not np.isfinite(display).all()
            or (native <= 0).any() or (display <= 0).any()):
        raise ValueError('Grid spacing must contain three finite positive values')
    ratio = display / native
    if (ratio < 1).any() or not np.allclose(ratio, np.round(ratio), rtol=0, atol=1e-9):
        raise ValueError('Display spacing must be an integer multiple of native spacing')
    return np.round(ratio).astype(int)


def display_quads(labels, meta, spacing):
    """Aggregate intersecting cells without dropping thin bodies or their bounds."""
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.any(labels > 0):
        raise ValueError('A nonempty three-dimensional GemPy label volume is required')
    native = np.asarray(meta['spacing'], dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    factor = grid_factor(native, spacing)
    origin = np.asarray(meta['origin'], dtype=float)
    quads_by_body, bodies = [], []
    for body in np.unique(labels[labels > 0]):
        indices = np.column_stack(np.nonzero(labels == body))[:, ::-1]
        low = origin + indices.min(0) * native
        high = origin + (indices.max(0) + 1) * native
        blocks = np.unique(indices // factor, axis=0)
        first, last = blocks.min(0) - 1, blocks.max(0) + 1
        shape = last - first + 1
        mask = np.zeros(tuple(shape[::-1]), dtype=bool)
        local = blocks - first
        mask[local[:, 2], local[:, 1], local[:, 0]] = True
        display_meta = {
            name + '_coords': origin[axis] + (
                np.arange(first[axis], last[axis] + 1) + .5) * spacing[axis]
            for axis, name in enumerate('xyz')
        }
        display_meta['spacing'] = spacing
        quads = np.clip(voxel_boundary_quads(mask, display_meta), low, high)
        areas = np.linalg.norm(np.cross(
            quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]), axis=1)
        quads = quads[areas > 1e-8]
        np.testing.assert_allclose(quads.min((0, 1)), low, rtol=0, atol=1e-7)
        np.testing.assert_allclose(quads.max((0, 1)), high, rtol=0, atol=1e-7)
        quads_by_body.append(quads)
        bodies.append({
            'model_code': int(body), 'display_block_count': len(blocks),
            'native_gempy_voxels': len(indices),
            'geometry_bounds_xyz': [low.tolist(), high.tolist()],
        })
    return np.concatenate(quads_by_body), bodies


def reconstruct_prediction(source, area, threshold):
    """Use the archived finite valid-mask domain, not a newer semantics file."""
    meta = load_voxel_meta_from_npz(source)
    with np.load(source, allow_pickle=False) as data:
        probability = np.asarray(data['probability_raw'])
        domain = np.asarray(data['valid_mask'], dtype=bool) & np.isfinite(probability)
    pairs, support = extract_component_interfaces(
        probability, meta, kind=PREDICTED_KIND,
        key_prefix=f'A{area}:PRED', label_prefix=f'Area {area} prediction',
        threshold=threshold, domain_mask=domain, include_unsupported=True,
    )
    _attach_voxel_meta(pairs, meta)
    labels, outcomes, _, _ = _model_family(pairs)
    reports = [outcome.to_dict() for outcome in outcomes]
    if any(outcome.status == 'compute_failed' for outcome in outcomes):
        raise RuntimeError(f'Area {area}: GemPy computation failed: {reports}')
    if any(outcome.details.get('sampling', {}).get('decimated') for outcome in outcomes):
        raise RuntimeError(f'Area {area}: refusing an undersampled native reconstruction')
    if labels is None or not np.any(labels > 0):
        raise ValueError(f'Area {area}: no supported GemPy bodies: {reports}')
    audit = {
        'threshold_prediction_voxels': int(np.count_nonzero(domain & (probability >= threshold))),
        'domain': 'finite_probability_and_archived_valid_mask',
        'component_support': support, 'gempy_outcomes': reports,
    }
    return labels, meta, audit


def render_area(source, area, output, threshold=.60, coarse=(150., 150., 50.)):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0, 1]')
    source = Path(source).resolve()
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    grid_factor(load_voxel_meta_from_npz(source)['spacing'], coarse)
    labels, meta, reconstruction = reconstruct_prediction(source, area, threshold)
    panels, surfaces = [], []
    for spacing in (meta['spacing'], coarse):
        quads, bodies = display_quads(labels, meta, spacing)
        surfaces.append(quads)
        panels.append({
            'spacing_xyz_m': np.asarray(spacing, dtype=float).tolist(),
            'display_block_count': sum(body['display_block_count'] for body in bodies),
            'geometry_bounds_xyz': [quads.min((0, 1)).tolist(), quads.max((0, 1)).tolist()],
            'bodies': bodies,
        })
    np.testing.assert_allclose(panels[0]['geometry_bounds_xyz'], panels[1]['geometry_bounds_xyz'])
    low, high = np.asarray(panels[0]['geometry_bounds_xyz'])
    span = np.maximum(high - low, 1.)
    fig = plt.figure(figsize=(20, 10.5), facecolor='white')
    try:
        for panel, (quads, audit) in enumerate(zip(surfaces, panels), 1):
            ax = fig.add_subplot(1, 2, panel, projection='3d')
            _draw_quads(ax, quads, '#348abd' if panel == 1 else '#e45a56', alpha=1.)
            for axis, name in enumerate('xyz'):
                getattr(ax, f'set_{name}lim')(low[axis] - .04 * span[axis], high[axis] + .04 * span[axis])
                getattr(ax, f'set_{name}label')('Elevation Z (m)' if name == 'z' else name.upper())
                getattr(ax, f'{name}axis').set_major_locator(MaxNLocator(4))
            ax.ticklabel_format(style='plain', useOffset=False)
            ax.tick_params(labelsize=8)
            ax.set_box_aspect((span[0], span[1], span[2] * 2.5))
            ax.view_init(elev=24, azim=-58)
            size = ' x '.join(f'{value:g}' for value in audit['spacing_xyz_m'])
            name = 'Archived prediction network' if panel == 1 else 'Same GemPy bodies, coarser display'
            ax.set_title(f'{name}\n{size} m | {audit["display_block_count"]:,} display voxels | '
                         f'{len(audit["bodies"])} modeled bodies', fontsize=12, pad=30)
        fig.suptitle(f'Area {area} voxel-size comparison | GemPy implicit models | threshold >= {threshold:.2f}',
                     fontsize=19, fontweight='bold', y=.97)
        fig.text(.5, .035,
                 'Both grids display ONE GemPy reconstruction of archived predictions; physical axes and body extents are shared.\n'
                 'Coarse blocks intersect the native solid, with boundary blocks trimmed; display volumes are not resource estimates.',
                 ha='center', fontsize=10)
        fig.subplots_adjust(left=.025, right=.975, bottom=.10, top=.83, wspace=.16)
        output = Path(output) / f'area{area}'
        output.mkdir(parents=True, exist_ok=True)
        stem = f'voxel_size_change_gempy_comparison_area{area}'
        fig.savefig(output / (stem + '.png'), dpi=180)
    finally:
        plt.close(fig)
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise RuntimeError('Input prediction artifact changed during reconstruction')
    audit = {
        'area_id': area, 'source': str(source), 'source_sha256': source_hash,
        'method': 'one_native_GemPy_fit_then_intersecting_display_blocks',
        'threshold': threshold, 'uses_predictions': True,
        'probability_snapshot': 'explicit_input_artifact_not_retrained',
        'same_source_geometry': True, 'same_physical_extent': True,
        'same_per_body_bounds': True,
        'coarse_probability_averaging': False, 'coarse_GemPy_refit': False,
        'display_block_volume_is_not_resource_volume': True,
        'count_unit': 'unique_model_code_and_display_cell',
        'caveat': 'Coarse blocks approximate local shape and can merge subcell gaps; no probabilities, training masks or resource results are modified.',
        **reconstruction, 'panels': panels,
    }
    (output / (stem + '.json')).write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--areas', nargs='+', type=int, default=[1, 2])
    parser.add_argument('--threshold', type=float, default=.60)
    parser.add_argument('--coarse', nargs=3, type=float, default=(150., 150., 50.))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for area in args.areas:
        source = args.source_root / f'area{area}' / 'asppn_probability_inference_raw.npz'
        audit = render_area(source, area, args.out, args.threshold, args.coarse)
        print(json.dumps({
            'area': area, 'native_voxels': audit['panels'][0]['display_block_count'],
            'coarse_blocks': audit['panels'][1]['display_block_count'],
            'modeled_bodies': len(audit['panels'][0]['bodies']),
        }), flush=True)


if __name__ == '__main__':
    main()
