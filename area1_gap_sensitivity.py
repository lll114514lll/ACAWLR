"""Archive-based, target-independent Area1 lateral/gap sensitivity scenarios."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from shapely.geometry import box
from shapely.ops import unary_union

from .grade_data import load_grade_data
from .resource_version_snapshot import sha256, verify_snapshot
from .supplemental_resource_scenarios import (
    body_controls, boundary_rows, corrected_boundary, integrate_geometry,
    make_field, polygon_parts, verify_calculation,
)
from .visual.style import apply_acawlr_style


def cell_union(samples, spacing):
    return unary_union([
        box(row.x - spacing['x'] / 2, row.y - spacing['y'] / 2,
            row.x + spacing['x'] / 2, row.y + spacing['y'] / 2)
        for row in samples.itertuples()
    ])


def load_evidence(path, field):
    columns = ['x', 'y', 'z', 'probability_raw', 'inference_domain_mask',
               'padding_mask', 'classification_observation_mask', 'target_raw_any_overlap']
    frame = pd.read_excel(path, usecols=columns)
    if frame.duplicated(['x', 'y', 'z']).any():
        raise ValueError('duplicate prediction coordinates')
    if not np.isfinite(frame[['x', 'y', 'z', 'probability_raw']]).all().all():
        raise ValueError('nonfinite prediction coordinates/probabilities')
    if not frame.probability_raw.between(0, 1).all():
        raise ValueError('probability outside [0, 1]')
    spacing = {}
    for axis in 'xyz':
        differences = np.diff(np.sort(frame[axis].unique()))
        if not len(differences) or not np.allclose(differences, np.median(differences)):
            raise ValueError('regular grid required')
        spacing[axis] = float(np.median(differences))
    frame = frame[frame.inference_domain_mask.eq(1) & frame.padding_mask.eq(0)].copy()
    xy, inverse = np.unique(frame[['x', 'y']].to_numpy(float), axis=0, return_inverse=True)
    surfaces = field(xy)[inverse]
    frame = frame[(frame.z + spacing['z'] / 2 >= surfaces[:, 1] - 5.) &
                  (frame.z - spacing['z'] / 2 <= surfaces[:, 0] + 5.)].copy()
    observed = frame.classification_observation_mask.eq(1)
    if not np.isfinite(frame.loc[observed, 'target_raw_any_overlap']).all():
        raise ValueError('nonfinite observed labels')
    frame['observed_positive'] = observed & frame.target_raw_any_overlap.gt(0)
    frame['observed_negative'] = observed & frame.target_raw_any_overlap.le(0)
    samples = frame.groupby(['x', 'y'], as_index=False).agg(
        layer_probability=('probability_raw', 'max'),
        observed_positive=('observed_positive', 'max'),
        observed_negative=('observed_negative', 'max'))
    samples['negative_only_column'] = samples.observed_negative & ~samples.observed_positive
    return samples, spacing


def build_geometry(seed, samples, spacing, extension_m, threshold, gap_m):
    if extension_m < 0 or gap_m < 0 or not 0 <= threshold <= 1:
        raise ValueError('invalid scenario parameters')
    domain = cell_union(samples, spacing)
    barriers = cell_union(samples[samples.negative_only_column], spacing)
    predicted = cell_union(samples[samples.layer_probability.ge(threshold)], spacing)
    cap = seed.buffer(extension_m).intersection(domain)
    additions = predicted.intersection(cap).difference(seed).difference(barriers)
    predicted_geometry = unary_union([seed, additions])
    if gap_m:
        radius = gap_m / 2
        closed = predicted_geometry.buffer(radius, join_style=2).buffer(-radius, join_style=2)
        gap = closed.difference(predicted_geometry).intersection(cap).difference(barriers)
    else:
        gap = seed.difference(seed)
    geometry = unary_union([predicted_geometry, gap])
    if not geometry.is_valid or geometry.is_empty:
        raise ValueError('invalid scenario geometry')
    if geometry.difference(seed).difference(cap).area > 1e-6:
        raise ValueError('scenario escaped domain/lateral limit')
    return geometry, additions, gap


def paint(axis, geometry, origin, color, alpha):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as PlotPath
    from shapely.geometry.polygon import orient
    for polygon in polygon_parts(geometry):
        polygon = orient(polygon, sign=1.)
        coordinates, codes = [], []
        for ring in [polygon.exterior, *polygon.interiors]:
            points = np.asarray(ring.coords) - origin
            coordinates.extend(points)
            codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(points) - 2) + [PlotPath.CLOSEPOLY])
        axis.add_patch(PathPatch(PlotPath(coordinates, codes), facecolor=color,
                                 edgecolor=color, alpha=alpha, linewidth=.3))


def run(archive, workbook, output):
    archive, workbook, output = Path(archive).resolve(), Path(workbook).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('will not overwrite an existing scenario')
    snapshot = archive / 'resource_versions/accepted_756p50_171p63_20261021'
    validation = verify_snapshot(snapshot)
    if not validation['all_requested_versions_located']:
        raise ValueError('baseline snapshot verification failed')
    prediction = archive / 'area1/voxel_predictions.xlsx'
    inputs = [workbook, prediction, snapshot / 'calculation_chain.xlsx']
    input_hashes = {str(path): sha256(path) for path in inputs}
    baseline = pd.read_excel(inputs[-1], sheet_name='per_body')
    own_baseline = baseline[baseline.area.eq(1) & baseline.source_contained_metal_t.notna()]
    baseline_metal = float(own_baseline.source_contained_metal_t.sum())
    raw = pd.read_excel(workbook, sheet_name='Sheet1')
    controls = body_controls(load_grade_data(workbook, raw)['intersections'], 1, 4)
    field, field_parameters = make_field(controls)
    seed, boundary_qc = corrected_boundary(workbook, 1)
    samples, spacing = load_evidence(prediction, field)
    if controls.top_z_m.max() >= own_baseline.z_min.min():
        raise ValueError('possible vertical overlap with baseline bodies; cannot add quantities')
    output.mkdir(parents=True)
    rows, vertex_tables, face_tables, boundaries = [], [], [], []
    selected = None
    for threshold in (.6, .5):
        for extension in (0., 100., 200., 300., 400.):
            for gap_m in (0., 50.):
                geometry, additions, gap = build_geometry(seed, samples, spacing, extension, threshold, gap_m)
                name = f'A1_O4_p{int(threshold * 100)}_extension{int(extension)}_gap{int(gap_m)}'
                summary, vertices, triangles = integrate_geometry(geometry, field, 50.)
                gap_summary = integrate_geometry(gap, field, 50.)[0] if gap.area > 1e-8 else {}
                summary.update(scenario=name, probability_threshold=threshold, extension_m=extension,
                    gap_closing_scale_m=gap_m, baseline_metal_t=baseline_metal,
                    total_scenario_metal_t=baseline_metal + summary['contained_metal_t'],
                    predicted_addition_area_m2=additions.area, filled_gap_area_m2=gap.area,
                    filled_gap_metal_t=gap_summary.get('contained_metal_t', 0.),
                    geometry_parts=len(polygon_parts(geometry)),
                    role='unvalidated_gap_sensitivity_not_reserves')
                rows.append(summary)
                vertex_tables.append(vertices.assign(scenario=name))
                face_tables.append(triangles.assign(scenario=name))
                boundaries.extend(boundary_rows(geometry, name))
                if threshold == .6 and extension == 200 and gap_m == 50:
                    selected = (geometry, additions, gap)
                print(f'{name}: total={summary["total_scenario_metal_t"]:.2f} t; gap={summary["filled_gap_metal_t"]:.2f} t', flush=True)
    rows = pd.DataFrame(rows)
    tables = dict(scenarios=rows, vertices=pd.concat(vertex_tables, ignore_index=True),
        triangles=pd.concat(face_tables, ignore_index=True), boundaries=pd.DataFrame(boundaries),
        controls=controls, boundary_qc=boundary_qc, layer_predictions=samples, baseline=own_baseline)
    with pd.ExcelWriter(output / 'calculation_chain.xlsx') as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
    rows.to_csv(output / 'sensitivity.csv', index=False, encoding='utf-8-sig')
    verification = verify_calculation(output / 'calculation_chain.xlsx')
    fine = integrate_geometry(selected[0], field, 25.)[0]
    display = rows[rows.probability_threshold.eq(.6) & rows.extension_m.eq(200) & rows.gap_closing_scale_m.eq(50)].iloc[0]
    verification['display_50m_vs_25m_relative_change'] = abs(fine['contained_metal_t'] / display.contained_metal_t - 1)
    verification['original_inputs_unchanged'] = all(sha256(path) == input_hashes[str(path)] for path in inputs)
    if not verification['original_inputs_unchanged']:
        raise ValueError('input changed during estimation')
    apply_acawlr_style()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    for threshold, axis in zip((.6, .5), axes):
        for gap_m, line in ((0, '--'), (50, '-')):
            subset = rows[rows.probability_threshold.eq(threshold) & rows.gap_closing_scale_m.eq(gap_m)]
            axis.plot(subset.extension_m, subset.total_scenario_metal_t, line + 'o',
                      color='#d94801' if gap_m else '#a63603', label=f'Gap scale {gap_m} m')
        axis.set(title=f'Area1 p >= {threshold}: all scenarios retained', xlabel='Lateral limit (m)',
                 ylabel='Contained metal (t; unvalidated scenario)')
        axis.grid(True)
        axis.legend()
    figure.savefig(output / 'sensitivity.png', dpi=170)
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(9, 6), layout='constrained')
    origin = controls[['x', 'y']].min().to_numpy(float)
    for geometry, color, alpha in ((selected[0], '#fdd49e', .6), (selected[1], '#fc8d59', .8),
                                   (selected[2], '#d94801', .9), (seed, '#7f2704', .5)):
        paint(axis, geometry, origin, color, alpha)
    axis.scatter(controls.x - origin[0], controls.y - origin[1], marker='^', color='#111827')
    for hole in controls.itertuples():
        axis.annotate(hole.hole_id_norm, (hole.x - origin[0], hole.y - origin[1]), fontsize=8)
    axis.legend(handles=[Patch(color=color, label=label) for color, label in
        (('#7f2704', 'Candidate O4 source boundary'), ('#fc8d59', 'Predicted additions'),
         ('#d94801', 'Filled narrow gaps (hypothesis)'))])
    axis.autoscale()
    axis.set(aspect='equal', xlabel='Local X (m)', ylabel='Local Y (m)',
             title='Fixed example: p>=0.6, lateral 200 m, gap scale 50 m (not target selected)')
    figure.savefig(output / 'gap_example.png', dpi=170)
    plt.close(figure)
    manifest = dict(created_local=datetime.now().astimezone().isoformat(), input_sha256=input_hashes,
        baseline_verification=validation, density_t_m3=2.1, grade_unit='source_percent_U_U3O8_unconfirmed',
        target_used_in_calculation=False, thresholds=[.6, .5], extensions_m=[0, 100, 200, 300, 400],
        gap_closing_scales_m=[0, 50], mesh_max_edge_m=50, layer_margin_m=5,
        field_parameters=field_parameters, exact_prediction_source=str(prediction),
        displayed_parameters=dict(threshold=.6, extension_m=200, gap_scale_m=50),
        caveats=['O4 boundary coordinate repairs remain unconfirmed',
            'O4 only: not an all-body full-domain grade estimate',
            'No statistical upper bound or reserve claim',
            'Retains disconnected predictions inside the lateral cap',
            'Observed negative-only XY columns block additions and gap infill',
            '50m closing scale is a geometric operation, not evidence of mineralization',
            'No volume overlap with baseline bodies by strict vertical separation of IDW field extrema',
            'No arbitrary grade multiplier, density change, probability volume weighting or target fitting'],
        verification=verification)
    manifest['sha256'] = {path.name: sha256(path) for path in output.iterdir() if path.is_file()}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.archive, args.workbook, args.output)


if __name__ == '__main__':
    main()
