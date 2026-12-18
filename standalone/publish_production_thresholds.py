import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.visual.production_3d import _axes, _surface
from ACAWLR.visual.resource_summary import calculate_resource_summary
from ACAWLR.voxel_output_contract import output_domains
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG, REPORT_FROZEN_THRESHOLD


def calculate_thresholds(volume, geometry, excluded, density, thresholds):
    probability = np.asarray(volume['probability_raw'])
    meta = volume['voxel_meta']
    geometry, excluded = np.asarray(geometry, bool), np.asarray(excluded, bool)
    if geometry.shape != probability.shape or excluded.shape != probability.shape:
        raise ValueError('Geometry/exclusion shape mismatch')
    domain = geometry & ~excluded & output_domains(probability, meta)['prediction']
    grade = np.asarray(volume['predicted_conditional_grade_pct'], dtype=np.float64)
    validity = np.asarray(volume['grade_prediction_valid_mask'], dtype=float)
    extrapolated = np.asarray(volume['grade_prediction_extrapolated_mask'], dtype=float)
    if any(values.shape != probability.shape for values in (grade, validity, extrapolated)):
        raise ValueError('Grade/support shape mismatch')
    valid = np.isfinite(validity) & (validity > .5) & np.isfinite(grade) & (grade >= 0)
    grade = np.where(valid, grade, np.nan)
    support = output_domains(probability, meta)['support']
    cell_volume = float(np.prod(meta['spacing']))
    cell_metal = grade / 100. * density * cell_volume
    rows, masks, projections = [], {}, []
    for index, threshold in enumerate(thresholds):
        row, body = calculate_resource_summary(probability, meta, domain, grade, area=meta['area_id'],
                                               threshold=threshold, density_t_m3=density)
        name = 'production_p{:03d}'.format(round(threshold * 1000))
        row.update(scenario=name, role='primary' if index == 0 else 'comparison',
                   grade_missing_voxels=int((body & ~valid).sum()))
        for label, partition in (('inside_drillhole_support', support),
                                 ('outside_drillhole_support', ~support),
                                 ('extrapolated_grade', np.isfinite(extrapolated) & (extrapolated > .5))):
            selected = body & partition
            covered = selected & valid
            row[label + '_voxels'] = int(selected.sum())
            row[label + '_metal_t'] = float(cell_metal[covered].sum()) if covered.any() else np.nan
        rows.append(row)
        masks[name] = body
        thickness = body.sum(axis=0) * float(meta['spacing'][2])
        projected_metal = np.where(body & valid, cell_metal, 0.).sum(axis=0)
        projected_metal[~(body & valid).any(axis=0)] = np.nan
        for row_index, column_index in np.argwhere(body.any(axis=0)):
            projections.append({'scenario': name, 'x': meta['x_coords'][column_index],
                                'y': meta['y_coords'][row_index],
                                'full_cell_thickness_m': thickness[row_index, column_index],
                                'covered_metal_t': projected_metal[row_index, column_index]})
    return rows, masks, pd.DataFrame(projections)


def plot_comparison(rows, masks, volume, excluded, projections, output):
    meta = volume['voxel_meta']
    spacing = np.asarray(meta['spacing'])
    extent = [meta['x_coords'][0] - spacing[0] / 2, meta['x_coords'][-1] + spacing[0] / 2,
              meta['y_coords'][0] - spacing[1] / 2, meta['y_coords'][-1] + spacing[1] / 2]
    arrays = []
    for row in rows:
        body = masks[row['scenario']]
        thickness = body.sum(axis=0).astype(float) * spacing[2]
        thickness[~body.any(axis=0)] = np.nan
        metal = np.full(body.shape[1:], np.nan)
        for record in projections[projections.scenario.eq(row['scenario'])].itertuples():
            column_index = int(np.abs(meta['x_coords'] - record.x).argmin())
            row_index = int(np.abs(meta['y_coords'] - record.y).argmin())
            metal[row_index, column_index] = record.covered_metal_t
        arrays.append((thickness, metal))
    figure, axes = plt.subplots(2, len(rows), figsize=(14, 10), squeeze=False, layout='constrained')
    for index, row in enumerate(rows):
        for panel, label in enumerate(('Selected full-cell thickness (m)', 'Covered model metal (t / XY cell)')):
            axis = axes[panel, index]
            maximum = max((float(values[panel][np.isfinite(values[panel])].max()) for values in arrays
                           if np.isfinite(values[panel]).any()), default=1.)
            image = axis.imshow(arrays[index][panel], origin='lower', extent=extent, cmap='YlOrRd',
                                vmin=0, vmax=max(maximum, 1e-9), aspect='equal')
            axis.set_title('{} | P >= {:.3f}\n{:,} cells | {:.2f} t'.format(
                row['role'], row['threshold'], row['body_voxels'], row['contained_metal_t']))
            axis.set_xlabel('X (m)')
            axis.set_ylabel('Y (m)')
            axis.ticklabel_format(style='plain', useOffset=False)
            figure.colorbar(image, ax=axis, label=label, shrink=.75)
    figure.suptitle('Area1 production selection | unchanged geometry and raw scores | not economic reserves')
    figure.savefig(output / 'production_threshold_projections.png', dpi=170)
    plt.close(figure)
    figure = plt.figure(figsize=(16, 8))
    for index, row in enumerate(rows):
        axis = figure.add_subplot(1, len(rows), index + 1, projection='3d')
        _surface(axis, masks[row['scenario']], dict(meta, production_exclusion_mask=excluded),
                 volume['probability_raw'], alpha=.95)
        _axes(axis, meta, 'P >= {:.3f} | {:,} cells | {:.2f} t'.format(
            row['threshold'], row['body_voxels'], row['contained_metal_t']))
    figure.suptitle('Area1 selected production bodies | smoothed display only; quantities use exact masks')
    figure.savefig(output / 'production_threshold_3d_comparison.png', dpi=170, bbox_inches='tight')
    plt.close(figure)


def publish(resources, output, comparison=.800):
    resources, output = Path(resources).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; historical artifacts are read-only')
    policy = dict(AREA_VOXEL_CONFIG[1]['resource_policy'])
    if policy['domain'] != 'production_geometry':
        raise ValueError('Explicit production_geometry policy required')
    primary = float(policy['threshold'])
    if not 0 <= comparison <= 1 or comparison == primary:
        raise ValueError('Distinct comparison threshold in [0, 1] required')
    source = resources / 'resource_recalculation.json'
    prior = json.loads(source.read_text(encoding='utf-8'))
    root = Path(prior['source_run'])
    inputs = [fingerprint(source)] + [fingerprint(item['path']) for item in prior['inputs']]
    for saved, current in zip(prior['inputs'], inputs[1:]):
        if saved['sha256'] != current['sha256']:
            raise RuntimeError('Formal source changed since resource recalculation')
    state = json.loads((root / 'run_status.json').read_text(encoding='utf-8'))
    if state['status'] != 'complete' or state.get('smoke_only'):
        raise ValueError('Completed formal run required')
    print('Loading saved formal fields once; no training, inference or geometry rebuild', flush=True)
    volume = load_area_volume_from_excel(1, root / 'production/voxel_predictions.xlsx')
    meta = volume['voxel_meta']
    saved = aligned_masks(root / 'production/production_interpretation_domains.npz', meta, ('geometry', 'excluded'))
    rows, masks, projections = calculate_thresholds(volume, saved['geometry'], saved['excluded'],
                                                   float(prior['density_t_m3']), (primary, comparison))
    output.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'production_threshold_summary.csv', index=False, encoding='utf-8-sig')
    projections.to_csv(output / 'production_threshold_projections.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'production_threshold_results.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='summary', index=False)
        projections.to_excel(writer, sheet_name='projections', index=False)
        pd.DataFrame(inputs).to_excel(writer, sheet_name='input_fingerprints', index=False)
    np.savez_compressed(output / 'production_selected_masks.npz', **masks,
                        **{key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    plot_comparison(rows, masks, volume, saved['excluded'], projections, output)
    if inputs != [fingerprint(item['path']) for item in inputs]:
        raise RuntimeError('Inputs changed during publication')
    report = {'status': 'complete', 'source_run': str(root), 'inputs': inputs, 'input_hashes_unchanged': True,
              'role': 'user_selected_production_scenario_not_validation_calibrated_or_economic_reserves',
              'resource_policy': policy, 'primary_threshold': primary, 'comparison_threshold': comparison,
              'independent_evaluation_threshold_unchanged': REPORT_FROZEN_THRESHOLD,
              'training_performed': False, 'probabilities_modified': False, 'labels_modified': False,
              'base_geometry_modified': False, 'historical_configuration_modified': False,
              'body_selection': 'saved_geometry & inference & ~padding & ~excluded & (raw_p >= threshold)',
              'formula': 'sum(full_cell_volume * density_t_m3 * own_run_conditional_grade_pct / 100)',
              'probability_weighted': False, 'density_t_m3': prior['density_t_m3'],
              'missing_grade_policy': 'covered_metal_only_no_total_extrapolation',
              'scenarios': rows}
    (output / 'production_threshold_policy.json').write_text(
        json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    shutil.copy2(Path(__file__).parents[1] / 'voxel_prediction_config.py', output / 'configuration_source.py')
    print(table[['role', 'threshold', 'body_voxels', 'contained_metal_t',
                 'outside_drillhole_support_metal_t']].to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Publish configured production threshold and a separate comparison')
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--comparison', type=float, default=.800)
    args = parser.parse_args()
    publish(args.resources, args.output, args.comparison)


if __name__ == '__main__':
    main()
