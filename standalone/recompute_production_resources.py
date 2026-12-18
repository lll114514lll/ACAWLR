import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.visual.resource_summary import calculate_resource_summary, occupancy_threshold
from ACAWLR.voxel_output_contract import output_domains
from ACAWLR.voxel_prediction_config import ORE_DENSITY_T_M3


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path.resolve()), 'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}


def aligned_masks(path, meta, fields):
    with np.load(path, allow_pickle=False) as artifact:
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            if artifact[axis].shape != np.asarray(meta[axis]).shape or not np.allclose(
                    artifact[axis], meta[axis], rtol=0, atol=1e-6):
                raise ValueError(f'{path.name}: {axis} mismatch')
        masks = {field: artifact[field].astype(bool) for field in fields}
    if any(mask.shape != tuple(meta['shape']) for mask in masks.values()):
        raise ValueError(f'{path.name}: mask shape mismatch')
    return masks


def calculate_scenarios(volume, geometry, excluded, band, policy, density):
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    prediction = output_domains(probability, meta)['prediction']
    if (geometry & excluded).any():
        raise ValueError('Saved production geometry overlaps excluded evidence')
    grade = np.asarray(volume['predicted_conditional_grade_pct'], dtype=float)
    grade_valid = np.asarray(volume['grade_prediction_valid_mask'], dtype=float)
    if grade.shape != probability.shape or grade_valid.shape != probability.shape:
        raise ValueError('Predicted grade/support shape mismatch')
    grade = np.where(np.isfinite(grade_valid) & (grade_valid > .5) & (grade >= 0), grade, np.nan)
    observed = np.asarray(volume.get('grade_valid_mask', np.zeros_like(probability)), dtype=float)
    extrapolated = np.asarray(volume.get('grade_prediction_extrapolated_mask', np.ones_like(probability)), dtype=float)
    if observed.shape != probability.shape or extrapolated.shape != probability.shape:
        raise ValueError('Grade evidence mask shape mismatch')
    production = geometry & prediction & ~excluded
    scenarios = [(f'production_p{int(threshold * 100)}', production, threshold, 'fixed_probability')
                 for threshold in (.5, .6, .7)]
    if policy.get('domain') != 'geology_band' or policy.get('thickness_fill'):
        raise ValueError('Only saved full-voxel geology_band policy is supported')
    expansion = int(policy.get('lateral_expansion_cells', 0))
    if expansion < 0:
        raise ValueError('Negative lateral expansion')
    expanded = binary_dilation(band, structure=np.ones((1, 2 * expansion + 1, 2 * expansion + 1), bool)) if expansion else band.copy()
    expanded &= prediction & ~excluded
    fraction = policy.get('target_space_fraction')
    threshold = occupancy_threshold(probability, expanded, float(fraction)) if fraction is not None else float(policy.get('threshold', .6))
    scenarios.append(('inherited_resource_policy', expanded, threshold,
                      'occupancy_quantile' if fraction is not None else 'fixed_probability'))
    rows, masks, projections = [], {}, []
    cell_volume = float(np.prod(meta['spacing']))
    cell_area = float(np.prod(np.asarray(meta['spacing'])[:2]))
    for name, domain, threshold, threshold_source in scenarios:
        row, body = calculate_resource_summary(probability, meta, domain, grade, area=meta['area_id'],
                                               threshold=threshold, density_t_m3=density)
        graded = body & np.isfinite(grade)
        supported = graded & np.isfinite(observed) & (observed > .5)
        extrapolation = graded & np.isfinite(extrapolated) & (extrapolated > .5)
        cell_metal = np.where(graded, grade, 0.) / 100. * cell_volume * density
        unknown_grade = (body & ~graded).sum(axis=0)
        thickness = body.sum(axis=0) * float(meta['spacing'][2])
        projected_metal = np.where(graded.any(axis=0), cell_metal.sum(axis=0), np.nan)
        yy, xx = np.meshgrid(meta['y_coords'], meta['x_coords'], indexing='ij')
        projections.append(pd.DataFrame({'scenario': name, 'x': xx.ravel(), 'y': yy.ravel(),
            'body_thickness_m': thickness.ravel(), 'covered_metal_t': projected_metal.ravel(),
            'covered_metal_t_per_m2': projected_metal.ravel() / cell_area,
            'grade_missing_voxels': unknown_grade.ravel()}))
        if graded.any() and not np.isclose(np.nansum(projected_metal), row['contained_metal_t'], rtol=1e-10, atol=1e-8):
            raise RuntimeError('Projected metal does not equal volume integral')
        row.update(scenario=name, threshold_source=threshold_source,
                   target_space_fraction=fraction if name == 'inherited_resource_policy' else None,
                   excluded_body_voxels=int((body & excluded).sum()),
                   body_grade_missing_voxels=int((body & ~graded).sum()),
                   model_grade_in_assay_support_voxels=int(supported.sum()),
                   model_grade_in_assay_support_metal_t=float(cell_metal[supported].sum()),
                   extrapolated_grade_voxels=int(extrapolation.sum()),
                   extrapolated_grade_metal_t=float(cell_metal[extrapolation].sum()),
                   probability_weighted=False)
        rows.append(row)
        masks[name] = body
    return rows, masks, pd.concat(projections, ignore_index=True)


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def plot_results(rows, projections, meta, output):
    main = next(row for row in rows if row['scenario'] == 'production_p60')
    selected = projections[projections.scenario.eq('production_p60')]
    shape = (len(meta['y_coords']), len(meta['x_coords']))
    spacing = np.asarray(meta['spacing'])
    extent = (meta['x_coords'][0] - spacing[0] / 2, meta['x_coords'][-1] + spacing[0] / 2,
              meta['y_coords'][0] - spacing[1] / 2, meta['y_coords'][-1] + spacing[1] / 2)
    figure, axes = plt.subplots(2, 1, figsize=(15, 8), layout='constrained')
    for axis, field, label in zip(axes, ('body_thickness_m', 'covered_metal_t_per_m2'),
                                 ('P >= 0.60 selected full-voxel thickness (m)', 'Model contained metal on grade-covered cells (t/m2)')):
        values = selected[field].to_numpy().reshape(shape)
        valid = selected.body_thickness_m.to_numpy().reshape(shape) > 0
        image = axis.imshow(np.ma.masked_where(~valid | ~np.isfinite(values), values),
                            origin='lower', extent=extent, aspect='equal', cmap='YlOrRd')
        axis.set_title(label)
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        axis.ticklabel_format(style='plain', useOffset=False)
        figure.colorbar(image, ax=axis, shrink=.8)
    figure.suptitle(f"Area 1 production resource diagnostic | density {main['density_t_m3']:.2f} t/m3 | not economic reserves")
    figure.savefig(output / 'resource_projection_p60.png', dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    labels = ['P50', 'P60', 'P70', 'Inherited\nquantile policy']
    for axis, key, title in zip(axes, ('orebody_volume_m3', 'contained_metal_t'),
                                ('Full-voxel body volume (million m3)', 'Grade-covered model contained metal (t)')):
        values = [row[key] / (1e6 if key == 'orebody_volume_m3' else 1.) for row in rows]
        bars = axis.bar(labels, values, color=['#f7b267', '#dc6b22', '#a13d0b', '#7696a8'])
        axis.bar_label(bars, fmt='%.2f', fontsize=9)
        axis.set_title(title)
        axis.margins(y=.2)
    figure.suptitle('Sensitivity / different selection rules; not uncertainty bounds or proven reserves')
    figure.savefig(output / 'resource_scenario_comparison.png', dpi=180)
    plt.close(figure)


def recompute(run, output, density=ORE_DENSITY_T_M3):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; historical results are read-only')
    production = run / 'production'
    paths = [production / 'voxel_predictions.xlsx', production / 'production_interpretation_domains.npz',
             production / 'gempy_stratiform_geo_mask.npz', run / 'configuration.json', run / 'run_status.json',
             run / 'independent/area1/voxel_metrics_heldout.json']
    inputs = [fingerprint(path) for path in paths]
    state = json.loads(paths[4].read_text(encoding='utf-8'))
    if state['status'] != 'complete' or state.get('smoke_only'):
        raise ValueError('A completed formal run is required')
    policy = json.loads(paths[3].read_text(encoding='utf-8'))['area1']['resource_policy']
    print('Loading formal production Excel (no training/inference/geology rebuild)', flush=True)
    volume = load_area_volume_from_excel(1, paths[0])
    meta = volume['voxel_meta']
    saved = aligned_masks(paths[1], meta, ('geometry', 'excluded', 'positive'))
    band = aligned_masks(paths[2], meta, ('geo_mask',))['geo_mask']
    if (saved['positive'] & ~saved['geometry']).any():
        raise ValueError('Saved production geometry lost source positives')
    rows, masks, projections = calculate_scenarios(volume, saved['geometry'], saved['excluded'], band, policy, density)
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Input artifacts changed during recalculation')
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'complete', 'area': 1, 'source_run': str(run), 'inputs': inputs,
              'input_hashes_unchanged': True, 'training_performed': False,
              'probabilities_modified': False, 'labels_modified': False, 'resources_recomputed': True,
              'primary_scenario': 'production_p60', 'density_t_m3': density, 'inherited_policy': policy,
              'quantity_role': 'observation_conditioned_model_diagnostic_not_economic_reserves',
              'formula': 'sum(selected_cell_volume * density_t_m3 * conditional_grade_pct / 100)',
              'probability_weighted': False, 'volume_basis': 'full_voxels_no_thickness_fill',
              'voxel_spacing_xyz_m': np.asarray(meta['spacing']).tolist(),
              'grade_unit': 'percent_as_exported_no_U_U3O8_conversion',
              'grade_semantics': 'own_run_model_prediction_including_unvalidated_extrapolation',
              'assay_support_semantics': 'predicted_grade_on_assay_support_not_source_assay_resources',
              'missing_grade_policy': 'report_covered_metal_only_no_total_extrapolation',
              'assay_support_grade_valid_voxels': int((np.asarray(volume.get('grade_valid_mask', 0.)) > .5).sum()),
              'cautions': ['Full-cell volume is not observed thin-bed ore volume.',
                           'P50/P60/P70 sensitivity is not a confidence interval.',
                           'Inherited policy uses expanded raw band, not rendered production geometry; exclusions reapplied.',
                           'Do not add overlapping scenarios or compare totals with different source models as a pure domain effect.'],
              'independent_test': json.loads(paths[5].read_text(encoding='utf-8'))['test'], 'scenarios': rows}
    table = pd.DataFrame([{key: value for key, value in row.items() if key != 'mask_provenance'} for row in rows])
    table.to_csv(output / 'resource_summary.csv', index=False, encoding='utf-8-sig')
    projections.to_csv(output / 'resource_projection_values.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'resource_results.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='resource_summary', index=False)
        projections.to_excel(writer, sheet_name='resource_projections', index=False)
        pd.DataFrame(inputs).to_excel(writer, sheet_name='input_fingerprints', index=False)
    np.savez_compressed(output / 'resource_body_masks.npz', **masks,
                        **{key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    plot_results(rows, projections, meta, output)
    shutil.copy2(__file__, output / Path(__file__).name)
    from ACAWLR.visual import resource_summary
    shutil.copy2(resource_summary.__file__, output / 'resource_summary_source.py')
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Input artifacts changed during output generation')
    (output / 'resource_recalculation.json').write_text(
        json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(table[['scenario', 'threshold', 'body_voxels', 'orebody_volume_m3', 'ore_tonnage_t',
                 'mean_grade_pct', 'grade_coverage_fraction', 'contained_metal_t']].to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Recompute saved Area1 production resources without retraining')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--density', type=float, default=ORE_DENSITY_T_M3)
    args = parser.parse_args()
    recompute(args.run, args.output, args.density)


if __name__ == '__main__':
    main()
