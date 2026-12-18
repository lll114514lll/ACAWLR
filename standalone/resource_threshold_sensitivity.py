import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.voxel_output_contract import output_domains


def nearest_target_threshold(probability, metal, target):
    probability = np.asarray(probability, dtype=np.float64)
    metal = np.asarray(metal, dtype=np.float64)
    if probability.ndim != 1 or probability.shape != metal.shape or not probability.size:
        raise ValueError('Matching nonempty probability and metal vectors required')
    if not np.isfinite(probability).all() or not np.isfinite(metal).all() or (metal < 0).any():
        raise ValueError('Finite scores and nonnegative metal required')
    if not np.isfinite(target) or target <= 0:
        raise ValueError('Positive finite target required')
    order = np.argsort(-probability, kind='stable')
    scores, weights = probability[order], metal[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    totals = np.cumsum(weights, dtype=np.float64)[ends]
    selected = int(np.argmin(np.abs(totals - target)))
    return {'threshold': float(scores[ends[selected]]), 'metal_t': float(totals[selected]),
            'body_voxels': int(ends[selected] + 1), 'target_t': float(target),
            'target_within_total_metal': bool(target <= totals[-1])}


def run(resources, output, target=5000.):
    resources, output = Path(resources).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    source = resources / 'resource_recalculation.json'
    resource_report = json.loads(source.read_text(encoding='utf-8'))
    root = Path(resource_report['source_run'])
    excel = root / 'production/voxel_predictions.xlsx'
    geometry_path = root / 'production/production_interpretation_domains.npz'
    paths = [source, excel, geometry_path]
    before = [fingerprint(path) for path in paths]
    for original in resource_report['inputs']:
        if fingerprint(original['path'])['sha256'] != original['sha256']:
            raise RuntimeError('Inputs changed since resource recalculation')
    print('Loading unchanged formal production fields for threshold sensitivity only', flush=True)
    volume = load_area_volume_from_excel(1, excel)
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    saved = aligned_masks(geometry_path, meta, ('geometry', 'excluded'))
    domain = saved['geometry'] & ~saved['excluded'] & output_domains(probability, meta)['prediction']
    grade = np.asarray(volume['predicted_conditional_grade_pct'], dtype=np.float64)
    valid = np.asarray(volume['grade_prediction_valid_mask'], bool) & np.isfinite(grade) & (grade >= 0)
    density = float(resource_report['density_t_m3'])
    cell_volume = float(np.prod(meta['spacing']))
    cell_metal = np.where(valid, grade, 0.) / 100. * density * cell_volume
    support = np.asarray(meta['valid_mask'], bool)
    extrapolated = np.asarray(volume['grade_prediction_extrapolated_mask'], bool)
    nearest = nearest_target_threshold(probability[domain], cell_metal[domain], target)
    previous = next(row['threshold'] for row in resource_report['scenarios']
                    if row['scenario'] == 'inherited_resource_policy')
    thresholds = sorted({.6, .7, .75, .78, .8, .81, .82, .83, .84, .85, previous,
                         nearest['threshold'], np.floor(nearest['threshold'] * 1000) / 1000,
                         np.ceil(nearest['threshold'] * 1000) / 1000})
    rows = []
    for threshold in thresholds:
        body = domain & (probability >= threshold)
        rows.append({'threshold': float(threshold), 'body_voxels': int(body.sum()),
            'volume_m3': float(body.sum() * cell_volume), 'ore_tonnage_t': float(body.sum() * cell_volume * density),
            'contained_metal_t': float(cell_metal[body].sum()),
            'grade_missing_voxels': int((body & ~valid).sum()),
            'inside_drillhole_support_voxels': int((body & support).sum()),
            'outside_drillhole_support_voxels': int((body & ~support).sum()),
            'inside_drillhole_support_metal_t': float(cell_metal[body & support].sum()),
            'outside_drillhole_support_metal_t': float(cell_metal[body & ~support].sum()),
            'extrapolated_grade_voxels': int((body & extrapolated).sum()),
            'extrapolated_grade_metal_t': float(cell_metal[body & extrapolated].sum())})
    if before != [fingerprint(path) for path in paths]:
        raise RuntimeError('Inputs changed during sensitivity calculation')
    output.mkdir(parents=True, exist_ok=False)
    table = pd.DataFrame(rows)
    table.to_csv(output / 'production_threshold_sensitivity.csv', index=False, encoding='utf-8-sig')
    table.to_excel(output / 'production_threshold_sensitivity.xlsx', index=False)
    report = {'role': 'target_quantity_inverse_scenario_not_validation_selected_threshold',
              'nearest_target': nearest, 'inputs': before, 'input_hashes_unchanged': True,
              'geometry': 'saved_current_production_geometry', 'density_t_m3': density,
              'body_selection': 'geometry & inference & ~padding & ~excluded & (p >= threshold)',
              'model_or_configuration_changed': False, 'training_performed': False,
              'grade_missing_not_assigned_as_observed_zero': True,
              'cautions': ['Not evidence of model improvement or economic reserves.',
                           'A target-tonnage-derived threshold is not a calibrated decision threshold.',
                           'Full-cell volume and extrapolated model grades remain unchanged.'],
              'scenarios': rows}
    (output / 'threshold_sensitivity.json').write_text(
        json.dumps(clean_json(report), indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(nearest, indent=2), flush=True)
    print(table.to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Read-only inverse resource threshold sensitivity on current geometry')
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target', type=float, default=5000.)
    args = parser.parse_args()
    run(args.resources, args.output, args.target)


if __name__ == '__main__':
    main()
