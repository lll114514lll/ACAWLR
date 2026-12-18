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
from ACAWLR.voxel_output_contract import output_domains


def partition(body, support, grade, cell_volume, density):
    body, support = np.asarray(body, bool), np.asarray(support, bool)
    grade = np.asarray(grade, float)
    if body.shape != support.shape or body.shape != grade.shape:
        raise ValueError('Body, support and grade must share a grid')
    parts = {}
    for label, selected in (('inside', body & support), ('outside', body & ~support)):
        valid = selected & np.isfinite(grade) & (grade >= 0)
        parts.update({label + '_voxels': int(selected.sum()),
                      label + '_volume_m3': float(selected.sum() * cell_volume),
                      label + '_grade_covered_voxels': int(valid.sum()),
                      label + '_metal_t': float(np.sum(grade[valid], dtype=np.float64) / 100. * cell_volume * density) if valid.any() else None})
    parts['outside_voxel_fraction'] = float((body & ~support).sum() / body.sum()) if body.any() else None
    return parts


def audit(resources, output):
    resources, output = Path(resources).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new support audit output directory')
    report = json.loads((resources / 'resource_recalculation.json').read_text(encoding='utf-8'))
    run = Path(report['source_run'])
    semantics = run / 'independent/area1/asppn_voxel_semantics.npz'
    paths = [Path(item['path']) for item in report['inputs']]
    paths.extend([semantics, resources / 'resource_body_masks.npz', resources / 'resource_recalculation.json'])
    before = [fingerprint(path) for path in paths]
    for original in report['inputs']:
        if fingerprint(original['path'])['sha256'] != original['sha256']:
            raise RuntimeError('Resource input changed since recalculation')
    print('Loading production support/grade fields; probabilities and resource bodies remain unchanged', flush=True)
    volume = load_area_volume_from_excel(1, run / 'production/voxel_predictions.xlsx')
    meta = volume['voxel_meta']
    prediction = output_domains(volume['probability_raw'], meta)['prediction']
    grade_valid = np.asarray(volume['grade_prediction_valid_mask'], bool)
    grade = np.where(grade_valid, np.asarray(volume['predicted_conditional_grade_pct'], dtype=np.float64), np.nan)
    training = aligned_masks(semantics, meta, ('valid_mask',))['valid_mask']
    geometry = aligned_masks(run / 'production/production_interpretation_domains.npz', meta, ('geometry', 'excluded'))
    supports = {'production_valid_mask': np.asarray(meta['valid_mask'], bool),
                'production_inference_support_mask': np.asarray(meta['inference_support_mask'], bool),
                'training_valid_mask': training,
                'grade_assay_support_mask': np.asarray(volume['grade_valid_mask'], bool),
                'grade_prediction_valid_mask': grade_valid,
                'production_geometry': geometry['geometry'], 'inference_domain': prediction,
                'outside_negative_exclusion': ~geometry['excluded']}
    supports['production_support_and_geometry'] = supports['production_valid_mask'] & geometry['geometry']
    supports['training_support_and_geometry'] = training & geometry['geometry']
    names = [row['scenario'] for row in report['scenarios']]
    bodies = aligned_masks(resources / 'resource_body_masks.npz', meta, names)
    rows = []
    for scenario in report['scenarios']:
        body = bodies[scenario['scenario']]
        if body.sum() != scenario['body_voxels']:
            raise ValueError('Saved resource body count changed')
        for name, support in supports.items():
            row = dict(scenario=scenario['scenario'], support_definition=name,
                       support_total_voxels=int((support & prediction).sum()),
                       **partition(body, support, grade, float(np.prod(meta['spacing'])), report['density_t_m3']))
            metal = sum(row[key] or 0. for key in ('inside_metal_t', 'outside_metal_t'))
            if not np.isclose(metal, scenario['contained_metal_t'], rtol=1e-10, atol=1e-8):
                raise RuntimeError('Inside/outside metal does not reconcile')
            rows.append(row)
    chosen = bodies['inherited_resource_policy']
    indices = np.argwhere(chosen)
    details = pd.DataFrame({axis: np.asarray(meta[axis + '_coords'])[indices[:, index]]
                            for axis, index in zip('xyz', (2, 1, 0))})
    details['probability'] = volume['probability_raw'][chosen]
    details['predicted_grade_pct'] = grade[chosen]
    details['contained_metal_t'] = grade[chosen] / 100. * np.prod(meta['spacing']) * report['density_t_m3']
    for name, support in supports.items():
        details[name] = support[chosen]
    expected_metal = next(row['contained_metal_t'] for row in report['scenarios']
                          if row['scenario'] == 'inherited_resource_policy')
    if not np.isclose(details['contained_metal_t'].sum(), expected_metal, rtol=1e-10, atol=1e-8):
        raise RuntimeError('Detailed selected-cell metal does not reconcile')
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output / 'support_partition_summary.csv', index=False, encoding='utf-8-sig')
    details.to_csv(output / 'inherited_policy_voxel_support.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'resource_support_audit.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='support_partition', index=False)
        details.to_excel(writer, sheet_name='inherited_policy_voxels', index=False)
    figure, axes = plt.subplots(2, 1, figsize=(14, 8), layout='constrained')
    spacing = meta['spacing']
    extent = (meta['x_coords'][0] - spacing[0] / 2, meta['x_coords'][-1] + spacing[0] / 2,
              meta['y_coords'][0] - spacing[1] / 2, meta['y_coords'][-1] + spacing[1] / 2)
    for axis, name in zip(axes, ('production_valid_mask', 'training_valid_mask')):
        for selected, color, label in ((chosen & supports[name], '#188b54', 'inside support'),
                                        (chosen & ~supports[name], '#c43e34', 'outside support')):
            yy, xx = np.nonzero(selected.any(axis=0))
            axis.scatter(np.asarray(meta['x_coords'])[xx], np.asarray(meta['y_coords'])[yy],
                         s=12, marker='s', c=color, label=label)
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
        axis.set_aspect('equal')
        axis.set_title('Inherited rule (~5258 t) | ' + name + ' | XY overlap can contain both classes')
        axis.ticklabel_format(style='plain', useOffset=False)
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        axis.legend(loc='upper left', fontsize=8)
    figure.savefig(output / 'selected_body_support_projection.png', dpi=180)
    plt.close(figure)
    if before != [fingerprint(path) for path in paths]:
        raise RuntimeError('Inputs changed during audit')
    result = {'status': 'complete', 'training_performed': False, 'resource_masks_modified': False,
              'input_hashes_unchanged': True, 'inputs': before, 'rows': rows,
              'support_semantics': {'training_valid_mask': 'train-hole spatial support; not geological boundary',
                                    'production_valid_mask': 'full-source input spatial support; not independent evaluation',
                                    'grade_assay_support_mask': 'sparse assay-supported grade domain',
                                    'grade_prediction_valid_mask': 'numerically valid model grade, not observed support'},
              'clipping_performed': False, 'threshold_reselected_after_clipping': False}
    (output / 'support_audit.json').write_text(json.dumps(clean_json(result), indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    print(table[table.scenario.eq('inherited_resource_policy')].to_string(index=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description='Audit saved resource estimates against distinct support domains')
    parser.add_argument('--resources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.resources, args.output)


if __name__ == '__main__':
    main()
