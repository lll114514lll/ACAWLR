import argparse
import copy
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ACAWLR.data_utils import PROVENANCE_CONFIG
from ACAWLR.networks import ASPNN
from ACAWLR.run_example import load_interval_data
from ACAWLR.standalone.predict_connected_production import FrozenVoxelPredictor
from ACAWLR.standalone.recompute_production_resources import clean_json, fingerprint
from ACAWLR.visual.threshold_reporting import heldout_split_report
from ACAWLR.voxel_prediction_pipeline import VoxelPredictionPipeline
from ACAWLR.voxel_prediction_support import build_classification_evaluation_mask


THRESHOLDS = {'frozen_independent_p600': .600, 'production_scenario_p800': .800,
              'production_scenario_p820': .820, 'production_scenario_p830': .830}


def reconcile_reference(report, reference):
    for key in ('n', 'positives'):
        if report[key] != reference[key]:
            raise ValueError('Recovered {} differs from archived independent report'.format(key))
    actual = report['thresholds']['frozen_independent_p600']
    expected = reference['thresholds']['production']
    if expected['threshold'] != .6 or actual['confusion_matrix'] != expected['confusion_matrix']:
        raise ValueError('Frozen P0.60 confusion matrix does not reproduce archived report')
    for key in ('roc_auc', 'average_precision'):
        if not np.isclose(report[key], reference[key], rtol=0, atol=1e-10):
            raise ValueError('Recovered {} does not reproduce archived report'.format(key))


def draw_matrices(report, path):
    count = len(report['thresholds'])
    figure, axes = plt.subplots(1, count, figsize=(max(7, count * 4.8), 6.5), squeeze=False)
    figure.subplots_adjust(left=.09 if count == 1 else .045, right=.97, bottom=.25, top=.75, wspace=.35)
    maximum = max(max(max(values) for values in record['confusion_matrix'])
                  for record in report['thresholds'].values())
    for axis, (name, record) in zip(axes.ravel(), report['thresholds'].items()):
        matrix = np.asarray(record['confusion_matrix'])
        axis.imshow(matrix, cmap='Blues', vmin=0, vmax=maximum)
        for row_index, column_index in np.ndindex(2, 2):
            label = (('TN', 'FP'), ('FN', 'TP'))[row_index][column_index]
            axis.text(column_index, row_index, '{}\n{}'.format(label, matrix[row_index, column_index]),
                      ha='center', va='center', fontsize=16,
                      color='white' if matrix[row_index, column_index] > maximum / 2 else '#111827')
        axis.set_xticks([0, 1], ['Barren', 'Mineralized'])
        axis.set_yticks([0, 1], ['Barren', 'Mineralized'])
        axis.set_xlabel('Predicted label')
        axis.set_ylabel('Observed label')
        if report.get('evaluation_role') == 'pooled_descriptive_including_training':
            role = 'All samples (includes training)'
        else:
            role = 'Frozen independent evaluation' if name.startswith('frozen') else 'Production-threshold diagnostic'
        axis.set_title('{}\nP >= {:.3f}'.format(role, record['threshold']), fontsize=11)
        axis.text(.5, -.25, 'Precision {:.1%} | Recall {:.1%}\nF1 {:.3f} | Balanced acc. {:.1%}'.format(
            record['precision'], record['recall'], record['f1'], record['balanced_accuracy']),
            ha='center', va='top', transform=axis.transAxes, fontsize=10)
    notice = ('Descriptive only; includes training; NOT independent evaluation'
              if report.get('evaluation_role') == 'pooled_descriptive_including_training'
              else 'Thresholds NOT selected on test')
    figure.suptitle('Area1 {} | {} observed voxels ({} positives) | no geology clipping\n'
                   'AUC {:.4f} | AP {:.4f} | all-negative accuracy {:.1%}\nThresholds NOT selected on test'.format(
                       report['split'], report['n'], report['positives'], report['roc_auc'],
                       report['average_precision'], report['majority_baseline_accuracy']).replace(
                           'Thresholds NOT selected on test', notice), fontsize=13, y=.98)
    figure.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(figure)


def recover_samples(run, workbook, device):
    config = json.loads((run / 'configuration.json').read_text(encoding='utf-8'))
    checkpoint = torch.load(run / 'checkpoints/model_area1/best_model_voxel.pt', map_location='cpu', weights_only=False)
    metadata = checkpoint['artifact_metadata']
    decision = metadata['voxel_decision']
    frame, features, spatial, target, _, split = load_interval_data(str(workbook))
    assignment = pd.read_csv(run / 'independent/area1/hole_split_assignment.csv')
    area = frame[pd.to_numeric(frame.mining_area, errors='coerce').eq(1)].copy()
    if (assignment.hole_id.duplicated().any() or set(assignment.hole_id) != set(area.hole_id)
            or not assignment['split'].isin(['train', 'validation', 'test']).all()):
        raise ValueError('Saved hole assignment must uniquely cover the original Area1 holes')
    area['saved_split'] = area.hole_id.map(assignment.set_index('hole_id')['split'])
    train = area[area.saved_split.eq('train')].copy()
    pipeline = VoxelPredictionPipeline(features, spatial_columns=spatial, target_column=target,
        base_channels=6, n_levels=1, n_coefficients=4, use_interval_voxel=True,
        training_config=config['training'], device=device)
    pipeline.area_voxel_config[1] = copy.deepcopy(config['area1'])
    pipeline.split_info = split
    pipeline.grade_data = split.get('grade_data')
    pipeline.interface_metadata = copy.deepcopy(split.get('preprocessing', {}).get('interface', {}))
    grid = pipeline._make_grid_spec(train, tuple(decision['effective_voxel_size_m']),
        int(decision['effective_estimate']['pad_to']), tuple(decision['x_range']), tuple(decision['y_range']),
        voxel_decision=decision, vertical_reference_df=area)
    print('Rebuilding original train-only feature schema and implicit prior; no optimizer', flush=True)
    train_geo, _, train_meta = pipeline._build_split_grid(train, grid, hole_reference_df=train,
                                                        grade_data=pipeline.grade_data)
    names = metadata['all_channel_names']
    train_geo, train_meta = pipeline._align_grid_to_schema(train_geo, train_meta, names)
    boost = 1.
    for name in ('redox_index', 'redox_oxidized', 'redox_reduced'):
        if name in train_meta['name_to_idx']:
            boost += max(0., float(train_geo[train_meta['name_to_idx'][name]].mean()))
            break
    direction = PROVENANCE_CONFIG.get(1, {'direction': (0., -1.)})['direction']
    state = checkpoint['model_state_dict']
    model = ASPNN(len(names), base_channels=int(state['geo_encoder.stem.0.weight'].shape[0]),
                  n_levels=1, n_coefficients=int(state['spatial_coord_encoder.2.weight'].shape[0]) - 1,
                  voxel_spacing=train_meta['spacing'])
    model.load_state_dict(state, strict=True)
    model._direction_prior = torch.tensor([[direction[0] * boost, direction[1] * boost, 0.]],
                                          dtype=torch.float32, device=device)
    predictor = FrozenVoxelPredictor(model, metadata, device)
    train_keys = {(1, str(hole).strip().casefold()) for hole in train.hole_id.unique()}
    priors = pipeline._select_grade_intersections(pipeline.grade_data['intersections'], 1, train_keys)
    samples = {}
    for split_name in ('validation', 'test'):
        heldout = area[area.saved_split.eq(split_name)].copy()
        geo, truth, meta = pipeline._build_split_grid(heldout, grid,
            thickness_quantiles=train_meta['thickness_eval']['quantiles'], hole_reference_df=train,
            grade_data=pipeline.grade_data, grade_prior_intersections=priors, include_block_targets=False)
        geo, meta = pipeline._align_grid_to_schema(geo, meta, names)
        with np.load(run / 'independent/area1/asppn_voxel_semantics.npz') as artifact:
            for axis in ('x_coords', 'y_coords', 'z_coords'):
                if not np.allclose(meta[axis], artifact[axis], rtol=0, atol=1e-6):
                    raise ValueError('Recovered heldout grid axes differ from archived independent grid')
        truth = np.asarray(meta.get('target_raw_any_overlap', truth))
        selected, source = build_classification_evaluation_mask(truth, voxel_meta=meta, split_name=split_name)
        print('Frozen {} inference on original grid; observed candidate count={}'.format(split_name, int(selected.sum())), flush=True)
        probability = np.asarray(predictor.predict_grid(geo, voxel_meta=meta))
        selected &= np.isfinite(truth) & np.isfinite(probability)
        samples[split_name] = {'truth': truth[selected], 'probability': probability[selected],
                               'indices_zyx': np.argwhere(selected), 'mask_source': source}
    for name, values in model.state_dict().items():
        if not torch.equal(values.detach().cpu(), state[name]):
            raise RuntimeError('Frozen inference changed checkpoint model state')
    return samples


def compare(run, sensitivity, output, device='cuda'):
    run, sensitivity, output = Path(run).resolve(), Path(sensitivity).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; original evaluation remains read-only')
    status = json.loads((run / 'run_status.json').read_text(encoding='utf-8'))
    if status['status'] != 'complete' or status.get('smoke_only'):
        raise ValueError('Completed formal run required')
    workbook = Path(status['workbook']['path'])
    if fingerprint(workbook)['sha256'] != status['workbook']['sha256']:
        raise ValueError('Original workbook hash changed')
    paths = [workbook, run / 'configuration.json', run / 'run_status.json',
             run / 'checkpoints/model_area1/best_model_voxel.pt',
             run / 'independent/area1/hole_split_assignment.csv',
             run / 'independent/area1/voxel_metrics_heldout.json', sensitivity]
    inputs = [fingerprint(path) for path in paths]
    resources = json.loads(sensitivity.read_text(encoding='utf-8'))
    for item in resources['inputs']:
        if fingerprint(item['path'])['sha256'] != item['sha256']:
            raise ValueError('Resource sensitivity input changed')
    reference = json.loads(paths[5].read_text(encoding='utf-8'))
    samples = recover_samples(run, workbook, device)
    reports = {}
    for split_name, sample in samples.items():
        reports[split_name] = heldout_split_report(sample['truth'], sample['probability'], THRESHOLDS, split_name)
        reconcile_reference(reports[split_name], reference[split_name])
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Source artifacts changed during recovery')
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for split_name, report in reports.items():
        sample = samples[split_name]
        np.savez_compressed(output / (split_name + '_observed_predictions.npz'),
                            **{key: sample[key] for key in ('truth', 'probability', 'indices_zyx')})
        draw_matrices(report, output / (split_name + '_confusion_thresholds.png'))
        frozen = dict(report, thresholds={'frozen_independent_p600': report['thresholds']['frozen_independent_p600']})
        draw_matrices(frozen, output / (split_name + '_confusion_frozen_p060.png'))
        for name, record in report['thresholds'].items():
            rows.append(dict(split=split_name, scenario=name, n=report['n'], positives=report['positives'],
                             **{key: value for key, value in record.items() if key != 'confusion_matrix'}))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'independent_threshold_metrics.csv', index=False, encoding='utf-8-sig')
    resource_rows = [row for row in resources['scenarios'] if row['threshold'] in (.8, .82, .83)]
    with pd.ExcelWriter(output / 'threshold_comparison.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='independent_metrics', index=False)
        pd.DataFrame(resource_rows).to_excel(writer, sheet_name='production_resource_scenarios', index=False)
    report = {'status': 'complete', 'reports': reports, 'production_resource_scenarios': resource_rows,
              'inputs': inputs, 'input_hashes_unchanged': True, 'training_performed': False,
              'original_p060_metrics_reproduced': True, 'production_policy_changed': False,
              'test_threshold_selection_performed': False, 'geology_clipping_applied_to_test': False,
              'unknown_voxels_counted_as_negative': False,
              'score_diagnostics': {name: {'min': float(sample['probability'].min()),
                                          'max': float(sample['probability'].max()),
                                          'mask_source': sample['mask_source']}
                                    for name, sample in samples.items()},
              'recovery': 'frozen_best_checkpoint_original_split_features_no_optimizer',
              'cautions': ['Resource quantities use production-conditioned fields, not independent test predictions.',
                           'User-requested production thresholds are post-hoc diagnostics, not preregistered evaluation.',
                           'Frozen independent P0.60 remains the primary evaluation, regardless of visual appearance.']}
    (output / 'threshold_comparison.json').write_text(json.dumps(clean_json(report), indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    print(table.to_string(index=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Recover frozen heldout predictions and compare fixed thresholds without training')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--sensitivity', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    compare(args.run, args.sensitivity, args.output, args.device)


if __name__ == '__main__':
    main()
