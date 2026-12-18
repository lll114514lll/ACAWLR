import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.compare_heldout_thresholds import THRESHOLDS, draw_matrices, reconcile_reference
from ACAWLR.standalone.recompute_production_resources import clean_json, fingerprint
from ACAWLR.visual.threshold_reporting import heldout_split_report
from ACAWLR.voxel_prediction_support import build_classification_evaluation_mask


def train_samples(volume):
    meta = volume['voxel_meta']
    if meta.get('classification_eval_mask') is None and meta.get('classification_observation_mask') is None:
        raise ValueError('Explicit classification observation/evaluation mask required; unknown is not negative')
    truth = meta.get('target_raw_any_overlap', meta.get('target_observed_raw'))
    if truth is None:
        raise ValueError('Saved observed mineralization target required')
    truth, probability = np.asarray(truth), np.asarray(volume['probability_raw'])
    if truth.shape != probability.shape:
        raise ValueError('Training target and probability shape mismatch')
    selected, source = build_classification_evaluation_mask(truth, voxel_meta=meta, split_name='train')
    if not np.isfinite(truth[selected]).all() or not np.isfinite(probability[selected]).all():
        raise ValueError('Nonfinite observed training labels or predictions')
    return {'truth': truth[selected], 'probability': probability[selected],
            'indices_zyx': np.argwhere(selected), 'mask_source': source}


def pool_samples(samples):
    records = []
    for split_name in ('train', 'validation', 'test'):
        sample = samples[split_name]
        report = heldout_split_report(sample['truth'], sample['probability'], THRESHOLDS, split_name)
        indices = np.asarray(sample['indices_zyx'])
        if indices.shape != (report['n'], 3) or not np.isfinite(indices).all() or (indices < 0).any():
            raise ValueError('Valid ZYX index per observed sample required')
        if not np.equal(indices, np.floor(indices)).all() or np.unique(indices, axis=0).shape[0] != report['n']:
            raise ValueError('Voxel indices must be integers and unique within each split')
        records.append(pd.DataFrame({'split': split_name, 'truth': sample['truth'],
            'probability': sample['probability'], 'z_index': indices[:, 0].astype(int),
            'y_index': indices[:, 1].astype(int), 'x_index': indices[:, 2].astype(int)}))
    table = pd.concat(records, ignore_index=True)
    report = heldout_split_report(table.truth, table.probability, THRESHOLDS, 'all_samples: train + validation + test')
    report['evaluation_role'] = 'pooled_descriptive_including_training'
    unique = table.drop_duplicates(['z_index', 'y_index', 'x_index'])
    report['coordinate_audit'] = {'split_sample_count': len(table), 'unique_grid_positions': len(unique),
        'cross_split_repeated_position_samples': len(table) - len(unique),
        'unit': 'split_specific_observed_voxel_sample',
        'deduplication_applied': False,
        'reason': 'Predictions use split-specific input contexts; pooled samples are not a single production grid.'}
    return report, table


def compare(run, heldout, output):
    run, heldout, output = Path(run).resolve(), Path(heldout).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; existing independent evaluation is read-only')
    independent = run / 'independent/area1'
    paths = [independent / 'voxel_predictions.xlsx', independent / 'asppn_probability_inference_raw.npz',
             independent / 'voxel_metrics_heldout.json', run / 'checkpoints/model_area1/best_model_voxel.pt',
             heldout / 'threshold_comparison.json', heldout / 'validation_observed_predictions.npz',
             heldout / 'test_observed_predictions.npz']
    inputs = [fingerprint(path) for path in paths]
    prior = json.loads(paths[4].read_text(encoding='utf-8'))
    if not prior.get('original_p060_metrics_reproduced') or Path(prior['inputs'][1]['path']).parent != run:
        raise ValueError('Verified heldout recovery from the SAME original run required')
    for item in prior['inputs']:
        if fingerprint(item['path'])['sha256'] != item['sha256']:
            raise ValueError('Source changed since heldout recovery')
    print('Loading saved training Excel once; no training or inference', flush=True)
    volume = load_area_volume_from_excel(1, paths[0])
    with np.load(paths[1]) as raw:
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            if not np.allclose(volume['voxel_meta'][axis], raw[axis], rtol=0, atol=1e-6):
                raise ValueError('Training Excel and archived raw probability grid differ')
        if not np.allclose(volume['probability_raw'], raw['probability_raw'], rtol=0, atol=1e-7, equal_nan=True):
            raise ValueError('Training Excel scores differ from archived raw inference')
    samples = {'train': train_samples(volume)}
    counts = torch.load(paths[3], map_location='cpu', weights_only=False)['artifact_metadata']['classification_mask_counts']
    if (len(samples['train']['truth']) != counts['classification_eval_count']
            or int(samples['train']['truth'].sum()) != counts['observed_positive']):
        raise ValueError('Training observed sample counts differ from original checkpoint')
    reference = json.loads(paths[2].read_text(encoding='utf-8'))
    for split_name, path in zip(('validation', 'test'), paths[5:]):
        with np.load(path) as saved:
            samples[split_name] = {key: saved[key] for key in ('truth', 'probability', 'indices_zyx')}
        sample = samples[split_name]
        reconcile_reference(heldout_split_report(sample['truth'], sample['probability'], THRESHOLDS, split_name),
                            reference[split_name])
    pooled, sample_table = pool_samples(samples)
    split_reports = {name: heldout_split_report(sample['truth'], sample['probability'], THRESHOLDS, name)
                     for name, sample in samples.items()}
    rows = []
    for name, report in dict(split_reports, all_samples=pooled).items():
        for scenario, record in report['thresholds'].items():
            rows.append({'population': name, 'scenario': scenario, 'n': report['n'], 'positives': report['positives'],
                         **{key: value for key, value in record.items() if key != 'confusion_matrix'}})
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Inputs changed while calculating pooled metrics')
    output.mkdir(parents=True, exist_ok=False)
    draw_matrices(pooled, output / 'all_samples_confusion_thresholds.png')
    for name, record in pooled['thresholds'].items():
        draw_matrices(dict(pooled, thresholds={name: record}),
                      output / 'all_samples_confusion_p{:03d}.png'.format(round(record['threshold'] * 1000)))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'all_sample_threshold_metrics.csv', index=False, encoding='utf-8-sig')
    sample_table.to_csv(output / 'all_observed_samples.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'all_sample_threshold_comparison.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='metrics_by_population', index=False)
        sample_table.to_excel(writer, sheet_name='observed_samples', index=False)
    report = {'status': 'complete', 'source_run': str(run), 'all_samples': pooled, 'by_split': split_reports,
              'inputs': inputs, 'input_hashes_unchanged': True, 'training_performed': False,
              'new_inference_performed': False, 'independent_test_metrics_unchanged': True,
              'geology_clipping_applied': False, 'unknown_voxels_counted_as_negative': False,
              'threshold_selection_performed': False, 'production_policy_changed': False,
              'cautions': ['Pooled metrics include training observations; not independent generalization.',
                           'Counts are observed voxel samples, not intervals or every inference voxel.',
                           'Split-specific input contexts are retained; this is not all-source production evaluation.']}
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Inputs changed during export')
    (output / 'all_sample_comparison.json').write_text(
        json.dumps(clean_json(report), indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    print(table[table.population.eq('all_samples')].to_string(index=False), flush=True)
    print(json.dumps(pooled['coordinate_audit'], indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Descriptive train + validation + test observed-voxel confusion matrices')
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--heldout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, args.heldout, args.output)


if __name__ == '__main__':
    main()
