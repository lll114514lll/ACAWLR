import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.mask_policy import resolve_interpretation_mask_policy
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.audit_current_mineralization import fingerprint
from ACAWLR.visual.style import apply_acawlr_style, get_probability_cmap
from ACAWLR.voxel_output_contract import interpretation_domains, masked_max_projection, output_domains


def map_fields(probability, meta, geology, controls):
    probability = np.asarray(probability)
    geology = np.asarray(geology, dtype=bool)
    columns = np.zeros(probability.shape[1:], dtype=bool)
    for point in controls.itertuples(index=False):
        column = int(np.abs(meta['x_coords'] - point.x).argmin())
        row = int(np.abs(meta['y_coords'] - point.y).argmin())
        if (abs(meta['x_coords'][column] - point.x) <= meta['spacing'][0] / 2 + 1e-6 and
                abs(meta['y_coords'][row] - point.y) <= meta['spacing'][1] / 2 + 1e-6):
            columns[row, column] = True
    policy = resolve_interpretation_mask_policy(meta['area_id'], meta)
    production = interpretation_domains(probability, meta, geology,
                                          policy['boundary_m'], columns)['geology']
    independent = output_domains(probability, meta)['prediction']
    return {'production_domain': production, 'independent_domain': independent,
            'production_projection': masked_max_projection(probability, production),
            'independent_projection': masked_max_projection(probability, independent)}


def test_metrics(report):
    test = report['test']
    metrics = test['thresholds']['production']
    matrix = np.asarray(metrics['confusion_matrix'], dtype=int)
    if matrix.shape != (2, 2) or (matrix < 0).any() or int(matrix.sum()) != test['n']:
        raise ValueError('Frozen independent test matrix does not match sample count')
    return test, metrics, matrix


def render(area, directory, workbook, output, production_directory=None):
    output.mkdir(parents=True, exist_ok=False)
    excel = directory / 'voxel_predictions.xlsx'
    geometry_path = directory / 'gempy_stratiform_geo_mask.npz'
    report_path = directory / 'voxel_metrics_heldout.json'
    split_paths = {split: directory / ('asppn_redox_classification_' + split + '.npz')
                   for split in ('train', 'validation', 'test')}
    input_paths = [excel, geometry_path, report_path, workbook, *split_paths.values()]
    assignment_path = directory / 'hole_split_assignment.csv'
    if assignment_path.is_file():
        input_paths.append(assignment_path)
    if production_directory is not None:
        production_excel = production_directory / 'voxel_predictions.xlsx'
        production_geometry = production_directory / 'gempy_stratiform_geo_mask.npz'
        input_paths.extend([production_excel, production_geometry])
    inputs = [fingerprint(path) for path in input_paths]
    volume = load_area_volume_from_excel(area, excel)
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    with np.load(geometry_path) as data:
        geometry = data['geo_mask'].astype(bool)
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            if not np.allclose(meta[axis], data[axis], rtol=0, atol=1e-6):
                raise ValueError('Source geometry and prediction coordinates differ')
    report = json.loads(report_path.read_text(encoding='utf-8'))
    test, metrics, matrix = test_metrics(report)
    intervals, _ = load_drillhole_frames(workbook)
    source = intervals[pd.to_numeric(intervals['mining_area'], errors='coerce').eq(area)]
    controls = source[['hole_id', 'x', 'y']].drop_duplicates('hole_id').sort_values('x').copy()
    positive_ids = set(source.loc[pd.to_numeric(source['mineralized'], errors='coerce').gt(0), 'hole_id'])
    controls['observed_mineralized'] = controls.hole_id.isin(positive_ids)
    controls['split'] = 'unassigned'
    for split, path in split_paths.items():
        with np.load(path) as data:
            footprint = data['observed_mask'].astype(bool).any(axis=0)
            for axis in ('x_coords', 'y_coords', 'z_coords'):
                if not np.allclose(data[axis], meta[axis], rtol=0, atol=1e-6):
                    raise ValueError('Split-location artifact and prediction coordinates differ')
        for index, point in controls.iterrows():
            column = int(np.abs(meta['x_coords'] - point.x).argmin())
            row = int(np.abs(meta['y_coords'] - point.y).argmin())
            if footprint[row, column]:
                if controls.at[index, 'split'] != 'unassigned':
                    raise ValueError('Hole belongs to overlapping split-location footprints')
                controls.at[index, 'split'] = split
    if assignment_path.is_file():
        assignment = pd.read_csv(assignment_path)
        if (assignment.hole_id.duplicated().any() or
                not assignment['split'].isin(['train', 'validation', 'test']).all() or
                set(assignment.hole_id) != set(controls.hole_id)):
            raise ValueError('Explicit hole split assignment must uniquely cover all source holes')
        controls['split'] = controls.hole_id.map(assignment.set_index('hole_id')['split'])
    fields = map_fields(probability, meta, geometry, controls)
    production_probability_source = 'current_excel_raw_without_posthoc_soft_multiplier'
    if production_directory is not None:
        production_volume = load_area_volume_from_excel(area, production_excel)
        production_probability = production_volume['probability_raw']
        production_meta = production_volume['voxel_meta']
        with np.load(production_geometry) as data:
            production_mask = data['geo_mask'].astype(bool)
            for axis in ('x_coords', 'y_coords', 'z_coords'):
                if (not np.allclose(meta[axis], production_meta[axis], rtol=0, atol=1e-6) or
                        not np.allclose(meta[axis], data[axis], rtol=0, atol=1e-6)):
                    raise ValueError('Production and independent grids must have identical axes')
        production_fields = map_fields(production_probability, production_meta,
                                         production_mask, controls)
        fields['production_domain'] = production_fields['production_domain']
        fields['production_projection'] = production_fields['production_projection']
        production_probability_source = 'frozen_checkpoint_full_source_production_input_no_posthoc_multiplier'
    observed = rasterize_sheet1_mineralization(intervals, meta, area)['mask']
    controls.to_csv(output / 'hole_source_and_split.csv', index=False, encoding='utf-8-sig')
    x_grid, y_grid = np.meshgrid(meta['x_coords'], meta['y_coords'])
    pd.DataFrame({'x': x_grid.ravel(), 'y': y_grid.ravel(),
                  'production_raw_zmax': fields['production_projection'].ravel(),
                  'independent_raw_zmax': fields['independent_projection'].ravel(),
                  'production_geometry_present': fields['production_domain'].any(axis=0).ravel(),
                  'source_observed_positive_column': observed.any(axis=0).ravel()}).to_csv(
                      output / 'map_values.csv', index=False, encoding='utf-8-sig')
    apply_acawlr_style()
    dx, dy = meta['spacing'][:2]
    extent = (meta['x_coords'][0] - dx / 2, meta['x_coords'][-1] + dx / 2,
              meta['y_coords'][0] - dy / 2, meta['y_coords'][-1] + dy / 2)

    def draw_map(axis, values, title):
        image = axis.imshow(np.ma.masked_invalid(values), origin='lower', extent=extent,
                            cmap=get_probability_cmap(), vmin=0, vmax=1, aspect='equal')
        axis.set_title(title)
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        axis.ticklabel_format(style='plain', axis='both', useOffset=False)
        axis.set_facecolor('#e5e7eb')
        return image

    figure, axes = plt.subplots(2, 1, figsize=(14, 10), layout='constrained')
    image = draw_map(axes[0], fields['production_projection'],
                     'Area {} | Production interpretation: all-source geology + unchanged raw model'.format(area))
    for positive, marker, color, label in ((True, '*', '#006c9c', 'Observed mineralization'),
                                           (False, 'o', '#111827', 'No positive Sheet1 interval')):
        group = controls[controls.observed_mineralized.eq(positive)]
        axes[0].scatter(group.x, group.y, marker=marker, facecolors='none', edgecolors=color,
                         s=70 if positive else 30, linewidths=1.2, label=label)
    for point in controls.head(4).itertuples(index=False):
        axes[0].annotate(str(point.hole_id), (point.x, point.y), xytext=(4, 5),
                          textcoords='offset points', fontsize=8)
    axes[0].legend(loc='lower left', fontsize=9)
    figure.colorbar(image, ax=axes[0], label='Raw model probability (no 0.6 mapping multiplier)', fraction=.025)
    thickness = fields['production_domain'].sum(axis=0) * meta['spacing'][2]
    thickness_image = draw_map(axes[1], np.where(thickness > 0, thickness, np.nan),
                               'Observation-conditioned interpreted thickness, not proven ore thickness')
    thickness_image.set_clim(0, float(thickness.max()))
    figure.colorbar(thickness_image, ax=axes[1], label='Interpreted band thickness (m)', fraction=.025)
    axes[1].scatter(controls.x, controls.y, facecolors='none', edgecolors='black', s=25)
    figure.supxlabel('No retraining; no probability promotion; source observations are a separate layer. Not independent validation.', fontsize=10)
    figure.savefig(output / 'area{}_production_interpretation.png'.format(area), dpi=180, bbox_inches='tight')
    plt.close(figure)

    figure = plt.figure(figsize=(14, 10), layout='constrained')
    layout = figure.add_gridspec(2, 2, height_ratios=[1.25, 1.])
    axis = figure.add_subplot(layout[0, :])
    image = draw_map(axis, fields['independent_projection'],
                     'Area {} | Raw inference overview + independent test-hole locations'.format(area))
    for split, marker, color in (('train', '.', '#222222'), ('validation', '^', '#18855d'),
                                 ('test', 's', '#0078b8')):
        group = controls[controls.split.eq(split)]
        axis.scatter(group.x, group.y, marker=marker, facecolors='none' if split != 'train' else color,
                       edgecolors=color, s=50 if split != 'train' else 12, label=split)
    axis.legend(loc='lower left', fontsize=9)
    figure.colorbar(image, ax=axis, label='Raw probability; no all-source geology clip', fraction=.025)
    matrix_axis = figure.add_subplot(layout[1, 0])
    matrix_axis.imshow(matrix, cmap='Blues')
    for row in range(2):
        for column in range(2):
            matrix_axis.text(column, row, str(matrix[row, column]), ha='center', va='center',
                              fontsize=20, color='white' if matrix[row, column] > matrix.max() / 2 else 'black')
    matrix_axis.set_xticks([0, 1], ['Predicted non-mineralized', 'Predicted mineralized'])
    matrix_axis.set_yticks([0, 1], ['Non-mineralized', 'Mineralized'], fontsize=10)
    matrix_axis.set_ylabel('Observed class')
    matrix_axis.set_title('Frozen test observations | threshold={:.2f}'.format(metrics['threshold']))
    text_axis = figure.add_subplot(layout[1, 1])
    text_axis.axis('off')
    text = ['Frozen independent mineralization test report',
            'Observed voxels: {} | positive: {}'.format(test['n'], test['positives']),
            'ROC-AUC: {:.4f} | AP: {:.4f}'.format(test['roc_auc'], test['average_precision']),
            'Accuracy: {:.2%} | all-negative: {:.2%}'.format(metrics['accuracy'], 1 - test['positives'] / test['n']),
            'Balanced accuracy: {:.2%}'.format(metrics['balanced_accuracy']),
            'Precision: {:.2%} | recall: {:.2%}'.format(metrics['precision'], metrics['recall']),
            'F1: {:.4f} | MCC: {:.4f}'.format(metrics['f1'], metrics['mcc']), '',
            'Metrics copied unchanged from held-out test report.',
            'Map Z-max is NOT voxelwise test accuracy.',
            'Split-location files supply locations only, not redox scores.',
            'No geometry forcing, no test-threshold optimization.',
            'No recalculation from production interpretation.']
    text_axis.text(0, .97, chr(10).join(text), va='top', fontsize=12, linespacing=1.6)
    figure.savefig(output / 'area{}_independent_test_evaluation.png'.format(area), dpi=180, bbox_inches='tight')
    plt.close(figure)
    if inputs != [fingerprint(path) for path in input_paths]:
        raise RuntimeError('Inputs changed during rendering; rerun on frozen artifacts')
    manifest = {'area': area, 'inputs': inputs, 'training_performed': False,
                'probabilities_modified': False, 'labels_modified': False,
                'production_role': 'all_source_observation_conditioned_interpretation_not_new_model_fit',
                'production_probability': production_probability_source,
                'evaluation_role': 'frozen_existing_test_metrics_without_all_source_geometry',
                'evaluation_metrics_recomputed': False, 'test_report': test,
                'production_domain_voxels': int(fields['production_domain'].sum()),
                'source_positive_voxels': int(observed.sum()),
                'source_positive_outside_production': int((observed & ~fields['production_domain']).sum()),
                'split_hole_counts': controls.split.value_counts().to_dict(),
                'soft_mapping_formula': 'p_soft = p_raw * (floor + (1-floor) * affinity)',
                'existing_mapping_floor': .6, 'new_maps_apply_mapping_multiplier': False,
                'training_prior_not_undone': True,
                'resource_quantities_recomputed': False}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: value for key, value in manifest.items() if key not in ('inputs', 'test_report')}, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Render separate production interpretation and frozen test figures without retraining')
    parser.add_argument('--area', type=int, default=1)
    parser.add_argument('--directory', type=Path, default=Path('ACAWLR/figure/voxel/area1'))
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--production-directory', type=Path)
    args = parser.parse_args()
    render(args.area, args.directory, args.workbook, args.output, args.production_directory)


if __name__ == '__main__':
    main()
