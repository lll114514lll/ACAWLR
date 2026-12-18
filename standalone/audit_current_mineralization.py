import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_mineralization
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.visual.resource_summary import calculate_resource_summary, occupancy_threshold
from ACAWLR.visual.sample_population import plot_support_prediction_counts
from ACAWLR.voxel_output_contract import masked_max_projection, output_domains
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG, ORE_DENSITY_T_M3


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path.resolve()), 'sha256': digest.hexdigest(),
            'mtime_ns': path.stat().st_mtime_ns}


def audit(area, directory, workbook, output):
    output.mkdir(parents=True, exist_ok=False)
    excel = directory / 'voxel_predictions.xlsx'
    mask_path = directory / 'gempy_stratiform_geo_mask.npz'
    projection_path = directory / 'geology_projection_values.xlsx'
    inputs = [fingerprint(path) for path in (excel, mask_path, workbook, projection_path)]
    volume = load_area_volume_from_excel(area, excel)
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    with np.load(mask_path) as artifact:
        geology = artifact['geo_mask'].astype(bool)
        for axis in ('x_coords', 'y_coords', 'z_coords'):
            if not np.allclose(artifact[axis], meta[axis], rtol=0, atol=1e-6):
                raise ValueError('Current geology mask and Excel coordinates do not match')
    if geology.shape != probability.shape:
        raise ValueError('Current geology mask and Excel shapes do not match')
    domains = output_domains(probability, meta, geology)
    policy = (AREA_VOXEL_CONFIG.get(area) or {}).get('resource_policy') or {}
    expansion = int(policy.get('lateral_expansion_cells', 0))
    expanded = binary_dilation(geology, structure=np.ones((1, 2 * expansion + 1,
                                2 * expansion + 1), dtype=bool)) if expansion else geology
    resource_domain = expanded & domains['prediction']
    target_fraction = policy.get('target_space_fraction')
    policy_threshold = (occupancy_threshold(probability, resource_domain, target_fraction)
                        if target_fraction is not None else float(policy.get('threshold', .6)))
    grade = volume.get('predicted_conditional_grade_pct')
    rows = []
    for name, domain in (('full_inference', domains['prediction']),
                         ('source_geology', domains['geology']),
                         ('expanded_geology_resource', resource_domain)):
        for threshold in sorted({.5, .6, policy_threshold}):
            row, _ = calculate_resource_summary(probability, meta, domain, grade, area=area,
                                                 threshold=threshold,
                                                 density_t_m3=ORE_DENSITY_T_M3)
            row['comparison_domain'] = name
            row['probability_source'] = 'current_excel_raw_unchanged'
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / 'domain_resource_comparison.csv', index=False,
                              encoding='utf-8-sig')
    observed = meta.get('classification_observation_mask')
    target = volume.get('target_raw_any_overlap', volume.get('target_observed_raw'))
    if observed is None or target is None:
        raise ValueError('Current Excel lacks explicit classification observations/targets')
    population = plot_support_prediction_counts(target, probability, observed,
                                                  domains['support'], output)
    intervals, _ = load_drillhole_frames(workbook)
    controls = intervals[pd.to_numeric(intervals['mining_area'], errors='coerce').eq(area)]
    controls = controls[['hole_id', 'x', 'y']].drop_duplicates('hole_id').sort_values('x')
    evidence = rasterize_sheet1_mineralization(intervals, meta, area)
    source_positive = evidence['mask']
    projection_frame = pd.read_excel(projection_path)
    mapped = projection_frame.pivot(index='y', columns='x', values='geology_max_probability')
    mapped = mapped.reindex(index=meta['y_coords'], columns=meta['x_coords']).to_numpy(float)
    hole_rows = []
    for hole in controls.itertuples(index=False):
        column = int(np.abs(meta['x_coords'] - hole.x).argmin())
        row_index = int(np.abs(meta['y_coords'] - hole.y).argmin())
        positive = source_positive[:, row_index, column]
        raw_values = probability[:, row_index, column]
        train_observed = np.asarray(observed, dtype=bool)[:, row_index, column]
        hole_rows.append({'hole_id': hole.hole_id, 'x': hole.x, 'y': hole.y,
                         'source_positive_voxels': int(positive.sum()),
                         'source_positive_outside_geology': int((positive & ~geology[:, row_index, column]).sum()),
                         'raw_column_max_probability': float(np.nanmax(raw_values)),
                         'raw_source_positive_max_probability': float(np.nanmax(raw_values[positive])) if positive.any() else None,
                         'mapped_column_max_probability': float(mapped[row_index, column]),
                         'train_observed_voxels': int(train_observed.sum()),
                         'train_positive_voxels': int((train_observed & (target[:, row_index, column] > .5)).sum())})
    pd.DataFrame(hole_rows).to_csv(output / 'hole_mineralization_audit.csv', index=False,
                                  encoding='utf-8-sig')
    snapshot = directory / 'current_interpretation_masks.npz'
    snapshot_audit = None
    if snapshot.exists():
        with np.load(snapshot) as old:
            current_body = old['effective_geo_mask'].astype(bool) & domains['prediction'] & (probability >= .6)
            saved_body = old['body_mask'].astype(bool)
            snapshot_audit = {'path': str(snapshot), 'saved_body_voxels': int(saved_body.sum()),
                              'current_raw_same_mask_p60_voxels': int(current_body.sum()),
                              'changed_body_voxels': int((saved_body ^ current_body).sum()),
                              'matches_current_probability': bool(np.array_equal(saved_body, current_body)),
                              'role': 'historical_snapshot_not_current_prediction_output'}
    if inputs != [fingerprint(path) for path in (excel, mask_path, workbook, projection_path)]:
        raise RuntimeError('Audit inputs changed during execution; rerun on stable inputs')
    report = {'area': area, 'inputs': inputs,
              'probabilities_modified': False, 'labels_modified': False,
              'training_performed': False, 'population': population,
              'geology_voxels': int(geology.sum()),
              'source_positive_voxels': int(source_positive.sum()),
              'source_positive_outside_geology': int((source_positive & ~geology).sum()),
              'resource_policy': policy, 'policy_threshold': policy_threshold,
              'resource_domain_voxels': int(resource_domain.sum()),
              'western_holes': hole_rows[:7], 'historical_snapshot': snapshot_audit,
              'resource_comparison': rows,
              'interpretation': 'Unknown support is not observed negative; smaller domains cannot increase fixed-field metal. Changing predictions, grade, or thresholds changes the comparison.'}
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    figure, axes = plt.subplots(3, 1, figsize=(14, 10), layout='constrained')
    dx, dy = meta['spacing'][:2]
    extent = (meta['x_coords'][0] - dx / 2, meta['x_coords'][-1] + dx / 2,
              meta['y_coords'][0] - dy / 2, meta['y_coords'][-1] + dy / 2)
    projections = (('Current source geology footprint (not model probability)',
                    np.where(geology.any(axis=0), 1., np.nan)),
                   ('Current raw model Z-max (no probability promotion)',
                    masked_max_projection(probability, domains['prediction'])),
                   ('Current published soft-layer Z-max', mapped))
    for axis, (title, values) in zip(axes, projections):
        image = axis.imshow(np.ma.masked_invalid(values), origin='lower', extent=extent,
                            cmap='YlOrRd', vmin=0, vmax=1, aspect='equal')
        axis.scatter(controls.x, controls.y, facecolors='none', edgecolors='black', s=24)
        for hole in controls.head(4).itertuples(index=False):
            axis.annotate(str(hole.hole_id), (hole.x, hole.y), xytext=(4, 5),
                          textcoords='offset points', fontsize=8)
        axis.set_title(title)
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        figure.colorbar(image, ax=axis, fraction=.025)
    figure.savefig(output / 'western_domain_comparison.png', dpi=160)
    plt.close(figure)
    print(json.dumps({'output': str(output), 'policy_threshold': policy_threshold,
                      'western_holes': hole_rows[:4], 'snapshot': snapshot_audit}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description='Audit current mineralization without changing predictions')
    parser.add_argument('--area', type=int, default=1)
    parser.add_argument('--directory', type=Path, default=Path('ACAWLR/figure/voxel/area1'))
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.area, args.directory, args.workbook, args.output)


if __name__ == '__main__':
    main()
