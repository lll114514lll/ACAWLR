"""Refresh classified projection markers and threshold diagnostics from exported Excel."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.geology_products import plot_geology_projection
from ACAWLR.geo_modeling.rebuild_uranium_outputs import rebuild_uranium_outputs
from ACAWLR.geo_modeling.stratiform_mask import GEO_MASK_ARTIFACT, load_geo_mask_for
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.hole_classification import attach_hole_classes, load_sheet9_hole_classification
from ACAWLR.utils import ProspectMetrics
from ACAWLR.visual import metrics_viz
from ACAWLR.visual.lithology_mapper import draw_constant_thickness_map
from ACAWLR.visual.prospect_mapper import plot_depth_slices
from ACAWLR.visual.threshold_reporting import threshold_comparison, voxel_sample_audit
from ACAWLR.voxel_prediction_config import REPORT_FROZEN_THRESHOLD
from ACAWLR.voxel_prediction_support import build_classification_evaluation_mask
from ACAWLR.voxel_output_contract import interpretation_domains


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def excel_grid(path, column):
    table = pd.read_excel(path)
    return table.pivot(index='y', columns='x', values=column).sort_index().sort_index(axis=1)


def refresh_metrics(volume, directory, backup):
    path = directory / 'voxel_metrics.json'
    previous = json.loads(path.read_text(encoding='utf-8'))
    if previous.get('split') != 'train':
        raise ValueError('Excel refresh cannot infer held-out split membership; expected split=train')
    threshold = float(REPORT_FROZEN_THRESHOLD)
    target = volume['target_raw_any_overlap']
    probabilities = volume['probability_raw']
    mask, mask_source = build_classification_evaluation_mask(
        target, voxel_meta=volume['voxel_meta'], split_name='train')
    mask &= np.isfinite(target) & np.isfinite(probabilities)
    targets, predictions = target[mask], probabilities[mask]
    sample_audit = voxel_sample_audit(target, probabilities, volume['voxel_meta'], mask)
    sample_audit['source_excel'] = volume['path']
    sample_audit['source_sheet'] = volume['sheet_name']
    for name in ('voxel_sample_audit.json', 'voxel_sample_counts_by_hole.csv',
                 'voxel_excluded_observations.csv'):
        backup(directory / name)
    (directory / 'voxel_sample_audit.json').write_text(
        json.dumps(sample_audit, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame(sample_audit.get('per_hole', [])).to_csv(
        directory / 'voxel_sample_counts_by_hole.csv', index=False, encoding='utf-8-sig')
    observation_value = volume['voxel_meta'].get('classification_eval_mask')
    if observation_value is None:
        observation_value = volume['classification_observation_mask']
    depth_indices, row_indices, column_indices = np.where(
        np.asarray(observation_value, dtype=bool) & ~mask)
    pd.DataFrame(dict(x=volume['voxel_meta']['x_coords'][column_indices],
                      y=volume['voxel_meta']['y_coords'][row_indices],
                      z=volume['voxel_meta']['z_coords'][depth_indices],
                      target=target[depth_indices, row_indices, column_indices],
                      probability_raw=probabilities[depth_indices, row_indices, column_indices],
                      valid_mask=volume['valid_mask'][depth_indices, row_indices, column_indices])).to_csv(
        directory / 'voxel_excluded_observations.csv', index=False, encoding='utf-8-sig')
    metrics = ProspectMetrics(targets, predictions, threshold=threshold, mode='binary')
    for name in ('voxel_metrics.json', 'voxel_threshold_comparison.json',
                 'voxel_roc_pr_curve.png', 'voxel_confusion_matrix.png',
                 'voxel_prediction_distribution.png', 'voxel_threshold_analysis.png'):
        backup(directory / name)
    curve_auc, curve_ap = metrics_viz.plot_roc_pr_curve(
        targets, predictions, save_dir=str(directory), prefix='voxel_')
    metrics_viz.plot_confusion_matrix(targets, predictions, threshold=threshold,
                                     save_dir=str(directory), prefix='voxel_', sample_split='train')
    metrics_viz.plot_prediction_distribution(targets, predictions, save_dir=str(directory), prefix='voxel_',
                                            frozen_threshold=threshold, sample_split='train')
    metrics_viz.plot_threshold_analysis(targets, predictions, save_dir=str(directory),
                                       prefix='voxel_', frozen_threshold=threshold, sample_split='train')
    comparison = threshold_comparison(targets, predictions, threshold, split='train')
    (directory / 'voxel_threshold_comparison.json').write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
    previous.update(threshold=threshold,
                    threshold_source='configured_report_frozen',
                    threshold_selection_metric=None, threshold_selection_value=None,
                    roc_auc=float(metrics.auc), average_precision=float(metrics.average_precision),
                    f1=float(metrics.f1), precision=float(metrics.precision), recall=float(metrics.recall),
                    accuracy=float(metrics.accuracy), confusion_matrix=metrics.cm.tolist(),
                    evaluation_positive_count=int((targets == 1).sum()),
                    evaluation_negative_count=int((targets == 0).sum()),
                    evaluation_mask_count=int(len(targets)),
                    grid_voxel_count=int(np.asarray(target).size),
                    evaluation_mask_semantics=mask_source + '_and_finite',
                    sample_unit=sample_audit['unit'],
                    sample_audit='voxel_sample_audit.json',
                    n_total=int(len(targets)), n_plot=int(len(targets)), plot_downsample_seed=None,
                    curve_roc_auc=float(curve_auc), curve_average_precision=float(curve_ap),
                    artifact_note='Excel-only train diagnostic; configured report threshold=0.60.')
    path.write_text(json.dumps(previous, ensure_ascii=False, indent=2), encoding='utf-8')
    return comparison


def add_interval_count_context(area, workbook, directory, backup):
    intervals = pd.read_excel(workbook, sheet_name=f'area{area}_all_predictions',
                              usecols=['hole_id', 'data_split', 'target'])
    context = {}
    for split, frame in intervals.groupby('data_split'):
        context[str(split)] = dict(interval_rows=len(frame), holes=int(frame['hole_id'].nunique()),
                                   positive_intervals=int(frame['target'].eq(1).sum()),
                                   negative_intervals=int(frame['target'].eq(0).sum()))
    path = directory / 'voxel_sample_audit.json'
    audit = json.loads(path.read_text(encoding='utf-8'))
    audit['interval_source'] = dict(excel=str(workbook), sheet=f'area{area}_all_predictions')
    audit['interval_counts_by_split'] = context
    audit['counts_not_interchangeable'] = 'interval rows, observed voxels, support voxels, inference grid voxels and holes are different units'
    backup(path)
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')


def refresh_voxel(area, directory, classes, backup):
    source = directory / 'voxel_predictions.xlsx'
    protected = [source, directory / 'geology_projection_values.xlsx',
                 directory / 'geology_projection_display_values.xlsx', directory / GEO_MASK_ARTIFACT]
    before = {str(path): file_hash(path) for path in protected}
    volume = load_area_volume_from_excel(area, source)
    meta = volume['voxel_meta']
    holes_path = directory / 'drillhole_projection_probability.xlsx'
    holes = attach_hole_classes(pd.read_excel(holes_path), classes, area=area)
    backup(holes_path)
    holes.to_excel(holes_path, index=False)
    audit_path = directory / 'geology_product_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    raw = excel_grid(directory / 'geology_projection_values.xlsx', 'geology_max_probability')
    display = excel_grid(directory / 'geology_projection_display_values.xlsx', 'geology_display_probability')
    if not raw.index.equals(display.index) or not raw.columns.equals(display.columns):
        raise ValueError('Raw/display projection grids are not aligned')
    projection_path = directory / 'prospect_2d_voxel_component_constrained_max.png'
    backup(projection_path)
    inferred = np.zeros(raw.shape, dtype=bool)
    inferred_coordinates = (audit.get('geometry_evidence') or {}).get(
        'observed_lateral_connection', {}).get('inferred_columns_xy', [])
    for x_value, y_value in inferred_coordinates:
        column = int(np.abs(meta['x_coords'] - x_value).argmin())
        row = int(np.abs(meta['y_coords'] - y_value).argmin())
        if (np.isclose(meta['x_coords'][column], x_value, rtol=0, atol=1e-6)
                and np.isclose(meta['y_coords'][row], y_value, rtol=0, atol=1e-6)):
            inferred[row, column] = True
    plot_geology_projection(raw.to_numpy(float), meta, projection_path,
        f'Area {area} | geology-constrained main projection', borehole_table=holes,
        inferred_columns=inferred, display_values=display.to_numpy(float),
        display_audit=audit.get('projection_display'))
    geo_mask, details = load_geo_mask_for(directory / GEO_MASK_ARTIFACT,
        volume['probability_raw'].shape, meta['x_coords'], meta['y_coords'], meta['z_coords'])
    if geo_mask is None:
        raise ValueError(f'Cannot safely refresh geological slices: {details}')
    controls = np.zeros(volume['probability_raw'].shape[1:], dtype=bool)
    for hole in holes.itertuples(index=False):
        column = int(np.abs(meta['x_coords'] - hole.x).argmin())
        row = int(np.abs(meta['y_coords'] - hole.y).argmin())
        if (abs(meta['x_coords'][column] - hole.x) <= meta['spacing'][0] / 2 + 1e-6
                and abs(meta['y_coords'][row] - hole.y) <= meta['spacing'][1] / 2 + 1e-6):
            controls[row, column] = True
    domains = interpretation_domains(volume['probability_raw'], meta, geo_mask,
                                     audit['boundary_band_m'], controls)
    backup(directory / 'depth_slices.png')
    backup(directory / 'depth_slices_audit.json')
    plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'],
        np.where(domains['geology'], volume['probability_raw'], np.nan),
        voxel_meta=meta, input_order='DHW', threshold=.6,
        borehole_table=holes, save_dir=str(directory))
    comparison = refresh_metrics(volume, directory, backup)
    backup(audit_path)
    marker_audit = dict(source='Sheet9:hole_class', n_holes=len(holes),
                        classes=holes['hole_class'].value_counts().to_dict(),
                        changes_model_values=False, includes_missing_predictions=True)
    audit['borehole_markers'] = marker_audit
    audit.setdefault('projection_display', {})['palette'] = 'orebody_probability_orange_red'
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    after = {str(path): file_hash(path) for path in protected}
    if before != after:
        raise RuntimeError('Display refresh changed protected Excel data or geological mask')
    return dict(markers=marker_audit, threshold_comparison=comparison,
                protected_artifact_sha256=after)


def refresh_tabular(area, root, workbook, classes, backup):
    with pd.ExcelFile(workbook) as excel:
        sheet = f'area{area}_plane_predictions'
        if sheet not in excel.sheet_names:
            return None
        frame = pd.read_excel(excel, sheet_name=sheet)
        source = pd.read_excel(excel, sheet_name=f'area{area}_all_predictions',
                               usecols=['target', 'depth_from', 'depth_to'])
    grid = frame.pivot(index='y', columns='x', values='prediction').sort_index().sort_index(axis=1)
    mineralized = source[pd.to_numeric(source['target'], errors='coerce').eq(1)]
    reference = float((mineralized['depth_to'] - mineralized['depth_from']).abs().median())
    if not np.isfinite(reference):
        reference = 10.
    holes = classes[pd.to_numeric(classes['mining_area'], errors='coerce').eq(area)]
    gx, gy = grid.columns.to_numpy(float), grid.index.to_numpy(float)
    spatial = dict(grid_x=gx, grid_y=gy, x_min=gx[0], x_max=gx[-1], y_min=gy[0], y_max=gy[-1],
                   x_span=float(np.ptp(gx)), y_span=float(np.ptp(gy)), fig_width=14,
                   fig_height=10, marker_size=20, classified_holes=holes)
    path = root / f'tabular_area{area}' / f'prospect_map_2d_area{area}.png'
    if not path.exists():
        return None
    backup(path)
    draw_constant_thickness_map(grid.to_numpy(float), gx, gy, reference, spatial,
        lithology_type='ore', save_path=str(path),
        title=f'Area {area} | Model potential thickness (reference={reference:.0f} m)')
    return dict(path=str(path), reference_thickness_m=reference, n_holes=len(holes))


def refresh(root, borehole_workbook=None, areas=(1, 2)):
    root = Path(root).resolve()
    borehole_workbook = Path(borehole_workbook or DRILLHOLE_PATH)
    classes = load_sheet9_hole_classification(str(borehole_workbook), area_ids=None)
    backup_root = root / '_projection_marker_backups' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')

    def backup(path):
        path = Path(path).resolve()
        relative = path.relative_to(root)
        target = backup_root / relative
        if path.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    report = dict(source_borehole_workbook=str(borehole_workbook), backup_directory=str(backup_root),
                  uses_npz_probability=False, retrained=False, areas={})
    for area in areas:
        directory = root / 'voxel' / f'area{area}'
        report['areas'][str(area)] = refresh_voxel(area, directory, classes, backup)
        add_interval_count_context(area, root / 'acawlr_all_data.xlsx', directory, backup)
        report['areas'][str(area)]['tabular_projection'] = refresh_tabular(
            area, root, root / 'acawlr_all_data.xlsx', classes, backup)
        print(f'[INFO] area{area}: classified projections and diagnostic threshold comparison refreshed')
    with pd.ExcelFile(root / 'acawlr_all_data.xlsx') as workbook:
        uranium_areas = tuple(sorted(set(areas) | {
            int(sheet.removeprefix('area').removesuffix('_plane_predictions'))
            for sheet in workbook.sheet_names if sheet.startswith('area')
            and sheet.endswith('_plane_predictions')
            and sheet.removeprefix('area').removesuffix('_plane_predictions').isdigit()}))
    report['uranium'] = rebuild_uranium_outputs(root / 'acawlr_all_data.xlsx', root / 'voxel',
        root / 'uranium', areas=uranium_areas, borehole_workbook=borehole_workbook)
    path = root / 'classified_projection_refresh.json'
    backup(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure-root', type=Path, default=Path(__file__).resolve().parents[1] / 'figure')
    parser.add_argument('--borehole-workbook', type=Path)
    parser.add_argument('--areas', type=int, nargs='+', default=[1, 2])
    args = parser.parse_args()
    refresh(args.figure_root, args.borehole_workbook, args.areas)


if __name__ == '__main__':
    main()
