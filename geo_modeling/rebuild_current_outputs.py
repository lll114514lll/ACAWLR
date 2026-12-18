"""Migrate exported CSV to Excel, then render exclusively from that workbook."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter

from ..data_utils import DRILLHOLE_PATH, read_drillhole_data
from ..hole_classification import attach_hole_classes, load_sheet9_hole_classification
from ..voxel_output_contract import output_domains, output_metadata, volume_by_domain
from ..voxel_prediction_pipeline import VoxelPredictionPipeline
from ..visual.prospect_mapper import plot_depth_slices, plot_2d_prospect_slice
from .run_gempy_modeling import _model_family
from .sources_observed import load_observed_orebody_pairs, load_drillhole_frames
from .stratiform_mask import build_stratiform_geo_mask, save_geo_mask, GEO_MASK_ARTIFACT
from .voxel_grid import load_area_volume_from_excel
from .render_excel_gempy_thresholds import _plot_isosurfaces, _plot_voxels, LEVELS
from .geology_products import write_geology_products
from .mask_policy import resolve_interpretation_mask_policy, stratiform_mask_kwargs
from .sheet1_evidence import rasterize_sheet1_mineralization, rasterize_sheet1_nonmineralized


def migrate_csv_to_excel(source_root, output, raw_shapes, intersections, polygons=()):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    with xlsxwriter.Workbook(str(output), {'constant_memory': True}) as workbook:
        for area, raw_shape in raw_shapes.items():
            source = Path(source_root) / f'area{area}' / 'asppn_predictions.csv'
            columns = ['x', 'y', 'z', 'probability_raw', 'valid_mask']
            frame = pd.read_csv(source, usecols=columns)
            indices = [np.searchsorted(np.sort(frame[axis].unique()), frame[axis])
                       for axis in ('z', 'y', 'x')]
            domain = np.ones(len(frame), dtype=bool)
            for values, count in zip(indices, raw_shape):
                domain &= values < int(count)
            frame['inference_domain_mask'] = domain
            frame['padding_mask'] = ~domain
            sheet = workbook.add_worksheet(f'area{area}_voxel_predictions')
            sheet.write_row(0, 0, list(frame.columns))
            for row_index, row in enumerate(frame.itertuples(index=False, name=None), start=1):
                sheet.write_row(row_index, 0, row)
            observed = intersections[intersections.area_id.eq(area)]
            sheet = workbook.add_worksheet(f'area{area}_observed_intersections')
            sheet.write_row(0, 0, list(observed.columns))
            for row_index, row in enumerate(observed.itertuples(index=False, name=None), start=1):
                sheet.write_row(row_index, 0, [None if pd.isna(value) else value for value in row])
            sheet = workbook.add_worksheet(f'area{area}_observed_polygons')
            sheet.write_row(0, 0, ['area_id', 'orebody_id', 'vertices_json'])
            selected = [item for item in polygons if int(item.get('area_id', -1)) == area]
            for row_index, polygon in enumerate(selected, start=1):
                sheet.write_row(row_index, 0, [area, int(polygon['orebody_id']),
                    json.dumps(np.asarray(polygon['vertices']).tolist())])
            print(f'[INFO] area{area}: CSV exported to Excel ({len(frame):,} voxels)', flush=True)
    return output


def write_figure_manifest(directory, report):
    directory = Path(directory)
    rows = []
    for name, path in report['figures'].items():
        product = report.get('geology_products', {}).get(name, {})
        domain = ('true_gempy_layer' if name.startswith('\u5256\u9762') else
                  'geology' if 'geology_constrained' in name else
                  'support' if 'support_only' in name else 'prediction')
        levels = ('full_probability_field' if name.startswith('prospect_2d') else
                  f'{LEVELS[0]:.2f}' if Path(name).name == 'depth_slices.png' else
                  ','.join(f'{level:.2f}' for level in LEVELS))
        rows.append({'figure': name, 'path': path, 'domain': product.get('domain', domain),
                     'source_excel': report['source_excel'], 'source_sheet': report['voxel_sheet'],
                     'display_levels': product.get('display_levels', levels),
                     'aggregation': product.get('aggregation', 'connected_area_weighted' if name.startswith('prospect_2d') else 'none'),
                     'artifact_role': product.get('artifact_role', 'reference' if name.startswith('\u5256\u9762') else 'diagnostic'),
                     'model_role': report['model_role']})
    pd.DataFrame(rows).to_csv(directory / 'figure_manifest.csv', index=False, encoding='utf-8-sig')
    (directory / 'figure_manifest.json').write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


def rebuild_area(area, excel, output_root, grade_data=None, refresh=False, geometry_excel=None,
                 borehole_points=None, borehole_source=None):
    volume = load_area_volume_from_excel(area, excel)
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    directory = Path(output_root) / f'area{area}'
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        audit_path = directory / 'output_audit.json'
        if not refresh or not audit_path.exists():
            raise FileExistsError(f'Refusing to overwrite outputs in {directory}')
        previous = json.loads(audit_path.read_text(encoding='utf-8'))
        if Path(previous['source_excel']).resolve() != Path(excel).resolve():
            raise ValueError('Refresh may only use the original audited Excel source')
    domains = output_domains(probability, meta)
    valid = domains['prediction']
    geometry_excel = geometry_excel or excel
    intersections = pd.read_excel(geometry_excel, sheet_name=f'area{area}_observed_intersections')
    polygon_frame = pd.read_excel(geometry_excel, sheet_name=f'area{area}_observed_polygons')
    polygons = [{'area_id': int(row.area_id), 'orebody_id': int(row.orebody_id),
                 'vertices': np.asarray(json.loads(row.vertices_json))}
                for row in polygon_frame.itertuples(index=False)]
    pairs, support = load_observed_orebody_pairs(
        grade_data={'intersections': intersections, 'polygons': polygons}, area_ids=[area])
    support.to_csv(directory / 'gempy_true_support.csv', index=False, encoding='utf-8-sig')
    for pair in pairs:
        pair.provenance['_voxel_meta'] = meta
    true_labels, outcomes, _, _ = _model_family(pairs)
    records = {level: {} for level in LEVELS}
    geo_mask = None
    mask_details = None
    products = None
    sheet1_source_path = borehole_source or DRILLHOLE_PATH
    sheet1_intervals = read_drillhole_data(str(sheet1_source_path))
    if borehole_points is None:
        borehole_points = sheet1_intervals.copy()
        if 'mining_area' in borehole_points:
            borehole_points = borehole_points[
                pd.to_numeric(borehole_points['mining_area'], errors='coerce').eq(int(area))]
    try:
        classified_holes = load_sheet9_hole_classification(
            str(sheet1_source_path), area_ids=(int(area),))
        borehole_points = attach_hole_classes(borehole_points, classified_holes, area=area)
    except Exception as error:
        print(f'[WARN] area{area}: classified drillhole markers unavailable: {error}')
    sheet1 = rasterize_sheet1_mineralization(sheet1_intervals, meta, area)
    control_columns = np.zeros(probability.shape[1:], dtype=bool)
    if {'x', 'y'}.issubset(borehole_points.columns):
        for point in borehole_points[['x', 'y']].dropna().drop_duplicates().itertuples(index=False):
            column = int(np.abs(np.asarray(meta['x_coords']) - point.x).argmin())
            row = int(np.abs(np.asarray(meta['y_coords']) - point.y).argmin())
            if (abs(meta['x_coords'][column] - point.x) <= meta['spacing'][0] / 2 + 1e-6 and
                    abs(meta['y_coords'][row] - point.y) <= meta['spacing'][1] / 2 + 1e-6):
                control_columns[row, column] = True
    meta['interpretation_control_columns'] = control_columns
    sheet1['intervals'].to_csv(directory / 'sheet1_mineralization_evidence.csv', index=False,
                               encoding='utf-8-sig')
    has_true_layers = true_labels is not None and np.any(true_labels)
    if has_true_layers or sheet1['mask'].any():
        mask_policy = resolve_interpretation_mask_policy(area, meta)
        geological = build_stratiform_geo_mask(
            true_labels if has_true_layers else np.zeros_like(probability, dtype=np.int32),
            sheet1['mask'] if sheet1['mask'].any() else None, meta,
            observed_negative_mask=rasterize_sheet1_nonmineralized(sheet1_intervals, meta, area),
            **stratiform_mask_kwargs(mask_policy))
        geological['details']['mask_policy'] = mask_policy
        geological['details']['sheet1_evidence'] = sheet1['details']
        geological['details']['sheet1_source_excel'] = str(sheet1_source_path)
        geological['details']['truth_figure_domain'] = 'Sheet10_11_only_not_fused_mask'
        geo_mask, mask_details = geological['mask'], geological['details']
        if mask_details.get('observed_voxels_in_protected_gap', 0):
            print(f'[WARN] area{area}: Sheet1 mineralization intersects protected Sheet10/11 gaps; '
                  f'retaining exact observations only: {mask_details["observed_voxels_in_protected_gap"]} voxels',
                  flush=True)
        save_geo_mask(directory / GEO_MASK_ARTIFACT, geological, meta)
        true_domain = valid & (true_labels > 0) if has_true_layers else np.zeros_like(valid)
        _plot_isosurfaces(area, probability, meta, true_domain, records,
                          directory / '\u5256\u9762\u7ed3\u679c\u9690\u5f0f\u5efa\u6a21\u56fe_\u7b49\u503c\u9762.png', role='Sheet10/11 true continuity only')
        _plot_voxels(area, probability, meta, true_domain, records,
                     directory / '\u5256\u9762\u7ed3\u679c\u9690\u5f0f\u5efa\u6a21\u56fe_\u4f53\u7d20.png', role='Sheet10/11 true continuity only')
        products = write_geology_products(
            area, probability, meta, geo_mask, directory, excel, volume['sheet_name'],
            borehole_points=(borehole_points if borehole_points is not None else
                             sheet1_intervals[sheet1_intervals.mining_area.eq(area)]
                             if 'mining_area' in sheet1_intervals else intersections),
            geometry_evidence=mask_details)
    else:
        print(f'[WARN] area{area}: no supported GemPy layer or Sheet1 mineralization; geological mask unavailable',
              flush=True)
    table = volume_by_domain(probability, meta, f'area{area}',
                            products['domains']['geology'] if products else geo_mask)
    table.to_csv(directory / 'orebody_volume_by_domain.csv', index=False, encoding='utf-8-sig')
    table.to_excel(directory / 'orebody_volume_by_domain.xlsx', index=False)
    report = {'area': area, 'source_excel': str(excel), 'voxel_sheet': volume['sheet_name'],
              'uses_npz_probability': False, 'levels': list(LEVELS),
              'prediction_role': 'raw_prediction_including_unsupported_extrapolation',
              'truth_role': 'gempy_true_layer_only_not_entire_assigned_prediction_components',
              'true_layer_voxels': int((true_labels > 0).sum()) if true_labels is not None else 0,
              'true_model_status': [outcome.to_dict() for outcome in outcomes],
              'geo_mask': mask_details, 'grid_shape': list(probability.shape),
              'domain_voxels': {name: int(mask.sum()) for name, mask in domains.items()},
              'probability_max': float(np.nanmax(probability)),
              'missing_levels': [level for level in LEVELS if not np.any(valid & (probability >= level))],
              'raw_shapes_source': 'explicit_audited_unpadded_shape',
              'mask_observed_thickness_source': 'source Sheet1 mineralized intervals plus GemPy Sheet10/11 layers',
              'sheet1_evidence': sheet1['details'],
              'sheet1_source_workbook': str(sheet1_source_path),
              'geological_projection_role': 'observation_conditioned_post_inference_not_independent_evaluation',
              'model_role': 'existing_last_epoch_diagnostic_no_retraining'}
    report['geometry_source_excel'] = str(geometry_excel)
    report['borehole_source_excel'] = str(sheet1_source_path)
    report['borehole_source_role'] = ('all_area_Sheet1_controls' if borehole_points is not None
                                      else 'source_Sheet1_controls')
    report['main_projection'] = ('prospect_2d_voxel_component_constrained_max.png' if products else None)
    report['main_projection_status'] = 'available' if products else 'unavailable_no_geology'
    report['geology_products'] = products['figures'] if products else {}
    report['geology_product_audit'] = products['audit_path'] if products else None
    report['figures'] = {path.relative_to(directory).as_posix(): str(path)
                         for path in sorted(directory.rglob('*.png'))}
    report['coordinate_policy'] = 'physical_cell_centers_edges_and_padded_mesh_offset_corrected'
    write_figure_manifest(directory, report)
    (directory / 'output_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[INFO] area{area}: Excel-derived figures, domain volumes and GemPy mask saved -> {directory}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('ACAWLR/figure/voxel'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--excel', type=Path, default=None)
    parser.add_argument('--geometry-excel', type=Path, default=None)
    parser.add_argument('--borehole-workbook', type=Path, default=None,
                        help='Optional Sheet1 workbook used for all area drillhole controls')
    parser.add_argument('--areas', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--refresh-existing', action='store_true',
                        help='Refresh only generated outputs with matching Excel provenance audit')
    parser.add_argument('--raw-shape', action='append', nargs=4, type=int,
                        metavar=('AREA', 'D', 'H', 'W'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=args.excel is not None)
    if args.excel is None:
        if not args.raw_shape:
            parser.error('--raw-shape is required when migrating CSV')
        raw_shapes = {entry[0]: tuple(entry[1:]) for entry in args.raw_shape}
        _, grade_data = load_drillhole_frames(args.workbook)
        excel = migrate_csv_to_excel(args.source, args.out / 'voxel_results.xlsx',
                                     raw_shapes, grade_data['intersections'], grade_data.get('polygons', []))
        areas = list(raw_shapes)
    else:
        excel, areas = args.excel, args.areas
    boreholes = (read_drillhole_data(str(args.borehole_workbook))
                 if args.borehole_workbook else None)
    for area in areas:
        area_excel = Path(str(excel).replace('{area}', str(area)))
        rebuild_area(area, area_excel, args.out, refresh=args.refresh_existing,
                     geometry_excel=args.geometry_excel,
                     borehole_points=(boreholes[boreholes['mining_area'].eq(area)]
                                      if boreholes is not None else None),
                     borehole_source=args.borehole_workbook)


if __name__ == '__main__':
    main()
