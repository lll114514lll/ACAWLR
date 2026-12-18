"""Rebuild uranium projections/comparisons from audited Excel outputs only."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..data_utils import DRILLHOLE_PATH
from ..run_example import compare_with_uranium_reference
from ..hole_classification import load_sheet9_hole_classification


def rebuild_uranium_outputs(excel, projection_root, output, areas=(1, 2, 3), projection_overrides=None,
                            borehole_workbook=None):
    excel, projection_root, output = Path(excel), Path(projection_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    backup = output.parent / '_uranium_backups' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    names = [f'uranium_{kind}_{area}.{extension}' for area in areas
             for kind, extension in (('compare', 'png'), ('compare', 'json'), ('projection', 'png'),
                                     ('comparison_values', 'xlsx'),
                                     ('projection_values', 'xlsx'))] + ['uranium_manifest.json']
    existing = [output / name for name in names if (output / name).is_file()]
    if existing:
        backup.mkdir(parents=True, exist_ok=False)
        for source in existing:
            shutil.copy2(source, backup / source.name)
    with pd.ExcelFile(excel) as workbook:
        reference_sheet = '\u94c0\u77ff\u63a5\u53d7\u91cf\u53c2\u8003'
        reference = pd.read_excel(workbook, sheet_name=reference_sheet)
        reference_grid = reference.pivot(index='y', columns='x', values='grid_code').sort_index().sort_index(axis=1)
        ref = {'grid': reference_grid.to_numpy(float), 'grid_x': reference_grid.columns.to_numpy(float),
               'grid_y': reference_grid.index.to_numpy(float), 'source_excel': str(excel.resolve()),
               'source_sheet': reference_sheet, 'source_independent': False}
        results = {}
        for area in areas:
            directory = Path((projection_overrides or {}).get(area, projection_root)) / f'area{area}'
            if (directory / 'geology_projection_values.xlsx').is_file():
                results[area] = {'geology_projection_values_artifact': str(directory / 'geology_projection_values.xlsx')}
                continue
            if f'area{area}_voxel_predictions' in workbook.sheet_names:
                print(f'[WARN] area{area}: voxel output exists but canonical geological projection is missing; no raw/tabular fallback')
                continue
            sheet = f'area{area}_plane_predictions'
            if sheet not in workbook.sheet_names:
                print(f'[WARN] area{area}: no canonical geology or tabular plane Excel source')
                continue
            frame = pd.read_excel(workbook, sheet_name=sheet, usecols=['x', 'y', 'prediction'])
            grid = frame.pivot(index='y', columns='x', values='prediction').sort_index().sort_index(axis=1)
            results[area] = {'prospect_map': grid.to_numpy(float),
                            'sp': {'grid_x': grid.columns.to_numpy(float), 'grid_y': grid.index.to_numpy(float)},
                            'plane_source_excel': str(excel.resolve()), 'plane_source_sheet': sheet}
    split_info = {'uranium_ref': ref, 'classified_holes': None}
    borehole_workbook = borehole_workbook or DRILLHOLE_PATH
    if borehole_workbook is not None:
        try:
            split_info['classified_holes'] = load_sheet9_hole_classification(
                str(borehole_workbook), area_ids=tuple(areas))
        except Exception as error:
            print(f'[WARN] classified uranium drillhole markers unavailable: {error}')
            split_info['classified_holes'] = None
    reports = compare_with_uranium_reference(results, split_info, save_dir=str(output))
    manifest = {'source_excel': str(excel.resolve()), 'projection_root': str(projection_root.resolve()),
                'projection_overrides': {str(area): str(Path(path).resolve())
                                          for area, path in (projection_overrides or {}).items()},
                'uses_npz_probability': False, 'backup_directory': str(backup.resolve()) if existing else None,
                'areas': {str(area): report for area, report in reports.items()}}
    (output / 'uranium_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--excel', type=Path, required=True)
    parser.add_argument('--projection-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--borehole-workbook', type=Path, default=None,
                        help='Optional Sheet1/Sheet9 workbook for classified drillhole markers')
    parser.add_argument('--areas', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--area-projection-root', nargs=2, action='append', metavar=('AREA', 'ROOT'))
    args = parser.parse_args()
    overrides = {int(area): Path(path) for area, path in (args.area_projection_root or [])}
    rebuild_uranium_outputs(args.excel, args.projection_root, args.out, args.areas, overrides,
                            args.borehole_workbook)


if __name__ == '__main__':
    main()
