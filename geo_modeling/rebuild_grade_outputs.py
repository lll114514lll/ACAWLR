"""Build observable per-orebody grade products and figures from the source workbook."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data_utils import DRILLHOLE_PATH, read_drillhole_data
from ..grade_data import load_grade_data
from ..orebody_grade import (attach_internal_samples, build_orebody_grade_product,
                             export_orebody_grade_product)
from ..visual.orebody_layer_viz import (plot_observed_orebody_layer_meshes,
                                        plot_orebody_grade_mesh)


def _grade_plan(product, output):
    field = product.get('grade_field') or {}
    grade = np.asarray(field.get('grade_estimate'), dtype=float)
    supported = np.asarray(field.get('supported_mask'), dtype=bool)
    if grade.ndim != 3 or supported.shape != grade.shape:
        return None
    projection = np.where(supported, grade, np.nan)
    finite_by_column = np.isfinite(projection).any(axis=0)
    projection = np.where(finite_by_column, np.nanmax(
        np.where(np.isfinite(projection), projection, -np.inf), axis=0), np.nan)
    x = np.asarray(field['x_coords'], dtype=float)
    y = np.asarray(field['y_coords'], dtype=float)
    figure, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    image = axis.imshow(projection, origin='lower', extent=(x.min(), x.max(), y.min(), y.max()),
                        cmap='YlOrRd', interpolation='nearest', aspect='equal')
    figure.colorbar(image, ax=axis, label='Estimated grade (%)')
    key = product.get('observed_orebody_key', 'unknown')
    axis.set(title=f'{key} | supported maximum grade projection\nSource Sheet10/11, IDW; not ASPNN probability',
             xlabel='X (m)', ylabel='Y (m)')
    figure.savefig(output, dpi=180, bbox_inches='tight')
    plt.close(figure)
    return projection


def rebuild_grade_outputs(workbook=DRILLHOLE_PATH, output_root='ACAWLR/figure/voxel',
                          areas=(1, 2), orebody_ids=None):
    from ..visual.style import apply_acawlr_style
    apply_acawlr_style()
    workbook = Path(workbook)
    output_root = Path(output_root)
    collar = read_drillhole_data(str(workbook))
    grade_data = load_grade_data(str(workbook), collar)
    reports = {}
    support = grade_data['support_summary']
    for area in areas:
        selected = support[support.area_id.eq(int(area))]
        if orebody_ids and int(area) in orebody_ids:
            selected = selected[selected.orebody_id.isin(orebody_ids[int(area)])]
        area_dir = output_root / f'area{int(area)}' / 'grade'
        area_dir.mkdir(parents=True, exist_ok=True)
        products = []
        quantity_rows = []
        extent_rows = []
        for body in selected.orebody_id.astype(int):
            product = attach_internal_samples(
                build_orebody_grade_product(grade_data, int(area), int(body)), grade_data)
            key = f'A{int(area)}_O{int(body)}'
            body_dir = area_dir / key
            body_dir.mkdir(parents=True, exist_ok=True)
            export_orebody_grade_product(product, body_dir)
            if product.get('status') not in ('ok', 'partial'):
                quantity_rows.append({'area': area, 'orebody_id': body, 'status': product.get('status')})
                continue
            plot_orebody_grade_mesh(product, save_path=body_dir / 'grade_3d.png')
            _grade_plan(product, body_dir / 'grade_plan_max.png')
            field = product.get('grade_field') or {}
            mask = np.asarray(field.get('supported_mask'), dtype=bool)
            grade = np.asarray(field.get('grade_estimate'), dtype=float)
            valid = mask & np.isfinite(grade)
            spacing = np.asarray((50., 50., 5.), dtype=float)
            volume = float(valid.sum() * np.prod(spacing))
            weighted = float(np.average(grade[valid], weights=np.ones(valid.sum()))) if valid.any() else np.nan
            quantity_rows.append({'area': area, 'orebody_id': body, 'status': product.get('status'),
                                  'supported_voxels': int(valid.sum()), 'supported_volume_m3': volume,
                                  'weighted_grade_pct': weighted,
                                  'grade_volume_pct_m3': float(np.nansum(grade[valid] * np.prod(spacing)))})
            indices = np.argwhere(valid)
            if len(indices):
                extent_rows.append({'area': area, 'orebody_id': body,
                                    'x_min': float(field['x_coords'][indices[:, 2]].min()),
                                    'x_max': float(field['x_coords'][indices[:, 2]].max()),
                                    'y_min': float(field['y_coords'][indices[:, 1]].min()),
                                    'y_max': float(field['y_coords'][indices[:, 1]].max()),
                                    'z_min': float(field['z_coords'][indices[:, 0]].min()),
                                    'z_max': float(field['z_coords'][indices[:, 0]].max())})
            products.append(product)
        if products:
            plot_observed_orebody_layer_meshes(
                [p['mesh'] | {'observed_orebody_key': p['observed_orebody_key']}
                 for p in products], intersections=grade_data['intersections'],
                polygons=grade_data['polygons'], save_path=area_dir / 'grade_orebody_overview_3d.png',
                title=f'Area {area} | observed orebody grade interpretation overview')
        pd.DataFrame(quantity_rows).to_csv(area_dir / 'grade_volume_quantity.csv', index=False,
                                           encoding='utf-8-sig')
        pd.DataFrame(quantity_rows).to_excel(area_dir / 'grade_volume_quantity.xlsx', index=False)
        pd.DataFrame(extent_rows).to_csv(area_dir / 'grade_orebody_extent.csv', index=False,
                                         encoding='utf-8-sig')
        pd.DataFrame(extent_rows).to_excel(area_dir / 'grade_orebody_extent.xlsx', index=False)
        reports[str(area)] = {'output': str(area_dir), 'orebodies': quantity_rows,
                              'extent_rows': extent_rows,
                              'source_workbook': str(workbook.resolve()),
                              'source_role': 'Sheet10/11 observed grade interpolation; not model probability'}
    manifest = output_root / 'grade_outputs_manifest.json'
    manifest.write_text(json.dumps(reports, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--output-root', type=Path, default=Path('ACAWLR/figure/voxel'))
    parser.add_argument('--areas', type=int, nargs='+', default=[1, 2])
    args = parser.parse_args()
    print(json.dumps(rebuild_grade_outputs(args.workbook, args.output_root, args.areas),
                     ensure_ascii=False, indent=2, default=str))


if __name__ == '__main__':
    main()
