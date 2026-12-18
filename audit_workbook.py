#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit the grade workbook and build one selected orebody product.

This entry point deliberately does not train ASPNN.  It is the inexpensive
first step for checking Sheet2/3 boundaries and Sheet10/11 assays before a
full prediction run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data_utils import DRILLHOLE_PATH, read_drillhole_data
from .grade_data import inspect_grade_workbook, load_grade_data
from .orebody_grade import (
    attach_internal_samples,
    build_orebody_grade_product,
    export_orebody_grade_product,
)


def audit_workbook(workbook_path, area_id=1, orebody_id=2, output_dir=None,
                   plot=False):
    """Return the audit payload and optionally write numeric/visual products."""
    workbook_path = str(Path(workbook_path))
    sheet_inventory = inspect_grade_workbook(workbook_path)
    collar = read_drillhole_data(workbook_path)
    if 'mining_area' not in collar.columns:
        payload = {
            'workbook': workbook_path,
            'sheet_inventory': sheet_inventory,
            'diagnostics': {'status': 'unsupported_missing_mining_area'},
            'support_summary': [],
            'selected_product': {
                'observed_orebody_key': f'A{int(area_id)}:O{int(orebody_id)}',
                'status': 'unsupported_missing_mining_area',
                'boundary_status': None, 'n_grade_samples': 0,
                'validation': {},
            },
        }
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / 'workbook_audit.json').write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding='utf-8')
        return payload
    grade_data = load_grade_data(workbook_path, collar)
    product = attach_internal_samples(
        build_orebody_grade_product(grade_data, int(area_id), int(orebody_id)),
        grade_data)
    payload = {
        'workbook': workbook_path,
        'sheet_inventory': grade_data['sheet_inventory'],
        'diagnostics': grade_data['diagnostics'],
        'support_summary': grade_data['support_summary'].to_dict('records'),
        'selected_product': {
            'observed_orebody_key': product['observed_orebody_key'],
            'status': product['status'],
            'boundary_status': product.get('boundary_status'),
            'n_grade_samples': product.get('n_grade_samples', 0),
            'validation': product.get('validation', {}).get('metrics', {}),
        },
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        export_orebody_grade_product(product, output_dir)
        if plot and product.get('status') in ('ok', 'partial'):
            from .visual.orebody_layer_viz import plot_orebody_grade_mesh
            plot_orebody_grade_mesh(
                product,
                save_path=output_dir / 'closed_orebody_grade_3d.png')
        (output_dir / 'workbook_audit.json').write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding='utf-8')
    return payload


def main():
    parser = argparse.ArgumentParser(description='ACAWLR 品位工作簿审计与矿体品位产品')
    parser.add_argument('--excel', default=DRILLHOLE_PATH)
    parser.add_argument('--area', type=int, default=1)
    parser.add_argument('--orebody', type=int, default=2)
    parser.add_argument('--output', type=Path, default=Path('./figure/orebody_grade/audit'))
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    payload = audit_workbook(
        args.excel, args.area, args.orebody, args.output, plot=not args.no_plot)
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


if __name__ == '__main__':
    main()
