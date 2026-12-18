#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Area-2 Path 1 thickness maps using the canonical lithology renderer."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ACAWLR.data_utils import DRILLHOLE_PATH, read_drillhole_data
from ACAWLR.visual.lithology_mapper import draw_lithology_thickness_direct

AREA_BOUNDS = {'x_range': (707000, 709000), 'y_range': (4671000, 4672500)}
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'figure' / 'idw_area2'


def compute_spatial_params(df, x_range=None, y_range=None, target_cell_m=25.0):
    """Build the spatial-parameter dictionary expected by the canonical renderer."""
    x_range = x_range or (float(df['x'].min()), float(df['x'].max()))
    y_range = y_range or (float(df['y'].min()), float(df['y'].max()))
    nx = max(50, min(240, int(np.ceil((x_range[1] - x_range[0]) / target_cell_m))))
    ny = max(50, min(240, int(np.ceil((y_range[1] - y_range[0]) / target_cell_m))))
    gx = np.linspace(*x_range, nx)
    gy = np.linspace(*y_range, ny)
    xx, yy = np.meshgrid(gx, gy)
    return {
        'grid_x': gx, 'grid_y': gy, 'grid_xx': xx, 'grid_yy': yy,
        'grid_nx': nx, 'grid_ny': ny,
        'x_min': x_range[0], 'x_max': x_range[1],
        'y_min': y_range[0], 'y_max': y_range[1],
        'x_span': x_range[1] - x_range[0],
        'y_span': y_range[1] - y_range[0],
        'fig_width': 14, 'fig_height': 10, 'marker_size': 20,
    }


def compute_lithology_thickness_grid(df, sp, lithology_type='sandstone',
                                      oxidation=None, interp_method='idw',
                                      closed_contour=None):
    """Compatibility wrapper returning the historical four-tuple.

    The grid itself is produced exclusively by
    ``visual.lithology_mapper.draw_lithology_thickness_direct``.
    """
    grid = draw_lithology_thickness_direct(
        df, sp, lithology_type=lithology_type, oxidation=oxidation,
        save_path=None, interp_method=interp_method,
        closed_contour=closed_contour, area_key=2, render=False)
    grid = np.asarray(grid)
    n_holes = int(df[['mining_area', 'hole_id']].drop_duplicates().shape[0]) \
        if 'mining_area' in df.columns else int(df['hole_id'].nunique())
    label = f'{lithology_type}/{oxidation or "all"}'
    return grid, n_holes, label, float(np.nanmax(grid)) if grid.size else 0.0


def render_area2_path1(df, sp, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ('sandstone', None, '矿区2 砂岩 实测厚度 [m]', False),
        ('sandstone', 'oxidized', '矿区2 氧化砂岩 实测厚度 [m]', False),
        ('sandstone', 'reduced', '矿区2 还原砂岩 实测厚度 [m]', False),
        ('mudstone', None, '矿区2 泥岩 实测厚度 [m]', True),
        ('siltstone', None, '矿区2 粉砂岩 实测厚度 [m]', True),
        ('mudstone', 'oxidized', '矿区2 红色泥岩(泥岩+粉砂岩) 实测厚度 [m]', True),
        ('mudstone', 'reduced', '矿区2 暗色泥岩(泥岩+粉砂岩) 实测厚度 [m]', True),
    ]
    paths = []
    for lith, oxidation, label, closed in specs:
        suffix = f'_{oxidation}' if oxidation else ''
        path = output_dir / f'area2_{lith}{suffix}_thickness_idw.png'
        grid = draw_lithology_thickness_direct(
            df, sp, lithology_type=lith, oxidation=oxidation,
            save_path=str(path),
            title=f'{label}\n[路径1数据基底｜canonical renderer]',
            interp_method='idw', closed_contour=closed, area_key=2)
        if grid is not None and np.asarray(grid).max() > 0:
            paths.append(str(path))
    return paths


def main():
    print('=' * 70)
    print('矿区2 Path 1 厚度图 — canonical lithology renderer')
    print('=' * 70)
    df = read_drillhole_data(DRILLHOLE_PATH)
    if 'mining_area' not in df.columns:
        raise ValueError('主数据缺少 mining_area，无法筛选矿区2')
    area2 = df[df['mining_area'].astype(str) == '2'].copy()
    if area2.empty:
        raise ValueError('矿区2没有可用区间')
    sp = compute_spatial_params(area2, **AREA_BOUNDS)
    paths = render_area2_path1(area2, sp)
    print(f'输出目录: {OUTPUT_DIR}')
    print(f'生成图片: {len(paths)}')
    for path in paths:
        print(f'  {os.path.basename(path)}')


if __name__ == '__main__':
    main()
