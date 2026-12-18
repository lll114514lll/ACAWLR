#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Area 3 3-D drillhole figure: real Sheet1 holes + boundary virtual wells.

Virtual wells come from ``area3_virtual_wells`` (area3_control_wells.csv).
Each one only carries per-lithology thickness, so a vertical log is built from
the nearest real hole of its source area (area 1 or 2): that hole's interval
order and grain-size labels are kept, and every classified interval is
rescaled so the sandstone / mudstone / siltstone totals equal the virtual
well's thicknesses.  Collar elevation is IDW-interpolated from real collars.
Virtual wells carry no mineralization.

Rendering reuses ``plot_3d_drillhole_with_orebody`` (same as ACAWLR's
drillhole_orebody_3d.png); virtual collars are marked with white triangles.

Usage (repo root):  python -m ACAWLR.area3_drillhole_3d
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ACAWLR.area3_virtual_wells import DEFAULT_OUTPUT, DRILLHOLE_XLSX, idw, main as build_maps
from ACAWLR.data_utils import parse_rock_types
from ACAWLR.thickness_conservation import LITHOLOGY_KEYS, classify_lithology_grain
from ACAWLR.visual.orebody_3d_viz import plot_3d_drillhole_with_orebody


def load_intervals(xlsx=DRILLHOLE_XLSX):
    """Sheet1 intervals for areas 1-3 with grain_size labels and a unique key."""
    frame = pd.read_excel(xlsx, sheet_name='Sheet1')
    frame = parse_rock_types(frame)
    frame['mining_area'] = pd.to_numeric(frame['mining_area'], errors='coerce')
    frame = frame[frame['mining_area'].isin([1, 2, 3])].copy()
    for column in ('x', 'y', 'elevation', 'depth_from', 'depth_to', 'mineralized'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    frame['mineralized'] = frame['mineralized'].fillna(0.)
    frame = frame.dropna(subset=['hole_id', 'x', 'y', 'elevation', 'depth_from', 'depth_to'])
    reverse = frame['depth_from'] > frame['depth_to']
    frame.loc[reverse, ['depth_from', 'depth_to']] = frame.loc[reverse, ['depth_to', 'depth_from']].to_numpy()
    frame = frame.drop_duplicates(subset=['mining_area', 'hole_id', 'depth_from', 'depth_to'])
    frame['area'] = frame['mining_area'].astype(int)
    frame['key'] = 'A' + frame['area'].astype(str) + '_' + frame['hole_id'].astype(str)
    frame['lithology'] = frame['grain_size'].fillna('未知').astype(str)
    frame['lith_class'] = frame['lithology'].map(classify_lithology_grain)
    return frame.sort_values(['key', 'depth_from'])


def collars_of(intervals):
    collar = (intervals.groupby('key', sort=False)
              .agg(hole_id=('hole_id', 'first'), area=('area', 'first'), x=('x', 'first'),
                   y=('y', 'first'), elevation=('elevation', 'first'),
                   log_top=('depth_from', 'min'), total_depth=('depth_to', 'max'))
              .reset_index())
    collar['z_top'] = collar['elevation']
    collar['z_bottom'] = collar['elevation'] - collar['total_depth']
    return collar


FALLBACK_LABELS = {'sandstone': '砂岩', 'mudstone': '泥岩', 'siltstone': '粉砂岩'}


def synthesize_virtual_logs(controls, intervals, collars):
    """Build a vertical log per virtual well from the nearest source-area hole."""
    real = collars[collars['area'].isin([1, 2, 3])]
    virtual = controls[controls['type'] == 'virtual'].reset_index(drop=True)
    real_xy, virtual_xy = real[['x', 'y']].to_numpy(float), virtual[['x', 'y']].to_numpy(float)
    elevation = idw(real_xy, real['elevation'].to_numpy(float), virtual_xy, k=8, power=2.)
    # Real logs start below an unlogged cover (area 3: 55-62 m); virtual logs
    # start at the IDW-interpolated logging top so tops and bases are comparable.
    log_top = idw(real_xy, real['log_top'].to_numpy(float), virtual_xy, k=8, power=2.)
    logs, rows = [], []
    for i, well in virtual.iterrows():
        area = int(well['source_area'])
        pool = collars[collars['area'] == area]
        nearest = pool.iloc[int(np.argmin(np.hypot(pool['x'] - well['x'], pool['y'] - well['y'])))]
        template = intervals[(intervals['key'] == nearest['key']) & intervals['lith_class'].notna()]
        length = (template['depth_to'] - template['depth_from']).to_numpy(float)
        classes = template['lith_class'].to_numpy()
        labels = template['lithology'].tolist()
        scaled, appended = length.copy(), []
        for key in LITHOLOGY_KEYS:
            target = float(well[f'thickness_{key}'])
            here = classes == key
            have = float(length[here].sum())
            if have > 0:
                scaled[here] = length[here] * target / have
            elif target > 0:
                # Template lacks this lithology: append it at the base.
                appended.append(target)
                labels.append(FALLBACK_LABELS[key])
        scaled = np.append(scaled, appended)
        bottom = float(log_top[i]) + np.cumsum(scaled)
        top = bottom - scaled
        key = f"V_{well['hole_id']}"
        for d0, d1, label in zip(top, bottom, labels):
            if d1 - d0 > 1e-6:
                logs.append({'key': key, 'hole_id': well['hole_id'], 'depth_from': d0,
                             'depth_to': d1, 'lithology': label, 'mineralized': 0.})
        rows.append({'key': key, 'hole_id': well['hole_id'], 'area': 3, 'type': 'virtual',
                     'source_area': area, 'template_hole': nearest['hole_id'],
                     'x': well['x'], 'y': well['y'], 'elevation': float(elevation[i]),
                     'total_depth': float(bottom[-1]) if len(bottom) else 0.})
    collar = pd.DataFrame(rows)
    collar['z_top'] = collar['elevation']
    collar['z_bottom'] = collar['elevation'] - collar['total_depth']
    return collar, pd.DataFrame(logs)


def plot_figure(real_collar, real_logs, virtual_collar, virtual_logs, output, dpi):
    collar = pd.concat([real_collar, virtual_collar], ignore_index=True)
    logs = pd.concat([real_logs, virtual_logs], ignore_index=True)
    n_ore = int((real_logs['mineralized'] > 0).sum())
    # ACAWLR's renderer matches intervals to collars by hole_id: use the unique key.
    fig, ax = plot_3d_drillhole_with_orebody(
        collar=collar.assign(hole_id=collar['key']),
        intervals=logs.assign(hole_id=logs['key']),
        category_col='lithology', figsize=(16, 12), dpi=dpi,
        title=(f'area3 钻孔岩性分段 + 实测矿化段\n'
               f'(真实钻孔 {len(real_collar)} 口, 邻区边界虚拟井 {len(virtual_collar)} 口, '
               f'矿化段: {n_ore})'))
    ax.scatter(virtual_collar['x'], virtual_collar['y'], virtual_collar['z_top'], marker='^',
               s=28, c='white', edgecolors='black', linewidths=0.5, depthshade=False, zorder=12)
    ax.scatter(real_collar['x'], real_collar['y'], real_collar['z_top'], marker='o',
               s=40, c='black', edgecolors='white', linewidths=0.4, depthshade=False, zorder=12)
    for _, hole in real_collar.iterrows():
        ax.text(hole['x'], hole['y'], hole['z_top'] + 8, str(hole['hole_id']), fontsize=8)
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], marker='o', ls='', mfc='black', mec='white', ms=7),
                Line2D([], [], marker='^', ls='', mfc='white', mec='black', ms=7)]
    labels += ['真实钻孔孔口 (area3)', '虚拟井孔口 (邻区边界外推, 无矿化)']
    ax.legend(handles, labels, fontsize=7, loc='upper left', bbox_to_anchor=(1.02, 1),
              ncol=2, title='lithology')
    fig.savefig(output, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--dpi', type=int, default=150)
    args = parser.parse_args(argv)
    controls_path = args.output / 'area3_control_wells.csv'
    if not controls_path.exists():
        build_maps(['--output', str(args.output)])
    controls = pd.read_csv(controls_path, encoding='utf-8-sig')
    intervals = load_intervals()
    collars = collars_of(intervals)
    virtual_collar, virtual_logs = synthesize_virtual_logs(controls, intervals, collars)
    real_collar = collars[collars['area'] == 3].assign(type='real')
    real_logs = intervals[intervals['area'] == 3][
        ['key', 'hole_id', 'depth_from', 'depth_to', 'lithology', 'mineralized']]
    # Conservation check: each virtual log's lithology totals vs the map wells.
    check = virtual_logs.assign(lith_class=virtual_logs['lithology'].map(classify_lithology_grain),
                                length=virtual_logs['depth_to'] - virtual_logs['depth_from'])
    got = check.pivot_table(index='hole_id', columns='lith_class', values='length',
                            aggfunc='sum', fill_value=0.)
    want = controls.set_index('hole_id').loc[got.index]
    error = max(float((got.get(k, 0.) - want[f'thickness_{k}']).abs().max()) for k in LITHOLOGY_KEYS)
    virtual_collar.to_csv(args.output / 'area3_virtual_collars.csv', index=False, encoding='utf-8-sig')
    virtual_logs.to_csv(args.output / 'area3_virtual_intervals.csv', index=False, encoding='utf-8-sig')
    figure = args.output / 'area3_drillhole_3d.png'
    plot_figure(real_collar, real_logs, virtual_collar, virtual_logs, figure, args.dpi)
    print(f'real holes={len(real_collar)} virtual wells={len(virtual_collar)} '
          f'lithology-thickness max error={error:.2e} m')
    print(f'figure -> {figure}')


if __name__ == '__main__':
    main()
