"""Refresh Excel-based body quantities, native Sheet7 comparisons and populations."""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data_utils import DRILLHOLE_PATH
from ..geo_modeling.projection_source import load_geology_projection
from ..orebody_resources import export_surface_resources
from ..run_example import load_interval_data
from ..sample_count_audit import export_sample_inventory
from ..sheet7_reference import load_sheet7_reference
from ..visual.style import apply_acawlr_style
from ..visual.uranium_viz import write_uranium_comparison
from ..voxel_prediction_config import ORE_DENSITY_T_M3


def correlation_diagnostics(old_audits, new_audits, directory):
    rows = []
    for area, audit in new_audits.items():
        old = old_audits.get(area, {}).get('full_common_domain', {})
        for name, metrics in [('Old resampled headline', old),
                               ('Input native / no attenuation', audit['constraint_stage_metrics']['input_before_cap_and_distance']),
                               ('Native / cap only', audit['constraint_stage_metrics']['cap_only']),
                               ('Native / cap and distance', audit['full_common_domain'])]:
            rows.append(dict(area=area, stage=name, n=metrics.get('n', 0), pearson=metrics.get('pearson'),
                             mae=metrics.get('mae'), spatially_independent=False,
                             role='descriptive_reference_comparison_not_validation_or_model_selection'))
    table = pd.DataFrame(rows)
    table.to_excel(directory / 'uranium_correlation_stage_comparison.xlsx', index=False)
    apply_acawlr_style()
    figure, axes = plt.subplots(1, len(new_audits), figsize=(6 * len(new_audits), 6), squeeze=False, layout='constrained')
    for axis, (area, audit) in zip(axes.ravel(), new_audits.items()):
        selected = table[table.area.eq(area)]
        values = selected.pearson.to_numpy(float)
        axis.bar(np.arange(len(values)), values, color=['#fdd49e', '#fdbb84', '#fc8d59', '#d94801'])
        for index, item in enumerate(selected.itertuples()):
            label = f'r={item.pearson:.4f}\nn={item.n:,}' if np.isfinite(item.pearson) else f'Undefined\nn={item.n:,}'
            axis.text(index, (item.pearson if np.isfinite(item.pearson) else 0) + .035, label, ha='center', fontsize=9)
        axis.axhline(0, color='grey', linewidth=.8)
        axis.set(xticks=np.arange(4), xticklabels=['Old display\npixels', 'Native\ninput', 'Native\ncap', 'Native\ncap+distance'],
                 ylim=(-.45, .85), ylabel='Pearson r', title=f'area{area} | unsmoothed metrics')
    figure.suptitle('相关性分阶段审计：不旋转参考图、不按 Sheet7 选参、不把平滑当精度提升', fontsize=13)
    figure.savefig(directory / 'uranium_correlation_stage_comparison.png', dpi=170, bbox_inches='tight')
    plt.close(figure)
    return table


def run(workbook, root, checkpoint_root, density):
    frame, _, _, _, _, split = load_interval_data(str(workbook), load_uranium_ref=False)
    raw = pd.read_excel(workbook, sheet_name='Sheet1')
    body_rows = export_surface_resources(split['grade_data'], root, density)
    print('[INFO] body surface resources generated; unsupported boundaries remain unavailable', flush=True)
    uranium_dir = root.parent / 'uranium'
    history = uranium_dir / ('audit_before_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    history.mkdir(parents=True, exist_ok=True)
    old_audits, new_audits = {}, {}
    reference = load_sheet7_reference(workbook)
    for area in (1, 2, 3):
        for path in uranium_dir.glob(f'*_{area}.*'):
            if path.is_file():
                shutil.copy2(path, history / path.name)
        old_path = uranium_dir / f'uranium_compare_{area}.json'
        if old_path.exists():
            old_audits[area] = json.loads(old_path.read_text('utf-8'))
        values, grid_x, grid_y, info = load_geology_projection(root / f'area{area}')
        classified = split.get('classified_holes')
        if classified is not None:
            classified = classified[classified.mining_area.eq(area)]
        controls = frame[frame.mining_area.eq(area)]
        new_audits[area] = write_uranium_comparison(area, values, grid_x, grid_y, reference, uranium_dir, info,
                                                   borehole_table=classified, constraint_borehole_table=controls)
        result = new_audits[area]['full_common_domain']
        print(f'[INFO] area{area} native comparison n={result["n"]} Pearson={result["pearson"]}', flush=True)
    correlation_diagnostics(old_audits, new_audits, uranium_dir)
    inventory, checks = export_sample_inventory(frame, split, raw, root, checkpoint_root)
    print(f'[INFO] sample audit: {len(checks)} checks, {(checks.status == "mismatch").sum()} mismatches', flush=True)
    return body_rows, inventory, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--root', type=Path, default=Path(__file__).parents[1] / 'figure' / 'voxel')
    parser.add_argument('--checkpoints', type=Path, default=Path(__file__).parents[1] / 'checkpoints')
    parser.add_argument('--density-t-m3', type=float, default=ORE_DENSITY_T_M3)
    parser.add_argument('--samples-only', action='store_true')
    args = parser.parse_args()
    if args.samples_only:
        frame, _, _, _, _, split = load_interval_data(str(args.workbook), load_uranium_ref=False)
        export_sample_inventory(frame, split, pd.read_excel(args.workbook, sheet_name='Sheet1'), args.root, args.checkpoints)
    else:
        run(args.workbook, args.root, args.checkpoints, args.density_t_m3)


if __name__ == '__main__':
    main()
