"""Rebuild source geometry and resource summaries without fitting a network.

Frozen archived probabilities, grades, density and threshold allow changes to
the geological domain to be audited independently of a new model run.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.geo_modeling.current_geo_mask import build_current_geo_mask
from ACAWLR.geo_modeling.mask_policy import resolve_interpretation_mask_policy
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.geo_modeling.stratiform_mask import load_geo_mask_for
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.geology_products import write_geology_products
from ACAWLR.hole_classification import load_sheet9_hole_classification, attach_hole_classes
from ACAWLR.orebody_resources import export_surface_resources
from ACAWLR.visual.resource_summary import calculate_resource_summary, plot_resource_summary
from ACAWLR.voxel_output_contract import interpretation_domains


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def align_grade_table(frame, meta):
    """Place exported grades only at matching cell centres; never extrapolate."""
    if frame.duplicated(['x', 'y', 'z']).any():
        raise ValueError('duplicate grade coordinates')
    indices = []
    for axis in 'zyx':
        coordinates = np.asarray(meta[axis+'_coords'])
        values = frame[axis].to_numpy(float)
        index = np.searchsorted(coordinates, values)
        index = np.clip(index, 0, len(coordinates)-1)
        left = np.maximum(index-1, 0)
        index = np.where(abs(coordinates[left]-values) < abs(coordinates[index]-values), left, index)
        if not np.allclose(coordinates[index], values, atol=1e-5, rtol=0):
            raise ValueError('grade coordinates do not match probability grid')
        indices.append(index)
    result = np.full(tuple(len(meta[a+'_coords']) for a in 'zyx'), np.nan)
    result[tuple(indices)] = frame.predicted_conditional_grade_pct.to_numpy(float)
    return result


def flat_row(row):
    return {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
            for k, v in row.items()}


def finish_figures(archive, workbook, output, probability, meta, body, grade, old_mask, mask, grade_data):
    """Keep dependent grade/projection figures on the rebuilt geometry."""
    import matplotlib.pyplot as plt
    from ACAWLR.geo_modeling.rebuild_grade_outputs import rebuild_grade_outputs
    from ACAWLR.geo_modeling.projection_source import load_geology_projection
    from ACAWLR.sheet7_reference import load_sheet7_reference
    from ACAWLR.visual.uranium_viz import write_uranium_comparison
    from ACAWLR.visual.grade_viz import plot_orebody_grade_3d
    from ACAWLR.visual.style import apply_acawlr_style

    apply_acawlr_style()
    directory = output/'voxel/area1'
    rebuild_grade_outputs(workbook, output/'voxel', areas=(1,), orebody_ids={1: [4]})
    grade_result = dict(conditional_grade_pct=grade, grade_valid_mask=np.isfinite(grade),
                        grade_semantics='model_prediction_including_unvalidated_extrapolation')
    figure = plot_orebody_grade_3d(probability, meta, body_mask=body, grade_result=grade_result,
        area_label='area1', title_suffix='地质约束矿体 P≥0.60；新增区缺失预测品位',
        save_path=directory/'probability_grade_3d_predicted.png')
    if figure is not None:
        plt.close(figure)
    values, x, y, info = load_geology_projection(directory)
    old = json.loads((archive/'uranium/uranium_compare_1.json').read_text(encoding='utf-8'))
    info['comparison_constraints'] = {k: old['constraint'][k] for k in ('distance_scale_m', 'max_distance_m')}
    holes = load_sheet9_hole_classification(workbook, area_ids=(1,))
    uranium = write_uranium_comparison(1, values, x, y, load_sheet7_reference(workbook),
        output/'uranium', info, borehole_table=holes, constraint_borehole_table=holes)
    extent = (meta['x_coords'][0]-meta['spacing'][0]/2, meta['x_coords'][-1]+meta['spacing'][0]/2,
              meta['y_coords'][0]-meta['spacing'][1]/2, meta['y_coords'][-1]+meta['spacing'][1]/2)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), layout='constrained')
    for ax, field, title in zip(axes, (old_mask, mask, mask & ~old_mask),
                               ('旧地质掩膜', '重建地质掩膜', '新增地质掩膜')):
        ax.imshow(np.where(field.any(axis=0), field.sum(axis=0)*meta['spacing'][2], np.nan),
                  origin='lower', extent=extent, cmap='Blues', vmin=0, vmax=100)
        for polygon in grade_data['polygons']:
            if polygon['area_id'] == 1 and polygon['orebody_id'] == 4:
                ring = np.asarray(polygon['vertices'])
                ring = np.vstack((ring, ring[:1]))
                ax.plot(ring[:, 0], ring[:, 1], color='#d62728', lw=1.5)
        ax.set(xlim=(699950, 701500), ylim=(4665200, 4666200), title=f'{title}：{field.sum():,} 格',
               xlabel='X (m)', ylabel='Y (m)')
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.tick_params(labelsize=8)
    fig.suptitle('研究区1 / 4号矿体附近：源闭合曲面补入地质有效域（红线为源边界）')
    fig.savefig(output/'geomask_before_after.png', dpi=180)
    plt.close(fig)
    return uranium['full_common_domain']


def run(archive, workbook, output, area=1, geometry_only=False):
    archive, workbook, output = map(lambda p: Path(p).resolve(), (archive, workbook, output))
    original = archive/'voxel'/f'area{area}'
    directory = output/'voxel'/f'area{area}'
    directory.mkdir(parents=True, exist_ok=True)
    inputs = [workbook, original/'voxel_predictions.xlsx', original/'predicted_grade.xlsx',
              original/'asppn_probability_inference_raw.npz', original/'gempy_stratiform_geo_mask.npz']
    hashes = {str(p): digest(p) for p in inputs}
    print('Loading archived probability Excel', flush=True)
    volume = load_area_volume_from_excel(area, original/'voxel_predictions.xlsx')
    probability, meta = volume['probability_raw'], volume['voxel_meta']
    with np.load(original/'asppn_probability_inference_raw.npz') as raw:
        np.testing.assert_allclose(probability, raw['probability_raw'], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(meta['inference_domain_mask'], raw['inference_domain_mask'])
        np.testing.assert_array_equal(meta['valid_mask'], raw['valid_mask'])
    old_audit = json.loads((original/'geo_mask_build_audit.json').read_text(encoding='utf-8'))
    policy = resolve_interpretation_mask_policy(area, meta)
    if policy != old_audit['mask_details']['mask_policy']:
        raise ValueError('mask policy changed: coordinate-only comparison would be confounded')
    old_mask, _ = load_geo_mask_for(original/'gempy_stratiform_geo_mask.npz', probability.shape,
        meta['x_coords'], meta['y_coords'], meta['z_coords'])
    print('Building current-source geo_mask', flush=True)
    mask, info = build_current_geo_mask(area, meta, directory, workbook)
    if mask is None or info.get('gempy_failure'):
        raise RuntimeError(f'Incomplete GemPy reconstruction: {info}')
    changed = dict(old_geo_mask_cells=int(old_mask.sum()), new_geo_mask_cells=int(mask.sum()),
                   added_cells=int((mask & ~old_mask).sum()), removed_cells=int((old_mask & ~mask).sum()))
    print('MASK_CHANGE', json.dumps(changed), flush=True)
    (output/'mask_change.json').write_text(json.dumps(changed, indent=2), encoding='utf-8')
    if geometry_only:
        return changed
    intervals, grade_data = load_drillhole_frames(workbook)
    controls = intervals[intervals.mining_area.eq(area)].copy()
    controls = attach_hole_classes(controls, load_sheet9_hole_classification(workbook, area_ids=(area,)), area=area)
    print('Rendering geology products and recalculating domain volumes', flush=True)
    products = write_geology_products(area, probability, meta, mask, directory,
        original/'voxel_predictions.xlsx', volume['sheet_name'], borehole_points=controls,
        geometry_evidence=info)
    old_controls = np.zeros(probability.shape[1:], bool)
    for point in info['source_borehole_controls']:
        ix = abs(meta['x_coords']-point['x']).argmin()
        iy = abs(meta['y_coords']-point['y']).argmin()
        if abs(meta['x_coords'][ix]-point['x']) <= meta['spacing'][0]/2+1e-6 and abs(meta['y_coords'][iy]-point['y']) <= meta['spacing'][1]/2+1e-6:
            old_controls[iy, ix] = True
    old_domain = interpretation_domains(probability, meta, old_mask, policy['boundary_m'], old_controls)['geology']
    grade_frame = pd.read_excel(original/'predicted_grade.xlsx')
    grade = align_grade_table(grade_frame, meta)
    previous = pd.read_excel(archive/'voxel/orebody_resource_summary.xlsx')
    old_row = previous.loc[previous.area.eq(area)].iloc[0]
    threshold, density = float(old_row.threshold), float(old_row.density_t_m3)
    old_calc, old_body = calculate_resource_summary(probability, meta, old_domain, grade, area, threshold, density)
    # The reconstructed baseline must reproduce the archived calculation.
    assert old_calc['body_voxels'] == int(old_row.body_voxels)
    np.testing.assert_allclose(old_calc['contained_metal_t'], old_row.contained_metal_t, rtol=1e-7)
    row, body = calculate_resource_summary(probability, meta, products['domains']['geology'],
        grade, area, threshold, density)
    row.update(grade_source=str(original/'predicted_grade.xlsx'),
               grade_policy='frozen_archived_predictions_no_new_fit_no_gap_filling',
               source_workbook_sha256=hashes[str(workbook)],
               missing_grade_body_voxels=int((body & ~np.isfinite(grade)).sum()),
               contained_metal_scope='covered_grade_cells_only' if not np.isfinite(grade[body]).all() else 'full_model_body')
    # Independent sum verifies exported quantity units and coverage.
    graded = body & np.isfinite(grade) & (grade >= 0)
    np.testing.assert_allclose(row['orebody_volume_m3'], body.sum()*np.prod(meta['spacing']))
    np.testing.assert_allclose(row['contained_metal_t'], np.sum(grade[graded]/100)*np.prod(meta['spacing'])*density)
    indices = np.argwhere(body)
    cells = pd.DataFrame({axis: meta[axis+'_coords'][indices[:, i]] for axis, i in zip('xyz', (2, 1, 0))})
    cells['probability_raw'] = probability[body]
    cells['grade_pct'] = grade[body]
    cells['grade_available'] = np.isfinite(grade[body])
    cells['cell_volume_m3'] = float(np.prod(meta['spacing']))
    cells['ore_tonnage_t'] = cells.cell_volume_m3*density
    cells['contained_metal_t'] = cells.ore_tonnage_t*cells.grade_pct/100
    cells['added_to_old_body'] = ~old_body[body]
    with pd.ExcelWriter(directory/'resource_calculation_chain.xlsx') as writer:
        pd.DataFrame([flat_row(row)]).to_excel(writer, sheet_name='summary', index=False)
        cells.to_excel(writer, sheet_name='selected_cells', index=False)
        pd.DataFrame([flat_row(old_calc), flat_row(row)]).assign(version=['old_mask_reproduced','rebuilt_mask']).to_excel(writer, sheet_name='before_after', index=False)
    pd.DataFrame([flat_row(row)]).to_excel(directory/'orebody_resource_summary.xlsx', index=False)
    plot_resource_summary([row], directory/'orebody_resource_summary.png')
    combined = pd.concat([previous[~previous.area.eq(area)], pd.DataFrame([flat_row(row)])], ignore_index=True).sort_values('area')
    combined.to_excel(output/'voxel/orebody_resource_summary.xlsx', index=False)
    combined.to_csv(output/'voxel/orebody_resource_summary.csv', index=False, encoding='utf-8-sig')
    plot_resource_summary(combined.to_dict('records'), output/'voxel/orebody_resource_summary.png')
    # Preserve grade tables for source-surface sampling; do not train a new head.
    for other in (1, 2, 3):
        path = archive/'voxel'/f'area{other}'/'predicted_grade.xlsx'
        if path.exists():
            dest = output/'voxel'/f'area{other}'/'predicted_grade.xlsx'
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
    surface = export_surface_resources(grade_data, output/'voxel', density)
    totals = []
    for number, group in surface.groupby('area'):
        available = group[group.volume_m3.notna()]
        total_volume = float(available.volume_m3.sum())
        metal = float(available.source_contained_metal_t.sum())
        totals.append(dict(area=int(number), volume_m3=total_volume, density_t_m3=density,
            ore_tonnage_t=total_volume*density, source_mean_grade_pct=metal/(total_volume*density)*100,
            source_contained_metal_t=metal, supported_bodies=len(available),
            complete_bodies=int(group.status.eq('ok').sum()),
            quantity_role='supported_source_surface_not_economic_reserve'))
    pd.DataFrame(totals).to_excel(output/'voxel/source_resource_area_totals.xlsx', index=False)
    uranium_metrics = finish_figures(archive, workbook, output, probability, meta, body,
                                     grade, old_mask, mask, grade_data)
    final = dict(area=area, source_hashes=hashes, mask_change=changed, probability_unchanged=True,
        training_support_unchanged=True, no_network_training=True, mask_policy=policy,
        old_resource=old_calc, new_resource=row, source_area_totals=totals,
        uranium_metrics=uranium_metrics,
        source_body_rows=surface[surface.area.eq(area)].to_dict('records'),
        verification=dict(archived_baseline_reproduced=True, independent_cell_sum_passed=True))
    for path, expected in hashes.items():
        assert digest(path) == expected, f'input changed: {path}'
    (output/'rebuild_manifest.json').write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding='utf-8')
    print('RESOURCE_RESULT', json.dumps(row, ensure_ascii=True), flush=True)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    run(args.archive, args.workbook, args.out, geometry_only=args.geometry_only)
