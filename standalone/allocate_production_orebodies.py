import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.source_surface_mask import rasterize_closed_source_parts
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.orebody_grade import build_closed_orebody_mesh, leave_one_hole_out_grade_cv, _valid_intersections
from ACAWLR.orebody_resources import integrate_layer_part
from ACAWLR.production_orebody_allocation import assign_production_voxels, prism_cell_overlap_volume
from ACAWLR.standalone.audit_unified_resources import write_material
from ACAWLR.standalone.publish_production_thresholds import calculate_thresholds
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.visual.style import apply_acawlr_style
from ACAWLR.voxel_output_contract import output_domains


def interval_reference(controls, meta):
    shape = tuple(len(meta[axis + '_coords']) for axis in 'zyx')
    result = np.zeros(shape, dtype=bool)
    x_coords, y_coords, z_coords = (np.asarray(meta[axis + '_coords'], float) for axis in 'xyz')
    dx, dy, dz = np.asarray(meta['spacing'], float)
    for point in controls.itertuples():
        column = int(np.abs(x_coords - point.x).argmin())
        row = int(np.abs(y_coords - point.y).argmin())
        if abs(x_coords[column] - point.x) > dx / 2 + 1e-6 or abs(y_coords[row] - point.y) > dy / 2 + 1e-6:
            continue
        overlap = np.minimum(z_coords + dz / 2, point.top_z_m) - np.maximum(z_coords - dz / 2, point.bottom_z_m)
        result[overlap > 1e-9, row, column] = True
    return result


def cell_group_row(area, name, body_id, selected, cell_metal, grade, cell_volume, reference=None):
    count = int(selected.sum())
    volume = count * cell_volume
    metal = float(cell_metal[selected].sum())
    return {'area': area, 'group': name, 'orebody_id': body_id, 'production_cells': count,
            'volume_m3': volume, 'density_t_m3': 2.1, 'ore_tonnage_t': volume * 2.1,
            'mean_grade_pct': float(grade[selected].mean()) if count else np.nan,
            'contained_metal_t': metal,
            'source_reference_cells': int((selected & reference).sum()) if reference is not None else 0,
            'inferred_assignment_cells': int((selected & ~reference).sum()) if reference is not None else 0}


def plot_allocation(meta, body, group_ids, cell_metal, area, output, title=None, supplement_label=None):
    apply_acawlr_style()
    body_ids = list(range(1, 5 if area == 1 else 4))
    colors = ['#c2410c', '#2563eb', '#16a34a', '#9333ea'][:len(body_ids)] + ['#9ca3af']
    supplement_value = len(body_ids) + 1
    depths = np.argsort(-body.sum(axis=(1, 2)), kind='stable')[:3]
    dx, dy = np.asarray(meta['spacing'])[:2]
    extent = [meta['x_coords'][0] - dx / 2, meta['x_coords'][-1] + dx / 2,
              meta['y_coords'][0] - dy / 2, meta['y_coords'][-1] + dy / 2]
    figure, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(.5, supplement_value + 1.5), len(colors))
    for axis, depth in zip(axes.flat[:3], depths):
        display = np.where(group_ids[depth] < 0, supplement_value, group_ids[depth]).astype(float)
        axis.imshow(np.ma.masked_where(~body[depth], display), origin='lower', extent=extent,
                    interpolation='nearest', aspect='equal', cmap=cmap, norm=norm)
        axis.set_title('Z = {:.2f} m | {} selected cells'.format(meta['z_coords'][depth], int(body[depth].sum())))
    projection = np.where(body, cell_metal, 0.).sum(axis=0)
    image = axes.flat[3].imshow(np.ma.masked_where(~body.any(axis=0), projection), origin='lower',
                                extent=extent, aspect='equal', interpolation='nearest', cmap='YlOrRd')
    axes.flat[3].set_title('All groups: metal per XY column (t)')
    figure.colorbar(image, ax=axes.flat[3], label='t / XY cell', shrink=.75)
    for axis in axes.flat:
        axis.set_xlabel('X (m)')
        axis.set_ylabel('Y (m)')
        axis.ticklabel_format(style='plain', useOffset=False)
    legend = [Patch(facecolor=color, label='O{}'.format(body_id)) for body_id, color in zip(body_ids, colors)]
    legend.append(Patch(facecolor=colors[-1], label=supplement_label or 'Supplement / ambiguous / remote'))
    axes.flat[0].legend(handles=legend, fontsize=8, loc='upper left')
    figure.suptitle(title or ('Area{} | P >= 0.82 | unique bounded production-voxel allocation\n'
                    'Full-cell model quantities; allocation is an interpretation, not validated geological identity'.format(area)))
    figure.savefig(output / 'production_orebody_allocation.png', dpi=160)
    plt.close(figure)


def allocate_area(area, directory, grade_data, output, xy_limit_m, z_limit_m):
    volume = load_area_volume_from_excel(area, directory / 'voxel_predictions.xlsx')
    meta, grade = volume['voxel_meta'], np.asarray(volume['predicted_conditional_grade_pct'], float)
    prediction = output_domains(volume['probability_raw'], meta)['prediction']
    if area == 1:
        saved = aligned_masks(directory / 'production_interpretation_domains.npz', meta, ('geometry', 'excluded'))
        geometry, excluded = saved['geometry'], saved['excluded']
    else:
        saved = aligned_masks(directory / 'current_interpretation_masks.npz', meta, ('effective_geo_mask',))
        geometry, excluded = saved['effective_geo_mask'], np.zeros_like(prediction)
    totals, masks, _ = calculate_thresholds(volume, geometry, excluded, 2.1, (.82,))
    total, body = totals[0], masks['production_p820']
    if total['grade_missing_voxels']:
        raise ValueError('Cannot allocate a complete quantity with missing selected-cell grades')
    cell_volume = float(np.prod(meta['spacing']))
    cell_metal = np.where(body, grade / 100 * 2.1 * cell_volume, 0.)
    references, physical, mesh_records, cvs, cv_predictions = {}, {}, [], {}, []
    for body_id in range(1, 5 if area == 1 else 4):
        controls = _valid_intersections(grade_data, area, body_id)
        mesh = build_closed_orebody_mesh(grade_data, area, body_id)
        parts = [part for part in mesh.get('parts', []) if part.get('status') == 'ok']
        physical[body_id] = prism_cell_overlap_volume(parts, meta)
        source = rasterize_closed_source_parts(parts, meta)
        np.testing.assert_array_equal(source, physical[body_id] > 1e-8)
        references[body_id] = (source | interval_reference(controls, meta)) & prediction & ~excluded
        expected_volume = sum(integrate_layer_part(part)['volume_m3'] for part in parts)
        np.testing.assert_allclose(physical[body_id].sum(), expected_volume, rtol=1e-7, atol=1e-4)
        if physical[body_id].max() > cell_volume * (1 + 1e-7):
            raise ValueError('Within-body source meshes overlap; unique physical volume needs repair')
        cv = leave_one_hole_out_grade_cv(controls)
        cvs[body_id] = {'n_holes': int(controls.hole_id_norm.nunique()), 'supported': cv['supported'],
                        'reason': cv['reason'], **cv['metrics']}
        if not cv['predictions'].empty:
            cv_predictions.append(cv['predictions'].assign(area=area, orebody_id=body_id))
        mesh_records.append({'area': area, 'orebody_id': body_id, 'status': mesh['status'],
                             'boundary_status': mesh.get('boundary_status'), 'n_holes': cvs[body_id]['n_holes'],
                             'complete_source_volume_m3': expected_volume,
                             'source_intersection_cells': int(source.sum()),
                             'source_reference_cells': int(references[body_id].sum()),
                             'selected_source_overlap_volume_m3': float(physical[body_id][body].sum()),
                             'rejected_parts': [{'status': part.get('status'), 'polygon_index': part.get('polygon_index')}
                                                for part in mesh.get('parts', []) if part.get('status') != 'ok']})
    allocation = assign_production_voxels(body, references, meta['spacing'], xy_limit_m, z_limit_m)
    assigned, exact = allocation['orebody_id'], allocation['exact_reference']
    ids = assigned.copy()
    rows, components = [], []
    for body_id in references:
        row = cell_group_row(area, 'O{}'.format(body_id), body_id, assigned == body_id,
                             cell_metal, grade, cell_volume, references[body_id])
        cv = cvs[body_id]
        row.update(n_holes=cv['n_holes'], mae_pct=cv.get('mae_pct', np.nan), rmse_pct=cv.get('rmse_pct', np.nan),
                   cv_coverage=cv.get('coverage', np.nan), cv_reason=cv['reason'],
                   quantity_role='current_production_voxel_assignment_not_archived_surface_quantity')
        rows.append(row)
    for rank, component in enumerate(allocation['supplement_components'], start=1):
        selected = allocation['supplement_component'] == component['component']
        ids[selected] = -rank
        indices = np.argwhere(selected)
        row = cell_group_row(area, 'S{:03d}'.format(rank), -rank, selected, cell_metal, grade, cell_volume)
        row.update(component_rank=rank, ambiguous_cells=int((selected & allocation['ambiguous']).sum()))
        for axis, position in (('x', 2), ('y', 1), ('z', 0)):
            centers = np.asarray(meta[axis + '_coords'])[indices[:, position]]
            half = float(meta['spacing']['xyz'.index(axis)]) / 2
            row[axis + '_min'] = float(centers.min() - half)
            row[axis + '_max'] = float(centers.max() + half)
        components.append(row)
    supplement = body & (assigned == 0)
    supplement_row = cell_group_row(area, '补充量（零散或未能归属）', 0, supplement, cell_metal, grade, cell_volume)
    supplement_row.update(n_holes=np.nan, mae_pct=np.nan, rmse_pct=np.nan, cv_coverage=np.nan,
                          cv_reason='no_assigned_observed_orebody_identity', quantity_role='unvalidated_supplement_not_additional_to_area_total')
    rows.append(supplement_row)
    assert (ids[body] != 0).all() and (ids[~body] == 0).all()
    assert sum(row['production_cells'] for row in rows) == total['body_voxels']
    np.testing.assert_allclose(sum(row['contained_metal_t'] for row in rows), total['contained_metal_t'], rtol=1e-12)
    np.testing.assert_allclose(sum(row['contained_metal_t'] for row in components), supplement_row['contained_metal_t'], atol=1e-9)
    source_volumes = np.stack(list(physical.values()))
    physical_lower = source_volumes.max(axis=0)
    physical_upper = np.minimum(source_volumes.sum(axis=0), cell_volume)
    physical_exact = np.allclose(physical_lower[body], physical_upper[body], rtol=0., atol=1e-6)
    source_overlap_cells = body & (physical_upper > 1e-8)
    rootcause = {'area': area, 'selected_cells': int(body.sum()), 'full_cell_volume_m3': total['orebody_volume_m3'],
                 'source_prism_overlap_cells': int(source_overlap_cells.sum()),
                 'source_prism_overlap_cell_full_metal_t': float(cell_metal[source_overlap_cells].sum()),
                 'outside_accepted_source_prism_cells': int((body & ~source_overlap_cells).sum()),
                 'outside_accepted_source_prism_metal_t': float(cell_metal[body & ~source_overlap_cells].sum()),
                 'selected_physical_source_overlap_volume_lower_m3': float(physical_lower[body].sum()),
                 'selected_physical_source_overlap_volume_upper_m3': float(physical_upper[body].sum()),
                 'physical_source_union_exact_without_interbody_overlap': physical_exact,
                 'physical_union_exact_scope': 'selected_production_cells_only',
                 'physical_overlap_constant_current_cell_grade_metal_lower_t': float((physical_lower[body] * grade[body] * 2.1 / 100).sum()),
                 'physical_overlap_constant_current_cell_grade_metal_upper_t': float((physical_upper[body] * grade[body] * 2.1 / 100).sum()),
                 'physical_overlap_role': 'diagnostic_only_accepted_current_source_parts_no_production_volume_change_not_reserves',
                 'missing_source_body_meshes': [row['orebody_id'] for row in mesh_records if not row['complete_source_volume_m3']],
                 'allocation_exact_reference_cells': int(exact.sum()),
                 'allocation_inferred_named_cells': int(((assigned > 0) & ~exact).sum()),
                 'allocation_ambiguous_cells': int(allocation['ambiguous'].sum()),
                 'supplement_cells': int(supplement.sum()), 'supplement_components': len(components),
                 'source_boundary_caveat': 'outside accepted source mesh is not automatically barren; missing/partial and extrapolated bodies remain possible'}
    build_audit = json.loads((directory / 'geo_mask_build_audit.json').read_text(encoding='utf-8'))
    details = build_audit['mask_details']
    rootcause['saved_geometry_build'] = {key: details.get(key) for key in ('gempy_voxels', 'mask_voxels',
        'source_weights', 'z_buffer_m', 'gempy_thickness_m', 'observed_thickness_m', 'band_thickness_m')}
    lateral = details.get('observed_lateral_connection', {})
    rootcause['saved_geometry_build']['lateral_inferred_added_cells'] = lateral.get('added_voxels', 0)
    rootcause['saved_geometry_build']['lateral_role'] = lateral.get('role')
    sheet1 = pd.read_csv(directory / 'sheet1_mineralization_evidence.csv')
    recorded_lengths = sheet1.top_z_m - sheet1.bottom_z_m
    mineralized_lengths = pd.to_numeric(sheet1.mineralized, errors='coerce')
    rootcause['sheet1_positive_record_lengths'] = {
        'record_count': len(sheet1), 'sum_record_interval_length_m': float(recorded_lengths.sum()),
        'sum_reported_mineralized_length_m': float(mineralized_lengths.sum()),
        'record_length_to_reported_mineralized_ratio': float(recorded_lengths.sum() / mineralized_lengths.sum()),
        'reported_mineralized_exceeds_record_count': int((mineralized_lengths > recorded_lengths + 1e-6).sum()),
        'rasterization_uses_full_record_interval_if_mineralized_positive': True,
        'interpretation': 'interval occurrence geometry is not proof that the full record interval is mineralized'}
    rootcause['supplement_metal_t'] = supplement_row['contained_metal_t']
    rootcause['supplement_fraction_total_metal'] = supplement_row['contained_metal_t'] / total['contained_metal_t']
    if components:
        largest_supplement = max(components, key=lambda row: row['production_cells'])
        rootcause['largest_supplement_cells'] = largest_supplement['production_cells']
        rootcause['largest_supplement_metal_t'] = largest_supplement['contained_metal_t']
    sensitivity = []
    for xy_radius, z_radius in ((50., 5.), (100., 5.), (150., 5.), (100., 10.)):
        alternative = assign_production_voxels(body, references, meta['spacing'], xy_radius, z_radius)
        for body_id in [*references, 0]:
            selected = body & (alternative['orebody_id'] == body_id)
            sensitivity.append({'area': area, 'xy_limit_m': xy_radius, 'z_limit_m': z_radius,
                                'orebody_id': body_id, 'cells': int(selected.sum()),
                                'metal_t': float(cell_metal[selected].sum())})
    area_output = output / 'area{}'.format(area)
    area_output.mkdir()
    np.savez_compressed(area_output / 'production_voxel_allocation.npz', production_mask=body,
                        group_id=ids, orebody_id=assigned, exact_reference=exact,
                        ambiguous=allocation['ambiguous'],
                        normalized_reference_distance=allocation['normalized_reference_distance'],
                        **{name: meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')},
                        **{'source_reference_O{}'.format(body_id): reference for body_id, reference in references.items()},
                        **{'physical_overlap_O{}'.format(body_id): overlap for body_id, overlap in physical.items()})
    indices = np.argwhere(body)
    voxels = pd.DataFrame({'area': area, 'group_id': ids[body], 'orebody_id': assigned[body],
                           'x': np.asarray(meta['x_coords'])[indices[:, 2]], 'y': np.asarray(meta['y_coords'])[indices[:, 1]],
                           'z': np.asarray(meta['z_coords'])[indices[:, 0]], 'probability': volume['probability_raw'][body],
                           'predicted_grade_pct': grade[body], 'cell_volume_m3': cell_volume,
                           'metal_t': cell_metal[body], 'exact_source_reference': exact[body],
                           'ambiguous': allocation['ambiguous'][body],
                           'source_physical_overlap_lower_m3': physical_lower[body],
                           'source_physical_overlap_upper_m3': physical_upper[body]})
    voxels.to_csv(area_output / 'production_voxels.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(area_output / 'per_orebody.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(components).to_csv(area_output / 'supplement_components.csv', index=False, encoding='utf-8-sig')
    plot_allocation(meta, body, ids, cell_metal, area, area_output)
    print('Area{}: {} cells, {:.8f} t, named {} cells, supplement {} cells'.format(
        area, int(body.sum()), total['contained_metal_t'], int((assigned > 0).sum()), int(supplement.sum())), flush=True)
    return rows, components, mesh_records, cvs, cv_predictions, total, rootcause, sensitivity


def audit(workbook, area1, area2, output, xy_limit_m=100., z_limit_m=5.):
    workbook, area1, area2, output = (Path(path).resolve() for path in (workbook, area1, area2, output))
    if output.exists():
        raise FileExistsError('Use a new output directory')
    sources = [workbook]
    for area, directory in ((1, area1), (2, area2)):
        sources.extend([directory / 'voxel_predictions.xlsx', directory / 'geo_mask_build_audit.json',
                        directory / ('production_interpretation_domains.npz' if area == 1 else 'current_interpretation_masks.npz'),
                        directory / 'sheet1_mineralization_evidence.csv'])
    before = [fingerprint(path) for path in sources]
    workbook_stat = workbook.stat()
    for directory in (area1, area2):
        saved_fingerprint = json.loads((directory / 'geo_mask_build_audit.json').read_text(encoding='utf-8'))['source_workbook_fingerprint']
        if saved_fingerprint['size'] != workbook_stat.st_size or saved_fingerprint['mtime_ns'] != workbook_stat.st_mtime_ns:
            raise ValueError('Current source workbook no longer matches the saved production geometry provenance')
    _, grade_data = load_drillhole_frames(workbook)
    output.mkdir(parents=True)
    all_rows, components, meshes, predictions, totals, causes, sensitivity = [], [], [], [], [], [], []
    for area, directory in ((1, area1), (2, area2)):
        result = allocate_area(area, directory, grade_data, output, xy_limit_m, z_limit_m)
        rows, own_components, own_meshes, _, own_predictions, total, cause, own_sensitivity = result
        all_rows.extend(rows)
        components.extend(own_components)
        meshes.extend(own_meshes)
        predictions.extend(own_predictions)
        totals.append(total)
        causes.append(cause)
        sensitivity.extend(own_sensitivity)
    np.testing.assert_allclose([row['contained_metal_t'] for row in totals],
                               [5295.724280120339, 3340.087420970667], rtol=1e-10)
    table, total_table = pd.DataFrame(all_rows), pd.DataFrame(totals)
    cv_predictions = pd.concat(predictions, ignore_index=True)
    tables = {'per_orebody': table, 'area_totals': total_table, 'supplement_components': pd.DataFrame(components),
              'source_meshes': pd.DataFrame(meshes), 'whole_hole_predictions': cv_predictions,
              'allocation_sensitivity': pd.DataFrame(sensitivity)}
    for name, frame in tables.items():
        frame.to_csv(output / (name + '.csv'), index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / '两矿区_生产体素分矿体金属量.xlsx', engine='xlsxwriter') as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        for area in (1, 2):
            pd.read_csv(output / 'area{}'.format(area) / 'production_voxels.csv').to_excel(
                writer, sheet_name='area{}_production_voxels'.format(area), index=False)
    roman = {1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ'}
    blocks = [('title', '两矿区生产体素分矿体含金属量与零散补充量'),
              ('paragraph', '两矿区均保持保存的生产几何、原始概率、预测条件品位和P≥0.82筛选不变。'
               '每个选中体素按50 m×50 m×5 m=12500 m³满单元、密度2.1 t/m³计算，'
               '金属量=体积×密度×预测条件品位/100，不再乘矿化概率。补充量已包含在全区总量内，不能再次相加。'),
              ('paragraph', '分配规则：按当前源工作簿构建各矿体可接受的封闭顶底面三角柱，'
               '以与三角柱有正体积重叠的体素及本矿体实际钻孔交段体素为归属参考。'
               '源边界不完整或两孔不足的矿体只使用可用部分及实际孔段，不虚造完整矿体。'
               '先按参考体素零距离归属，再在XY尺度{} m、Z尺度{} m的归一化椭球距离≤1内按最近参考归属；'
               '等距冲突和超过支持距离的体素保留为补充量，补充量按26邻域连通块逐块编号。'
               '这里的补充量包含零散小块及大块未归属区，并不把所有未归属区都称为零散矿体。'.format(xy_limit_m, z_limit_m)),
              ('paragraph', '该规则是明确披露的生产数量分配解释，不是网络训练出的矿体身份，'
               '不保证各矿体地质边界唯一正确。已导出逐体素归属和50/100/150 m、Z5/10 m分配敏感性，'
               '改变分配距离只改变分项，不改变全区体素数和金属量。留孔MAE/RMSE重新按当前矿体控制孔计算，'
               '仅评价本矿体IDW品位，不是神经网络独立测试误差，也不是资源量误差。'
               '总量先按未舍入值合计再保留两位小数，显示分项相加可能与显示合计存在0.01 t舍入差。')]
    for area in (1, 2):
        own_rows = []
        for row in table.loc[table.area.eq(area)].itertuples():
            known = row.orebody_id > 0
            own_rows.append([roman[row.orebody_id] if known else '零散/未归属补充量',
                             str(int(row.n_holes)) if known else '—',
                             '{:.5f}'.format(row.mae_pct) if np.isfinite(row.mae_pct) else '不支持' if known else '—',
                             '{:.5f}'.format(row.rmse_pct) if np.isfinite(row.rmse_pct) else '不支持' if known else '—',
                             '{:.1%}'.format(row.cv_coverage) if np.isfinite(row.cv_coverage) else '—',
                             str(row.production_cells), '{:.2f}'.format(row.contained_metal_t)])
        total = totals[area - 1]
        own_rows.append(['全区合计', '—', '—', '—', '—', str(total['body_voxels']), '{:.2f}'.format(total['contained_metal_t'])])
        blocks.append(('table', ('Area{}：P≥0.82生产体素分矿体表'.format(area),
                                ['矿体', '孔数', '留孔MAE（百分点）', '留孔RMSE（百分点）',
                                 '留孔覆盖率', '生产体素数', '模型金属量（t）'], own_rows)))
    blocks.append(('heading', 'Area2旧新数量为何相差较大'))
    blocks.append(('paragraph', '220.23 t旧值为Ⅱ、Ⅲ号支持域物理厚度积分加Ⅰ号100 m扩展情景；'
                   '当时生产门槛保留0.60，扩展筛选另用0.50。当前P≥0.82体积1125万m³，旧体积77.13万m³。'
                   '展示掩膜融合Sheet1多段见矿记录并保留完整记录区间、扩展缓冲和横向走廊，再按满体素作为物理矿石体积，'
                   '这是数量偏大的根本口径风险，而非提高概率门槛导致增加。'))
    for cause in causes:
        build = cause['saved_geometry_build']
        recorded = cause['sheet1_positive_record_lengths']
        blocks.append(('paragraph', 'Area{}更直接的厚度语义检查：Sheet1正记录共{}条，记录区间长度合计{:.2f} m，'
                       '而mineralized字段报告的矿化厚度合计{:.2f} m，前者为后者{:.3f}倍。'
                       'sheet1_evidence.py仅以mineralized>0判定后保留整个编录区间，并没有按矿化厚度缩减体积；'
                       '这样做可表示该区间存在矿化，但不能证明整段都是矿石。'
                       '再把它用于层厚融合、横向连接及满体素金属量核算，会把“出现矿化的记录区间”与“实际矿化厚度”混为一谈。'
                       '以上为各记录长度合计，不是跨孔可相加的矿体真厚度；字段超过记录长度的异常有{}条，需另行质控。'.format(
                           cause['area'], recorded['record_count'], recorded['sum_record_interval_length_m'],
                           recorded['sum_reported_mineralized_length_m'], recorded['record_length_to_reported_mineralized_ratio'],
                           recorded['reported_mineralized_exceeds_record_count'])))
        blocks.append(('paragraph', 'Area{}：保存的GemPy源体素{}个，最终融合几何{}个；'
                       '源GemPy累计厚度中位数{} m，Sheet1累计厚度中位数{} m，融合域累计厚度中位数{} m；'
                       '横向解释走廊记录新增{}体素。以上为构建阶段数据，不能把这些计数简单叠加或全部称为真实矿厚。'
                       '当前P≥0.82有{}体素、{:.2f} t位于可接受源封闭三角柱之外；'
                       '这些体素可能是扩展解释、其他见矿记录、缺失源矿体或补充量，并不自动等于无矿。'.format(
                           cause['area'], build['gempy_voxels'], build['mask_voxels'],
                           build['gempy_thickness_m']['median'], build['observed_thickness_m']['median'],
                           build['band_thickness_m']['median'], build['lateral_inferred_added_cells'],
                           cause['outside_accepted_source_prism_cells'], cause['outside_accepted_source_prism_metal_t'])))
        blocks.append(('paragraph', 'Area{}源几何重叠诊断：按三角柱与体素实际交叠体积计算，'
                       '选中体素内可接受源部分占体积{:.2f}–{:.2f} m³；'
                       '仍沿用当前每体素预测品位时，诊断金属量{:.2f}–{:.2f} t。'
                       '这是源部分的诊断上下界，不是全区修正储量，尤其不包含没有完整源几何的矿体及解释扩展；'
                       '本次不据此削减或改写已采用的生产体素总量。'.format(
                           cause['area'], cause['selected_physical_source_overlap_volume_lower_m3'],
                           cause['selected_physical_source_overlap_volume_upper_m3'],
                           cause['physical_overlap_constant_current_cell_grade_metal_lower_t'],
                           cause['physical_overlap_constant_current_cell_grade_metal_upper_t'])))
        blocks.append(('paragraph', 'Area{}未归属补充量{:.2f} t，占全区模型金属量{:.2%}，共{}个连通块；'
                       '最大未归属块{}个体素、{:.2f} t。因此不能把它们全部描述为少量零散矿体，'
                       '更不能声称现有源矿体已解释全区高值。分配结果暴露了生产域与已编号矿体之间的显著不一致，'
                       '需要后续地质核验；本次按要求完整保留并单列，不为了降低补充量而扩大归属距离。'.format(
                           cause['area'], cause['supplement_metal_t'], cause['supplement_fraction_total_metal'],
                           cause['supplement_components'], cause.get('largest_supplement_cells', 0),
                           cause.get('largest_supplement_metal_t', 0.))))
    blocks.extend([('paragraph', '当前源数据与历史归档不同，Area1Ⅰ号当前有效控制孔为12口而非旧11口，'
                    '因此本表孔数及留孔误差使用当前重新计算结果。Area2Ⅰ号仅2口，留孔评价按至少3孔规则不支持；'
                    '其已编号归属仅为实际孔段及有界邻近解释，不代表已建立可靠完整曲面。'),
                   ('paragraph', '表中数值均为满体素模型含金属量，不等同于已证实经济储量。'
                    '如需改为物理矿厚核算，应另外固定工业边界、矿体顶底面及体积填充规则后重新计算，'
                    '不能一边保留满体素展示域、一边把其全部体积称为真实矿石体积。原第5章.docx不修改、不备份。')])
    write_material(blocks, output / '第5章_两矿区生产体素分矿体金属量.docx', output / '第5章_两矿区生产体素分矿体金属量.md')
    if before != [fingerprint(path) for path in sources]:
        raise ValueError('Scientific source files changed during allocation')
    report = {'status': 'complete', 'date': '2026-11-26', 'inputs': before, 'source_inputs_unchanged': True,
              'threshold': .82, 'xy_limit_m': xy_limit_m, 'z_limit_m': z_limit_m,
              'named_vs_supplement_policy': 'unique_nearest_bounded_source_reference_ties_or_remote_supplement_26connected',
              'all_voxels_assigned_exactly_once': True, 'all_area_totals_conserved': True,
              'new_body_identity_is_interpretation_not_trained_label': True,
              'source_workbook_matches_saved_geometry_size_and_mtime': True,
              'per_orebody': all_rows, 'area_totals': totals, 'rootcause': causes,
              'training_performed': False, 'inference_performed': False,
              'probability_or_grade_modified': False, 'original_chapter_modified': False}
    (output / 'audit.json').write_text(json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(table[['area', 'group', 'n_holes', 'production_cells', 'contained_metal_t']].to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description='Allocate fixed production voxels to current source orebodies and supplemental components')
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--area1', type=Path, default=Path('ACAWLR/figure/area1_retrain_connected_20261121/production'))
    parser.add_argument('--area2', type=Path, default=Path('ACAWLR/figure/voxel/area2'))
    parser.add_argument('--xy-limit-m', type=float, default=100.)
    parser.add_argument('--z-limit-m', type=float, default=5.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.workbook, args.area1, args.area2, args.output, args.xy_limit_m, args.z_limit_m)


if __name__ == '__main__':
    main()
