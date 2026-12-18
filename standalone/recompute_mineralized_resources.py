import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

from ACAWLR.data_utils import DRILLHOLE_PATH
from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.mineralized_volume import thin_body_segments, constrain_logged_segments, integrate_segments
from ACAWLR.orebody_continuity import _collapse_hole_intersections
from ACAWLR.orebody_grade import _valid_intersections, _interpolate_surface
from ACAWLR.standalone.audit_unified_resources import write_material
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.visual.style import apply_acawlr_style
from ACAWLR.voxel_output_contract import output_domains


THRESHOLDS = (.82, .60)


def logged_columns(intervals, meta):
    columns, records = {}, []
    for source_row, point in intervals.loc[intervals.mining_area.eq(1)].iterrows():
        column = int(np.abs(meta['x_coords'] - point.x).argmin())
        row = int(np.abs(meta['y_coords'] - point.y).argmin())
        if abs(meta['x_coords'][column] - point.x) > meta['spacing'][0] / 2 + 1e-6 or abs(
                meta['y_coords'][row] - point.y) > meta['spacing'][1] / 2 + 1e-6:
            raise ValueError('Production grid does not cover a source hole')
        bottom, top = float(point.z_bottom_absolute), float(point.z_top_absolute)
        mineralized = float(point.mineralized)
        status = 'valid'
        if not np.isfinite([bottom, top, mineralized]).all() or top <= bottom or mineralized < 0:
            status = 'invalid_or_missing_record'
        elif mineralized > top - bottom + 1e-6:
            status = 'invalid_mineralized_exceeds_record'
        record = {'bottom': bottom, 'top': top, 'mineralized': mineralized, 'status': status,
                  'hole_id': str(point.hole_id), 'source_frame_index': int(source_row),
                  'row': row, 'column': column, 'hole_x': float(point.x), 'hole_y': float(point.y)}
        columns.setdefault((row, column), []).append(record)
        records.append(record)
    return columns, pd.DataFrame(records)


def modeled_surfaces(grade_data, meta, morphology_ids, columns):
    yy, xx = np.meshgrid(meta['y_coords'], meta['x_coords'], indexing='ij')
    queries = np.column_stack([xx.ravel(), yy.ravel()])
    for (row, column), records in columns.items():
        if len({record['hole_id'] for record in records}) == 1:
            queries[row * xx.shape[1] + column] = [records[0]['hole_x'], records[0]['hole_y']]
    surfaces, controls = {}, []
    for body_id in range(1, 5):
        own, ambiguous = _collapse_hole_intersections(_valid_intersections(grade_data, 1, body_id))
        if ambiguous or len(own) < 3:
            raise ValueError('Thin-body interpolation requires unambiguous own-body controls')
        np.testing.assert_allclose(own.top_z_m - own.bottom_z_m, own.thickness_m, rtol=0, atol=1e-6)
        xy = own[['x', 'y']].to_numpy(float)
        top, distance = _interpolate_surface(xy, own.top_z_m.to_numpy(float), queries)
        bottom, _ = _interpolate_surface(xy, own.bottom_z_m.to_numpy(float), queries)
        inside = Delaunay(xy).find_simplex(queries, tol=1e-8) >= 0
        footprint = (morphology_ids == body_id).any(axis=0)
        surfaces[body_id] = {'top': top.reshape(xx.shape), 'bottom': bottom.reshape(xx.shape),
                             'footprint': footprint, 'inside_control_hull': inside.reshape(xx.shape),
                             'nearest_own_control_m': distance.reshape(xx.shape)}
        controls.append(own.assign(area=1, orebody_id=body_id))
    return surfaces, pd.concat(controls, ignore_index=True)


def plot_results(meta, fills, metals, summary, output):
    apply_acawlr_style()
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), layout='constrained')
    dx, dy, dz = np.asarray(meta['spacing'], float)
    extent = [meta['x_coords'][0] - dx / 2, meta['x_coords'][-1] + dx / 2,
              meta['y_coords'][0] - dy / 2, meta['y_coords'][-1] + dy / 2]
    for index, threshold in enumerate(THRESHOLDS):
        key = 'p{:03d}'.format(round(threshold * 1000))
        thickness = fills[key].sum(axis=0) * dz
        projected = metals[key].sum(axis=0)
        for axis, values, label in ((axes[index, 0], thickness, 'Accounted mineralized thickness (m)'),
                                     (axes[index, 1], projected, 'Model metal per XY cell (t)')):
            image = axis.imshow(np.ma.masked_where(values <= 0, values), origin='lower', extent=extent,
                                cmap='YlOrRd', interpolation='nearest', aspect='equal')
            figure.colorbar(image, ax=axis, shrink=.75, label=label)
            axis.set_xlabel('X (m)')
            axis.set_ylabel('Y (m)')
            axis.ticklabel_format(style='plain', useOffset=False)
            axis.set_title('P >= {:.2f} | {:.2f} t | {}'.format(threshold, summary[index]['metal_t'], label))
    figure.suptitle('Area1 | Thin mineralized-body block integration\n'
                    'Modeled partial occupancy, not full logged intervals; inferred portions are not observations')
    figure.savefig(output / 'mineralized_volume_comparison.png', dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    for index, threshold in enumerate(THRESHOLDS):
        key = 'p{:03d}'.format(round(threshold * 1000))
        depths = np.argsort(-fills[key].sum(axis=(1, 2)), kind='stable')[:3]
        for axis, depth in zip(axes[index], depths):
            values = fills[key][depth]
            image = axis.imshow(np.ma.masked_where(values <= 0, values), origin='lower', extent=extent,
                                cmap='YlOrRd', vmin=0., vmax=1., interpolation='nearest', aspect='equal')
            axis.set_title('P >= {:.2f} | Z = {:.2f} m'.format(threshold, meta['z_coords'][depth]))
            axis.set_xlabel('X (m)')
            axis.set_ylabel('Y (m)')
            axis.ticklabel_format(style='plain', useOffset=False)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=.7, label='Accounted mineralized fraction of cell (0-1)')
    figure.suptitle('Area1 | Fractional-volume resource slices\n'
                    'Own-control-hull bounded; blank accounting volume = 0, not an observed negative label')
    figure.savefig(output / 'mineralized_fraction_slices.png', dpi=150)
    plt.close(figure)


def recalculate(project, workbook, output, primary_threshold=.60):
    project, workbook, output = (Path(path).resolve() for path in (project, workbook, output))
    if output.exists():
        raise FileExistsError('Use a new output directory')
    production = project / 'figure/area1_retrain_connected_20261121/production'
    prior = project / 'figure/orebody_reporting_corrected_20261126_verified'
    archive = project / 'figure/archived_orebody_retrace_20261125'
    inputs = [workbook, production / 'voxel_predictions.xlsx', production / 'production_interpretation_domains.npz',
              production / 'geo_mask_build_audit.json', prior / 'area1/continuity_allocation.npz',
              prior / 'per_orebody.csv', archive / 'per_orebody.csv', archive / 'audit.json']
    before = [fingerprint(path) for path in inputs]
    geometry_audit = json.loads(inputs[3].read_text(encoding='utf-8'))
    expected = geometry_audit['source_workbook_fingerprint']
    if workbook.stat().st_size != expected['size'] or workbook.stat().st_mtime_ns != expected['mtime_ns']:
        raise ValueError('Workbook no longer matches the saved production geometry provenance')
    prior_audit = json.loads((prior / 'audit.json').read_text(encoding='utf-8'))
    expected_prediction = next(source for source in prior_audit['inputs'] if source['path'] == str(inputs[1]))
    if expected_prediction['sha256'] != before[1]['sha256']:
        raise ValueError('Frozen model probabilities or grades changed')
    volume = load_area_volume_from_excel(1, inputs[1])
    meta = volume['voxel_meta']
    probability = np.asarray(volume['probability_raw'], float)
    grade = np.asarray(volume['predicted_conditional_grade_pct'], float)
    validity = np.asarray(volume['grade_prediction_valid_mask'], float)
    grade = np.where(np.isfinite(validity) & (validity > .5), grade, np.nan)
    domains = aligned_masks(inputs[2], meta, ('geometry', 'excluded'))
    allowed = domains['geometry'] & ~domains['excluded'] & output_domains(probability, meta)['prediction']
    morphology = allowed & (probability >= .60)
    with np.load(inputs[4], allow_pickle=False) as saved:
        for axis in 'xyz':
            np.testing.assert_allclose(saved[axis + '_coords'], meta[axis + '_coords'], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(saved['morphology_p060'], morphology)
        morphology_ids = saved['morphology_orebody_id']
    intervals, grade_data = load_drillhole_frames(workbook)
    columns, source_records = logged_columns(intervals, meta)
    surfaces, controls = modeled_surfaces(grade_data, meta, morphology_ids, columns)
    dx, dy, dz = np.asarray(meta['spacing'], float)
    xy_area, cell_volume = dx * dy, dx * dy * dz
    footprint = np.logical_or.reduce([surface['footprint'] for surface in surfaces.values()])
    ledger, log_caps, rejected, segment_audit, surface_rows = [], [], [], [], []
    for row, column in np.argwhere(footprint):
        own_intervals = []
        for body_id, surface in surfaces.items():
            if not surface['footprint'][row, column]:
                continue
            bottom, top = surface['bottom'][row, column], surface['top'][row, column]
            own_intervals.append((body_id, bottom, top))
            surface_rows.append({'row': int(row), 'column': int(column), 'orebody_id': body_id,
                                 'bottom_z_m': float(bottom), 'top_z_m': float(top),
                                 'thickness_m': float(top - bottom),
                                 'inside_own_control_hull': bool(surface['inside_control_hull'][row, column]),
                                 'nearest_own_control_m': float(surface['nearest_own_control_m'][row, column])})
        segments = thin_body_segments(own_intervals, meta['z_coords'], dz, morphology[:, row, column])
        records = columns.get((row, column))
        if records:
            if len({record['hole_id'] for record in records}) > 1:
                rejected.append({'row': int(row), 'column': int(column), 'reason': 'multiple_holes_share_cell',
                                 'holes': ';'.join(sorted({record['hole_id'] for record in records}))})
                segments = [dict(segment, fill=0., evidence='multiple_holes_share_cell_quarantined')
                            for segment in segments]
            else:
                segments, audits = constrain_logged_segments(segments, records)
                for audit in audits:
                    log_caps.append({**audit, 'row': int(row), 'column': int(column),
                                     'hole_id': records[audit['record_index']]['hole_id'],
                                     'source_frame_index': records[audit['record_index']]['source_frame_index']})
        for segment in segments:
            segment_audit.append({**segment, 'row': int(row), 'column': int(column)})
        rows = integrate_segments(segments, probability[:, row, column], grade[:, row, column],
                                  THRESHOLDS, xy_area)
        for segment in rows:
            body_id = segment['orebody_id']
            surface = surfaces.get(body_id)
            candidates = [int(value) for value in segment['candidate_orebody_ids'].split(';')]
            inside_control_hull = any(surfaces[candidate]['inside_control_hull'][row, column]
                                      for candidate in candidates)
            segment.update(row=int(row), column=int(column), x=float(meta['x_coords'][column]),
                           y=float(meta['y_coords'][row]), z=float(meta['z_coords'][segment['layer']]),
                           source_hole_column=bool(records),
                           inside_own_control_hull=bool(inside_control_hull),
                           included_in_primary_volume=bool(inside_control_hull),
                           nearest_own_control_m=float(surface['nearest_own_control_m'][row, column]) if surface else np.nan)
            ledger.append(segment)
    ledger = pd.DataFrame(ledger)
    if ledger.empty:
        raise ValueError('No mineralized model volume survives; publish a diagnostic, not an invented positive total')
    summaries, per_body, fills, metals = [], [], {}, {}
    metrics = pd.read_csv(prior / 'per_orebody.csv').query('area == 1 and orebody_id > 0')
    for threshold in THRESHOLDS:
        selected = allowed & (probability >= threshold)
        broad = ledger.loc[ledger.threshold.eq(threshold)]
        own = broad.loc[broad.included_in_primary_volume]
        key = 'p{:03d}'.format(round(threshold * 1000))
        fill = np.zeros(probability.shape, float)
        cell_metal = np.zeros_like(fill)
        for segment in own.itertuples():
            fill[segment.layer, segment.row, segment.column] += segment.volume_m3 / cell_volume
            cell_metal[segment.layer, segment.row, segment.column] += segment.metal_t
        if fill.max() > 1 + 1e-8 or (fill < 0).any() or np.any((fill > 0) & ~selected):
            raise ValueError('Partial physical volume exceeds selected-cell capacity')
        fills[key], metals[key] = fill, cell_metal
        positive_logged = own.loc[own.source_hole_column]
        inferred = own.loc[~own.source_hole_column]
        full_metal = float((grade[selected] / 100 * 2.1 * cell_volume).sum())
        summary = {'area': 1, 'threshold': threshold, 'primary': threshold == primary_threshold,
                   'raw_selected_cells': int(selected.sum()), 'mineralized_cells': int((fill > 0).sum()),
                   'full_cell_volume_m3': int(selected.sum()) * cell_volume,
                   'accounted_mineralized_volume_m3': float(own.volume_m3.sum()),
                   'metal_t': float(own.metal_t.sum()), 'full_cell_model_metal_t': full_metal,
                   'broad_thin_model_metal_t': float(broad.metal_t.sum()),
                   'unconstrained_extrapolation_not_in_primary_t': float(
                       broad.loc[~broad.included_in_primary_volume].metal_t.sum()),
                   'logged_column_model_metal_t': float(positive_logged.metal_t.sum()),
                   'inferred_between_hole_model_metal_t': float(inferred.metal_t.sum()),
                   'outside_own_control_hull_metal_t': float(own.loc[~own.inside_own_control_hull].metal_t.sum()),
                   'unresolved_body_overlap_metal_t': float(own.loc[own.orebody_id.eq(0)].metal_t.sum()),
                   'mean_grade_pct': float(own.metal_t.sum() / own.volume_m3.sum() / 2.1 * 100) if len(own) else np.nan,
                   'density_t_m3': 2.1,
                   'physical_volume_basis': 'own_control_hull_bounded_thin_interval_union_with_logged_thickness_caps'}
        summaries.append(summary)
        for body_id in (1, 2, 3, 4, 0):
            own_body = own.loc[own.orebody_id.eq(body_id)]
            row = {'area': 1, 'threshold': threshold, 'orebody_id': body_id,
                   'volume_m3': float(own_body.volume_m3.sum()), 'metal_t': float(own_body.metal_t.sum()),
                   'accounted_cell_equivalents': float(own_body.volume_m3.sum() / cell_volume)}
            own_metrics = metrics.loc[metrics.orebody_id.eq(body_id)]
            for name in ('n_holes', 'mae_pct', 'rmse_pct', 'cv_coverage'):
                row[name] = float(own_metrics.iloc[0][name]) if len(own_metrics) else np.nan
            per_body.append(row)
    if summaries[0]['metal_t'] > summaries[1]['metal_t'] + 1e-8:
        raise ValueError('Threshold monotonicity violated')
    area2 = pd.read_csv(archive / 'per_orebody.csv').query('area == 2')
    np.testing.assert_allclose(area2.contained_metal_t.sum(), 220.231938663348, rtol=0, atol=1e-8)
    output.mkdir(parents=True)
    tables = {'summary': pd.DataFrame(summaries), 'per_body': pd.DataFrame(per_body), 'segment_ledger': ledger,
              'segment_audit': pd.DataFrame(segment_audit), 'logged_caps': pd.DataFrame(log_caps),
              'source_log_records': source_records, 'body_controls': controls, 'thin_surfaces': pd.DataFrame(surface_rows),
              'quarantined_columns': pd.DataFrame(rejected, columns=['row', 'column', 'reason', 'holes']),
              'area2_unchanged': area2}
    with pd.ExcelWriter(output / 'Area1_矿化体积修正_两档门槛.xlsx', engine='xlsxwriter') as writer:
        for name, frame in tables.items():
            frame.to_csv(output / (name + '.csv'), index=False, encoding='utf-8-sig')
            frame.to_excel(writer, sheet_name=name, index=False)
    np.savez_compressed(output / 'mineralized_partial_volumes.npz',
                        **{name: meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')},
                        **{'fill_' + key: values for key, values in fills.items()},
                        **{'metal_' + key: values for key, values in metals.items()},
                        selected_p820=allowed & (probability >= .82), selected_p600=morphology,
                        production_geometry=domains['geometry'], excluded=domains['excluded'])
    plot_results(meta, fills, metals, summaries, output)
    roman = {1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ', 0: '矿体重叠归属待核实'}
    blocks = [('title', 'Area1矿化体积修正核算：P≥0.82与P≥0.60'),
              ('paragraph', '本稿替代把编录区间和展示缓冲域按满体素计量的Area1数量。'
               '不为保留5295.72 t调节参数；不训练、不修改预测概率或品位。Area2仍暂定220.23 t。'),
              ('paragraph', '矿化几何使用Sheet10各矿体自己的顶底标高及实际厚度，按本矿体控制孔XY反距离平方插值。'
               '横向只使用既有P≥0.60源锚点连通形态中各矿体的投影，不新增外扩半径；'
               '这是新的薄矿体解释模型，不是已经验证的真实矿体界面。XY按50×50 m块中心代表，'
               '有单一钻孔的格柱改用该孔XY代表；Z方向按矿化顶底界与5 m格子交叠长度计量。'
               '该积分对块内常值顶底界的Z交叠精确，但不是连续斜曲面XY方向的精确积分。'),
              ('paragraph', '主报告进一步限于各矿体控制孔XY凸包以内的模型体积，凸包外无独立约束的外推仅列对照，'
               '不直接计入主报告总量。凸包不是实际矿体边界，而是本次保守核算的证据范围。'
               '因此数量变化同时包含“厚度/部分体积修正”和“未约束外推不计入”两个步骤，'
               '不能把全部下降只归因于扣除编录空白。原有横向展示形态不因此裁剪。'),
              ('paragraph', '孔柱内：明确非矿化编录部分、未编录部分和异常记录不计量；正矿化记录只是容器，'
               '其实际计量厚度总和不得超过mineralized字段。矿化小段位置未知时，'
               '在薄矿体与正记录交叠部分上等比例分配容量，仅为计量假设，不伪造实际见矿小段。'
               '本矿体顶底界重叠只计一次，归属单列待核实。记录上限在门槛筛选前固定，降低门槛不重新分配容量。'),
              ('paragraph', '孔间：只计薄矿体模型占据的部分体积，其余空白计量为0；'
               '未观测位置并未被改成无矿标签。孔间模型量、控制孔凸包外外推量均单列，'
               '不能将其视作实测储量。孔柱约束也只是将钻孔作为50 m块的代表，不能把全格称为观测体积。'
               '两矿区仍为不同计算口径，不宜据此直接比较资源精度。')]
    for summary in summaries:
        threshold = summary['threshold']
        blocks.append(('heading', 'Area1 P≥{:.2f}{}'.format(threshold, '（本次主报告门槛）' if threshold == primary_threshold else '（对照）')))
        blocks.append(('paragraph', '矿化计量体积{:.2f} m³，模型金属量{:.2f} t；'
                       '同门槛原满体素模型量{:.2f} t。编录约束孔柱模型量{:.2f} t，'
                       '孔间插值模型量{:.2f} t。若连控制孔凸包外薄矿体外推也计入则为{:.2f} t，'
                       '其中未计入主报告的无约束外推为{:.2f} t。'.format(
                           summary['accounted_mineralized_volume_m3'], summary['metal_t'], summary['full_cell_model_metal_t'],
                           summary['logged_column_model_metal_t'], summary['inferred_between_hole_model_metal_t'],
                           summary['broad_thin_model_metal_t'], summary['unconstrained_extrapolation_not_in_primary_t'])))
        display = []
        for row in tables['per_body'].loc[tables['per_body'].threshold.eq(threshold)].itertuples():
            display.append([roman[row.orebody_id], str(int(row.n_holes)) if np.isfinite(row.n_holes) else '—',
                            '{:.5f}'.format(row.mae_pct) if np.isfinite(row.mae_pct) else '—',
                            '{:.5f}'.format(row.rmse_pct) if np.isfinite(row.rmse_pct) else '—',
                            '{:.1%}'.format(row.cv_coverage) if np.isfinite(row.cv_coverage) else '—', '{:.2f}'.format(row.metal_t)])
        display.append(['全区合计', '—', '—', '—', '—', '{:.2f}'.format(summary['metal_t'])])
        blocks.append(('table', ('分矿体模型金属量（实际体积修正）',
                       ['矿体', '孔数', '留孔MAE（百分点）', '留孔RMSE（百分点）', '覆盖率', '金属量（t）'], display)))
    blocks.append(('paragraph', '留孔误差沿用当前源控制孔IDW品位评估，不是本次金属量误差或神经网络独立测试误差。'
                   '本次采用0.60作为修正核算的主报告门槛，0.82保留对照；'
                   '这不改变原训练配置、独立评价阈值或原始展示文件，也不代表旧满体素输出已自动切换为本新体积口径。'))
    blocks.append(('paragraph', 'Area2归档Ⅰ、Ⅱ、Ⅲ号分别48.60、113.38、58.25 t，总量220.23 t，'
                   '仍为原物理曲面积分及Ⅰ号100 m扩展情景，不按本次模型比例调整。'))
    write_material(blocks, output / '第5章_Area1矿化体积修正核算.docx', output / '第5章_Area1矿化体积修正核算.md')
    snapshot = output / 'code_snapshot'
    snapshot.mkdir()
    for source in (Path(__file__), project / 'mineralized_volume.py'):
        (snapshot / source.name).write_bytes(source.read_bytes())
    after = [fingerprint(path) for path in inputs]
    if before != after:
        raise ValueError('Input changed during recalculation')
    report = {'status': 'complete', 'date': '2026-11-27', 'inputs': before, 'input_hashes_unchanged': True,
              'primary_threshold': primary_threshold, 'comparison_threshold': .82,
              'density_t_m3': 2.1, 'xy_cell_sampling': 'block_center_or_single_source_hole_representative',
              'thickness_source': 'own_body_Sheet10_top_bottom_not_full_Sheet1_record_length',
              'interpolation': 'own_body_XY_inverse_distance_squared_within_existing_morphology_footprint',
              'logged_constraint': 'physical_negative_veto_unknown_no_count_positive_total_thickness_cap_before_threshold',
              'unobserved_assigned_negative_training_label': False, 'unobserved_thin_model_included_as_inferred': True,
              'primary_lateral_resource_boundary': 'own_body_control_hole_XY_convex_hull_conservative_evidence_policy',
              'unconstrained_lateral_extrapolation_excluded_from_primary_not_assumed_barren': True,
              'zero_in_blank_space_is_accounting_policy_not_observed_barrenness': True,
              'xy_continuous_sloping_surface_exact_integration': False,
              'source_anomalies': source_records.loc[source_records.status.ne('valid')].to_dict('records'),
              'quarantined_columns': rejected, 'summary': summaries, 'per_body': per_body,
              'area2_unchanged_metal_t': 220.231938663348, 'training_performed': False,
              'probability_grade_original_geometry_modified': False, 'original_chapter_modified': False,
              'separate_revised_policy_not_global_full_voxel_config_change': True}
    (output / 'audit.json').write_text(json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(tables['summary'].to_string(index=False))
    print(tables['per_body'][['threshold', 'orebody_id', 'volume_m3', 'metal_t']].to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description='Recalculate Area1 partial mineralized volume at P>=.82 and P>=.60')
    parser.add_argument('--project', type=Path, default=Path('ACAWLR'))
    parser.add_argument('--workbook', type=Path, default=Path(DRILLHOLE_PATH))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    recalculate(args.project, args.workbook, args.output)


if __name__ == '__main__':
    main()
