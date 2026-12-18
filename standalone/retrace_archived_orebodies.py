import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.orebody_grade import leave_one_hole_out_grade_cv
from ACAWLR.standalone.audit_unified_resources import write_material
from ACAWLR.standalone.recompute_production_resources import clean_json, fingerprint


def integrate_saved_surface(vertices, triangles, grade_column, density=2.1):
    vertices = vertices.sort_values('vertex')
    if not np.array_equal(vertices.vertex.to_numpy(), np.arange(len(vertices))):
        raise ValueError('Surface vertex indices must be contiguous within each part')
    indices = triangles[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
    if not len(indices) or indices.min() < 0 or indices.max() >= len(vertices):
        raise ValueError('Invalid surface triangles')
    points = vertices[['x_offset_m', 'y_offset_m']].to_numpy(float)[indices]
    first = points[:, 1] - points[:, 0]
    second = points[:, 2] - points[:, 0]
    areas = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / 2
    thickness = (vertices.top_z_m - vertices.bottom_z_m).to_numpy(float)[indices]
    grades = vertices[grade_column].to_numpy(float)[indices]
    if not np.isfinite(thickness).all() or not np.isfinite(grades).all() or (thickness <= 0).any() or (grades < 0).any():
        raise ValueError('Invalid thickness or grade')
    volumes = areas * thickness.mean(axis=1)
    metal = areas * (grades.sum(axis=1) * thickness.sum(axis=1) +
                     (grades * thickness).sum(axis=1)) / 12 * density / 100
    np.testing.assert_allclose(volumes, triangles.volume_m3, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(metal, triangles.contained_metal_t, rtol=1e-9, atol=1e-8)
    return {'footprint_area_m2': float(areas.sum()), 'volume_m3': float(volumes.sum()),
            'contained_metal_t': float(metal.sum()), 'triangles': len(indices)}


def verify_manifest(root, filename, hash_key):
    manifest = json.loads((root / filename).read_text(encoding='utf-8'))
    for relative, expected in manifest[hash_key].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Manifest path outside archive')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Archive hash mismatch: {}'.format(path))
    return len(manifest[hash_key])


def audit(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    area2_root = project / 'figures_thickness/figure/voxel/resource_scenarios/relaxed_boundary_upper_bound_20261022_v3'
    area1_root = project / 'figure/voxel/resource_scenarios/area1_gap_sensitivity_20261023_frozen_3049_51_with_gap'
    verified = {'area2': verify_manifest(area2_root, 'manifest.json', 'sha256'),
                'area1': verify_manifest(area1_root, 'freeze_manifest.json', 'files')}
    baseline_path = area2_root / 'inputs/accepted_calculation_chain.xlsx'
    area1_path = area1_root / 'selected_scenario_chain.xlsx'
    area2_path = area2_root / 'calculation_chain.xlsx'
    validation_path = project / 'docs/grade_report_supplement_audit_20261103.json'
    comparison_path = project / 'figure/area1_independent_threshold_comparison_20261124/threshold_comparison.json'
    sources = [baseline_path, area1_path, area2_path, validation_path, comparison_path]
    before = [fingerprint(path) for path in sources]
    baseline = pd.read_excel(baseline_path, sheet_name=None)
    scenario_books = {1: pd.read_excel(area1_path, sheet_name=None),
                      2: pd.read_excel(area2_path, sheet_name=None)}
    archived_cv = json.loads(validation_path.read_text(encoding='utf-8'))['idw_leave_one_hole_out_recomputed']
    rows, predictions = [], []
    for (area, orebody), controls in baseline['source_intersections'].groupby(['area_id', 'orebody_id']):
        key = 'A{}:O{}'.format(area, orebody)
        cv = leave_one_hole_out_grade_cv(controls)
        if cv['supported'] != archived_cv[key]['supported']:
            raise ValueError('Archived validation support changed')
        for metric in ('mae_pct', 'rmse_pct', 'coverage'):
            if metric in cv['metrics']:
                np.testing.assert_allclose(cv['metrics'][metric], archived_cv[key]['metrics'][metric], rtol=1e-12)
        if not cv['predictions'].empty:
            predictions.append(cv['predictions'].assign(area=area, orebody_id=orebody))
        own = baseline['per_body'].query('area == @area and orebody_id == @orebody').iloc[0]
        total = dict(footprint_area_m2=0., volume_m3=0., contained_metal_t=0., triangles=0)
        if (area, orebody) in ((1, 4), (2, 1)):
            scenario = 'A1_O4_p50_extension400_gap50' if area == 1 else 'A2_O1_extension_100m'
            book = scenario_books[area]
            vertices = book['vertices'].loc[book['vertices'].scenario.eq(scenario)]
            triangles = book['triangles'].loc[book['triangles'].scenario.eq(scenario)]
            total = integrate_saved_surface(vertices, triangles, 'grade_pct')
            expected = book['scenarios'].loc[book['scenarios'].scenario.eq(scenario)].iloc[0]
            expected_metal, expected_volume = expected.contained_metal_t, expected.volume_m3
            role = '扩展补隙情景' if area == 1 else '100 m侧向扩展情景'
        else:
            vertices = baseline['vertices'].loc[baseline['vertices'].orebody_key.eq(key)]
            triangles = baseline['triangles'].loc[baseline['triangles'].orebody_key.eq(key)]
            for part, part_vertices in vertices.groupby('part'):
                result = integrate_saved_surface(part_vertices, triangles.loc[triangles.part.eq(part)], 'source_grade_pct')
                total = {name: total[name] + result[name] for name in total}
            expected_metal, expected_volume = own.source_contained_metal_t, own.volume_m3
            scenario, role = 'accepted_surface_baseline', '本矿体支持域曲面积分'
        np.testing.assert_allclose([total['contained_metal_t'], total['volume_m3']],
                                   [expected_metal, expected_volume], rtol=1e-9, atol=1e-6)
        metrics = cv['metrics']
        rows.append({'area': int(area), 'orebody_id': int(orebody), 'orebody_key': key,
                     'n_holes': int(controls.loc[controls.qc_status.eq('valid'), 'hole_id_norm'].nunique()),
                     'cv_supported': cv['supported'], 'cv_reason': cv['reason'],
                     'mae_pct': metrics.get('mae_pct', np.nan), 'rmse_pct': metrics.get('rmse_pct', np.nan),
                     'cv_coverage': metrics.get('coverage', np.nan),
                     'supported_holdouts': metrics.get('n_supported_predictions', 0),
                     'scenario': scenario, 'role': role, **total,
                     'archived_metal_t': float(expected_metal),
                     'difference_t': total['contained_metal_t'] - expected_metal,
                     'mean_thickness_m': total['volume_m3'] / total['footprint_area_m2'],
                     'density_t_m3': 2.1, 'ore_tonnage_t': total['volume_m3'] * 2.1,
                     'mean_grade_pct': total['contained_metal_t'] / (total['volume_m3'] * 2.1) * 100})
    table = pd.DataFrame(rows)
    totals = table.groupby('area', as_index=False)[['volume_m3', 'ore_tonnage_t', 'contained_metal_t']].sum()
    np.testing.assert_allclose(totals.contained_metal_t, [3049.512862648293, 220.231938663348], atol=1e-8, rtol=0)
    comparison = json.loads(comparison_path.read_text(encoding='utf-8'))
    candidates = []

    def find_quantity(value):
        if isinstance(value, dict):
            if 'contained_metal_t' in value and np.isclose(value['contained_metal_t'], 3961.985845104209, rtol=0, atol=1e-8):
                candidates.append(value)
            for child in value.values():
                find_quantity(child)
        elif isinstance(value, list):
            for child in value:
                find_quantity(child)

    find_quantity(comparison)
    if not candidates or not any(np.isclose(row.get('threshold', -1), .83) for row in candidates):
        raise ValueError('Cannot verify the separate 3961.99 t P0.83 result')
    output.mkdir(parents=True)
    table.to_csv(output / 'per_orebody.csv', index=False, encoding='utf-8-sig')
    totals.to_csv(output / 'totals.csv', index=False, encoding='utf-8-sig')
    holdouts = pd.concat(predictions, ignore_index=True)
    holdouts.to_csv(output / 'whole_hole_predictions.csv', index=False, encoding='utf-8-sig')
    blocks = [('title', '分矿体留孔品位误差与归档金属量复算'),
              ('paragraph', '按矿体列出整孔留一MAE、RMSE及归档含金属量，不按矿区阈值汇总替代分矿体表。'
               '误差是本矿体IDW品位估计的整孔留一结果，不是神经网络独立测试误差，也不是金属量误差。'
               '品位及其误差均以%数值表达，误差差值单位为百分点。'),
              ('paragraph', '归档体积从每个三角形的顶底面厚度积分重新计算，密度2.1 t/m³；'
               '金属量按厚度与本矿体品位乘积的三角形积分复算，不使用缓冲体素满单元体积，也不重复乘成矿概率。')]
    roman = {1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ'}
    for area in (1, 2):
        values = []
        for row in table.loc[table.area.eq(area)].itertuples():
            values.append([roman[row.orebody_id] + '号矿体', str(row.n_holes),
                           '{:.5f}'.format(row.mae_pct) if row.cv_supported else '不支持',
                           '{:.5f}'.format(row.rmse_pct) if row.cv_supported else '不支持',
                           '{:.0%}'.format(row.cv_coverage) if row.cv_supported else '—',
                           '{:.2f}'.format(row.contained_metal_t), row.role])
        subtotal = totals.loc[totals.area.eq(area)].iloc[0]
        values.append(['合计', '—', '—', '—', '—', '{:.2f}'.format(subtotal.contained_metal_t), '按未舍入分项合计'])
        blocks.append(('table', ('Area{} 分矿体结果'.format(area),
                                ['矿体', '控制孔数', '留孔MAE（百分点）', '留孔RMSE（百分点）',
                                 '留孔预测覆盖率', '归档金属量（t）', '数量口径'], values)))
    blocks.extend([('paragraph', 'Area2复算：Ⅱ号113.3825036379543 t与Ⅲ号58.24716470991081 t构成支持域基准171.6296683478651 t；'
                    'Ⅰ号100 m扩展情景48.60227031548285 t，合计220.23 t。Ⅰ号只有2口控制孔，按现行至少3孔规则不支持留孔误差报告；'
                    '界面可借相邻矿体坡度趋势，但品位不借用相邻矿体。扩展情景约89.48%的平面面积在原边界之外，不能等同实测储量。'),
                   ('paragraph', 'Area1分项222.57、416.86、117.07、2293.01 t按未舍入值合计3049.51 t。'
                    'Ⅳ号3口留孔中仅2口获得支持预测，MAE/RMSE仅覆盖这2口，不能解释为全部范围的误差保证。'),
                   ('paragraph', '3961.99 t是另一套Area1生产几何域内P≥0.83的满体素模型估算，不是上述四矿体的归档合计，'
                    '不能替换合计、重复相加或按比例拆回各矿体。当前资源量P≥0.82政策及模型预测均未修改。'),
                   ('paragraph', '以上均为地质解释/预测情景含金属量，未经经济可采性、矿石质量及储量类别认证，不称为已证实储量。'
                    '本次仅另存材料，原第5章.docx不修改、不备份。')])
    write_material(blocks, output / '分矿体留孔误差与归档金属量复算.docx', output / '分矿体留孔误差与归档金属量复算.md')
    with pd.ExcelWriter(output / 'orebody_recalculation.xlsx', engine='xlsxwriter') as writer:
        table.to_excel(writer, sheet_name='per_orebody', index=False)
        totals.to_excel(writer, sheet_name='totals', index=False)
        holdouts.to_excel(writer, sheet_name='whole_hole_predictions', index=False)
    if before != [fingerprint(path) for path in sources]:
        raise ValueError('Source changed during audit')
    report = {'status': 'complete', 'manifest_files_verified': verified, 'sources': before,
              'source_files_unchanged': True, 'training_performed': False, 'inference_performed': False,
              'per_orebody': rows, 'totals': totals.to_dict('records'),
              'separate_area1_p083_metal_t': 3961.985845104209,
              'quantity_role': 'reproduced_archived_surface_interpretation_not_economic_reserves'}
    (output / 'audit.json').write_text(json.dumps(clean_json(report), ensure_ascii=False,
                                                indent=2, allow_nan=False), encoding='utf-8')
    print(table[['orebody_key', 'mae_pct', 'rmse_pct', 'contained_metal_t', 'difference_t']].to_string(index=False))
    print(totals.to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description='Recompute archived per-orebody metal and whole-hole grade validation')
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.project, args.output)


if __name__ == '__main__':
    main()
