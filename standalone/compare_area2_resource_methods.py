import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.audit_unified_resources import write_material
from ACAWLR.standalone.publish_production_thresholds import calculate_thresholds
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.voxel_output_contract import output_domains


def markdown_blocks(text):
    blocks = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith('|'):
            headers = [cell.strip() for cell in line.strip('|').split('|')]
            index += 2
            rows = []
            while index < len(lines) and lines[index].strip().startswith('|'):
                rows.append([cell.strip() for cell in lines[index].strip().strip('|').split('|')])
                index += 1
            blocks.append(('table', ('', headers, rows)))
            continue
        if line.startswith('# '):
            blocks.append(('title', line[2:]))
        elif line.startswith('## '):
            blocks.append(('heading', line[3:]))
        elif line:
            blocks.append(('paragraph', line))
        index += 1
    return blocks


def audit(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    archived = project / 'figures_thickness/figure/voxel/resource_scenarios/relaxed_boundary_upper_bound_20261022_v3'
    current = project / 'figure/voxel/area2'
    tables_root = project / 'figure/archived_orebody_retrace_20261125'
    material = tables_root / '第5章_分矿体表_Area1最新5295.72t.md'
    paths = [archived / 'inputs/area2_voxel_predictions.xlsx', archived / 'manifest.json',
             tables_root / 'per_orebody.csv', current / 'voxel_predictions.xlsx',
             current / 'current_interpretation_masks.npz', material]
    before = [fingerprint(path) for path in paths]
    manifest = json.loads(paths[1].read_text(encoding='utf-8'))
    historical = pd.read_csv(paths[2])
    historical = historical.loc[historical.area.eq(2)]
    old_volume = float(historical.volume_m3.sum())
    old_metal = float(historical.contained_metal_t.sum())
    old_grade = old_metal / (old_volume * 2.1) * 100
    volume = load_area_volume_from_excel(2, paths[3])
    meta = volume['voxel_meta']
    geometry = aligned_masks(paths[4], meta, ('effective_geo_mask',))['effective_geo_mask']
    rows, masks, _ = calculate_thresholds(volume, geometry, np.zeros_like(geometry), 2.1, (.82, .60))
    assert not (masks['production_p820'] & ~masks['production_p600']).any()
    higher, lower = rows
    assert higher['contained_metal_t'] <= lower['contained_metal_t']
    np.testing.assert_allclose([higher['contained_metal_t'], lower['contained_metal_t']],
                               [3340.087420970667, 6088.150701764971], rtol=1e-10)
    archived_volume = load_area_volume_from_excel(2, paths[0])
    for axis in ('x_coords', 'y_coords', 'z_coords'):
        np.testing.assert_allclose(archived_volume['voxel_meta'][axis], meta[axis], rtol=0, atol=1e-6)
    old_probability = archived_volume['probability_raw']
    probability = volume['probability_raw']
    common = output_domains(old_probability, archived_volume['voxel_meta'])['prediction'] & output_domains(probability, meta)['prediction']
    changed = common & (old_probability != probability)
    probability_diagnostic = {'common_cells': int(common.sum()), 'different_score_cells': int(changed.sum()),
                              'different_score_fraction': float(changed.sum() / common.sum()),
                              'mean_absolute_score_difference': float(np.abs(old_probability[common] - probability[common]).mean())}
    geometry_score_diagnostic = []
    for threshold in (.60, .82):
        geometry_score_diagnostic.append({'threshold': threshold,
                                         'archived_scores_on_current_geometry_cells': int((geometry & common & (old_probability >= threshold)).sum()),
                                         'current_scores_on_current_geometry_cells': int((geometry & common & (probability >= threshold)).sum())})
    volume_factor = higher['orebody_volume_m3'] / old_volume
    grade_factor = higher['mean_grade_pct'] / old_grade
    metal_factor = higher['contained_metal_t'] / old_metal
    np.testing.assert_allclose(volume_factor * grade_factor, metal_factor, rtol=1e-12)
    cell_area = float(np.prod(meta['spacing'][:2]))
    xy_cells = int(masks['production_p820'].any(axis=0).sum())
    current_column_height = higher['orebody_volume_m3'] / (xy_cells * cell_area)
    additive_volume_effect = (higher['orebody_volume_m3'] - old_volume) * 2.1 * old_grade / 100
    additive_grade_effect = higher['orebody_volume_m3'] * 2.1 * (higher['mean_grade_pct'] - old_grade) / 100
    np.testing.assert_allclose(old_metal + additive_volume_effect + additive_grade_effect,
                               higher['contained_metal_t'], rtol=1e-12)
    comparison = pd.DataFrame([
        {'case': '归档曲面与100m扩展情景', 'threshold_note': '生产0.60；Ⅰ号侧向扩展0.50；无全区统一体素阈值',
         'volume_m3': old_volume, 'mean_grade_pct': old_grade, 'contained_metal_t': old_metal},
        *[{'case': '当前同一生产域满体素', 'threshold_note': 'P≥{:.2f}'.format(row['threshold']),
           'volume_m3': row['orebody_volume_m3'], 'mean_grade_pct': row['mean_grade_pct'],
           'contained_metal_t': row['contained_metal_t']} for row in (lower, higher)]])
    notes = [
        '旧新结果不是只改阈值：旧为本矿体物理顶底面厚度与实测交段品位IDW的曲面积分，新为生产几何域选中体素的完整体积与模型预测条件品位积分。',
        '同一套当前几何、概率和品位下，门槛0.60升至0.82，选中体素从1682降至900，金属量从6088.15降至3340.09 t；阈值效应本身没有反常。',
        '归档220.23 t的体积为{:.2f} m³、体积加权品位{:.8f}%；当前P≥0.82为11250000 m³、{:.8f}%。体积扩大{:.4f}倍，品位变化{:.4f}倍，合计金属量为旧值{:.4f}倍。'.format(old_volume, old_grade, higher['mean_grade_pct'], volume_factor, grade_factor, metal_factor),
        '按先变体积、再变平均品位的算术分解：220.23 t + 体积项{:.2f} t + 平均品位项{:.2f} t =3340.09 t。此分解用于解释总量差，不是对模型或各地质因素的独立因果归因。'.format(additive_volume_effect, additive_grade_effect),
        '当前P≥0.82覆盖{}个XY柱，完整体素累计高度平均{:.2f} m；旧各矿体平均物理厚度仅约3.30–5.23 m。累计高度可能包含不同矿体或间断段，不等于单层真实矿厚，但足以表明新旧体积定义不同。'.format(xy_cells, current_column_height),
        '两套概率场也已变化：共同网格中{:.2%}像元概率值不同，绝对差均值{:.6f}；不能把归档0.60与当前0.82视为同一评分场上的纯阈值对比。'.format(probability_diagnostic['different_score_fraction'], probability_diagnostic['mean_absolute_score_difference']),
        '当前P≥0.82有{}/{}体素的品位属于外推预测，外推品位对应金属量{:.2f} t。此为品位观测覆盖问题，不等于全部位于钻孔几何支持域外；几何支持域外另为{}体素、{:.2f} t。'.format(
            higher['extrapolated_grade_voxels'], higher['body_voxels'], higher['extrapolated_grade_metal_t'],
            higher['outside_drillhole_support_voxels'], higher['outside_drillhole_support_metal_t']),
        '结论：新值较高的主要算术来源是体积口径扩大，并非提高门槛使资源量增加。两者不能直接作为同口径储量增长；若要可比，应固定物理矿体几何、厚度、品位来源及密度，仅改变概率筛选。'
    ]
    output.mkdir(parents=True)
    blocks = markdown_blocks(material.read_text(encoding='utf-8'))
    blocks.append(('heading', '五、Area2旧新计算口径差异检测'))
    blocks.extend(('paragraph', note) for note in notes)
    blocks.append(('table', ('Area2计算口径对照', ['结果', '门槛说明', '体积（m³）', '平均品位（%）', '金属量（t）'],
                            [[row.case, row.threshold_note, '{:.2f}'.format(row.volume_m3),
                              '{:.8f}'.format(row.mean_grade_pct), '{:.2f}'.format(row.contained_metal_t)]
                             for row in comparison.itertuples()])))
    write_material(blocks, output / '第5章_分矿体表_Area1最新5295.72t与Area2口径核查.docx',
                   output / '第5章_分矿体表_Area1最新5295.72t与Area2口径核查.md')
    comparison.to_csv(output / 'area2_method_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(geometry_score_diagnostic).to_csv(output / 'probability_field_comparison.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'area2_method_comparison.xlsx', engine='xlsxwriter') as writer:
        comparison.to_excel(writer, sheet_name='method_comparison', index=False)
        pd.DataFrame(geometry_score_diagnostic).to_excel(writer, sheet_name='score_diagnostic', index=False)
        historical.to_excel(writer, sheet_name='archived_orebodies', index=False)
    if before != [fingerprint(path) for path in paths]:
        raise ValueError('Source changed during audit')
    report = {'status': 'complete', 'sources': before, 'sources_unchanged': True,
              'same_current_model_threshold_is_monotonic': True, 'probability_fields': probability_diagnostic,
              'archived_production_threshold': manifest['production_threshold_unchanged'],
              'archived_scenario_lateral_threshold': manifest['scenario_lateral_threshold'],
              'volume_factor': volume_factor, 'grade_factor': grade_factor, 'metal_factor': metal_factor,
              'volume_effect_t': additive_volume_effect, 'grade_effect_t': additive_grade_effect,
              'current_rows': rows, 'training_performed': False, 'inference_performed': False,
              'area1_adopted_total_t': 5295.724280120339, 'area1_current_body_allocation_available': False}
    (output / 'audit.json').write_text(json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(comparison.to_string(index=False))
    print('\n'.join(notes))
    return report


def main():
    parser = argparse.ArgumentParser(description='Explain archived/current Area2 quantity differences and publish updated Area1 table')
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.project, args.output)


if __name__ == '__main__':
    main()
