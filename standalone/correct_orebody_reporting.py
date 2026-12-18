import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.production_orebody_allocation import assign_connected_production_voxels
from ACAWLR.standalone.allocate_production_orebodies import plot_allocation
from ACAWLR.standalone.audit_unified_resources import write_material
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.voxel_output_contract import output_domains


def verify_sources(report):
    checked = []
    for source in report['sources']:
        current = fingerprint(Path(source['path']))
        if current['sha256'] != source['sha256']:
            raise ValueError('Archived calculation input changed: {}'.format(source['path']))
        checked.append(current)
    return checked


def correct_report(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory')
    previous = project / 'figure/production_orebody_allocation_20261126_final'
    archive = project / 'figure/archived_orebody_retrace_20261125'
    production = project / 'figure/area1_retrain_connected_20261121/production'
    archived_report = json.loads((archive / 'audit.json').read_text(encoding='utf-8'))
    sources = verify_sources(archived_report)
    inputs = [previous / 'area1/production_voxel_allocation.npz',
              previous / 'area1/production_voxels.csv', previous / 'area1/per_orebody.csv',
              archive / 'per_orebody.csv', archive / 'audit.json', production / 'voxel_predictions.xlsx',
              production / 'production_interpretation_domains.npz']
    before = [fingerprint(path) for path in inputs]
    volume = load_area_volume_from_excel(1, production / 'voxel_predictions.xlsx')
    meta = volume['voxel_meta']
    domains = aligned_masks(production / 'production_interpretation_domains.npz', meta, ('geometry', 'excluded'))
    probability = np.asarray(volume['probability_raw'], float)
    grade = np.asarray(volume['predicted_conditional_grade_pct'], float)
    prediction = output_domains(probability, meta)['prediction']
    morphology = domains['geometry'] & ~domains['excluded'] & prediction & (probability >= .60)
    selected = morphology & (probability >= .82)
    with np.load(inputs[0], allow_pickle=False) as saved:
        np.testing.assert_array_equal(selected, saved['production_mask'])
        references = {int(key.removeprefix('source_reference_O')): saved[key]
                      for key in saved.files if key.startswith('source_reference_O')}
    cell_volume = float(np.prod(meta['spacing']))
    metal = np.where(selected, grade * cell_volume * 2.1 / 100., 0.)
    np.testing.assert_allclose(metal.sum(), 5295.724280120339, rtol=1e-10)
    result = assign_connected_production_voxels(selected, morphology, references, meta['spacing'])
    ids = result['orebody_id'].copy()
    ids[result['unanchored']] = -1
    ids[result['unresolved']] = -2
    metrics = pd.read_csv(previous / 'area1/per_orebody.csv')
    rows = []
    for body_id, name in ((1, 'Ⅰ'), (2, 'Ⅱ'), (3, 'Ⅲ'), (4, 'Ⅳ'),
                          (-1, '无源锚点独立连通体（候选零散补充）'), (-2, '矿体归属待核实（非零散）')):
        own = selected & (ids == body_id)
        if body_id < 0 and not own.any():
            continue
        own_metrics = metrics.loc[metrics.orebody_id.eq(body_id)]
        row = {'area': 1, 'orebody_id': body_id, 'group': name, 'production_cells': int(own.sum()),
               'volume_m3': float(own.sum() * cell_volume), 'contained_metal_t': float(metal[own].sum()),
               'quantity_method': 'current_p082_full_voxel_model_grade',
               'assignment_method': result['method'], 'assignment_validated_geological_identity': False}
        for key in ('n_holes', 'mae_pct', 'rmse_pct', 'cv_coverage'):
            row[key] = float(own_metrics.iloc[0][key]) if len(own_metrics) else np.nan
        rows.append(row)
    area2 = pd.read_csv(archive / 'per_orebody.csv').query('area == 2').sort_values('orebody_id')
    np.testing.assert_allclose(area2.contained_metal_t.sum(), 220.231938663348, atol=1e-8, rtol=0)
    roman = {1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ'}
    for record in area2.to_dict('records'):
        record.update(group=roman[record['orebody_id']], production_cells=np.nan,
                      quantity_method='archived_physical_surface_integration',
                      assignment_method='archived_own_body_surface',
                      assignment_validated_geological_identity=np.nan)
        rows.append(record)
    table = pd.DataFrame(rows)
    totals = table.groupby('area', as_index=False)[['volume_m3', 'contained_metal_t']].sum()
    np.testing.assert_allclose(totals.contained_metal_t, [5295.724280120339, 220.231938663348], atol=1e-8, rtol=0)
    ledger = pd.read_csv(previous / 'area1/production_voxels.csv')
    indices = np.argwhere(selected)
    for position, axis in enumerate('zyx'):
        np.testing.assert_allclose(ledger[axis], np.asarray(meta[axis + '_coords'])[indices[:, position]])
    np.testing.assert_allclose(ledger.metal_t, metal[selected], rtol=1e-10)
    ledger['orebody_id'] = ids[selected]
    ledger['group_id'] = ids[selected]
    ledger['ambiguous'] = result['ambiguous'][selected]
    exact_reference = np.zeros_like(selected)
    for body_id, reference in references.items():
        exact_reference |= reference & (ids == body_id)
    ledger['exact_source_reference'] = exact_reference[selected]
    ledger['group'] = ledger.orebody_id.map(dict(zip(table.loc[table.area.eq(1), 'orebody_id'],
                                                   table.loc[table.area.eq(1), 'group'])))
    ledger['geodesic_distance_m'] = result['geodesic_distance_m'][selected]
    ledger['morphology_component'] = result['morphology_component'][selected]
    supplemental, count = label(result['unanchored'], structure=np.ones((3, 3, 3), bool))
    components = pd.DataFrame([{'component': component, 'production_cells': int((supplemental == component).sum()),
                               'contained_metal_t': float(metal[supplemental == component].sum())}
                              for component in range(1, count + 1)],
                             columns=['component', 'production_cells', 'contained_metal_t'])
    output.mkdir(parents=True)
    area1_output = output / 'area1'
    area1_output.mkdir()
    np.savez_compressed(area1_output / 'continuity_allocation.npz', production_mask=selected,
                        morphology_p060=morphology, reporting_group_id=ids, **result,
                        **{name: meta[name] for name in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
    table.to_csv(output / 'per_orebody.csv', index=False, encoding='utf-8-sig')
    totals.to_csv(output / 'area_totals.csv', index=False, encoding='utf-8-sig')
    ledger.to_csv(area1_output / 'production_voxels.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / '两矿区_分矿体金属量_口径修正.xlsx', engine='xlsxwriter') as writer:
        for name, frame in (('per_orebody', table), ('area_totals', totals),
                            ('area1_voxels', ledger), ('area1_supplement', components), ('area2_archived', area2)):
            frame.to_excel(writer, sheet_name=name, index=False)
    plot_allocation(meta, selected, ids, metal, 1, area1_output,
                    title='Area1 | P >= 0.82 resources; P >= 0.60 continuity\n'
                          'Source-anchored geodesic interpretation, not validated geological identity',
                    supplement_label='Unanchored component / unresolved identity')
    blocks = [('title', '第5章：两矿区分矿体金属量口径修正'),
              ('paragraph', '本稿替代此前“近源100 m、垂向5 m之外全部计入零散补充量”的分配表。'
               '该规则只反映近孔距离，不等于矿体是否独立；此前92.17%的Area1补充量不能解释为真实零散矿体比例。'),
              ('paragraph', 'Area1维持5295.72 t，计量门槛P≥0.82，形态连通沿用P≥0.60，'
               '仅对原1410个计量体素分配，不新增体素或调高品位。'
               '矿体标签从各自源几何/见矿区间锚点出发，沿形态域内26邻域最短物理距离传播。'
               '这是一种可追溯的解释性归属，不是模型学习得到或经地质验证的分矿体真值。'
               '源锚点冲突、等距归属单列待核实，不算零散；无源锚点连通体仅为候选零散补充。'),
              ('paragraph', 'Area2按用户指定暂定220.23 t，恢复与该值匹配的归档物理曲面积分：'
               'Ⅰ号100 m侧向扩展情景，Ⅱ、Ⅲ号本矿体支持域积分。'
               '归档生产门槛保留0.60，Ⅰ号扩展筛选另用0.50；220.23 t不能表述为当前P≥0.82满体素积分。'
               '不把3340.09 t按比例压缩，不凭空增加零散量；当前满体素结果只作另一口径对照，不进入本表。'),
              ('paragraph', '两区数量口径不同，暂不进行资源量横向可比性或精度优劣判断。'
               '留孔MAE/RMSE单位为百分点，评价源控制孔IDW品位，不是金属量误差或神经网络独立测试误差。'
               'Area1使用当前源控制孔指标，Area2使用与归档曲面一致的控制孔指标。')]
    for area in (1, 2):
        display_rows = []
        for row in table.loc[table.area.eq(area)].itertuples():
            display_rows.append([row.group, str(int(row.n_holes)) if np.isfinite(row.n_holes) else '—',
                '{:.5f}'.format(row.mae_pct) if np.isfinite(row.mae_pct) else '不支持' if row.orebody_id > 0 else '—',
                '{:.5f}'.format(row.rmse_pct) if np.isfinite(row.rmse_pct) else '不支持' if row.orebody_id > 0 else '—',
                '{:.1%}'.format(row.cv_coverage) if np.isfinite(row.cv_coverage) else '—',
                '{:.2f}'.format(row.contained_metal_t)])
        total = totals.loc[totals.area.eq(area)].iloc[0]
        display_rows.append(['全区合计', '—', '—', '—', '—', '{:.2f}'.format(total.contained_metal_t)])
        blocks.append(('table', ('Area{}{}'.format(area, '（当前模型体素量）' if area == 1 else '（暂定归档量）'),
                      ['矿体', '孔数', '留孔MAE（百分点）', '留孔RMSE（百分点）', '留孔覆盖率', '金属量（t）'], display_rows)))
    supplement_metal = float(metal[result['unanchored']].sum())
    unresolved_metal = float(metal[result['unresolved']].sum())
    blocks.append(('paragraph', 'Area1无源锚点独立连通体：{}个计量体素，{:.2f} t，'
                   '占全区金属量{:.4%}；归属待核实体素{}个、{:.2f} t，另列而不混入零散量。'
                   '没有人为规定零散占比，也未为达到小比例而改变概率门槛或扩大近孔半径。'.format(
                       int(result['unanchored'].sum()), supplement_metal, supplement_metal / metal.sum(),
                       int(result['unresolved'].sum()), unresolved_metal)))
    write_material(blocks, output / '第5章_分矿体金属量_口径修正.docx',
                   output / '第5章_分矿体金属量_口径修正.md')
    snapshot = output / 'code_snapshot'
    snapshot.mkdir()
    for source in (Path(__file__), project / 'production_orebody_allocation.py'):
        (snapshot / source.name).write_bytes(source.read_bytes())
    after = [fingerprint(path) for path in inputs]
    if before != after:
        raise ValueError('Input changed while generating corrected material')
    report = {'status': 'complete', 'supersedes_reporting': str(previous), 'inputs': before,
              'archived_inputs_verified': sources, 'area1_assignment_method': result['method'],
              'area1_geological_identity_validated': False, 'display_threshold': .60,
              'area1_quantity_threshold': .82, 'area2_reporting_metal_t': 220.231938663348,
              'area2_quantity_method': 'archived_physical_surface_integration',
              'area2_not_current_p082_voxel_quantity': True,
              'area1_unanchored_metal_t': supplement_metal, 'area1_unresolved_metal_t': unresolved_metal,
              'area1_unanchored_metal_fraction': supplement_metal / float(metal.sum()),
              'training_performed': False, 'probability_grade_or_geometry_changed': False,
              'original_chapter_modified': False, 'per_orebody': rows,
              'area_totals': totals.to_dict('records')}
    (output / 'audit.json').write_text(json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(table[['area', 'group', 'production_cells', 'contained_metal_t']].to_string(index=False))
    return report


def main():
    parser = argparse.ArgumentParser(description='Correct Area1 continuity allocation and retain Area2 archived 220.23 t')
    parser.add_argument('--project', type=Path, default=Path('ACAWLR'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    correct_report(args.project, args.output)


if __name__ == '__main__':
    main()
