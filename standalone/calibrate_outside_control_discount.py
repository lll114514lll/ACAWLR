import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ACAWLR.standalone.recompute_production_resources import fingerprint


def solve_discount(inside_t, outside_t, target_t):
    values = np.asarray([inside_t, outside_t, target_t], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Quantities must be finite and nonnegative')
    if outside_t <= 0:
        raise ValueError('Positive outside-control metal is required to identify a discount')
    if not inside_t <= target_t <= inside_t + outside_t:
        raise ValueError('Target must be between retained inside metal and the broad total')
    return float((target_t - inside_t) / outside_t)


def apply_discount(ledger, threshold, coefficient):
    if not np.isfinite(coefficient) or not 0 <= coefficient <= 1:
        raise ValueError('Discount coefficient must be between zero and one')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Probability threshold must be between zero and one')
    selected = ledger.loc[ledger.threshold.eq(threshold)].copy()
    if selected.empty:
        raise ValueError('No segments at the requested threshold')
    for name in ('included_in_primary_volume', 'inside_own_control_hull'):
        if selected[name].isna().any() or selected[name].dtype != bool:
            raise ValueError('Control-domain flags must be nonmissing booleans')
    if not selected.included_in_primary_volume.equals(selected.inside_own_control_hull):
        raise ValueError('Primary accounting must match the saved own-control-hull partition')
    if not np.isfinite(selected.metal_t).all() or selected.metal_t.lt(0).any():
        raise ValueError('Segment metal must be finite and nonnegative')
    selected['scenario_coefficient'] = np.where(selected.included_in_primary_volume, 1., coefficient)
    selected['scenario_metal_t'] = selected.metal_t * selected.scenario_coefficient
    selected['discounted_out_metal_t'] = selected.metal_t - selected.scenario_metal_t
    return selected


def body_partition(ledger, metadata):
    rows = []
    for body_id, segments in ledger.groupby('orebody_id', sort=True):
        inside = segments.included_in_primary_volume
        rows.append({
            'area': 1, 'orebody_id': int(body_id),
            'identity': 'unresolved_overlap_not_scattered' if body_id == 0 else 'source_body',
            'inside_control_metal_t': float(segments.loc[inside, 'metal_t'].sum()),
            'outside_control_raw_metal_t': float(segments.loc[~inside, 'metal_t'].sum()),
            'outside_control_scenario_metal_t': float(segments.loc[~inside, 'scenario_metal_t'].sum()),
            'scenario_metal_t': float(segments.scenario_metal_t.sum()),
        })
    return pd.DataFrame(rows).merge(
        metadata[['orebody_id', 'n_holes', 'mae_pct', 'rmse_pct', 'cv_coverage']],
        on='orebody_id', how='left', validate='one_to_one')


def check_fingerprints(records):
    for record in records:
        if fingerprint(record['path'])['sha256'] != record['sha256']:
            raise ValueError('Source changed: ' + record['path'])


def generate(source, output, threshold=.60, target_t=None, chapter=None, document_output=None):
    from ACAWLR.standalone.audit_unified_resources import write_material

    source, output = Path(source).resolve(), Path(output).resolve()
    chapter = Path(chapter).resolve() if chapter else None
    destination = Path(document_output).resolve() if document_output else None
    if output.exists() or source == output or source in output.parents or output in source.parents:
        raise FileExistsError('Use a new output directory separate from the source report')
    if destination and (destination.exists() or destination.suffix.lower() != '.docx' or destination == chapter):
        raise FileExistsError('Use a new .docx path; never overwrite the original chapter')
    filenames = ['summary.csv', 'per_body.csv', 'segment_ledger.csv', 'area2_unchanged.csv',
                 'audit.json', 'verification.json']
    input_records = [fingerprint(source / name) for name in filenames]
    if chapter:
        input_records.append(fingerprint(chapter))
    audit = json.loads((source / 'audit.json').read_text(encoding='utf-8'))
    verification = json.loads((source / 'verification.json').read_text(encoding='utf-8'))
    if verification.get('status') != 'complete':
        raise ValueError('The underlying physical-volume report must have passed verification')
    upstream = audit['inputs']
    check_fingerprints(upstream)
    archived_audit = next(record for record in upstream
                          if Path(record['path']).name == 'audit.json')
    archived_sources = json.loads(Path(archived_audit['path']).read_text(encoding='utf-8'))['sources']
    check_fingerprints(archived_sources)
    summary = pd.read_csv(source / 'summary.csv')
    reference = summary.loc[summary.threshold.eq(.82)].iloc[0]
    historical_t = float(reference.full_cell_model_metal_t)
    target_t = historical_t if target_t is None else float(target_t)
    current = summary.loc[summary.threshold.eq(threshold)]
    if len(current) != 1:
        raise ValueError('Requested threshold must identify exactly one source summary')
    current = current.iloc[0]
    inside_t = float(current.metal_t)
    outside_t = float(current.unconstrained_extrapolation_not_in_primary_t)
    coefficient = solve_discount(inside_t, outside_t, target_t)
    ledger = pd.read_csv(source / 'segment_ledger.csv')
    weighted = apply_discount(ledger, threshold, coefficient)
    inside = weighted.included_in_primary_volume
    np.testing.assert_allclose([weighted.loc[inside, 'metal_t'].sum(),
                                weighted.loc[~inside, 'metal_t'].sum()],
                               [inside_t, outside_t], rtol=1e-12, atol=1e-8)
    np.testing.assert_allclose(weighted.metal_t.sum(), current.broad_thin_model_metal_t, rtol=1e-12)
    np.testing.assert_allclose(weighted.scenario_metal_t.sum(), target_t, rtol=1e-12)
    pd.testing.assert_frame_equal(weighted[ledger.columns], ledger.loc[ledger.threshold.eq(threshold)])
    metadata = pd.read_csv(source / 'per_body.csv')
    bodies = body_partition(weighted, metadata.loc[metadata.threshold.eq(threshold)])
    area2 = pd.read_csv(source / 'area2_unchanged.csv')
    area2_t = float(area2.archived_metal_t.sum())
    np.testing.assert_allclose(area2_t, audit['area2_unchanged_metal_t'], atol=1e-8)
    np.testing.assert_allclose(bodies.scenario_metal_t.sum(), target_t, rtol=1e-12)
    sensitivity = pd.DataFrame([
        {'outside_coefficient': factor, 'inside_control_metal_t': inside_t,
         'outside_control_scenario_metal_t': outside_t * factor,
         'scenario_metal_t': inside_t + outside_t * factor,
         'coefficient_role': 'target_calibrated' if factor == coefficient else 'fixed_sensitivity'}
        for factor in sorted(set([0., .4, .5, .51, .6, 1., coefficient]))])
    policy = {
        'status': 'complete', 'quantity_role': 'target_calibrated_outside_control_discount_scenario',
        'independent_resource_validation': False, 'area': 1, 'probability_threshold': threshold,
        'target_t': target_t, 'historical_reference_t': historical_t,
        'historical_reference_probability_threshold': .82,
        'historical_reference_volume_basis': 'full_cells_not_current_partial_mineralized_volume',
        'control_domain': 'own_body_control_hole_XY_convex_hull_conservative_accounting_boundary',
        'inside_control_coefficient': 1., 'outside_control_coefficient': coefficient,
        'coefficient_basis': '(requested_target_t - inside_control_metal_t) / outside_control_raw_metal_t',
        'inside_control_metal_t': inside_t, 'outside_control_raw_metal_t': outside_t,
        'broad_raw_metal_t': inside_t + outside_t,
        'outside_control_scenario_metal_t': outside_t * coefficient,
        'scenario_metal_t': float(weighted.scenario_metal_t.sum()),
        'scenario_outside_metal_fraction': outside_t * coefficient / target_t if target_t else None,
        'area2_unchanged_metal_t': area2_t, 'geometry_probability_grade_modified': False,
        'original_physical_volume_modified': False, 'training_performed': False,
        'inputs': input_records, 'upstream_inputs': upstream, 'archived_inputs': archived_sources,
        'word_visual_page_rendering_performed': False,
        'external_new_document': str(destination) if destination else None,
    }
    names = {0: '重叠归属待定', 1: 'Ⅰ', 2: 'Ⅱ', 3: 'Ⅲ', 4: 'Ⅳ'}
    body_rows = [[names.get(int(body.orebody_id), str(body.orebody_id)),
                  f'{body.inside_control_metal_t:.2f}', f'{body.outside_control_raw_metal_t:.2f}',
                  f'{body.outside_control_scenario_metal_t:.2f}', f'{body.scenario_metal_t:.2f}']
                 for body in bodies.itertuples()]
    body_rows.append(['合计', f'{inside_t:.2f}', f'{outside_t:.2f}',
                      f'{outside_t * coefficient:.2f}', f'{target_t:.2f}'])
    cv_rows = [[names.get(int(body.orebody_id), str(body.orebody_id)), f'{body.n_holes:.0f}',
                f'{body.mae_pct:.5f}', f'{body.rmse_pct:.5f}', f'{body.cv_coverage:.1%}',
                f'{body.scenario_metal_t:.2f}']
               for body in bodies.loc[bodies.orebody_id.ne(0)].itertuples()]
    blocks = [
        ('title', 'Area1 钻孔控制域外折减：目标校准情景（非独立核定储量）'),
        ('paragraph', f'沿用 P≥{threshold:.2f} 的矿化厚度、负样本排除及空白体积分离结果。'
         '控制域为各矿体钻孔 XY 凸包，属于保守计量边界，并非真实矿体边界；'
         '域内也含孔间模型推断量，不能全部称为实测金属量。'),
        ('paragraph', f'保留域内 {inside_t:.8f} t，域外原始模型量为 {outside_t:.8f} t。'
         f'按用户指定目标 {target_t:.8f} t 反算统一系数 α={coefficient:.12f}。'
         f'M={inside_t:.8f}+{coefficient:.12f}×{outside_t:.8f}={target_t:.8f} t。'
         '计算使用未舍入系数；表格显示值经四舍五入，逐行加总可能有0.01 t尾差。'),
        ('paragraph', f'旧参考量 {historical_t:.2f} t 来自 P≥0.82 的完整体素计算；'
         '本情景使用部分矿化体积及当前所选概率门槛，两者不是同一计算方法。'
         '该系数是目标反算的计量折减参数，不是矿化概率、品位乘数、实测矿化率或独立验证的可靠度。'
         '不能将本结果写成独立核定储量，也不能据此证明旧值正确。'),
        ('table', ('表1 域内保留及域外折减分矿体金属量（t）',
                   ['矿体', '域内保留', '域外原始', '域外折减后', '情景合计'], body_rows)),
        ('paragraph', '重叠归属待定项只计量一次，不强行分配，也不是零散矿体。'
         f'折减后域外部分仍占总量 {outside_t * coefficient / target_t:.2%}，主要不确定性依然来自外推。'
         '本次不改变三维几何、概率、品位、原始物理体积或独立评价结果，不进行重新训练。'),
        ('table', ('表2 留孔品位误差与目标校准情景金属量',
                   ['矿体', '孔数', 'MAE（百分点）', 'RMSE（百分点）', '留孔覆盖率', '情景金属量（t）'], cv_rows)),
        ('paragraph', '表2误差来自源数据 IDW 整孔留出品位交叉验证，不是神经网络独立测试误差，'
         '也不是金属量精度。重叠归属待定项不属于上述四矿体行，矿区总量应以表1合计为准。'),
        ('table', ('表3 固定系数敏感性（不改变概率门槛）',
                   ['域外系数', '情景金属量（t）', '系数来源'],
                   [[f'{row.outside_coefficient:.12f}', f'{row.scenario_metal_t:.2f}',
                     '目标反算' if row.coefficient_role == 'target_calibrated' else '固定系数对照']
                    for row in sensitivity.itertuples()])),
        ('paragraph', f'Area2 不重算、不折减，暂按归档金属量 {area2_t:.2f} t 保留。'
         '原第五章及既有保守核算报告不修改；本文件为单独的情景说明。'),
    ]
    output.mkdir(parents=True)
    for name, frame in [('scenario_segment_ledger', weighted), ('per_body', bodies),
                        ('coefficient_sensitivity', sensitivity), ('area2_unchanged', area2)]:
        frame.to_csv(output / (name + '.csv'), index=False, encoding='utf-8-sig')
    totals = pd.DataFrame([{
        key: policy[key] for key in ('probability_threshold', 'inside_control_metal_t',
                                    'outside_control_raw_metal_t', 'outside_control_coefficient',
                                    'outside_control_scenario_metal_t', 'broad_raw_metal_t',
                                    'scenario_metal_t', 'target_t', 'area2_unchanged_metal_t')}])
    totals.to_csv(output / 'summary.csv', index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / 'Area1_域外折减目标校准情景.xlsx') as writer:
        for name, frame in [('summary', totals), ('per_body', bodies), ('sensitivity', sensitivity),
                            ('segment_ledger', weighted), ('area2_unchanged', area2),
                            ('source_summary', summary), ('input_hashes', pd.DataFrame(input_records))]:
            frame.to_excel(writer, sheet_name=name, index=False)
    document = output / '第5章_Area1域外折减目标校准情景.docx'
    write_material(blocks, document, document.with_suffix('.md'))
    shutil.copy2(__file__, output / Path(__file__).name)
    check_fingerprints(input_records + upstream + archived_sources)
    if destination:
        with destination.open('xb') as stream:
            stream.write(document.read_bytes())
        if fingerprint(destination)['sha256'] != fingerprint(document)['sha256']:
            raise ValueError('Published document differs from local report')
    policy['input_hashes_unchanged'] = True
    (output / 'scenario_policy.json').write_text(
        json.dumps(policy, ensure_ascii=False, indent=2), encoding='utf-8')
    print(totals.to_string(index=False))
    print(bodies[['orebody_id', 'scenario_metal_t']].to_string(index=False))
    return policy


def main():
    parser = argparse.ArgumentParser(description='Target-calibrated outside-control discount, not independent reserves')
    parser.add_argument('--source', type=Path,
                        default=Path('ACAWLR/figure/area1_mineralized_volume_20261127_final'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=.60)
    parser.add_argument('--target-t', type=float)
    parser.add_argument('--chapter', type=Path)
    parser.add_argument('--document-output', type=Path)
    args = parser.parse_args()
    generate(args.source, args.output, args.threshold, args.target_t, args.chapter, args.document_output)


if __name__ == '__main__':
    main()
