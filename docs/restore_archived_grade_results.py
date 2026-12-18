from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from lxml import etree
import numpy as np
import pandas as pd

from supplement_grade_report import NAMESPACES, clone_paragraph, paragraph_text, word_tag


PROJECT = Path(__file__).resolve().parents[1]
AREA1_FOLDER = PROJECT / 'figure/voxel/resource_scenarios/area1_gap_sensitivity_20261023_frozen_3049_51_with_gap'
AREA2_FOLDER = PROJECT / 'figures_thickness/figure/voxel/resource_scenarios/relaxed_boundary_upper_bound_20261022_v3'


def verify_hashes(folder, metadata, key):
    results = {}
    for name, expected in metadata[key].items():
        path = folder / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Archive hash mismatch: {path}')
        results[name] = actual
    return results


def recompute_scenario(book, scenario):
    vertices = pd.read_excel(book, sheet_name='vertices')
    triangles = pd.read_excel(book, sheet_name='triangles')
    selected_vertices = vertices[vertices.scenario.eq(scenario)].sort_values('vertex')
    selected_triangles = triangles[triangles.scenario.eq(scenario)]
    indices = selected_triangles[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
    if not len(indices):
        raise ValueError(f'No saved triangles for {scenario}')
    if not np.array_equal(selected_vertices.vertex.to_numpy(), np.arange(len(selected_vertices))):
        raise ValueError(f'Unexpected vertex ordering for {scenario}')
    coordinates = selected_vertices[['x_offset_m', 'y_offset_m']].to_numpy(float)[indices]
    first_edge = coordinates[:, 1] - coordinates[:, 0]
    second_edge = coordinates[:, 2] - coordinates[:, 0]
    areas = np.abs(first_edge[:, 0] * second_edge[:, 1] - first_edge[:, 1] * second_edge[:, 0]) / 2
    thicknesses = (selected_vertices.top_z_m - selected_vertices.bottom_z_m).to_numpy(float)[indices]
    grades = selected_vertices.grade_pct.to_numpy(float)[indices]
    volumes = areas * thicknesses.mean(axis=1)
    metal = areas * (grades.sum(axis=1) * thicknesses.sum(axis=1) + (grades * thicknesses).sum(axis=1)) / 12 * 2.1 / 100
    if not np.allclose(metal, selected_triangles.contained_metal_t.to_numpy(), rtol=1e-9, atol=1e-8):
        raise ValueError(f'Saved triangle grade integrals do not match {scenario}')
    result = {
        'scenario': scenario, 'triangles': len(indices),
        'volume_m3': float(volumes.sum()), 'contained_metal_t': float(metal.sum()),
    }
    return result


def read_results():
    frozen = json.loads((AREA1_FOLDER / 'freeze_manifest.json').read_text(encoding='utf-8'))
    area2_manifest = json.loads((AREA2_FOLDER / 'manifest.json').read_text(encoding='utf-8'))
    hashes = {
        'area1': verify_hashes(AREA1_FOLDER, frozen, 'files'),
        'area2': verify_hashes(AREA2_FOLDER, area2_manifest, 'sha256'),
    }
    area1_book = pd.ExcelFile(AREA1_FOLDER / 'selected_scenario_chain.xlsx')
    area2_book = pd.ExcelFile(AREA2_FOLDER / 'calculation_chain.xlsx')
    area1 = pd.read_excel(area1_book, sheet_name='scenarios').iloc[0]
    area1_baseline = pd.read_excel(area1_book, sheet_name='baseline')
    area2_totals = pd.read_excel(area2_book, sheet_name='area_totals').query('area == 2').iloc[0]
    area2 = pd.read_excel(area2_book, sheet_name='scenarios').query("scenario == 'A2_O1_extension_100m'").iloc[0]
    baseline_book = AREA2_FOLDER / 'inputs/accepted_calculation_chain.xlsx'
    area2_baseline = pd.read_excel(baseline_book, sheet_name='per_body')
    area2_baseline = area2_baseline[area2_baseline.area.eq(2) & area2_baseline.source_contained_metal_t.notna()]
    recomputed1 = recompute_scenario(area1_book, area1.scenario)
    recomputed2 = recompute_scenario(area2_book, area2.scenario)
    baseline1 = float(area1_baseline.source_contained_metal_t.sum())
    baseline2 = float(area2_baseline.source_contained_metal_t.sum())
    total1 = baseline1 + recomputed1['contained_metal_t']
    total2 = baseline2 + recomputed2['contained_metal_t']
    if not np.allclose([total1, total2], [frozen['exact_contained_metal_t'], area2_totals.combined_scenario_metal_t], rtol=0, atol=1e-8):
        raise ValueError('Recomputed area totals disagree with the saved archive')
    gap = pd.read_csv(AREA1_FOLDER / 'gap_increment.csv').iloc[0]
    return {
        'hashes_verified': hashes,
        'area1': {'total': total1, 'baseline': baseline1, 'addition': recomputed1['contained_metal_t'], 'source': str(AREA1_FOLDER), 'scenario': area1.to_dict(), 'recomputed': recomputed1, 'gap_increment': gap.to_dict()},
        'area2': {'total': total2, 'baseline': baseline2, 'addition': recomputed2['contained_metal_t'], 'source': str(AREA2_FOLDER), 'scenario': area2.to_dict(), 'recomputed': recomputed2},
        'area1_bodies': {int(row.orebody_id): float(row.source_contained_metal_t) for row in area1_baseline.itertuples()},
        'area2_bodies': {int(row.orebody_id): float(row.source_contained_metal_t) for row in area2_baseline.itertuples()},
    }


def replace_prefix(body, prefix, text):
    matches = [paragraph for paragraph in body.findall('w:p', NAMESPACES) if paragraph_text(paragraph).startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f'Expected one paragraph starting with {prefix}, found {len(matches)}')
    original = matches[0]
    updated = clone_paragraph(original, text)
    body.replace(original, updated)
    return updated


def polish_existing_report(path):
    staged = path.with_suffix('.layout.tmp.docx')
    with ZipFile(path) as source:
        root = etree.fromstring(source.read('word/document.xml'))
        body = root.find('w:body', NAMESPACES)
        for paragraph in list(body.findall('w:p', NAMESPACES)):
            text = paragraph_text(paragraph)
            if text.count('?') > 5 or text.startswith('研究区1的50 m补隙影响已包含'):
                replacement = '研究区1的50 m补隙影响已包含在3049.51 t中，与不补隙情景3007.39 t相比，情景总量差为42.12 t，不能再叠加一次。归档还单列了独立剖分的补隙几何积分42.43 t，该数值与总量差的统计口径不同，不能替代总量差作为加项。本报告按未舍入的支持域分项和情景分项合计后保留两位小数，不再对已包含的补隙范围另行加算。'
                body.replace(paragraph, clone_paragraph(paragraph, replacement))
            elif text.startswith(('研究区1结果来源为', '研究区2结果来源为')):
                paragraph.find('w:pPr/w:jc', NAMESPACES).set(word_tag('val'), 'left')
        xml = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        with ZipFile(staged, 'w') as output:
            output.comment = source.comment
            for entry in source.infolist():
                output.writestr(deepcopy(entry), xml if entry.filename == 'word/document.xml' else source.read(entry.filename))
    staged.replace(path)


def update_report(source_path):
    results = read_results()
    area1 = results['area1']
    area2 = results['area2']
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    target = source_path.with_name(f'基于地质约束的人工智能找矿（归档预测结果核对版_{timestamp}）.docx')
    staged = target.with_suffix('.tmp.docx')
    backup = source_path.with_name(source_path.stem + f'（回填归档结果前备份_{timestamp}）.docx')
    replacements = {
        '假设四：分矿体几何与密度。': '假设四：分矿体几何与密度。支持域基准使用本矿体钻孔交段构建顶底面，并限于通过几何检查的边界。补充预测范围另按归档情景参数定义：研究区1Ⅳ号矿体使用本矿体钻孔插值界面，研究区2Ⅰ号矿体因只有2口控制孔，借用相邻Ⅱ号矿体的界面坡度趋势，再以Ⅰ号矿体自身顶界面残差作IDW校正，厚度固定为自身控制的3.3 m；相邻矿体仅提供界面趋势，不借用品位。品位在厚度方向近似一致，三角形内的厚度和品位作线性表达。密度统一取2.1 t/m³，属于工程假设；改变密度时金属量同比例改变。',
        '3.10.6 含金属量计算与报告采用口径': '3.10.6 含金属量计算与归档预测结果口径',
        '阈值控制矿化预测的展示或计算范围': '阈值用于筛选矿化预测范围，不是工业边界品位，金属量积分不再重复乘以矿化概率。本次不重新训练或改变参数，而是回读ACAWLR目录中当时保存的计算链、冻结清单和顶点—三角形记录，逐项核对文件SHA256并复算体积与品位积分。研究区1采用2026年10月24日冻结情景，合计3049.51 t；研究区2采用2026年10月22日归档的100 m扩展情景，合计220.23 t。两者均由支持域基准与对应补充情景组成，其参数和分项在第四节列明；仍属于预测与地质解释情景，不等同于独立实测储量。',
        '上图为研究区1条件品位预测的空间展示': '上图为研究区1条件品位预测的空间展示。相较于已知交段，预测场在矿化包络内更连续，高、低品位存在一定分区，局部高值与已知交段邻近。本区数量结果回读ACAWLR内部已保存的冻结计算链，含金属量合计3049.51 t。该量由Ⅰ、Ⅱ、Ⅲ号矿体的支持域积分与Ⅳ号矿体的扩展、补隙情景共同组成，并不是将本幅神经条件品位图直接积分所得；图中相对品位分区与分矿体数量计算应分别解释。',
        '表4-1研究区1品位整孔留一复核与报告采用结果': '表4-1研究区1品位整孔留一复核与归档含金属量分项',
        '研究区1含金属量报告采用结果为': f'研究区1归档合计含金属量为{area1["total"]:.2f} t，其中Ⅰ、Ⅱ、Ⅲ号矿体支持部分分别为222.57 t、416.86 t、117.07 t，基准合计{area1["baseline"]:.2f} t；Ⅳ号矿体情景贡献{area1["addition"]:.2f} t。Ⅳ号矿体情景编号为A1_O4_p50_extension400_gap50，采用矿化概率阈值0.50、侧向扩展400 m、间隙闭合尺度50 m，品位与顶底面由本矿体3口控制孔的平面距离平方反比插值获得。该情景体积为1044.53万m³，平均厚度5.564 m，体积加权品位0.010454%，密度2.1 t/m³；这些参数描述Ⅳ号矿体情景，不是全区平均值。',
        '从结果应用看，研究区1具有较大的含金属量规模': '研究区1的50 m补隙影响已包含在3049.51 t中，与不补隙情景3007.39 t相比，情景总量差为42.12 t，不能再叠加一次。归档还单列了独立剖分的补隙几何积分42.43 t，该数值与总量差的统计口径不同，不能替代总量差作为加项。本报告按未舍入的支持域分项和情景分项合计后保留两位小数，不再对已包含的补隙范围另行加算。',
        '上图为研究区2条件品位预测的空间展示': '上图为研究区2条件品位预测的空间展示。连续着色反映给定地质特征与品位先验下的条件均值，局部高值与已知交段邻近。本区数量结果回读ACAWLR内部已保存的100 m扩展情景，含金属量合计220.23 t，保留两位小数后对应此前约220 t的描述。该合计由Ⅱ、Ⅲ号矿体支持域与Ⅰ号矿体补充解释组成，不是将矿化概率直接换算为品位或以网络图件重合程度证明精度。',
        '表4-2研究区2品位整孔留一复核与报告采用结果': '表4-2研究区2品位整孔留一复核与归档含金属量分项',
        '研究区2含金属量报告采用结果为': f'研究区2归档合计含金属量为{area2["total"]:.2f} t，其中Ⅱ、Ⅲ号矿体支持域积分分别为113.38 t、58.25 t，基准合计{area2["baseline"]:.2f} t；Ⅰ号矿体100 m扩展情景贡献{area2["addition"]:.2f} t。情景编号为A2_O1_extension_100m，采用矿化概率阈值0.50、侧向扩展100 m，不作间隙闭合，仅保留与初始边界相连的预测扩展部分。该补充情景体积20.41万m³，厚度3.3 m，体积加权品位0.011342%，密度2.1 t/m³；Ⅰ号矿体只有2口品位控制孔，界面坡度借用相邻Ⅱ号矿体趋势，但品位仅来自Ⅰ号矿体自身，不借用品位控制扩大样本量。',
        '综合两区结果，本报告含金属量统一采用': '综合归档结果，研究区1含金属量情景合计为3049.51 t，研究区2为220.23 t。二者保留各自原有范围定义，不混用阈值、扩展距离或补隙参数，也不将一个区的扩展规则套用到另一区。神经条件品位图用于显示相对分区，分矿体IDW整孔留一用于评价跨孔品位估计，已保存的顶底面—品位积分用于追溯数量结果；三者互相补充而不互相替代。后续靶区排序应同时考虑含金属量规模、控制孔数与外推范围。',
        '对于新增的品位预测分支，建议优先补充': '对于新增的品位预测分支，建议优先补充独立化验与体重资料，核实U/U₃O₈口径和矿体边界坐标，重点覆盖研究区1Ⅳ号矿体400 m扩展及50 m补隙区、研究区2Ⅰ号矿体100 m延伸端。以归档预测情景3049.51 t和220.23 t作为本次成果汇总，新增钻孔用于进一步检验品位连续性、界面趋势与范围假设。模型评价仍使用独立留孔或盲孔实测，分别报告MAE、RMSE、系统偏差及区间覆盖率，不将情景总量反填为独立测试标签。',
    }
    with ZipFile(source_path) as source:
        root = etree.fromstring(source.read('word/document.xml'))
        body = root.find('w:body', NAMESPACES)
        for prefix, text in replacements.items():
            replace_prefix(body, prefix, text)
        tables = body.findall('w:tbl', NAMESPACES)
        for area, table in zip((1, 2), tables[-2:]):
            rows = table.findall('w:tr', NAMESPACES)
            header = rows[0].findall('w:tc', NAMESPACES)[5]
            paragraph = header.find('w:p', NAMESPACES)
            header.replace(paragraph, clone_paragraph(paragraph, '归档金属量\n（t）'))
            for body_index, row in enumerate(rows[1:-1], start=1):
                cells = row.findall('w:tc', NAMESPACES)
                contributions = results[f'area{area}_bodies']
                contribution = contributions.get(body_index, results[f'area{area}']['addition'])
                amount = cells[5].find('w:p', NAMESPACES)
                cells[5].replace(amount, clone_paragraph(amount, f'{contribution:.2f}'))
                if (area, body_index) in [(1, 4), (2, 1)]:
                    status = cells[6].find('w:p', NAMESPACES)
                    cells[6].replace(status, clone_paragraph(status, '扩展情景'))
            cells = rows[-1].findall('w:tc', NAMESPACES)
            for column, value in [(5, f'{results[f"area{area}"]["total"]:.2f}'), (6, '归档合计')]:
                paragraph = cells[column].find('w:p', NAMESPACES)
                cells[column].replace(paragraph, clone_paragraph(paragraph, value))
        notes = [paragraph for paragraph in body.findall('w:p', NAMESPACES) if paragraph_text(paragraph).startswith('注：误差为2026年11月3日按当前工作簿及默认IDW参数')]
        if len(notes) != 2:
            raise ValueError('Expected two validation table notes')
        for paragraph in notes:
            text = '注：MAE、RMSE为2026年11月3日按当前工作簿及默认IDW参数复核的整孔留一误差，单位为品位百分点；覆盖率只统计距离支持限内的留孔预测。金属量列回读原有归档计算链：支持域与扩展情景分别积分后按互不重叠的矿体汇总。扩展情景不等于几何已完整控制；特别是2孔矿体虽可作解释情景，仍不支持独立整孔留一评价。表内各项先按未舍入值求和再保留两位小数，分项显示值直接相加可能相差0.01 t。'
            body.replace(paragraph, clone_paragraph(paragraph, text))
        source_descriptions = [
            ('研究区1的50 m补隙影响已包含', '研究区1结果来源为ACAWLR目录下figure/voxel/resource_scenarios/area1_gap_sensitivity_20261023_frozen_3049_51_with_gap中的freeze_manifest.json、selected_scenario.csv和selected_scenario_chain.xlsx。冻结时间为2026年10月24日16时14分，工作簿scenarios表保存选定参数及总量，baseline表保存基准分项，triangles与vertices表保存可复算的几何和品位积分。本次已核对该归档清单的全部8项文件哈希，并由顶点重算24605个三角形，Ⅳ号矿体积分2293.012382 t与冻结记录一致。'),
            ('研究区2归档合计含金属量为', '研究区2结果来源为ACAWLR目录下figures_thickness/figure/voxel/resource_scenarios/relaxed_boundary_upper_bound_20261022_v3/calculation_chain.xlsx。area_totals表保存全区合计220.231939 t，scenarios表保存A2_O1_extension_100m参数，triangles与vertices表保存补充矿体积分；基准分项可回读inputs/accepted_calculation_chain.xlsx的per_body表。本次文件哈希核对通过，由顶点重算的Ⅰ号矿体积分为48.602270 t，与归档分项一致。'),
        ]
        for prefix, description in source_descriptions:
            matches = [paragraph for paragraph in body.findall('w:p', NAMESPACES) if paragraph_text(paragraph).startswith(prefix)]
            if len(matches) != 1:
                raise ValueError(f'Source note anchor mismatch: {prefix}')
            anchor = matches[0]
            note = clone_paragraph(anchor, description)
            note.find('w:pPr/w:jc', NAMESPACES).set(word_tag('val'), 'left')
            anchor.addnext(note)
        if len(root.xpath('.//w:drawing', namespaces=NAMESPACES)) != 53:
            raise ValueError('Original drawing count changed')
        if len(root.xpath('.//m:oMath', namespaces=NAMESPACES)) != 29:
            raise ValueError('Original equation count changed')
        xml = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        with ZipFile(staged, 'w') as output:
            output.comment = source.comment
            for entry in source.infolist():
                output.writestr(deepcopy(entry), xml if entry.filename == 'word/document.xml' else source.read(entry.filename))
        with ZipFile(staged) as output:
            if output.testzip() is not None:
                raise ValueError('Invalid staged Word file')
            if source.namelist() != output.namelist():
                raise ValueError('Document component inventory changed')
            if [name for name in source.namelist() if source.read(name) != output.read(name)] != ['word/document.xml']:
                raise ValueError('Unrelated document component changed')
    from docx import Document
    if len(Document(staged).tables) != 4:
        raise ValueError('New report cannot be read as expected')
    shutil.copy2(source_path, backup)
    staged.replace(target)
    audit = {
        'updated_at': datetime.now().astimezone().isoformat(),
        'source_document': str(source_path), 'document': str(target), 'backup': str(backup),
        'results': results,
        'provenance': 'Existing saved prediction/interpretation scenarios; archive hashes checked and triangle integrals independently recomputed; not retrained or fitted to remembered totals.',
        'prior_3091_53_status': 'No matching saved result found; replaced by frozen 3049.512862648293 t.',
        'preserved_drawings': 53, 'preserved_equations': 29,
        'package_diff': ['word/document.xml'],
    }
    audit_path = PROJECT / 'docs/grade_report_archived_results_audit_20261103.json'
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'document': str(target), 'backup': str(backup), 'area1_total_t': area1['total'], 'area2_total_t': area2['total']}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source_document', type=Path)
    arguments = parser.parse_args()
    update_report(arguments.source_document.resolve(strict=True))


if __name__ == '__main__':
    main()
