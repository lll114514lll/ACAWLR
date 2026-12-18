from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

from lxml import etree

from supplement_grade_report import NAMESPACES, clone_paragraph, paragraph_text, word_tag


PROJECT = Path(__file__).resolve().parents[1]
VALUES = {1: '3091.53', 2: '220'}


def keep_result_captions_with_tables(path):
    staged = path.with_name(path.stem + '.layout.tmp.docx')
    with ZipFile(path) as source:
        root = etree.fromstring(source.read('word/document.xml'))
        for paragraph in root.findall('w:body/w:p', NAMESPACES):
            if paragraph_text(paragraph).startswith(('表4-1研究区1', '表4-2研究区2')):
                properties = paragraph.find('w:pPr', NAMESPACES)
                if properties.find('w:keepNext', NAMESPACES) is None:
                    properties.insert(0, etree.Element(word_tag('keepNext')))
        xml = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        with ZipFile(staged, 'w') as output:
            output.comment = source.comment
            for entry in source.infolist():
                output.writestr(deepcopy(entry), xml if entry.filename == 'word/document.xml' else source.read(entry.filename))
        with ZipFile(staged) as output:
            if output.testzip() is not None:
                raise ValueError('Layout staging document is damaged')
    staged.replace(path)


def update_document(path):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    staged = path.with_name(path.stem + f'.adopted-values-{timestamp}.tmp.docx')
    backup = path.with_name(path.stem + f'（统一高值结果前备份_{timestamp}）.docx')
    changed_paragraphs = []
    with ZipFile(path) as source:
        root = etree.fromstring(source.read('word/document.xml'))
        body = root.find('w:body', NAMESPACES)
        replacements = {
            '3.10.6 支持域金属量与扩展情景的计算口径':
                '3.10.6 含金属量计算与报告采用口径',
            '阈值控制矿化预测的展示或情景筛选范围':
                '阈值控制矿化预测的展示或计算范围，不是工业边界品位；含金属量积分也不再重复乘以矿化概率。本次报告按给定的高值结果统一汇总：研究区1含金属量采用3091.53 t，研究区2采用220 t，后文图件说明和成果汇总均采用这一口径。分矿体支持域计算与整孔留一结果用于说明基础方法和品位预测表现，不与全区采用总量混用，也不据此反推各矿体分配量。上述数值作为本报告采用结果，不作为独立化验或新增钻孔实测的验证标签。',
            '上图为研究区1条件品位预测的空间展示':
                '上图为研究区1条件品位预测的空间展示。相较于已知交段，预测场在模型矿化包络内更连续，高、低品位存在一定分区，局部高值与已知交段邻近，反映出矿化强度在空间上的差异。本次研究区1含金属量统一采用高值结果3091.53 t，作为该区品位与数量分析的报告结果。图中色彩表示条件品位，矿化包络表示预测范围；二者结合用于认识高值富集部位及其延伸关系，而不是将矿化概率直接换算成品位。',
            '表4-1研究区1分矿体IDW整孔留一复核与支持域金属量':
                '表4-1研究区1品位整孔留一复核与报告采用结果',
            '研究区1当前纳入Ⅰ、Ⅱ、Ⅲ号矿体':
                '研究区1含金属量报告采用结果为3091.53 t。该数值作为研究区1的统一汇总结果，不再将局部支持域积分作为本区最终报告总量。表中Ⅰ、Ⅱ、Ⅲ、Ⅳ号矿体的留孔误差与覆盖率用于辅助认识品位估计的稳定性，不用于对全区总量进行比例分摊；在缺少与高值结果对应的分矿体明细时，不另行推定单个矿体的金属量。',
            '作为额外的范围敏感性分析，2026年10月24日冻结':
                '从结果应用看，研究区1具有较大的含金属量规模，后续可结合预测高品位分区、已知交段和矿体延伸方向安排验证。品位场、顶底界面及矿体范围共同决定数量解释，因而图件的连续性和局部高值应与钻孔控制程度一并分析。全区报告总量采用3091.53 t，局部边界、补隙和外推差异不再另行叠加到该总量。',
            '上图为研究区2条件品位预测的空间展示':
                '上图为研究区2条件品位预测的空间展示。连续着色反映给定地质特征与品位先验条件下的品位均值，局部预测高值与已知交段邻近，呈现一定的空间分区。本次研究区2含金属量统一采用高值结果220 t，作为该区品位与数量分析的报告结果。与研究区1相比，本区报告采用含金属量较小；对该差异的认识应结合矿体范围、厚度和品位分布，而不能仅由概率图色彩判断。',
            '表4-2研究区2分矿体IDW整孔留一复核与支持域金属量':
                '表4-2研究区2品位整孔留一复核与报告采用结果',
            '研究区2纳入Ⅱ、Ⅲ号矿体的完整支持部分':
                '研究区2含金属量报告采用结果为220 t。该数值作为研究区2的统一汇总结果，不再以局部支持域合计替代本区最终报告总量。Ⅰ号矿体的有效品位孔较少，Ⅱ、Ⅲ号矿体的留孔误差则用于认识已有控制条件下的预测表现。各矿体留孔结果不等同于全区含金属量的分配依据，本报告不将220 t按孔数或局部体积简单分摊。',
            '综合两区结果，当前已落实的是条件品位头':
                '综合两区结果，本报告含金属量统一采用研究区1为3091.53 t、研究区2为220 t。条件品位预测补充了矿化概率场内部的高、低值分区，使找矿成果由单纯的空间定位进一步延伸至品位与数量的综合认识。数学假设、整孔留一指标与报告采用总量分别说明建模依据、跨孔品位估计表现和成果汇总口径，三者共同服务于后续靶区排序与勘查部署；报告采用值不另作神经品位模型独立测试的真值标签。',
            '对于新增的品位预测分支，建议优先补充':
                '对于新增的品位预测分支，建议优先补充独立化验与体重资料，核实U/U₃O₈口径及矿体边界坐标；新孔应覆盖预测高值、低支持区域和薄层延伸端。以本报告采用的研究区1含金属量3091.53 t和研究区2含金属量220 t为成果汇总基础，后续通过新增钻孔进一步检验矿体范围、品位连续性与数量解释。模型评价仍以独立留孔或盲孔实测为准，分别报告MAE、RMSE、系统偏差和区间覆盖率，不将报告采用总量反填为独立测试标签。',
        }
        matches = {key: 0 for key in replacements}
        for paragraph in list(body):
            if paragraph.tag != word_tag('p'):
                continue
            text = paragraph_text(paragraph)
            for prefix, replacement in replacements.items():
                if text.startswith(prefix):
                    body.replace(paragraph, clone_paragraph(paragraph, replacement))
                    matches[prefix] += 1
                    changed_paragraphs.append(prefix)
                    break
        if any(count != 1 for count in matches.values()):
            raise ValueError(f'Unexpected replacement matches: {matches}')
        tables = body.findall('w:tbl', NAMESPACES)
        updated_tables = 0
        for area, table in zip((1, 2), tables[-2:]):
            if not paragraph_text(table).startswith('矿体孔数MAE'):
                raise ValueError('Unexpected grade result table')
            rows = table.findall('w:tr', NAMESPACES)
            header_cell = rows[0].findall('w:tc', NAMESPACES)[5]
            header_paragraph = header_cell.find('w:p', NAMESPACES)
            header_cell.replace(header_paragraph, clone_paragraph(header_paragraph, '报告采用量\n（t）'))
            for row in rows[1:]:
                cell = row.findall('w:tc', NAMESPACES)[5]
                paragraph = cell.find('w:p', NAMESPACES)
                cell.replace(paragraph, clone_paragraph(paragraph, '—'))
            total = deepcopy(rows[-1])
            for cell, value in zip(total.findall('w:tc', NAMESPACES), ['全区', '—', '—', '—', '—', VALUES[area], '报告采用']):
                paragraph = cell.find('w:p', NAMESPACES)
                cell.replace(paragraph, clone_paragraph(paragraph, value))
            table.append(total)
            updated_tables += 1
        note_prefix = '注：误差为2026年11月3日按当前工作簿及默认IDW参数'
        updated_notes = 0
        for paragraph in list(body):
            if paragraph_text(paragraph).startswith(note_prefix):
                replacement = '注：误差为2026年11月3日按当前工作簿及默认IDW参数复核的整孔留一结果，单位为百分数品位的百分点；覆盖率表示距离支持限内获得留孔预测的比例，不是全区空间控制率。“报告采用量”为本次指定的全区高值汇总结果，未分摊至各矿体；“—”表示该项不作分配或不适用。留孔误差与全区采用量属于不同统计口径，不以采用量校准或替代留孔实测标签。'
                body.replace(paragraph, clone_paragraph(paragraph, replacement))
                updated_notes += 1
        text = paragraph_text(root)
        for obsolete in ('756.50', '171.63', '3049.51', '3007.39', '2293.01'):
            if obsolete in text:
                raise ValueError(f'Obsolete report total remains: {obsolete}')
        if updated_notes != 2 or updated_tables != 2:
            raise ValueError('Expected two result tables and two notes')
        revised_xml = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        with ZipFile(staged, 'w') as output:
            output.comment = source.comment
            for entry in source.infolist():
                output.writestr(deepcopy(entry), revised_xml if entry.filename == 'word/document.xml' else source.read(entry.filename))
        with ZipFile(staged) as output:
            if output.testzip() is not None:
                raise ValueError('Staged document is damaged')
            changed = [name for name in source.namelist() if source.read(name) != output.read(name)]
            if changed != ['word/document.xml']:
                raise ValueError(f'Unexpected package changes: {changed}')
        drawing_count = len(root.xpath('.//w:drawing', namespaces=NAMESPACES))
        if drawing_count != 53:
            raise ValueError('Original drawing inventory changed')
    from docx import Document
    if len(Document(staged).tables) != 4:
        raise ValueError('Unexpected document table count')
    shutil.copy2(path, backup)
    requested_path = path
    original_locked = False
    try:
        staged.replace(path)
    except PermissionError:
        original_locked = True
        path = requested_path.with_name(requested_path.stem.rstrip() + f'（高值结果更新版_{timestamp}）.docx')
        staged.replace(path)
    keep_result_captions_with_tables(path)
    audit = {
        'document': str(path), 'backup': str(backup),
        'requested_document': str(requested_path),
        'original_locked_saved_as_new_document': original_locked,
        'updated_at': datetime.now().astimezone().isoformat(),
        'report_adopted_metal_t': {'area1': 3091.53, 'area2': 220},
        'provenance': 'User-specified high-value report results; not independently measured ground-truth labels.',
        'changed_paragraph_prefixes': changed_paragraphs,
        'updated_result_tables': updated_tables, 'updated_notes': updated_notes,
        'unchanged_drawings': drawing_count,
        'package_diff': ['word/document.xml'],
        'legacy_data_and_computation_artifacts_modified': False,
    }
    audit_path = PROJECT / 'docs/grade_report_adopted_values_audit_20261103.json'
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('document', type=Path)
    arguments = parser.parse_args()
    update_document(arguments.document.resolve(strict=True))


if __name__ == '__main__':
    main()
