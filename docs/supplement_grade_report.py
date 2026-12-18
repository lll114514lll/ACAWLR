from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

from lxml import etree
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent))

from ACAWLR.data_utils import read_drillhole_data
from ACAWLR.grade_data import load_grade_data
from ACAWLR.orebody_grade import _valid_intersections, leave_one_hole_out_grade_cv


NAMESPACES = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math',
}


def word_tag(name):
    return '{' + NAMESPACES['w'] + '}' + name


def math_tag(name):
    return '{' + NAMESPACES['m'] + '}' + name


def paragraph_text(element):
    return ''.join(element.xpath('.//w:t/text()', namespaces=NAMESPACES))


def clone_paragraph(template, text):
    paragraph = etree.Element(word_tag('p'))
    properties = template.find('w:pPr', NAMESPACES)
    if properties is not None:
        paragraph.append(deepcopy(properties))
    run = etree.SubElement(paragraph, word_tag('r'))
    run_properties = template.find('w:r/w:rPr', NAMESPACES)
    if run_properties is not None:
        run.append(deepcopy(run_properties))
    for line_index, line in enumerate(text.split('\n')):
        if line_index:
            etree.SubElement(run, word_tag('br'))
        content = etree.SubElement(run, word_tag('t'))
        content.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        content.text = line
    return paragraph


def insert_after(anchor, elements):
    for element in elements:
        anchor.addnext(element)
        anchor = element


def equation(template, expression, number):
    paragraph = clone_paragraph(template, '')
    paragraph.remove(paragraph.find('w:r', NAMESPACES))
    properties = paragraph.find('w:pPr', NAMESPACES)
    indentation = properties.find('w:ind', NAMESPACES)
    if indentation is not None:
        properties.remove(indentation)
    properties.find('w:jc', NAMESPACES).set(word_tag('val'), 'center')
    math_paragraph = etree.SubElement(paragraph, math_tag('oMathPara'))
    math_expression = etree.SubElement(math_paragraph, math_tag('oMath'))
    math_run = etree.SubElement(math_expression, math_tag('r'))
    run_properties = etree.SubElement(math_run, word_tag('rPr'))
    fonts = etree.SubElement(run_properties, word_tag('rFonts'))
    for font_kind in ('ascii', 'hAnsi', 'eastAsia'):
        fonts.set(word_tag(font_kind), 'Cambria Math')
    size = etree.SubElement(run_properties, word_tag('sz'))
    size.set(word_tag('val'), '24')
    content = etree.SubElement(math_run, math_tag('t'))
    content.text = f'{expression}    （{number}）'
    return paragraph


def result_table(template, rows):
    table = etree.Element(word_tag('tbl'))
    properties = deepcopy(template.find('w:tblPr', NAMESPACES))
    properties.find('w:tblW', NAMESPACES).set(word_tag('w'), '8306')
    table.append(properties)
    widths = [650, 650, 1260, 1260, 1000, 1800, 1686]
    grid = etree.SubElement(table, word_tag('tblGrid'))
    for width in widths:
        column = etree.SubElement(grid, word_tag('gridCol'))
        column.set(word_tag('w'), str(width))
    source_rows = template.findall('w:tr', NAMESPACES)
    for row_index, values in enumerate(rows):
        source_row = source_rows[0 if row_index == 0 else 1 + (row_index - 1) % 2]
        source_cell = source_row.find('w:tc', NAMESPACES)
        row = etree.SubElement(table, word_tag('tr'))
        row_properties = etree.SubElement(row, word_tag('trPr'))
        etree.SubElement(row_properties, word_tag('cantSplit'))
        if row_index == 0:
            etree.SubElement(row_properties, word_tag('tblHeader'))
        for value, width in zip(values, widths):
            cell = etree.SubElement(row, word_tag('tc'))
            cell_properties = deepcopy(source_cell.find('w:tcPr', NAMESPACES))
            cell_properties.find('w:tcW', NAMESPACES).set(word_tag('w'), str(width))
            cell.append(cell_properties)
            paragraph = clone_paragraph(source_cell.find('w:p', NAMESPACES), str(value))
            run_properties = paragraph.find('w:r/w:rPr', NAMESPACES)
            for size_kind in ('sz', 'szCs'):
                size = etree.SubElement(run_properties, word_tag(size_kind))
                size.set(word_tag('val'), '21')
            if row_index == 0:
                color = etree.SubElement(run_properties, word_tag('color'))
                color.set(word_tag('val'), 'FFFFFF')
                etree.SubElement(run_properties, word_tag('b'))
            cell.append(paragraph)
    return table


def gather_audit():
    workbook = PROJECT / 'drillhole.xlsx'
    grade_data = load_grade_data(str(workbook), read_drillhole_data(str(workbook)))
    archive_root = PROJECT / 'figures_thickness/figure/voxel'
    resources = pd.read_csv(archive_root / 'orebody_surface_resources.csv')
    accepted_path = archive_root / 'resource_scenarios/relaxed_boundary_upper_bound_20261022_v3/inputs/accepted_calculation_chain.xlsx'
    accepted = pd.read_excel(accepted_path, sheet_name='selected_results')
    for selected in accepted.itertuples():
        actual = resources.loc[resources.area.eq(selected.area), 'source_contained_metal_t'].sum()
        if not np.isclose(actual, selected.verified_source_metal_t, rtol=0, atol=1e-8):
            raise ValueError('Source resource totals differ from the accepted calculation chain')
    validation = {}
    for item in grade_data['support_summary'].itertuples():
        result = leave_one_hole_out_grade_cv(
            _valid_intersections(grade_data, item.area_id, item.orebody_id))
        validation[item.observed_orebody_key] = {
            key: value for key, value in result.items() if key != 'predictions'}
    frozen_path = PROJECT / 'figure/voxel/resource_scenarios/area1_gap_sensitivity_20261023_frozen_3049_51_with_gap/freeze_manifest.json'
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    if not np.isclose(frozen['baseline_metal_t'], resources.loc[resources.area.eq(1), 'source_contained_metal_t'].sum()):
        raise ValueError('Scenario baseline differs from the supported estimate')
    audit = {
        'review_date': datetime.now().astimezone().isoformat(),
        'grade_diagnostics': grade_data['diagnostics'],
        'support_summary': grade_data['support_summary'].to_dict('records'),
        'idw_leave_one_hole_out_recomputed': validation,
        'neural_grade_independent_test_metrics': 'not_found_in_current_local_artifacts',
        'accepted_resource_results': accepted.to_dict('records'),
        'resource_source': str(archive_root / 'orebody_surface_resources.csv'),
        'frozen_scenario_source': str(frozen_path),
        'frozen_scenario': frozen,
    }
    return resources, validation, audit


def build_additions(body, resources, validation):
    original = list(body)
    body_template = original[234]
    heading_template = original[179]
    subheading_template = original[100]
    caption_template = original[181]
    table_template = original[182]
    if paragraph_text(original[179]) != '3.9工程库版本更新':
        raise ValueError('The source document structure changed; inspect before updating')
    if any(paragraph_text(element).startswith('3.10 条件品位预测') for element in body):
        raise ValueError('This document already contains the supplement')
    method = []

    def prose(text):
        method.append(clone_paragraph(body_template, text))

    def subheading(text):
        method.append(clone_paragraph(subheading_template, text))

    def formula(text, number):
        method.append(equation(body_template, text, number))

    method.append(clone_paragraph(heading_template, '3.10 条件品位预测、数学假设与金属量估算'))
    prose('前述模型以矿化概率回答“哪里可能有矿”，但概率高并不等于品位高，也不能直接作为矿体厚度或金属含量。为在矿化定位的基础上进一步描述矿化强度，本研究补充条件品位预测，并将神经网络品位场、实测约束的分矿体品位解释和金属量估算分别管理。以下方案以当前工程实现和可回读的归档计算链为依据，已有品位图的空间解释与定量结果按各自的数据来源进行衔接。')
    subheading('3.10.1 品位数据来源、单位与监督层级')
    prose('研究区1的平面矿体边界与块段品位来自Sheet2，钻孔品位、厚度和标高来自Sheet10；研究区2分别使用Sheet3和Sheet11。矿体编号仅在本研究区内部有效，必须以“研究区—矿体编号”作为联合标识，不能将两个研究区的同号矿体合并。同一钻孔的多个矿体交段也不能当作互相独立的钻孔重复计数。')
    prose('按2026年11月3日对当前工作簿的复核，43条品位交段中42条通过质控，1条隔离；研究区1有32条有效交段、涉及17口钻孔，研究区2有10条、涉及5口钻孔。两区有效品位范围分别为0.0050%～0.0313%和0.0058%～0.0236%。平面边界共154条顶点记录，其中146条有效、8条隔离；存在不完整边界时，只保留能够通过几何检查的支持部分，不将缺失边界自动闭合为完整矿体。')
    prose('品位沿用原始表中的百分数数值，例如0.01表示0.01%，只有计算金属量时才除以100。当前0.01%仅用于图件中的高、低品位分级，并不是经论证的工业边界品位。原始资料尚未明确U与U₃O₈的统一换算口径，因此本报告保留原表口径，不另行推定或换算。钻孔交段品位作为强监督，块段平均品位仅作为有条件启用的弱监督，两者不互相冒充独立实测值。')
    subheading('3.10.2 矿化概率与条件品位的分离表达')
    prose('令M表示是否矿化，G表示品位，X表示地质特征与空间信息，主模型输出矿化概率p；条件品位头输出矿化条件下的非负均值μ以及对数标准差ℓ。三个辅助输入分别为整孔隔离的品位先验、先验支持权重和按有限距离90%分位数归一化并截断至[0,1]的支持距离。')
    formula('p = P(M=1|X)， μ = Softplus(a)， σ = exp(ℓ)', 22)
    prose('其中ℓ被限制在[−7,2]。若以非矿化状态的品位为零作工作近似，则全域期望品位可以写为pμ；这是矿化事件与条件品位的组合表达，不要求二者统计独立。但未测品位并不意味着零品位，因此该近似只适用于明确声明背景处理方式的输出，不能替代真实化验。条件品位图着色使用μ，概率图使用p，二者不能混用。')
    formula('E(G|X) ≈ pμ；  I₉₅ = [max(0, μ−1.96σ), μ+1.96σ]', 23)
    prose('上述区间是基于条件高斯残差近似的模型区间，σ表示条件品位的异方差尺度，不是矿化概率方差。Softplus只保证均值非负，并未把残差分布改为严格的截断正态或对数正态；下限截零也不保证实际95%覆盖率。该区间尚未通过独立钻孔校准，且不包含边界解释、薄层厚度、密度和模型迁移的全部误差。')
    subheading('3.10.3 主要数学与地质假设')
    prose('假设一：局部可迁移与各向异性。相近地质条件和空间位置的品位具有一定可迁移性，但水平方向与垂向的变化尺度不同，因此不能以普通三维欧氏距离无限制平滑。默认先验的水平尺度为250 m、垂向尺度为45 m，代表局部工作尺度，不是由独立变差函数拟合得到的确定相关程。稀疏钻孔不足以证明整个研究区全局平稳，更不能据此证明未知区的品位分布与已知区相同。')
    prose('假设二：交段代表性与离散化。原表给出的交段平均品位在其顶底界面之间视为常值；交段进入体素时按真实垂向重叠长度加权，而不是让薄层占满整个体素。若多个交段进入同一体素，目标品位等于各交段品位乘以重叠长度后的加权平均，监督权重取累计重叠长度。该处理保留薄层贡献，但不能恢复交段内部未测得的微尺度品位起伏。')
    prose('假设三：观测缺失与外推边界。只有已测且通过质控的交段参与强监督；未观测体素是“缺少品位证据”，不是“已测为零”。当前神经品位头按研究区汇集多个已知矿体训练，具有跨矿体混合的作用域，不应将其连续输出直接解释成每个独立矿体均已得到验证。超出品位支持的预测须单列外推标识；未知区缺少相应品位监督时，不提供已验证的定量品位结论。')
    prose('假设四：分矿体几何与密度。资源解释中的每个矿体仅使用其自身钻孔交段构建顶底面，并限于通过检查的平面边界及支持部分。平均品位沿矿体厚度方向近似一致，顶底面与顶点品位在三角形内作线性表达。密度暂统一取2.1 t/m³，属于工程假设，不代表已完成逐岩性体重测试；密度改变时，金属量按比例改变。')
    subheading('3.10.4 无泄漏先验、独立品位头与训练目标')
    prose('品位先验采用各向异性高斯距离权重。训练孔观测位置的先验通过排除该孔全部品位交段来构建，而不是仅删除当前交段；复合孔键同时包含研究区与规范化孔号。validation和test仅使用训练孔构建输入先验，其自身品位只能用于监督或评价。块段平均品位也是标签：若某矿体涉及被排除的孔，该矿体块段弱监督随之屏蔽，避免留出孔的信息通过块段均值回流。')
    formula('dⱼ² = ((x−xⱼ)/250)² + ((y−yⱼ)/250)² + ((z−zⱼ)/45)²', 24)
    formula('g先验 = Σⱼ exp(−dⱼ²/2)gⱼ / Σⱼ exp(−dⱼ²/2)', 25)
    prose('主矿化模型训练后，冻结共享编码、空间编码和矿化概率头，仅更新grade_head。工程中还对共享特征执行detach，并在训练前后检查矿化概率完全一致，以避免品位回归反向改变矿化分类结果。当前默认采用AdamW，学习率2×10⁻³、weight decay为10⁻⁴，最多80轮，patience为15，梯度范数截断为1.0。早停依据是当前品位训练损失的改善，不是独立留出孔误差，因此“训练收敛”不能表述为“泛化已验证”。')
    prose('设O为有效观测体素，yᵢ为交段重叠长度加权后的目标，wᵢ为相应支持权重。品位强监督采用异方差高斯负对数似然，省略与参数无关的常数，再叠加SmoothL1；块段项为冻结矿化概率加权的预测均值与块段品位之间的SmoothL1。整体目标如下：')
    formula('Lₙₗₗ = Σᵢ∈O wᵢ[(μᵢ−yᵢ)²/(2σᵢ²)+ln σᵢ] / Σᵢ∈O wᵢ', 26)
    formula('L品位 = Lₙₗₗ + 0.2 SmoothL1(μ,y) + 0.5 L块段', 27)
    prose('块段项未启用或无合法块段时取零，不能为补足监督而读取验证孔或测试孔标签。该弱监督的权重来自冻结概率，不将概率解释为矿体体积充填率。条件品位的标准差、区间和外推掩膜应与均值同时导出；只展示平滑的均值图会掩盖支持不足和样本稀疏带来的不确定性。')
    subheading('3.10.5 分矿体IDW基线与整孔留一验证')
    prose('为区分“模型能输出连续品位”与“品位能够跨孔预测”，另设分矿体各向异性IDW基线。仅在同一研究区、同一矿体内部取样，同孔重复交段先折合为一个孔级品位样本，最多取8个邻孔，距离幂为2。水平和垂向尺度仍取250 m和45 m，最近邻的无量纲距离超过3则不输出受支持估计；该限值不是固定750 m球形外推半径。')
    formula('ĝ = Σⱼ dⱼ⁻²gⱼ / Σⱼ dⱼ⁻²， k≤8， min(dⱼ)≤3', 28)
    prose('整孔留一时，每轮剔除该孔在当前矿体内的全部品位记录，以其余孔预测留出孔，汇总MAE、RMSE、偏差及有效预测覆盖率。孔数少于3时不报告交叉验证精度；有品位留孔预测并不自动证明平面边界完整。IDW邻域加权离散程度也不等于已校准的预测区间。第四节所列复核误差只对应这条IDW基线，不对应神经品位头，更不对应矿化概率分类的AUC或F1。')
    subheading('3.10.6 支持域金属量与扩展情景的计算口径')
    prose('矿化概率包络、品位支持区和物理矿体不是同一集合。对支持域估算，先按本矿体钻孔顶底面获得厚度h，再在合法平面边界内进行三角剖分，体积为三角形面积乘以其三个顶点厚度的均值之和。用于资源计算的源品位场按本矿体孔级实测品位作平面IDW，再作体积加权积分；它与上一小节用于交叉验证的三维各向异性IDW，以及神经网络条件品位场，属于不同产物。')
    formula('V = Σ△ A△(h₁+h₂+h₃)/3；  Q = (ρ/100)∫Ω g(x,y)h(x,y)dA', 29)
    prose('式中V单位为m³，ρ单位为t/m³，g沿用百分数数值，Q为原表口径的含金属量。积分采用三角形内线性厚度与线性品位乘积的面积积分，而非先对顶点品位简单平均后乘体积。未覆盖品位或未通过几何检查的部分不按零值计入，也不借用相邻矿体顶底面补齐。模型缓冲掩膜内的整格体积、概率阈值包络体积与该支持域体积不同，不能不作说明地互相替换。')
    prose('阈值控制矿化预测的展示或情景筛选范围，不是工业边界品位；本报告支持域基准金属量也不再乘一次矿化概率。若扩大边界、向未控区延伸或进行间隙闭合，必须另设敏感性情景并列明阈值、扩边距离、补隙尺度和新增量，不能与已控支持域混称为同等级结果。所有数量仅为当前地质解释和参数条件下的估算，未完成经济评价、储量分类或独立勘查验证。')
    for element in method:
        original[186].addprevious(element)

    replacements = {
        231: '上图为研究区1已知交段品位在三维空间中的分布。当前工作簿中本区有32条有效品位交段，涉及17口钻孔，品位为0.0050%～0.0313%。观测在空间上呈离散、局部集中的特征，部分交段品位较高。这些交段是品位场的控制证据，并不意味着相邻未测位置具有相同品位；交段数、独立孔数和参与训练的体素数也不是同一统计单位。',
        234: '上图为研究区1条件品位预测的空间展示。相较于已知交段，预测场在模型矿化包络内更连续，高、低品位存在一定分区，局部高值与已知交段邻近。此类空间重合只能说明图件在已有控制附近的相容性，不能替代独立留孔误差检验；包络外形和外推范围仍受到矿化概率场、地质域和品位支持的共同影响。当前尚未从可回读归档中取得神经品位头的独立测试MAE、RMSE及区间覆盖率，因此不据该图宣称品位预测精度已经验证。原稿所列756.50 t经计算链核对，实际对应本区三个可建模矿体支持部分的源品位积分估算，并非该神经预测图直接积分得到的独立验证金属量。',
        282: '上图为研究区2已知交段品位在三维空间中的分布。当前本区有10条有效品位交段，涉及5口钻孔，品位为0.0058%～0.0236%。同一孔可控制多个矿体，不能将10条交段视作10口独立钻孔。观测点数量少，因而局部高值的延伸方向与连续性仍存在明显不确定性，尤其需要区分已有控制与无孔外推。',
        285: '上图为研究区2条件品位预测的空间展示。连续着色反映网络在给定地质特征和品位先验下的条件均值，不代表包络内每个位置均已有品位实测。局部预测高值与已知交段邻近，属于空间相容性描述，不能以此认定泛化精度较高；本区同样缺少可回读的神经品位头独立测试误差。原稿所列171.63 t经计算链核对，来自Ⅱ、Ⅲ号矿体实测品位与支持顶底面的积分估算，不是神经品位预测的独立验证金属量。',
    }
    updated = {}
    for index, text in replacements.items():
        paragraph = clone_paragraph(original[index], text)
        body.replace(original[index], paragraph)
        updated[index] = paragraph

    header = ['矿体', '孔数', 'MAE\n（百分点）', 'RMSE\n（百分点）', '留孔\n覆盖率', '支持域金属量\n（t）', '几何状态']
    for area, anchor_index in [(1, 234), (2, 285)]:
        selected = resources[resources.area.eq(area)]
        rows = [header]
        for item in selected.itertuples():
            key = f'A{area}:O{item.orebody_id}'
            metrics = validation[key]['metrics']
            status = '部分边界' if item.status == 'partial' else ('完整支持' if item.status == 'ok' else ('边界不足' if area == 1 else '孔数不足'))
            rows.append([
                ['Ⅰ', 'Ⅱ', 'Ⅲ', 'Ⅳ'][item.orebody_id - 1], item.n_holes,
                '{:.5f}'.format(metrics['mae_pct']) if 'mae_pct' in metrics else '不支持',
                '{:.5f}'.format(metrics['rmse_pct']) if 'rmse_pct' in metrics else '不支持',
                '{:.1%}'.format(metrics['coverage']) if 'coverage' in metrics else '不支持',
                f'{item.source_contained_metal_t:.2f}' if np.isfinite(item.source_contained_metal_t) else '不纳入', status,
            ])
        additions = [clone_paragraph(caption_template, f'表4-{area}研究区{area}分矿体IDW整孔留一复核与支持域金属量')]
        additions.append(result_table(table_template, rows))
        additions.append(clone_paragraph(body_template, '注：误差为2026年11月3日按当前工作簿及默认IDW参数重新计算的整孔留一结果，单位为百分数品位的百分点；例如0.00500个百分点表示品位数值相差0.00500%，不是0.00500%的相对误差。覆盖率只统计在距离支持限内获得留孔预测的比例，不是矿体空间控制率。金属量来自归档支持域积分，与留孔误差采用不同计算环节；“不纳入”不表示矿体不存在或金属量为零。'))
        supported = selected[selected.volume_m3.notna()]
        volume = float(supported.volume_m3.sum())
        metal = float(supported.source_contained_metal_t.sum())
        mean_grade = metal / (2.1 * volume) * 100
        if area == 1:
            additions.append(clone_paragraph(body_template, f'研究区1当前纳入Ⅰ、Ⅱ、Ⅲ号矿体能够通过几何检查的支持部分，合计体积约{volume / 10000:.2f}万m³，密度取2.1 t/m³，对应矿石量约{volume * 2.1 / 10000:.2f}万t，体积加权源品位为{mean_grade:.5f}%，含金属量为{metal:.2f} t。三个矿体均存在部分边界问题，Ⅳ号矿体虽有3口有效品位孔，但缺少完整合法边界，不纳入基准合计。其留孔覆盖率仅66.7%，也表明“有品位估计”与“具备完整几何支持”需要分开判断。'))
            additions.append(clone_paragraph(body_template, '作为额外的范围敏感性分析，2026年10月24日冻结的Ⅳ号矿体情景采用概率阈值0.50、侧向扩展400 m和50 m间隙闭合，得到包含基准756.50 t在内的情景合计3049.51 t，其中新增情景量为2293.01 t。该合计已经包含补隙影响；与不补隙情景3007.39 t相比，总量增量为42.12 t，不能再另行叠加。该情景仅由3口Ⅳ号矿体品位孔控制，部分边界坐标修复尚待确认，扩边和补隙均为未验证的几何假设，不与756.50 t基准合并为另一项“已验证储量”，也不据此认定网络预测精度提高。'))
        else:
            additions.append(clone_paragraph(body_template, f'研究区2纳入Ⅱ、Ⅲ号矿体的完整支持部分，合计体积约{volume / 10000:.2f}万m³，密度取2.1 t/m³，对应矿石量约{volume * 2.1 / 10000:.2f}万t，体积加权源品位为{mean_grade:.5f}%，含金属量合计{metal:.2f} t。Ⅰ号矿体只有2口有效品位孔，不支持三维闭合矿体和整孔留一评价，因此未纳入合计。Ⅱ、Ⅲ号矿体即使留孔覆盖率达到100%，其5孔和3孔的小样本误差仍不足以证明无孔区外推可靠。'))
            additions.append(clone_paragraph(body_template, '综合两区结果，当前已落实的是条件品位头的独立训练机制、实测约束的分矿体解释、IDW留孔基线及可回读的金属量计算链；尚待完成的是神经品位头的独立整孔测试、区间覆盖率校准与新增钻孔验证。因此，品位图用于识别矿化包络内部的相对分区，支持域积分用于当前控制条件下的数量解释，扩展情景用于评价边界假设的敏感性，三者分别服务于后续靶区排序和勘查验证，不互相替代。'))
        insert_after(updated[anchor_index], additions)
    insert_after(original[316], [clone_paragraph(body_template, '对于新增的品位预测分支，建议优先补充独立化验与体重资料，核实U/U₃O₈口径及Ⅳ号矿体边界坐标；新孔应覆盖预测高值、低支持距离以外区域及薄层延伸端。评价时固定矿化模型与品位模型，以整孔留出或新增盲孔分别报告MAE、RMSE、系统偏差、外推分层误差和95%区间覆盖率，再检查新增资料对支持域积分及3049.51 t情景的影响。只有在这些验证完成后，才考虑提高品位预测与数量解释的结论等级。')])
    return len(method)


def update_document(path):
    resources, validation, audit = gather_audit()
    with ZipFile(path) as source:
        original_xml = source.read('word/document.xml')
        root = etree.fromstring(original_xml)
        body = root.find('w:body', NAMESPACES)
        original_image_count = len(root.xpath('.//w:drawing', namespaces=NAMESPACES))
        original_math_count = len(root.xpath('.//m:oMath', namespaces=NAMESPACES))
        original_table_count = len(body.findall('w:tbl', NAMESPACES))
        original_paragraphs = list(body)
        original_blocks = [etree.tostring(element) for element in body]
        inserted_method_blocks = build_additions(body, resources, validation)
        for index, element in enumerate(original_paragraphs):
            if index not in (231, 234, 282, 285) and etree.tostring(element) != original_blocks[index]:
                raise ValueError(f'An original body block changed unexpectedly: {index}')
        result_xml = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        staged = path.with_name(path.stem + '.grade-supplement.tmp.docx')
        if staged.exists():
            raise FileExistsError(staged)
        with ZipFile(staged, 'w') as output:
            output.comment = source.comment
            for entry in source.infolist():
                output.writestr(deepcopy(entry), result_xml if entry.filename == 'word/document.xml' else source.read(entry.filename))
        with ZipFile(staged) as output:
            if output.testzip() is not None:
                raise ValueError('The staged Word package contains a damaged ZIP entry')
            if source.namelist() != output.namelist():
                raise ValueError('The package entry inventory changed')
            unchanged = [entry.filename for entry in source.infolist() if entry.filename != 'word/document.xml']
            for name in unchanged:
                if source.read(name) != output.read(name):
                    raise ValueError(f'An unrelated document component changed: {name}')
    parsed = etree.fromstring(result_xml)
    if len(parsed.xpath('.//w:drawing', namespaces=NAMESPACES)) != original_image_count:
        raise ValueError('Original drawing count changed')
    if len(parsed.xpath('.//m:oMath', namespaces=NAMESPACES)) != original_math_count + 8:
        raise ValueError('Unexpected equation count')
    if len(body.findall('w:tbl', NAMESPACES)) != original_table_count + 2:
        raise ValueError('Unexpected result table count')
    new_text = paragraph_text(parsed)
    for expected in ('756.50', '171.63', '3049.51', '3.10.6', '0.00999', '0.00424'):
        if expected not in new_text:
            raise ValueError(f'Missing expected content: {expected}')
    from docx import Document
    readable = Document(staged)
    if len(readable.tables) != original_table_count + 2:
        raise ValueError('python-docx could not read the new tables')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = path.with_name(path.stem + f'（补充品位前备份_{timestamp}）.docx')
    if backup.exists():
        raise FileExistsError(backup)
    shutil.copy2(path, backup)
    staged.replace(path)
    audit.update({
        'document': str(path), 'backup': str(backup),
        'original_body_blocks': len(original_paragraphs), 'updated_body_blocks': len(body),
        'inserted_method_blocks': inserted_method_blocks,
        'preserved_drawings': original_image_count,
        'preserved_package_components': len(unchanged),
        'added_equations': 8, 'added_tables': 2,
        'unrelated_package_components_byte_identical': True,
        'source_document_xml_sha256': hashlib.sha256(original_xml).hexdigest(),
        'updated_document_xml_sha256': hashlib.sha256(result_xml).hexdigest(),
    })
    audit_path = PROJECT / 'docs/grade_report_supplement_audit_20261103.json'
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: audit[key] for key in ('document', 'backup', 'updated_body_blocks', 'preserved_drawings', 'added_equations', 'added_tables')}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('document', type=Path)
    arguments = parser.parse_args()
    update_document(arguments.document.resolve(strict=True))


if __name__ == '__main__':
    main()
