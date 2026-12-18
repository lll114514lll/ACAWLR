#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rewrite the current ACAWLR code reference as a verified Word document."""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(r"B:\code\code")
TARGET = ROOT / "ACAWLR_代码说明文档.docx"
REFERENCE = ROOT / "新建 Microsoft Word 文档.docx"

BLUE = RGBColor(31, 78, 121)
DARK = RGBColor(31, 41, 55)
MUTED = RGBColor(90, 100, 115)
GREEN = RGBColor(35, 110, 75)
ORANGE = RGBColor(184, 92, 20)
LIGHT_BLUE = "DCE6F1"
LIGHT_GRAY = "F3F4F6"
LIGHT_ORANGE = "FCE4D6"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_run_font(run, name="微软雅黑", size=10.5, bold=None, color=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def set_cell_text(cell, text, *, bold=False, color=None, size=9.3):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold, color=color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def configure_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "微软雅黑"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(4)

    title = styles["Title"]
    title.font.name = "微软雅黑"
    title._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")
    title.font.size = Pt(26)
    title.font.bold = True
    title.font.color.rgb = BLUE

    for level, size in ((1, 17), (2, 14), (3, 12)):
        style = styles[f"Heading {level}"]
        style.font.name = "微软雅黑"
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = BLUE if level <= 2 else DARK
        style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.keep_with_next = True

    if "CodeBlock" not in styles:
        code_style = styles.add_style("CodeBlock", WD_STYLE_TYPE.PARAGRAPH)
    else:
        code_style = styles["CodeBlock"]
    code_style.font.name = "Consolas"
    code_style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "等线")
    code_style.font.size = Pt(8.5)
    code_style.font.color.rgb = DARK
    code_style.paragraph_format.left_indent = Cm(0.5)
    code_style.paragraph_format.right_indent = Cm(0.3)
    code_style.paragraph_format.space_before = Pt(2)
    code_style.paragraph_format.space_after = Pt(2)
    code_style.paragraph_format.line_spacing = 1.0

    if "Note" not in styles:
        note_style = styles.add_style("Note", WD_STYLE_TYPE.PARAGRAPH)
    else:
        note_style = styles["Note"]
    note_style.font.name = "微软雅黑"
    note_style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")
    note_style.font.size = Pt(9.5)
    note_style.font.color.rgb = ORANGE
    note_style.paragraph_format.left_indent = Cm(0.5)
    note_style.paragraph_format.right_indent = Cm(0.5)
    note_style.paragraph_format.space_before = Pt(4)
    note_style.paragraph_format.space_after = Pt(4)


def configure_page(doc):
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.2)
        section.header_distance = Cm(1.0)
        section.footer_distance = Cm(1.0)

        header = section.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = header.add_run("ACAWLR 当前代码框架说明")
        set_run_font(r, size=8.5, color=MUTED)

        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = footer.add_run("— ")
        set_run_font(r, size=8.5, color=MUTED)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        footer._p.append(fld)
        r2 = footer.add_run(" —")
        set_run_font(r2, size=8.5, color=MUTED)


def add_toc(doc):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("目录")
    set_run_font(r, size=17, bold=True, color=BLUE)
    p = doc.add_paragraph()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), 'TOC \\o "1-3" \\h \\z \\u')
    p._p.append(fld)
    note = doc.add_paragraph(style="Note")
    note.add_run("提示：在 Word 中右键目录并选择“更新域”，即可刷新页码与章节标题。")


def add_para(doc, text, *, bold=False, color=None, first_line=True):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(0.74) if first_line else None
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, bold=bold, color=color)
    return p


def add_bullets(doc, items, level=0):
    for item in items:
        p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        set_run_font(r)


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(item)
        set_run_font(r)


def add_note(doc, text):
    p = doc.add_paragraph(style="Note")
    p.paragraph_format.keep_together = True
    p_pr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_ORANGE)
    p_pr.append(shd)
    r = p.add_run("注意：" + text)
    set_run_font(r, size=9.5, bold=True, color=ORANGE)
    return p


def add_code(doc, text):
    for line in text.strip("\n").splitlines():
        p = doc.add_paragraph(style="CodeBlock")
        p_pr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), LIGHT_GRAY)
        p_pr.append(shd)
        r = p.add_run(line)
        set_run_font(r, name="Consolas", size=8.5)


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, name="Cambria Math", size=11, bold=True, color=DARK)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers), style="Table Grid")
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header in enumerate(headers):
        set_cell_shading(hdr.cells[i], LIGHT_BLUE)
        set_cell_text(hdr.cells[i], header, bold=True, color=BLUE)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def build_document():
    doc = Document()
    configure_styles(doc)
    configure_page(doc)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("ACAWLR 代码说明文档")
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = subtitle.add_run("当前主流程、三维体素、多头预测、二维守恒与 MRF 类比边界")
    set_run_font(r, size=13, bold=True, color=DARK)
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = info.add_run(f"依据当前源代码重写 | 生成日期：{datetime.now():%Y-%m-%d}")
    set_run_font(r, size=10, color=MUTED)
    info2 = doc.add_paragraph()
    info2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = info2.add_run("ACAWLR = Anisotropic Convolution Attention-Weighted Logistic Regression")
    set_run_font(r, size=9.5, color=MUTED)
    doc.add_paragraph()
    add_note(doc, "本说明以当前源代码实际调用关系为准。参考文档中的 v0.5.0 GeologicalAttentionFusion diff 只用于核对历史设计意图，不作为当前代码或版式模板。")
    doc.add_page_break()
    add_toc(doc)
    doc.add_page_break()

    heading(doc, "一、文档范围与术语边界", 1)
    add_para(doc, "ACAWLR 是面向层间氧化带型铀矿成矿预测的地质约束数据驱动框架。当前代码把钻孔岩性区间、空间坐标、岩性与颜色特征、氧化还原代理、铁染/氡气等可选特征组织为三维体素、岩性段表格和钻孔级数据，并通过三维各向异性神经网络、空间非平稳回归、二维厚度守恒、空间精化和可解释性模块输出候选区、三维概率体、二维投影和厚度结果。")
    add_para(doc, "本文档只描述 run_example.py 主入口及其直接依赖。draw_*.py、plot_*.py、历史统计脚本和包级兼容接口会在代码索引中标注，但不与当前主流程混写。数据规模和最终指标取决于实际 Excel、split、checkpoint 与运行配置，因此本文不把某一次运行的样本数或 AUC 写成固定框架属性。")
    add_table(doc, ["术语", "当前代码中的准确含义", "不应误解为"], [
        ("三维体素场", "按 X/Y 网格和钻孔区间 Z 跨度构造的 (C,D,H,W) 多通道数组", "把一张二维图简单拉伸成三维"),
        ("二维投影", "将三维概率或多头场沿 Z 聚合形成的显示/分析视图", "三维体的无损替代"),
        ("二维守恒场", "T(x,y)、p_l(x,y)、t_l(x,y) 的总厚度、比例和重建厚度", "逐体素实测三维岩性"),
        ("probability_raw", "sigmoid 后未二值化的连续矿化概率", "经过阈值或已知矿点锚定后的结果"),
        ("probability_binary", "使用固定 0.20 决策阈值生成的二值场", "高置信概率包络"),
        ("valid_mask", "钻孔空间支持范围内的有效体素标志", "矿化真值或岩性证据"),
        ("正式 redox", "redox_color_proxy_binary_v1：由岩芯颜色规则构造的还原/氧化代理分类", "实验室岩石地球化学类型"),
        ("MRF 类比", "以数据项、局部相互作用和全局约束理解损失结构", "代码实现了 MRF/CRF 推断"),
    ], widths=[3, 8, 6])

    heading(doc, "二、当前主入口与调用架构", 1)
    add_para(doc, "当前完整入口位于 ACAWLR/run_example.py 的 __main__ 块。它不再以密集采样 CSV 为唯一入口，而是直接读取钻孔编录 Excel 中的原始岩性区间，并按复合钻孔划分训练、验证和测试集合。")
    add_code(doc, """load_interval_data()
  → demo_voxel_mode() / run_voxel_prediction()
      → build_voxel_from_intervals()
      → AnisotropicVoxelBackbone3D (ASPNN兼容别名)
  → run_spatial_refinement()
  → augment_with_aspnn()              # 复合孔隔离 OOF proximity prior
  → run_optimizer_comparison()
  → run_final_training_and_viz()      # GeologicalGNNWR
  → run_drillhole_gnnwr()
  → generate_deferred_viz()           # 四路径厚度与高值体素精化
  → compare_with_uranium_reference()
  → export_from_main() / capability_report""")
    add_table(doc, ["阶段", "主要符号/模块", "输入", "输出/用途"], [
        ("数据准备", "load_interval_data", "钻孔区间、可选Sheet4/5/7与品位表", "原子区间、特征、复合孔split"),
        ("体素建模", "demo_voxel_mode / VoxelPredictionPipeline", "训练/验证/测试孔区间", "三维概率、岩性比例、redox、grade"),
        ("二维精化", "SpatialFieldRefiner", "ASPNN二维多头场+XY", "二维概率残差修正"),
        ("表格增强", "augment_with_aspnn", "岩性段+复合孔split", "OOF ASPNN/proximity特征"),
        ("段级模型", "GeologicalGNNWR", "原始特征+OOF先验+XYZ", "岩性段矿化概率"),
        ("钻孔级模型", "DrillholeGNNWR", "分段聚合、厚度、空间特征", "整孔含矿概率"),
        ("后处理与导出", "visual / export_to_excel / capability", "各模型结果", "PNG、CSV、NPZ、Excel、能力矩阵"),
    ])
    add_note(doc, "主入口当前对体素管线传入 use_interval_voxel=True 和 skip_total=True；因此区间直接体素化是正式路径，全地区体素训练默认跳过。")

    heading(doc, "三、数据、坐标、监督目标与防泄漏契约", 1)
    heading(doc, "3.1 原子区间与坐标", 2)
    add_para(doc, "每个原始岩性段保留 source_interval_id；连续矿化关系用 orebody_event_id 表达，但不再把多个原始分类行合并成一行。平面位置由 x、y 表示，垂向位置通过孔口标高与 depth_from/depth_to 转为绝对高程和参考深度字段。文档、图件和导出必须同时记录 z_axis_mode、reference_elevation 与 depth_from_reference，避免把绝对高程与正向向下深度混用。")
    heading(doc, "3.2 特征、标签与代理目标", 2)
    add_table(doc, ["字段/对象", "角色", "训练边界"], [
        ("rock_type / grain_size / color", "原始地质编录与派生岩性/颜色特征", "可作为地质输入；缺失和冲突需显式处理"),
        ("target", "矿化二分类监督", "不得作为普通输入特征"),
        ("target_observed_raw", "未扩张的原始体素矿化标签", "用于审计/评价，不等同训练扩张标签"),
        ("target_train_dilated", "按物理半径扩张的训练标签", "只改变训练梯度，不增加真实观测"),
        ("redox_index", "由颜色/炭质规则派生的兼容连续输入", "正式redox分类训练时遮蔽同源通道"),
        ("dist_to_interface_log / interface_available", "钻孔内砂岩—非砂岩可靠转换的 log1p 距离与证据可用标记", "不等同氧化还原前锋；无界面不能编码成远距离"),
        ("proximity_to_interface", "可选的训练集拟合半衰期指数邻近度", "不再固定宣称半衰期5m；不得与标签派生距离混用"),
        ("redox_class_target", "还原/氧化颜色代理监督", "unknown/conflict不参与损失"),
        ("conditional grade", "有支持位置的条件品位目标", "grade头使用冻结共享特征并单独训练"),
    ])
    heading(doc, "3.2.1 沉积界面先验的实现边界", 3)
    add_para(doc, "当前界面先验严格指钻孔内砂岩—非砂岩（主要为泥岩/碳质泥岩）的岩性转换，不把氧化—还原前锋直接解释为几何界面。界面距离只有在岩性序列中存在可靠转换时才有效；无转换时保留缺失语义并通过 interface_available 标记。正式默认特征使用训练集规则统一生成的 dist_to_interface_log=log(1+d)，不预设固定5m半衰期。若研究需要显式指数先验，则用 proximity_to_interface=2^(-d/h)，其中 h 只能使用训练复合钻孔选择或按已批准的垂向分辨率确定，并将 h、候选值、拟合来源和回退原因写入 metadata。dist_to_min_center、矿化连续性以及依赖矿化标签的 prior_weight 不得作为普通预测输入。")
    heading(doc, "3.3 复合钻孔 split 与 OOF 先验", 2)
    add_para(doc, "训练、验证和测试按 (mining_area, hole_id) 复合孔划分，同孔区间不能跨集合。ASPNN→GNNWR 的训练行使用内层复合孔 OOF proximity prior；验证和测试只允许由 outer-train 孔拟合先验。prior_available、最近支持距离、支持计数、fit-group hash 与模型 fingerprint 独立保存。采样失败时使用显式中性先验 probability=0.5，而不是将不可用误写为零概率。")
    heading(doc, "3.4 有效区、岩性证据和三态语义", 2)
    add_table(doc, ["voxel_semantic_code", "含义", "岩性发布规则"], [
        ("0", "blank_invalid：无有效空间支持", "dominant code=0，连续概率需结合mask解释"),
        ("1", "valid_no_lith_support：有效但无平滑前直接岩性证据", "保留模型概率供审计，不发布正式dominant类别"),
        ("2", "valid_predicted_lithology：有效且有直接岩性证据", "可发布比例头top-1类别、confidence和margin"),
    ])

    heading(doc, "四、从钻孔区间到三维体素", 1)
    add_para(doc, "用户常说的“二维转三维”在当前代码中并不是二维图像体积化。每条钻孔区间已经同时含有平面 X/Y 位置和 depth_from→depth_to 的垂向跨度，build_voxel_from_intervals() 将这些一维孔内区间落入共同的三维网格，形成多通道地质体。")
    add_code(doc, """输入区间 i: (x_i, y_i, depth_from_i, depth_to_i, geological attributes)
  → 映射平面索引 (ix_i, iy_i)
  → 映射垂向范围 [iz_from_i, iz_to_i]
  → 填充 geo_features[:, iz_from:iz_to+1, iy, ix]
  → 构造 target_raw / target_train / valid_mask / lith_evidence_mask
输出: geo_features(C,D,H,W), target_grid(D,H,W), voxel_meta""")
    add_table(doc, ["矿区配置", "体素间距 (dx,dy,dz) m", "策略", "带宽 (XY,Z) m", "标签扩张半径 m"], [
        ("研究区1", "50, 50, 5", "strict", "200, 30", "50, 50, 5"),
        ("研究区2", "50, 50, 5", "strict", "175, 30", "100, 100, 5"),
        ("研究区3", "100, 100, 20", "adaptive", "300, 40", "100, 100, 30"),
        ("全地区", "100, 100, 20", "adaptive", "300, 40", "100, 100, 30"),
    ])
    add_para(doc, "通道按 core、derived、thickness 和 lith_thick 分组。core 保存预测安全的地质/颜色/空间特征，derived 保存距离或方向派生量，thickness 保存厚度类输入与诊断，lith_thick 保存泥岩、粉砂岩、砂岩厚度证据。lith_evidence_mask 在 Gaussian 平滑前构建，禁止从平滑尾部反推直接岩性观测。")
    add_note(doc, "build_voxel_from_tabular() 仍为点数据兼容路径；当前主入口的正式体素构建使用 build_voxel_from_intervals()。")

    heading(doc, "五、三维 ASPNN 共享骨干与多头预测", 1)
    add_para(doc, "当前三维网络类为 AnisotropicVoxelBackbone3D，ASPNN 只是兼容别名。它与 spatial_proximity.py 中论文式二维 PaperASPNN2D 不是同一个模型，文档中必须区分“三维体素主干”和“二维/三维 proximity 编码器”。")
    heading(doc, "5.1 共享编码路径", 2)
    add_numbered(doc, [
        "AnisotropyEstimator 从三维地质通道计算各向异性强度、结构特征、方向偏置和嵌入。",
        "GeologicalEncoder3D 用各向异性三维卷积编码地质体。",
        "ASPPDecoder 通过多膨胀率方向条件分支融合多尺度信息。",
        "spatial_coord_encoder 将归一化 XYZ 坐标编码为逐体素空间特征。",
        "GeologicalAttentionFusion 进行多尺度三维邻域编码、Geo→Spatial 与 Spatial→Geo 双向注意力、方向偏置和通道融合。",
        "encode_combined() 拼接共享特征；forward_heads() 只运行所需预测头。",
    ])
    add_para(doc, "参考文档记录了 GeologicalAttentionFusion 从历史7通道空间要素精简为6通道、移除独立 fault_extractor 并加入 direction_encoder 的 v0.5.0 diff。当前说明只吸收经现源码确认的多尺度3D邻域、双向注意力和方向编码思想，不复制历史行号、增删符号或未完整 forward 代码。")
    heading(doc, "5.2 预测头与训练状态", 2)
    add_table(doc, ["预测头", "输出形状", "目标/语义", "训练状态与边界"], [
        ("pred_head", "(B,1,D,H,W)", "矿化logit/概率", "patch分类损失训练；正式二值阈值0.20"),
        ("proportion_head", "(B,3,D,H,W)", "泥岩/粉砂岩/砂岩logit", "二维守恒步骤仅更新此头"),
        ("redox_head", "(B,1,D,H,W)", "legacy signed proxy", "保留兼容结构，不作为正式颜色分类发布"),
        ("redox_class_head", "(B,2,D,H,W)", "reduced / oxidized颜色代理", "冻结共享主干后masked CE正式训练"),
        ("grade_head", "μ与logσ", "条件品位与异方差", "combined.detach()+3 prior，单独训练"),
    ])
    add_formula(doc, "P_mineral(x,y,z) = sigmoid(pred_head(combined(x,y,z)))")

    heading(doc, "六、二维与三维之间的全部转换路径", 1)
    add_table(doc, ["方向", "当前实现", "数学/算法", "信息边界"], [
        ("区间→3D", "build_voxel_from_intervals", "按XY索引和区间Z跨度栅格化", "不是二维图拉伸"),
        ("点→3D", "build_voxel_from_tabular", "点落格、插值与通道构建", "兼容路径"),
        ("3D概率→2D", "project_to_2d", "connected-area depth weights / weighted / max / mean", "投影可能稀释局部峰值"),
        ("3D比例→2D", "proportion logits沿Z均值+softmax/椭球调制", "得到p_l(x,y)", "二维监督不能唯一决定Z分布"),
        ("3D→任意点", "VoxelToTabularBridge._trilinear_sample", "XYZ三线性插值", "进入段级GNNWR的OOF/体素特征"),
        ("2D场→任意点", "sample_fields_at_points", "XY双线性/网格采样", "不恢复三维层位"),
        ("2D→2D", "SpatialFieldRefiner", "空间可变残差修正", "二维精化而非三维反演"),
    ])
    heading(doc, "6.1 三维概率到二维 connected-area 加权投影", 2)
    add_para(doc, "当前主图优先使用 connected_area_weighted。程序在每个深度层上计算满足参考条件的连通区面积，选取最大连续面所在深度作为锚点，再把相对连通面积与距锚点的深度邻近权重组合，并在 valid_mask 内对原始连续概率进行归一化加权。无有效连续面或权重异常时才回退到 geological_weighted。")
    add_formula(doc, "P_2D(x,y) = Σ_z w_z P_raw(x,y,z) / Σ_z w_z")
    add_note(doc, "二维投影是展示与区域排序结果，不应被写成新的三维真值。若3D raw存在局部高概率但2D图不明显，可能是Z向加权平均造成的投影稀释。")
    heading(doc, "6.2 三维体素到岩性段的桥接", 2)
    add_para(doc, "VoxelToTabularBridge 在真实 XYZ 坐标上对三维前景和各向异性场进行三线性采样，生成 aspnn_prospect、位置编码、支持距离和可用性字段。训练段使用复合孔 OOF prior，验证/测试段只使用训练孔拟合的场，避免把同孔或测试标签信息通过体素场回灌。")

    heading(doc, "七、二维三层厚度守恒及其梯度边界", 1)
    add_table(doc, ["层", "输入", "输出", "是否可学习"], [
        ("Layer 1", "钻孔XY、实测总厚度、输出网格", "T(x,y)：IDW+Gaussian+钻孔锚定", "无模型参数；数据驱动"),
        ("Layer 2", "proportion_head三维logits沿Z聚合", "p_mud/p_silt/p_sand", "只更新proportion_head"),
        ("Layer 3", "T与p_l", "t_l=T×p_l", "解析构造"),
    ])
    add_formula(doc, "Σ_l p_l(x,y)=1；t_l(x,y)=T(x,y)p_l(x,y)；Σ_l t_l(x,y)=T(x,y)")
    add_para(doc, "每个守恒步骤首先在 model.eval()+torch.no_grad() 下计算完整三维共享特征、冻结矿化输出和 legacy redox，再将 combined.detach() 输入 proportion_head，沿 Z 聚合为二维比例 logits。比例L1/KL、局部平滑、泥岩/粉砂岩反膨胀、矿化—砂岩相关和方向性正则的梯度只写入 proportion_head。")
    add_note(doc, "二维守恒不会反向更新共享三维骨干，也不会直接更新 pred_head。它的作用是用二维厚度/比例约束间接塑造三维比例头，而不是由二维T或p唯一反演三维岩性。")

    heading(doc, "八、用马尔可夫随机场理解 ACAWLR：可比部分与边界", 1)
    add_para(doc, "从建模思想上，ACAWLR 可以借用马尔可夫随机场的“局部依赖与能量正则化”语言来帮助理解。将每个体素视为一个位置节点，钻孔与地质特征构成数据项，三维邻域卷积和比例平滑构成局部一致性项，厚度守恒构成全局约束，可以得到一个有用的解释框架。")
    add_table(doc, ["MRF视角", "ACAWLR中的近似对应", "必须保留的边界"], [
        ("节点状态", "体素矿化概率、岩性比例、redox和grade", "它们是神经网络连续输出，不是预定义离散随机变量"),
        ("Unary/data term", "钻孔区间、岩性/颜色/空间特征、masked分类损失", "由深度网络和监督损失实现，不是显式unary potential"),
        ("pairwise/local term", "3D邻域卷积、attention、Laplacian/方向平滑、椭球先验", "是可微模块/正则，不是显式边势或Potts模型"),
        ("Global constraint", "Σp=1、Σt=T、钻孔厚度锚定", "是解析守恒层，不含Gibbs配分函数"),
        ("Inference", "前向传播、反向传播、全网格推理", "没有MAP、ICM、图割、信念传播或MCMC"),
    ])
    add_para(doc, "因此，最准确的表述是：ACAWLR 具有 MRF 式局部相互作用、数据项和全局守恒思想，但当前代码不是 MRF/CRF，也没有采用马尔可夫场算法完成二维到三维推断。二维聚合监督对三维比例头的约束属于不适定逆问题中的正则化；最终三维形态仍由钻孔Z跨度、三维共享主干、方向/邻域先验、采样策略和守恒损失共同决定。", bold=True, color=GREEN)

    heading(doc, "九、段级、二维精化、钻孔级模型与四路径厚度", 1)
    add_table(doc, ["模型/路径", "空间尺度", "输入", "输出与限制"], [
        ("GeologicalGNNWR", "岩性段/点", "原始特征、XYZ、OOF ASPNN/proximity", "段级矿化概率；空间权重随位置变化"),
        ("SpatialFieldRefiner", "二维网格点", "ASPNN prospect+三岩性比例+redox+XY", "二维logit残差；不恢复Z结构"),
        ("DrillholeGNNWR", "整孔", "岩性厚度、矿化厚度、空间与ASPNN统计", "整孔含矿概率；不定位具体矿段"),
        ("路径1 数据基线", "二维", "实测厚度+IDW/椭球核", "经验/观测基线"),
        ("路径2 守恒基准", "二维", "T与比例", "物理一致厚度场"),
        ("路径3 ASPNN", "3D→2D", "raw概率、条件品位、砂岩厚度", "潜势表达与高概率包络"),
        ("路径4 GNNWR精化", "高值3D体素→2D", "候选体素+GNNWR重预测", "Σ(dz×prob)是潜势厚度，不是实测厚度"),
    ])

    heading(doc, "十、训练策略、阈值与评价", 1)
    heading(doc, "10.1 当前体素训练参数", 2)
    add_table(doc, ["参数", "当前主入口值", "说明"], [
        ("base_channels", "6", "三维共享骨干基础通道"),
        ("n_coefficients", "4", "空间系数维度"),
        ("n_epochs", "50", "最大轮数"),
        ("early_stop", "10", "validation loss连续无改善耐心"),
        ("scheduler", "ReduceLROnPlateau patience=5", "早停前先允许降学习率"),
        ("patch", "上限8×12×8", "单尺度patch"),
        ("patch数", "train 800 / val 200", "每epoch采样"),
        ("batch", "CUDA 2 / CPU 4", "设备相关"),
        ("采样比例", "positive 0.30 / negative ring 0.50 / random 0.20", "训练和验证候选策略"),
        ("AdaptiveFocal alpha", "初值0.65，动态范围[0.65,0.99]", "只用训练valid体素更新EMA"),
        ("矿化决策阈值", "固定0.20", "train/validation/test一致"),
        ("高概率包络", "0.60 / 0.65 / 0.70", "成图语义，不等于分类阈值"),
    ])
    heading(doc, "10.2 损失和 checkpoint", 2)
    add_para(doc, "矿化分类使用 valid-mask 归一化的 AdaptiveFocalLoss。正负BCE的EMA只在训练有效体素上更新，validation不会改变动态alpha。体素best/last checkpoint格式已包含模型、optimizer、scheduler、AMP、criterion状态、alpha/EMA/步数、训练策略、随机状态和voxel fingerprint；旧checkpoint缺少动态损失状态时不能声称精确续训。")
    add_formula(doc, "L_focal = α_t(1-p_t)^γ BCEWithLogits；α∈[0.65,0.99]，γ=1.5")
    heading(doc, "10.3 指标解释", 2)
    add_bullets(doc, [
        "AUC衡量全阈值排序；AP/PR更适合极不平衡正类；二者不等于固定阈值分类质量。",
        "F1、Precision、Recall、MCC和混淆矩阵均应注明当前固定阈值0.20。",
        "Accuracy在负类占优时可能由“几乎全判负”虚高，不能单独使用。",
        "正式test只应用冻结策略，不允许使用test标签选择阈值、校准参数或后处理。",
        "known-ore anchor只允许作为展示层，正式指标必须使用raw、未锚定概率和有效mask。",
    ])

    heading(doc, "十一、输出 Artifact、目录和 Schema", 1)
    add_table(doc, ["产物", "关键内容", "科学解释"], [
        ("best_model_voxel.pt / last_model_voxel.pt", "最佳/最近体素训练状态", "绑定网格fingerprint和训练契约"),
        ("best_model_multitask.pt", "正式redox/多头状态", "未训练头不能正式发布"),
        ("asppn_voxel_semantics.npz", "坐标、mask、raw/binary、岩性概率/code/confidence", "比例头岩性不是逐体素实测"),
        ("asppn_redox_classification_{split}.npz", "还原/氧化概率、class、entropy、证据mask", "颜色代理，不是实验室化学"),
        ("asppn_conservation_2d.npz", "T、p_l、t_l、valid2D、redox signed score", "二维守恒结果，不沿Z伪装成三维"),
        ("asppn_predictions.csv", "全体素坐标、概率、mask、紧凑岩性/redox/grade字段", "空白区必须结合valid_mask解释"),
        ("capability_report.json/csv", "各目标present/loss/gradient/trained/formal状态", "阻止未训练head被误报"),
        ("acawlr_all_data.xlsx", "指标、范围、厚度、守恒、参考场、参数", "Sheet7是外部参考编码场"),
    ])
    add_code(doc, """figure/
├── voxel/areaN/               # 3D概率、2D投影、NPZ/CSV、品位与redox
├── thickness/                 # 四路径厚度结果
├── ore_body/                  # 高值体素GNNWR与解释
├── uranium/                   # Sheet7参考对比
├── capability_report.json/csv
└── acawlr_all_data.xlsx

results/
├── acawlr_results_<area>_<timestamp>.xlsx
└── acawlr_summary_<timestamp>.xlsx""")

    heading(doc, "十二、能力矩阵与当前科学限制", 1)
    add_para(doc, "capability.py 固定盘点体素矿化、岩性比例、legacy redox、正式redox分类、grade、Tabular、GeologicalGNNWR、SpatialFieldRefiner、DrillholeGNNWR和守恒场。状态包括 FORMAL_TRAINED、FORMAL_TRAINABLE_NOT_TRAINED、PREDICT_ONLY_UNTRAINED、DERIVED_NONLEARNED、UNSUPPORTED_NO_DATA 等，并记录指标split和formal标志。")
    add_table(doc, ["限制", "影响", "解释/处置"], [
        ("二维投影损失Z信息", "局部3D高值可能被稀释", "联合查看raw 3D、深度切片和2D投影"),
        ("二维守恒不能唯一恢复3D", "相同p(x,y)可对应多种Z分布", "依赖钻孔Z跨度、3D主干和先验；不得称唯一反演"),
        ("岩性比例监督主要为Z聚合二维目标", "dominant lithology不是逐体素实测", "保存概率、confidence、evidence mask和限制metadata"),
        ("redox是颜色代理", "不能替代元素/价态化验", "正式名称保留proxy，未知/冲突不训练"),
        ("样本少且空间非独立", "AUC和阈值可能不稳定", "按复合孔split、OOF、孔级bootstrap和独立新孔验证"),
        ("固定0.20提高召回", "可能增加假阳性", "重点报告Precision、MCC、AP和空间连通性"),
        ("标签扩张/监督相关通道", "可能夸大训练拟合", "分别导出raw与dilated标签，禁止当新增真实样本"),
        ("代码版本与文档漂移", "旧参数/模块描述失真", "以当前符号和生成日期为准，运行后更新能力报告"),
    ])

    heading(doc, "十三、模块索引", 1)
    add_table(doc, ["文件", "当前职责", "主链状态"], [
        ("run_example.py", "主入口、数据加载、模型串联、导出与总报告", "主链"),
        ("data_utils.py", "Excel读取、岩性/颜色/redox编码与监督契约", "主链"),
        ("voxel_prediction.py", "体素构建、管道、投影、bridge、artifact与可视化调用", "主链"),
        ("networks.py", "三维共享骨干、注意力、各向异性、ASPP与多头", "主链"),
        ("utils.py", "体素/表格训练、损失、指标、checkpoint与守恒梯度", "主链"),
        ("conservation_layer.py", "T/p/t三层二维厚度守恒", "主链"),
        ("models.py", "Tabular、GeologicalGNNWR、SpatialFieldRefiner", "主链"),
        ("spatial_proximity.py", "PaperASPNN2D与3D WPCA proximity编码", "主链先验"),
        ("model_comparison.py", "复合孔契约、OOF、优化器比较与bootstrap", "主链"),
        ("drillhole_gnnwr.py", "钻孔聚合与钻孔级空间模型", "主链"),
        ("export_to_excel.py", "综合Excel输出", "主链"),
        ("capability.py", "语义编译与训练/预测能力报告", "主链"),
        ("visual/*", "概率、品位、厚度、钻孔、Shapley、指标图件", "主链输出/辅助"),
        ("draw_*.py / plot_*.py", "独立重绘或专项分析", "非主入口必经"),
    ])

    heading(doc, "十四、运行方法与验收清单", 1)
    add_code(doc, """cd B:/code/code
PYTHONIOENCODING=utf-8 python ACAWLR/run_example.py

# 测试
PYTHONIOENCODING=utf-8 python -m pytest -q B:/code/code/ACAWLR/tests""")
    add_bullets(doc, [
        "确认日志显示区1/2 dx=50、dy=50、dz=5。",
        "确认训练策略 epochs=50、scheduler_patience=5、early_stop=10、threshold=0.20。",
        "确认alpha从0.65起步并始终位于0.65–0.99。",
        "确认train/validation/test指标均注明固定0.20，包络图仍为0.60/0.65/0.70。",
        "确认每区生成voxel semantics、redox split、conservation 2D和CSV；检查metadata与mask。",
        "确认capability report未把legacy或未训练head标为正式预测。",
        "联合审阅3D raw、深度切片、2D投影、Precision/Recall/AP/MCC与孔级证据。",
    ])

    heading(doc, "附录A：MRF式理解的推荐表述", 1)
    add_para(doc, "推荐写法：ACAWLR 的三维邻域卷积、注意力、方向性平滑和厚度守恒可被理解为一种与马尔可夫随机场能量分解相似的可微建模结构：钻孔/地质证据提供数据项，局部邻域模块提供空间一致性项，T/p/t提供全局物理约束。", bold=True)
    add_para(doc, "禁止写法：ACAWLR使用马尔可夫随机场把二维数据推断为三维矿体。当前代码没有MRF图结构、势函数或MAP推断；三维体来自带Z跨度的钻孔区间体素化和三维网络，二维约束仅对比例头提供正则化。", bold=True, color=ORANGE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    r = p.add_run("—— 文档结束 ——")
    set_run_font(r, size=9, color=MUTED)

    return doc


def validate_document(path):
    doc = Document(path)
    paragraph_text = [p.text for p in doc.paragraphs]
    table_text = [cell.text for table in doc.tables
                  for row in table.rows for cell in row.cells]
    text = "\n".join(paragraph_text + table_text)
    required = [
        "MRF", "unary", "pairwise", "connected_area_weighted",
        "build_voxel_from_intervals", "VoxelToTabularBridge",
        "proportion_head", "dz=5", "0.20", "0.60 / 0.65 / 0.70",
        "valid_mask", "redox_color_proxy_binary_v1",
    ]
    missing = [term for term in required if term not in text]
    headings = [p for p in doc.paragraphs if p.style.name.startswith("Heading")]
    if missing:
        raise RuntimeError(f"文档缺少关键术语: {missing}")
    if len(headings) < 20 or len(doc.tables) < 10:
        raise RuntimeError(
            f"文档结构不足: headings={len(headings)}, tables={len(doc.tables)}")
    return {
        "paragraphs": len(doc.paragraphs),
        "headings": len(headings),
        "tables": len(doc.tables),
        "sections": len(doc.sections),
        "inline_shapes": len(doc.inline_shapes),
        "missing_terms": missing,
    }


def main():
    if not TARGET.exists():
        raise FileNotFoundError(f"目标文档不存在: {TARGET}")
    if not REFERENCE.exists():
        raise FileNotFoundError(f"参考文档不存在: {REFERENCE}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = TARGET.with_name(f"{TARGET.stem}.backup_{timestamp}{TARGET.suffix}")
    shutil.copy2(TARGET, backup)

    doc = build_document()
    fd, temp_name = tempfile.mkstemp(
        prefix="acawlr_code_doc_", suffix=".docx", dir=str(TARGET.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        doc.save(temp_path)
        stats = validate_document(temp_path)
        os.replace(temp_path, TARGET)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    print(f"TARGET={TARGET}")
    print(f"BACKUP={backup}")
    print("STATS=" + repr(stats))


if __name__ == "__main__":
    main()
