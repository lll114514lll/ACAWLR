#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成铀矿接受量对比算法与损失函数综合报告。"""

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pathlib import Path

OUT = Path(__file__).with_name("ACAWLR_铀矿接受量对比算法与损失函数综合报告.docx")


def set_run_font(run, name="微软雅黑", size=10.5, bold=False, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text="", bold=False, size=10.5, align=None, color=None, space_after=4):
    p = doc.add_paragraph()
    if text:
        r = p.add_run(text)
        set_run_font(r, size=size, bold=bold, color=color)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    return p


def code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.right_indent = Inches(0.15)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.1
    r = p.add_run(text)
    set_run_font(r, name="Consolas", size=8.5, color=(55, 55, 55))
    return p


def h(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for r in p.runs:
        set_run_font(r, size={1: 15, 2: 12.5, 3: 11}[level], bold=True, color=(31, 78, 121))
    p.paragraph_format.space_before = Pt(8 if level == 1 else 5)
    p.paragraph_format.space_after = Pt(5)
    return p


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers), style="Table Grid")
    t.autofit = True
    for i, value in enumerate(headers):
        cell = t.rows[0].cells[i]
        shade_cell(cell, "D9EAF7")
        cell.text = str(value)
        for r in cell.paragraphs[0].runs:
            set_run_font(r, size=9, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(1)
                for r in p.runs:
                    set_run_font(r, size=8.5)
    if widths:
        for row in t.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return t


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    r = p.add_run(text)
    set_run_font(r, size=10.2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.2
    return p


def add_page_number(section):
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("第 ")
    set_run_font(r, size=9)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    r2 = footer.add_run(" 页")
    set_run_font(r2, size=9)


def build():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    add_page_number(section)

    title = doc.add_heading("ACAWLR 铀矿接受量对比算法与损失函数综合报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in title.runs:
        set_run_font(r, size=20, bold=True, color=(31, 78, 121))
    para(doc, "基于当前代码库静态审查 | ACAWLR v0.9.x / GNN 重实现", size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "生成日期：2026-08-01", size=10, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "文档目的：说明当前铀矿接受量外部对比的完整计算链路、平面图成矿概率算法、主要模型与参数，并汇总所有主要模块中的训练损失函数。", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)

    h(doc, "一、审查范围与核心结论", 1)
    para(doc, "本报告覆盖 ACAWLR 主工程和 B:\\code\\code\\GNN 重实现中的主要算法入口，重点检查 Sheet7 铀矿接受量读取、ASPNN 三维概率体、二维投影、统一网格对比、训练损失和守恒约束。")
    para(doc, "当前铀矿接受量对比不是简单的二分类准确率比较，而是一个连续空间场对比流程：Sheet7 散点先网格化，ASPNN 连续概率体先按最大连续高值面构造深度权重并投影到平面，随后两张平面图裁剪到共同空间范围、重采样到 100×100 网格，并计算 Pearson、Spearman、MAE、RMSE。")
    para(doc, "Sheet7 的 grid_code 在当前工程中应解释为“铀矿接受量/参考编码场”，不是经过独立确认的概率真值。因此相关系数主要反映空间高低分布的一致性，MAE/RMSE 不应直接解释为严格的概率预测误差。", bold=True, color=(156, 0, 6))

    table(doc, ["结论项", "当前实现"], [
        ["模型对比来源", "优先 ASPNN 原始连续概率体 prospect_volume_raw；可选 SpatialFieldRefiner；最后回退 Tabular prospect_map"],
        ["Sheet7 数据", "X、Y、grid_code；先线性插值为 200×200 参考网格"],
        ["ASPNN 平面图", "连续概率体按最大连续面面积与深度邻近性加权投影，不做最终二值化"],
        ["统一比较网格", "模型图和 Sheet7 图在共同 XY 交集上重采样为 100×100"],
        ["有效像元", "(model > 0.01) OR (reference > 0.02)"],
        ["外部指标", "Pearson r、Spearman ρ、MAE、RMSE"],
        ["关键风险", "Sheet7 语义/量纲、目标调权、标签派生厚度通道、背景像元筛选"],
    ])

    h(doc, "二、铀矿接受量对比完整流程", 1)
    h(doc, "2.1 总体数据流", 2)
    code(doc, "Excel Sheet7 (X, Y, grid_code)\n  → read_excel(sheet_name='Sheet7')\n  → 线性散点插值为 200×200 参考网格\n\n钻孔岩性段数据\n  → 体素构建 / ASPNN 训练\n  → prospect_volume_raw (D,H,W) 连续概率体\n  → connected_area_weighted 深度投影\n  → ASPNN 2D 平面概率图\n\nASPNN 2D + Sheet7 2D\n  → 共同 XY 交集\n  → 两者分别插值到 100×100\n  → 有效像元筛选\n  → Pearson / Spearman / MAE / RMSE\n  → uranium_compare_*.png")
    h(doc, "2.2 代码入口", 2)
    table(doc, ["功能", "文件与位置", "作用"], [
        ["加载 Sheet7", "ACAWLR/run_example.py:425-448", "读取 X、Y、grid_code 并建立 200×200 网格"],
        ["对比主函数", "ACAWLR/run_example.py:2028-2214", "统一范围、重采样、计算指标并出图"],
        ["ASPNN 2D 投影", "ACAWLR/voxel_prediction.py:1345-1381", "优先读取连续 raw 概率并调用投影"],
        ["投影实现", "ACAWLR/voxel_prediction.py:3864-3896", "调用 connected_area_weighted 或其他投影方法"],
        ["深度权重", "ACAWLR/voxel_prediction.py:266-341", "计算各深度层最大连续高值面及权重"],
        ["ASPNN 模型", "ACAWLR/networks.py:1085-1317", "输出三维 logits、概率、比例 logits、redox 预测"],
        ["GNN 外部指标", "GNN/gnn/metrics/uranium_reference.py:19-35", "只报告 Pearson/Spearman，并显式标注非概率真值"],
    ])

    h(doc, "三、Sheet7 铀矿接受量读取与网格化", 1)
    h(doc, "3.1 字段与插值", 2)
    para(doc, "主流程要求 Sheet7 至少包含 X、Y、grid_code 三列。读取后删除缺失记录，使用 scipy.interpolate.griddata 的 linear 方法，将不规则散点插值到规则二维网格。")
    code(doc, "nx, ny = 200, 200\nx_vals = np.linspace(X.min(), X.max(), nx)\ny_vals = np.linspace(Y.min(), Y.max(), ny)\ngrid = griddata(points, values, (gx, gy), method='linear')\ngrid = np.nan_to_num(grid, nan=0.0)")
    table(doc, ["参数", "当前值", "说明"], [
        ["Sheet 名称", "Sheet7", "外部铀矿接受量/参考编码数据"],
        ["坐标列", "X、Y", "平面投影坐标，单位通常为米"],
        ["值列", "grid_code", "接受量/参考编码，不自动证明为概率"],
        ["插值方法", "linear", "三角剖分线性插值"],
        ["初始参考网格", "200×200", "由 run_example.py 固定设置"],
        ["插值空值", "0.0", "网格范围内无法线性插值的位置填 0"],
    ])
    h(doc, "3.2 Sheet7 统计分级", 2)
    table(doc, ["范围", "代码标签", "用途"], [
        ["0.02 ≤ value < 0.20", "low", "低值统计与分布图"],
        ["0.20 ≤ value < 0.44", "mid", "中值统计与分布图"],
        ["0.44 ≤ value < 0.6765", "high", "较高值统计与分布图"],
        ["value ≥ 0.6765", "top", "高值统计与分布图"],
    ])
    para(doc, "这些分级阈值在当前 uranium_compare 连续指标计算中不用于将两张图二值化；最终相关性和误差指标仍使用连续数值。")

    h(doc, "四、ASPNN 三维成矿概率计算", 1)
    h(doc, "4.1 概率定义", 2)
    para(doc, "ASPNN 的主预测头输出每个体素的 logit。模型默认返回 sigmoid 后的连续概率：")
    code(doc, "logits = pred_head(combined)\nprospectivity = sigmoid(logits)\np(x,y,z) ∈ [0, 1]")
    para(doc, "因此三维概率体可写为：")
    code(doc, "p(x,y,z) = σ(l(x,y,z))")
    h(doc, "4.2 主要网络组件", 2)
    table(doc, ["组件", "算法/作用", "当前主要参数"], [
        ["AnisotropyEstimator", "前向差分梯度、加权结构张量、迹/Frobenius 不变量、各向异性编码", "kernel_size=5；输出结构特征 6 通道、aniso embedding 8 通道、方向偏置 3 通道"],
        ["AnisotropicConv3d", "X/Y/Z 三轴方向卷积；depthwise+pointwise；多尺度 softmax 注意力", "kernel=(3,5,7)；dilation=(1,1,1)"],
        ["GeologicalEncoder3D", "多尺度各向异性编解码器，含 skip connection", "base_channels=6（主流程）；n_levels=1（主流程）"],
        ["ASPPDecoder", "多尺度方向条件膨胀卷积与全局池化融合", "dilations=(1,6,12,18)"],
        ["GeologicalAttentionFusion", "空间网格、邻域卷积、双向 Geo↔Spatial 局部交叉注意力、通道注意力", "spatial_dim=6；hidden_dim=64；kernels=(3,5,7)"],
        ["Spatial coordinate encoder", "归一化体素坐标编码为逐体素空间特征", "3→16→n_coefficients+1；n_coefficients=4（主流程）"],
        ["pred_head", "解码特征+各向异性+空间编码后输出矿化 logits", "3D Conv 32→16→1"],
    ])
    h(doc, "4.3 地质方向先验", 2)
    table(doc, ["矿区", "默认物源方向", "代码来源"], [
        ["1", "(0, -1, 0)，正北→南", "ACAWLR/data_utils.py:34-38"],
        ["2", "(0, -1, 0)，正北→南", "ACAWLR/data_utils.py:34-38"],
        ["3", "(-1, 0, 0)，正东→西", "ACAWLR/data_utils.py:34-38"],
    ])
    para(doc, "方向向量经过 direction_encoder 或方向条件卷积注入注意力，属于结构先验，不是一个单独的概率后处理公式。redox 均值还会调节方向先验强度：redox_boost = 1 + max(0, redox_mean)。")

    h(doc, "五、平面图成矿概率算法", 1)
    h(doc, "5.1 选择连续概率体", 2)
    para(doc, "铀矿接受量对比优先使用结果对象中的 prospect_volume_raw，即 sigmoid 后、未按最佳阈值二值化的连续概率体。只有 raw 不存在时才回退到 prospect_volume。")
    code(doc, "_vol = result.get('prospect_volume_raw')\nif _vol is None:\n    _vol = result.get('prospect_volume')")
    para(doc, "这一区分非常重要：prospect_volume_raw 适合排序、投影、相关性和连续误差；prospect_volume 主要适合矿体范围、占据率和二值分类评价。")
    h(doc, "5.2 connected_area_weighted 投影", 2)
    para(doc, "当前铀矿对比默认调用 connected_area_weighted，而不是简单 max 或 mean。设三维连续概率体为 p(x,y,z)，二维平面概率为：")
    code(doc, "P2D(x,y) = Σz w(z) p(x,y,z) / Σz w(z)")
    h(doc, "5.3 深度层高值面与连续域面积", 2)
    para(doc, "对每一个深度层 z_i，代码先用 connected_threshold=0.5 构造高值掩膜，并用 8 邻域计算该层的最大二维连通域面积 A_i。")
    code(doc, "M_i(x,y) = 1[p(x,y,z_i) >= 0.5]\nA_i = largest_connected_component_area(M_i, connectivity=8)\nA_max = max_i A_i")
    h(doc, "5.4 面积与深度邻近权重", 2)
    para(doc, "最大连续面积所在深度作为 anchor_depth。各层面积得分、深度高斯邻近度和最低权重底值组合为：")
    code(doc, "area_score_i = (A_i / A_max) ** connected_area_power\ndepth_proximity_i = exp(-0.5 * ((depth_i-anchor_depth)/sigma_m)**2)\nraw_i = connected_floor + area_score_i * depth_proximity_i\nw_i = raw_i / Σj raw_j")
    table(doc, ["参数", "默认值", "作用"], [
        ["connected_threshold", "0.5", "识别高值连续面的概率阈值"],
        ["connected_connectivity", "8", "二维连通域邻域"],
        ["connected_min_component_pixels", "1", "允许的最小连续面像元数"],
        ["connected_sigma_m", "80.0 m", "anchor_depth 附近的高斯深度衰减尺度"],
        ["connected_area_power", "1.0", "最大连续面积归一化幂次"],
        ["connected_floor", "0.02", "每个深度层的最低原始权重"],
    ])
    h(doc, "5.5 无连续高值面的回退", 2)
    para(doc, "如果没有任何深度层形成达到阈值的连续预测面，则回退到地质深度先验：默认 160–320 m 权重为 1.0，其余深度权重为 0.3，并裁剪到 [0.3,1.0]。")
    code(doc, "favorable_intervals = [(160.0, 320.0, 1.0)]\ndefault_weight = 0.3\nmin_weight = 0.3\nmax_weight = 1.0")
    para(doc, "配置中仍存在 tune_from_target=True 的目标调权开关。正式外部对比应关闭该开关并禁止传入 _target_grid，避免训练标签影响二维投影。", bold=True, color=(156, 0, 6))

    h(doc, "六、模型图与 Sheet7 的统一对比", 1)
    h(doc, "6.1 共同空间范围", 2)
    code(doc, "common_x_min = max(model_x.min(), ref_x.min())\ncommon_x_max = min(model_x.max(), ref_x.max())\ncommon_y_min = max(model_y.min(), ref_y.min())\ncommon_y_max = min(model_y.max(), ref_y.max())")
    h(doc, "6.2 统一 100×100 网格", 2)
    para(doc, "两张二维图都在共同 XY 交集范围内使用 RegularGridInterpolator 重采样到 N=100 的规则网格。最终指标是在统一网格上逐像元计算，而不是直接比较原始网格。")
    h(doc, "6.3 有效像元筛选", 2)
    code(doc, "valid = (model_uni > 0.01) | (ref_uni > 0.02)")
    para(doc, "这是一种非对称 OR 条件：模型侧阈值为 0.01，参考侧阈值为 0.02。它会排除大量双方都接近零的背景像元，因此结果表示非低值候选区内的一致性，不是整个研究区的无条件一致性。")
    h(doc, "6.4 连续对比指标", 2)
    table(doc, ["指标", "公式/实现", "解释边界"], [
        ["Pearson r", "Cov(model,ref)/(std(model)·std(ref))", "线性数值相关；不等于概率校准准确度"],
        ["Spearman ρ", "Corr(rank(model),rank(ref))", "高低排序一致性；对等级型参考更稳妥"],
        ["MAE", "mean(|model-ref|)", "只有量纲/标度一致时才有严格误差意义"],
        ["RMSE", "sqrt(mean((model-ref)^2))", "对大差异更敏感；同样受量纲可比性限制"],
    ])
    h(doc, "6.5 输出图件", 2)
    bullet(doc, "左上：ASPNN/ACAWLR 模型二维概率图")
    bullet(doc, "右上：Sheet7 铀矿接受量/参考编码图")
    bullet(doc, "左下：模型减参考的差值图")
    bullet(doc, "右下：模型值与参考值的散点密度图，并标注 Pearson r 和 Spearman ρ")

    h(doc, "七、当前主流程主要参数总表", 1)
    h(doc, "7.1 训练与体素参数", 2)
    table(doc, ["参数", "当前值/规则", "来源"], [
        ["主流程 base_channels", "6", "run_example.py:1871-1880"],
        ["主流程 n_coefficients", "4", "run_example.py:1871-1880"],
        ["训练 epochs", "50", "run_example.py:1871-1880"],
        ["early_stop", "25", "run_example.py:1871-1880"],
        ["optimizer", "Adam", "ACAWLR_VoxelTrainer"],
        ["learning rate", "1e-4（体素主入口）", "VoxelPredictionPipeline"],
        ["weight decay", "1e-4", "VoxelPredictionPipeline"],
        ["scheduler", "ReduceLROnPlateau", "factor=0.5；体素 Trainer patience=15；min_lr=1e-6"],
        ["ASPP dilations", "(1,6,12,18)", "ASPNN 初始化"],
        ["aniso kernel", "5", "5×5×5 局部池化/估计"],
        ["矿区1体素", "XY=150m，Z=50m", "_get_voxel_size"],
        ["矿区2体素", "XY=50m，Z=25m", "_get_voxel_size"],
        ["矿区3体素", "XY=100m，Z=20m", "_get_voxel_size"],
        ["最大体素量", "500,000", "超过后自动放大体素尺寸"],
    ])
    h(doc, "7.2 Patch 采样与后处理参数", 2)
    table(doc, ["参数", "当前值"], [
        ["训练 patch/epoch", "800"], ["验证 patch/epoch", "200"],
        ["GPU/CPU batch", "2 / 4"], ["正样本中心采样", "0.30"],
        ["负样本环带采样", "0.50"], ["随机采样", "0.20"],
        ["负样本环带膨胀", "3 次"], ["训练噪声", "每通道 std 的 2%，验证关闭"],
        ["阈值扫描", "0.05–0.60，步长 0.01，默认 MCC"],
        ["体素占据统计阈值", "0.8、0.9、0.95"],
        ["GNNWR 高值体素默认阈值", "0.5；部分可视化路径使用 0.8 或 0.15"],
    ])

    h(doc, "八、全部主要损失函数清单", 1)
    para(doc, "以下汇总 ACAWLR 和 GNN 目录中当前可执行代码涉及的训练损失、约束损失和辅助损失。评价指标如 AUC、F1、MCC、Pearson 等不属于训练损失，单独列在第九节。")
    h(doc, "8.1 BCEWithLogitsLoss 系列", 2)
    para(doc, "二元分类基础损失：")
    code(doc, "L_BCE = -[ y log(sigmoid(logit)) + (1-y) log(1-sigmoid(logit)) ]")
    bullet(doc, "ACAWLR_TabularTrainer 默认使用 BCEWithLogitsLoss。")
    bullet(doc, "类别不平衡时设置 pos_weight = n_neg / n_pos。")
    bullet(doc, "ACAWLR_VoxelTrainer 无守恒模块时使用带类别权重的 BCEWithLogitsLoss。")
    bullet(doc, "drillhole_gnnwr.py 的 DrillholeGNNWRTrainer 使用普通 BCEWithLogitsLoss。")
    bullet(doc, "GNN 新实现使用带 valid_mask 的 masked BCEWithLogitsLoss。")
    h(doc, "8.2 AdaptiveFocalLoss", 2)
    code(doc, "bce = BCEWithLogitsLoss(reduction='none')\npt = exp(-bce)\nalpha_t = alpha*y + (1-alpha)*(1-y)\nL_focal = alpha_t * (1-pt)^gamma * bce")
    table(doc, ["参数", "默认值", "说明"], [
        ["alpha", "0.35", "正类初始权重"], ["gamma", "1.5", "难样本聚焦强度"],
        ["alpha_min", "0.35", "动态 alpha 下限"], ["alpha_max", "1.0", "动态 alpha 上限"],
        ["momentum", "0.9", "正负 BCE 比值 EMA 平滑"],
    ])
    para(doc, "每轮根据 ratio=L_pos/L_neg 更新 alpha_target=ratio/(1+ratio)，再使用 EMA 并裁剪到 [0.35,1.0]。")
    h(doc, "8.3 MultiTaskLoss", 2)
    code(doc, "L_multi = L_focal(binary) + reg_weight * L_SmoothL1(thickness)\nreg_weight = 0.2（默认）")
    para(doc, "厚度项使用 SmoothL1Loss(reduction='none')，仅在 target>0.5 的矿化体素上计算。")
    h(doc, "8.4 三层厚度守恒基础损失", 2)
    code(doc, "L = lambda_cls*L_cls + lambda_anchor*L_anchor + lambda_sum*L_sum\n  + lambda_smooth*L_smooth + lambda_frac*L_frac")
    table(doc, ["损失", "实现公式", "当前作用"], [
        ["L_cls", "BCEWithLogits 或 AdaptiveFocalLoss", "矿化二元分类；patch 阶段主要使用"],
        ["L_anchor", "mean(|T_at_holes - T_obs|)", "钻孔总厚度锚点约束；F.l1_loss"],
        ["L_sum", "mean(|Σ_l p_l - 1|)", "比例和约束；softmax 已构造保证，当前守恒梯度步置零"],
        ["L_smooth", "各岩性场 Laplacian 绝对值均值", "空间平滑；当前梯度步作用于 p_l"],
        ["L_frac", "mean(|Σ_l t_l - T|)", "厚度重建守恒；主要诊断，当前通常不反传"],
    ])
    h(doc, "8.5 比例监督 L1 与 KL", 2)
    code(doc, "L_prop = (1/L) * Σ_l mean(|p_pred_l - p_target_l|)\nL_KL = Σ_l p_target_l * log(p_target_l / p_pred_l)")
    para(doc, "p_target 来自岩性比例目标网格。L_prop 默认权重 lambda_prop=5.0，但训练器将其上限限制为 3.0；L_KL 默认 lambda_kl=2.0，训练器将其上限限制为 1.5。")
    h(doc, "8.6 Redox L1 损失", 2)
    code(doc, "L_redox = 0.1 * mean(|redox_pred - redox_target|)")
    para(doc, "redox_head 使用 Tanh 输出 [-1,1]，目标为 redox_index 地质通道。")
    h(doc, "8.7 矿体-砂岩相关性损失", 2)
    code(doc, "corr = Pearson(prospect_2d, p_sandstone_2d)\nL_ore_sand = 1.5 * (1 - corr)")
    para(doc, "该项鼓励二维成矿概率与砂岩比例正相关，属于结构耦合约束而非标签监督。")
    h(doc, "8.8 各向异性平滑损失", 2)
    code(doc, "grad_along = gx*dx + gy*dy\ngrad_across = gx*(-dy) + gy*dx\nL_aniso_smooth = 0.2 * mean(0.3*abs(grad_along) + 0.7*abs(grad_across))")
    para(doc, "沿物源方向与垂直方向使用不同权重，以鼓励沿物源方向连续延伸。")
    h(doc, "8.9 泥岩/粉砂岩反膨胀单边损失", 2)
    code(doc, "over_l = max(p_pred_l - p_target_l, 0)\nL_inflate = 3.0 * mean(over_mudstone) + 3.0 * mean(over_siltstone)")
    para(doc, "只惩罚预测比例高于目标的部分，用于抑制泥岩/粉砂岩比例异常上漂。")
    h(doc, "8.10 当前守恒梯度步骤的实际组合", 2)
    code(doc, "L_cons = L_smooth + L_sum + L_prop + L_KL + L_inflate\n       + L_ore_sand + L_redox + L_aniso_smooth + 0.5*L_anchor")
    para(doc, "当前实现中 L_sum 由 softmax 构造保证而置零，L_frac 在全网格诊断中记录但通常不参与 backward；L_cls 在 patch 训练阶段独立计算。")
    h(doc, "8.11 GNN 新实现损失", 2)
    code(doc, "loss_i = BCEWithLogitsLoss(logit_i, target_i)\nL_masked = Σ_i mask_i*loss_i / max(Σ_i mask_i, 1)")
    bullet(doc, "GNNTrainer：训练使用 train_mask & valid_mask，验证使用 val_mask & valid_mask。")
    bullet(doc, "GNNWR refinement：仅在 train_mask 节点上使用 BCEWithLogitsLoss。")
    bullet(doc, "gnn.graph.masks.masked_mean_loss：通用逐节点 masked mean 工具。")

    h(doc, "九、评价指标与损失的区别", 1)
    table(doc, ["类别", "指标", "是否训练损失"], [
        ["分类", "ROC-AUC、F1、Precision、Recall、Accuracy、MCC、AP/PR", "否，训练/验证评价或阈值选择"],
        ["回归", "RMSE、MAE、R²", "否，主要用于回归评价；MSE 可作为回归训练 criterion"],
        ["铀矿外部对比", "Pearson、Spearman、MAE、RMSE", "否，空间参考一致性评价"],
        ["厚度诊断", "连续性、集中度、边界梯度、均厚度", "否，后处理诊断"],
    ])

    h(doc, "十、当前实现的主要风险与解释边界", 1)
    h(doc, "10.1 Sheet7 不是已证明的概率真值", 2)
    para(doc, "Sheet7 的 grid_code 名称和代码语义更接近接受量或参考编码。尽管数值范围和分级阈值看起来类似概率，当前代码没有证明其生成机制、校准方式或量纲与 sigmoid 概率完全一致。")
    h(doc, "10.2 目标调权可能污染外部对比", 2)
    para(doc, "DEFAULT_DEPTH_WEIGHT_CONFIG 中 tune_from_target=True。若正式投影链路传入 target_grid，深度权重会依据目标正样本率调节，进而可能提高与训练标签或参考场的相关性。正式外部对比应显式关闭目标调权。")
    code(doc, "depth_weight_config = {'tune_from_target': False}\nproject_to_2d(volume, method='connected_area_weighted', voxel_meta=meta,\n              depth_weight_config=depth_weight_config)")
    h(doc, "10.3 标签派生厚度通道造成数据泄漏风险", 2)
    para(doc, "当前静态审计确认，部分体素输入中的矿化厚度通道由 mineralized/target 派生后进入 ASPNN。这样模型可能直接利用“厚度非零≈矿化”的标签信息，导致概率体、二维投影和外部相关性被高估。")
    h(doc, "10.4 有效像元筛选会改变相关性含义", 2)
    para(doc, "最终比较使用 (model>0.01) OR (reference>0.02)，会排除双方都接近零的背景区。因此指标应写成“非低值候选区域空间一致性”，不能直接写成全区一致性。")
    h(doc, "10.5 valid_mask 在旧体素 patch 分类损失中的使用不完整", 2)
    para(doc, "代码审计指出 valid_mask 用于采样和后处理，但旧体素 patch 分类损失仍可能对整个 patch 求损失。GNN 新实现已经将 valid_mask 纳入 masked BCE，是更严格的实现方向。")

    h(doc, "十一、建议的正式报告口径", 1)
    para(doc, "推荐在技术报告中使用以下表述：")
    para(doc, "本系统将 ASPNN 输出的三维连续成矿前景概率，经基于深度层最大连续高值面面积和深度邻近性的加权投影，得到二维平面成矿前景图；再将其与 Sheet7 的铀矿接受量/参考编码场统一重采样到共同空间范围内的 100×100 网格，并在非低值有效像元上计算 Pearson 相关系数、Spearman 秩相关系数、MAE 和 RMSE。该对比用于评价模型预测空间高低分布与外部参考场的一致性，不应将 Sheet7 直接视为独立概率真值，也不应将 MAE/RMSE 直接解释为严格的概率误差。", bold=True)

    h(doc, "十二、关键源文件索引", 1)
    table(doc, ["文件", "关键内容"], [
        ["ACAWLR/run_example.py", "Sheet7 加载、200×200 网格化、uranium_compare 对比和四联图"],
        ["ACAWLR/voxel_prediction.py", "深度权重、连续面积投影、ASPNN 体素训练、阈值扫描、raw 概率保存"],
        ["ACAWLR/networks.py", "ASPNN、AnisotropyEstimator、ASPPDecoder、AttentionFusion、概率头"],
        ["ACAWLR/conservation_layer.py", "三层厚度守恒、L_anchor/L_sum/L_smooth/L_frac/L_prop/L_KL"],
        ["ACAWLR/utils.py", "AdaptiveFocalLoss、MultiTaskLoss、Tabular/Voxel Trainer、守恒梯度组合"],
        ["ACAWLR/drillhole_gnnwr.py", "钻孔表格 GNNWR 及 BCE 训练器"],
        ["GNN/gnn/models/losses.py", "masked BCEWithLogitsLoss"],
        ["GNN/gnn/training/trainer.py", "train/val mask 训练、验证、checkpoint"],
        ["GNN/gnn/pipeline_gnnwr.py", "图原生 GNNWR refinement BCE"],
        ["GNN/gnn/metrics/uranium_reference.py", "Sheet7 参考编码语义及 Pearson/Spearman"],
        ["ACAWLR/docs/ACAWLR_main_code_static_audit_2026-07-14.md", "标签泄漏、target 调权、valid_mask、语义风险审计"],
    ])

    # 设置正文默认字体
    styles = doc.styles
    for style_name in ["Normal", "Body Text"]:
        if style_name in styles:
            style = styles[style_name]
            style.font.name = "微软雅黑"
            style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
            style.font.size = Pt(10.5)

    doc.save(OUT)
    print(f"已生成: {OUT}")


if __name__ == "__main__":
    build()
