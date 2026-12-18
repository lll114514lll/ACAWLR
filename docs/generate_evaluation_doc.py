#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""生成 ACAWLR 全部评价成图说明文档"""

import os, datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

def p(doc, text, bold=False, size=11, color=None):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = '微软雅黑'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    if color: run.font.color.rgb = color
    para.paragraph_format.space_after = Pt(4)
    para.paragraph_format.line_spacing = 1.3
    return para

def h1(doc, text): doc.add_heading(text, level=1)
def h2(doc, text): doc.add_heading(text, level=2)
def h3(doc, text): doc.add_heading(text, level=3)

def add_table(doc, headers, rows):
    tbl = doc.add_table(rows=len(rows)+1, cols=len(headers), style='Light Grid Accent 1')
    for j, h in enumerate(headers): tbl.cell(0, j).text = h
    for i, row in enumerate(rows):
        for j, val in enumerate(row): tbl.cell(i+1, j).text = str(val)
    return tbl

def build():
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8); s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(1.0); s.right_margin = Inches(1.0)

    t = doc.add_heading('ACAWLR 评价成图说明文档', level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p(doc, f'v0.9.3 | {datetime.date.today().isoformat()}', size=10)
    p(doc, '本文档解释所有输出图件的评价意义、判读方法和地质含义', size=10)

    # ═══════════════════════════════════
    h1(doc, '一、体素预测图 (figure/voxel/)')

    h2(doc, '1.1 voxel_red_white_3d.png — 矿化体素红白渲染')
    p(doc, '评价意义: 直观展示 ASPNN 预测的高概率矿化体素在三维空间中的形态、规模和位置。红色=概率≥0.85的矿化体素，白色=低概率背景。')
    p(doc, '判读方法: 红色体素的聚集程度反映矿化连续性；孤立红点可能是假阳性噪声；红色体素沿特定方向延伸(如北→南)反映物源方向控矿。')
    p(doc, '地质含义: 3D矿化体空间分布形态，直接指示找矿靶区的三维位置。')

    h2(doc, '1.2 voxel_red_green_3d.png — 红绿连续概率体')
    p(doc, '评价意义: 用颜色梯度替代二值化，展示矿化概率的连续空间变化。红色=高概率(≥0.85)，绿色=低概率(~0.3)，颜色过渡反映概率梯度。')
    p(doc, '判读方法: 红→绿的渐变带代表氧化-还原过渡带的位置；大面积绿色可能是砂岩通道(非矿化)；局部红色团块是找矿目标。')
    p(doc, '地质含义: 层间氧化带前锋的空间位置——红绿过渡带即为铀沉淀富集的最有利部位。')

    h2(doc, '1.3 orebody_isosurface_3d.png — Marching Cubes 等值面')
    p(doc, '评价意义: 将概率体转化为光滑连续的三维曲面，三层嵌套(绿=0.85/黄=0.90/红=0.95)展示不同置信度下的矿体边界。')
    p(doc, '判读方法: 三层等值面的空间重叠程度反映概率梯度的陡缓——三层紧密重叠=边界清晰=高置信度；三层分散=边界模糊=需更多钻孔验证。')
    p(doc, '地质含义: 矿体的三维几何形态——舌状、卷状、透镜状，反映古水流方向和氧化还原界面的空间形态。')

    h2(doc, '1.4 voxel_roc_pr_curve.png — ROC/PR 曲线')
    p(doc, '评价意义: ROC曲线(AUC)衡量模型区分矿化/非矿化的整体排序能力；PR曲线(AP)衡量对正样本(矿化)的识别精度。AUC≥0.85为优秀，AP越高表示矿化体素被正确排在前面的比例越高。')
    p(doc, '判读方法: ROC越靠近左上角越好；PR曲线在低Recall区保持高Precision表示模型对高置信预测的准确性高。')

    h2(doc, '1.5 voxel_confusion_matrix.png — 混淆矩阵')
    p(doc, '评价意义: 展示在最优阈值下TP(正确识别矿化)/TN(正确排除非矿化)/FP(误报)/FN(漏报)的数量。反映模型的实际分类效果。')
    p(doc, '判读方法: FP高=假阳性多→需提高阈值或增加约束；FN高=漏矿多→需降低阈值或补充特征。')

    h2(doc, '1.6 voxel_prediction_distribution.png — 预测概率分布')
    p(doc, '评价意义: 展示正/负样本的预测概率分布直方图。理想情况下双峰分明——负样本集中在低概率区，正样本集中在高概率区。')
    p(doc, '判读方法: 双峰重叠多=区分度差；正样本有大量低概率预测=漏矿风险；负样本有高概率预测=假阳性风险。')

    h2(doc, '1.7 voxel_threshold_analysis.png — 阈值分析')
    p(doc, '评价意义: 展示 F1/MCC/Precision/Recall 随决策阈值变化的曲线。用于选择最优分类阈值。')
    p(doc, '判读方法: F1与MCC的交点或最大值处为推荐阈值；Precision和Recall的交叉点代表假阳和假阴的平衡点。')

    h2(doc, '1.8 prospect_2d_voxel.png — 2D 最大连续面面积加权投影')
    p(doc, '评价意义: 将3D概率体按最大连续预测面构造深度权重后积分到2D平面，展示矿化概率的水平空间分布。纯色块(无等值线)避免视觉干扰。')
    p(doc, '判读方法: 高值区(红色)的空间连续性和延伸方向；权重最大层对应最大2D连通预测面，其附近层权重最高，其余层随连通预测面积和深度距离逐渐降低。')
    p(doc, '地质含义: 成矿远景区平面分布图，直接指导勘探部署。')

    h2(doc, '1.9 pv_curve_voxel.png — P-V 曲线')
    p(doc, '评价意义: 横轴=预测为远景区的体积占比，纵轴=被捕获的已知矿化占比。AUC_PV∈[0,1]，越接近1模型效率越高。')
    p(doc, '判读方法: 曲线越靠近左上角越好；capture_at_10pct 表示仅10%体积已捕获的矿化比例；陡升段=高置信矿化区。')

    h2(doc, '1.11 depth_slice_*.png — 深度切片')
    p(doc, '评价意义: 将3D概率体沿Z轴等间距切为4层，分别展示不同深度(标高)的矿化概率水平分布。')
    p(doc, '判读方法: 不同深度的概率分布变化反映矿化在垂向上的迁移和富集规律——深层高概率+浅层低概率=深部矿化；多层连续高概率=厚大矿体。')

    h2(doc, '1.12 asppn_predictions.csv — 全量体素预测数据')
    p(doc, '评价意义: 全部体素(x,y,z)的 ASPNN 预测概率 + 原始连续概率，可供外部软件做进一步分析和自定义可视化。')

    # ═══════════════════════════════════
    h1(doc, '二、矿体 GNNWR 精化图 (figure/ore_body/)')

    h2(doc, '2.1 ore_threshold_analysis.png — 阈值-性能扫描')
    p(doc, '评价意义: 与 voxel_threshold_analysis 类似，针对全区域预测 vs 真值做多指标扫描，辅助选最优阈值。')
    h2(doc, '2.2 ore_shapley_summary.png — Shapley 全局特征重要性')
    p(doc, '评价意义: 展示每个输入特征对模型预测的平均贡献大小(mean|SHAP|)。排名越靠前=该特征对矿化预测越重要。')
    p(doc, '判读方法: redox_index 排名第一→氧化还原是首要控矿因素；砂岩厚度排名靠前→岩性控矿显著；若无关特征排名靠前→模型可能过拟合。')
    h2(doc, '2.3 ore_top1/2/3_waterfall.png — Shapley 瀑布图')
    p(doc, '评价意义: 对预测概率最高的3个矿化体素，展示每个特征如何将其预测从基线推高/压低。红色=推高(促矿)，蓝色=压低(抑矿)。')
    p(doc, '判读方法: 同一体素中哪些特征贡献最大→该位置的具体控矿因素；不同体素间特征贡献差异→控矿因素的空间异质性。')
    h2(doc, '2.4 ore_shapley_feat*_spatial.png — Shapley 空间分布')
    p(doc, '评价意义: 对TOP-3重要特征，展示其 Shapley 值在研究区内的空间分布模式。红色=该特征在此处促进矿化，蓝色=抑制。')
    p(doc, '判读方法: 红色聚集区=该特征指示的找矿有利区；空间模式与地质认识一致→模型可信；空间模式与地质认识矛盾→需检查数据或模型。')
    h2(doc, '2.5 ore_lith_thickness_shapley.png — 岩性厚度 Shapley 归因')
    p(doc, '评价意义: 量化泥岩/粉砂岩/砂岩三种岩性厚度对矿体概率的边际贡献。辅助判断哪种岩性厚度是最重要的控矿因素。')
    h2(doc, '2.6 ore_prospectivity_gnnwr.png — GNNWR 精化前景')
    p(doc, '评价意义: 路径4后处理——将 ASPNN 高值体素(≥0.85)用 GNNWR 空间重加权后投影到2D。比纯 ASPNN 更精细。')
    h2(doc, '2.7 ore_potential_thickness.png — 精化潜势厚度')
    p(doc, '评价意义: Σ(dz × GNNWR概率) 沿Z轴累加，得到每个(x,y)位置的"等效矿化厚度"。非物理厚度(不直接等于钻孔测量值)，但反映成矿潜力强度。')
    h2(doc, '2.8 ore_prospectivity_oxidized/reduced.png — 氧化/还原型精化前景')
    p(doc, '评价意义: 将 GNNWR 精化前景按 redox 状态分为氧化型和还原型两类。氧化型=氧化带内矿化(已活化运移的可能较小)，还原型=还原带内矿化(沉淀富集)。')

    h2(doc, '2.9 orebody_3d/ 矿体三维可视化')
    add_table(doc, ['图件', '评价意义'],
        [['orebody_drillhole_3d.png', '钻孔轨迹(彩色分段)+矿体等值面(半透明)叠加——验证矿体与钻孔的空间关系，检查矿体是否沿特定方向延伸'],
         ['orebody_pointcloud_3d.png', '矿体高值体素点云(平面+侧视)——展示矿体在三维空间中的分布密度和形态'],
         ['lithology_pointcloud_3d.png', '三岩性分类点云(泥岩=绿/粉砂岩=蓝/砂岩=红)——展示三种岩性在三维空间中的分布关系和比例'],
         ['orebody_dashboard.png', '四合一综合面板——钻孔+矿体+岩性+方向视角的统一展示']])

    # ═══════════════════════════════════
    h1(doc, '三、Tabular 模型图 (figure/tabular_area*/)')

    h2(doc, '3.1 prospect_map_2d.png — 2D 前景图')
    p(doc, '评价意义: GNNWR(Tabular模式)输出的全区域2D矿产前景图。概率×中位矿化厚度=模型潜势厚度(非物理厚度，但反映成矿可能性)。')
    h2(doc, '3.2 定量评价图 (ROC/PR/混淆矩阵/分布/阈值/可靠性/校准)')
    p(doc, '评价意义: 与体素评价图(1.4-1.7)含义相同，针对 Tabular 模式独立评估。对比体素和Tabular的评价指标可判断两种模式在不同矿区的适用性。')
    h2(doc, '3.3 tabular_*_spatial_performance.png — 空间性能分解')
    p(doc, '评价意义: 按矿区分组展示 AUC/F1 等指标的差异。若某矿区指标显著低于其他矿区→该矿区地质条件不同或数据质量问题。')
    h2(doc, '3.4 tabular_*_shapley_summary.png — Shapley 特征重要性')
    p(doc, '评价意义: Tabular 模式的特征重要性排序。与体素模式的 Shapley 对比可揭示两种模式下控矿因素的差异。')
    h2(doc, '3.5 tabular_*_pv_curve.png — P-V 曲线')
    p(doc, '评价意义: Tabular 模式的预测效率评估。AUC_PV 越大→模型越高效(小范围捕获大比例矿化)。')

    h2(doc, '3.6 岩性面板 (lithology_dashboard/)')
    p(doc, '评价意义: 综合展示钻孔实测总厚度、各岩性守恒厚度、岩性比例的空间分布。用于验证厚度守恒约束是否满足、岩性分布是否符合地质实际。')
    add_table(doc, ['图件', '形状', '评价意义'],
        [['total_thickness_field.png', '连续', 'IDW总厚度场=所有岩性厚度之和，验证锚点修正后钻孔处是否等于实测'],
         ['lith_mudstone_conserved_thickness.png', '自然封闭', '泥岩守恒厚度=实测比例→IDW→加法椭球→softmax×T，远离钻孔处自动归零'],
         ['lith_siltstone_conserved_thickness.png', '自然封闭', '粉砂岩守恒厚度，同上'],
         ['lith_sandstone_conserved_thickness.png', '开放连续', '砂岩IDW插值厚度，~93%背景岩性']])

    # ═══════════════════════════════════
    h1(doc, '四、厚度图 (figure/thickness/)')

    h2(doc, '4.1 路径1 — 数据基底 (path1_data/)')
    p(doc, '评价意义: 纯经验参考基线——仅依赖钻孔实测数据和空间插值，不含任何模型学习。用于回答"如果不用AI，仅靠插值能做出什么样的厚度图"。')
    add_table(doc, ['图件', '形状', '评价意义'],
        [['path1_mudstone.png', '封闭椭圆', '泥岩实测厚度 IDW→椭球核密度。钻孔周围高值、远离钻孔衰减至零。反映泥岩透镜状分布特征'],
         ['path1_mudstone_oxidized.png', '封闭椭圆', '仅氧化色泥岩段的厚度。氧化环境中的泥岩→隔水层，指示氧化带的空间位置'],
         ['path1_mudstone_reduced.png', '封闭椭圆', '仅还原色泥岩段的厚度。还原环境中的泥岩→还原障，有利于铀沉淀'],
         ['path1_siltstone.png', '封闭椭圆', '粉砂岩实测厚度。封闭椭圆反映粉砂岩透镜状不连续分布'],
         ['path1_siltstone_oxidized.png', '封闭椭圆', '氧化粉砂岩的分布范围和厚度'],
         ['path1_siltstone_reduced.png', '封闭椭圆', '还原粉砂岩的分布范围和厚度'],
         ['path1_sandstone.png', '开放连续', '砂岩实测厚度 IDW 连续扩散。全图覆盖，占~93%总量'],
         ['path1_sandstone_oxidized.png', '开放连续', '氧化砂岩=含氧流体通道，指示铀的运移路径'],
         ['path1_sandstone_reduced.png', '开放连续', '还原砂岩=铀沉淀的潜在场所']])

    h2(doc, '4.2 路径2 — ASPNN 守恒厚度 (path2_model/)')
    p(doc, '评价意义: 深度学习主模型输出——ASPNN 的 proportion_head 学习岩性空间分布后，与数据驱动的 T(x,y) 相乘得到各岩性守恒厚度。用于回答"AI模型比纯插值多了什么"。')
    add_table(doc, ['图件', '评价意义'],
        [['path2_T_total.png', '总厚度场 T(x,y)——来自钻孔实测 IDW+锚点修正，与路径1相同，为所有岩性提供统一的厚度预算'],
         ['path2_t_mudstone.png', '泥岩守恒厚度 t=T×p_mud——ASPNN学习后的泥岩分布，与路径1对比可评估模型的空间分配能力'],
         ['path2_t_siltstone.png', '粉砂岩守恒厚度——同上'],
         ['path2_t_sandstone.png', '砂岩守恒厚度——T-泥岩-粉砂岩的残差，保证Σt=T']])

    h2(doc, '4.3 路径3 — 矿体潜势 (path3_ore/)')
    add_table(doc, ['图件', '形状', '评价意义'],
        [['path3_ore_measured.png', '封闭椭圆', '矿体实测厚度→椭球核密度。钻孔含矿段厚度加权，钻孔周围高值，远离→0。物理厚度(m)'],
         ['path3_ore_potential.png', '连续', 'ASPNN概率×中位矿化厚度。模型潜势厚度，不代表物理测量值，但代表成矿可能性强度'],
         ['path3_ore_sand_coupling.png', '连续', 't_sandstone×ASPNN概率。矿体-砂岩耦合潜势，两者空间正相关=铀矿赋存于砂岩的验证']])

    h2(doc, '4.4 路径4 — GNNWR 精化 (path4_gnnwr/)')
    add_table(doc, ['图件', '评价意义'],
        [['path4_gnnwr_prospect.png', '高值体素(≥0.85)GNNWR空间重加权后的2D前景。路径4后处理，比纯ASPNN更精细地刻画矿体边界'],
         ['path4_gnnwr_thickness.png', 'Σ(dz×GNNWR概率)的Z轴累加→精化潜势厚度。非物理厚度，但反映GNNWR精化后的成矿强度分布']])

    # ═══════════════════════════════════
    h1(doc, '五、铀矿对比图 (figure/uranium/)')
    h2(doc, 'uranium_compare_*.png — Sheet7 铀矿接受量对比')
    p(doc, '评价意义: 四面板图——左上ASPNN预测、右上Sheet7参考、左下散点相关、右下分位数对比。独立外部验证：模型预测与已知铀矿概率分布的一致性。')
    p(doc, '判读方法: 散点图中点集中在45°线附近=模型预测与参考一致；点分散=模型与参考分布差异大；相关系数 r>0.5=正相关显著。')

    # ═══════════════════════════════════
    h1(doc, '六、守恒验证图 (figure/conservation/)')
    h2(doc, 'A_T_total_thickness.png — 总厚度场')
    p(doc, '评价意义: 路径2纯数学守恒基准的总厚度场，IDW+锚点修正。与路径1/2的T对比验证一致性。')
    h2(doc, 'B_t_*_thickness.png — 各岩性守恒厚度')
    p(doc, '评价意义: Layer3输出 t_l=T×p_l 的直观展示。验证 Σt_l=T 是否成立(加和守恒)。')
    h2(doc, 'C_t_*_oxidized/reduced_mask.png — 氧化还原掩膜')
    p(doc, '评价意义: redox_head 预测的氧化还原状态与岩性厚度的交叉分析。氧化区砂岩厚→运移通道；还原区泥岩厚→还原障。')
    h2(doc, 'conservation_verification.json — 守恒验证报告')
    p(doc, '评价意义: 量化验证 Σt_l=T 和 Σp_l=1 的满足精度。max|Σt_l-T|<0.01m 表示构造保证严格成立。')

    # ═══════════════════════════════════
    h1(doc, '七、独立分析图')

    h2(doc, '7.1 底界面图 (figure/bottom/)')
    p(doc, 'bottom_interface_rbf.png / idw.png: RBF 和 IDW 两种方法估算的底界面(基底)埋深。圆点=已见底钻孔实测值，三角=未见底钻孔IDW估算值。')
    p(doc, '评价意义: 底界面埋深控制着砂岩含水层的总厚度——埋深越大，砂岩沉积越厚，成矿空间越大。')

    h2(doc, '7.2 厚度分析图 (figures_thickness/)')
    p(doc, 'thickness_histogram.png: 矿化段厚度的线性和对数分布直方图。揭示矿化厚度的统计特征。')
    p(doc, 'thickness_transforms.png: 7种变换(原始/log10/log1p/sqrt/cbrt/Box-Cox/Yeo-Johnson/Quantile)的归一化效果对比+Shapiro-Wilk正态性检验p值。')
    p(doc, '评价意义: 帮助选择最优的厚度归一化方法。p值最高的变换最适合后续统计建模。')
    p(doc, 'thickness_by_area.png: 分矿区厚度分布对比。不同矿区矿化厚度差异反映成矿强度的空间不均匀性。')

    h2(doc, '7.3 网络架构图 (figures/)')
    p(doc, 'acawlr_network_diagram.png/svg: ASPNN 完整网络结构图，包括 AnisotropyEstimator→Encoder→ASPPDecoder→AttentionFusion→SWNN→四头输出的完整数据流。')
    p(doc, '评价意义: 技术交流用——展示模型的完整架构和组件间的数据流动关系。')

    # ═══════════════════════════════════
    h1(doc, '八、Excel 导出数据 (figure/acawlr_all_data.xlsx)')
    add_table(doc, ['Sheet', '评价意义'],
        [['钻孔岩性厚度', '逐孔统计→验证钻井数据质量+识别异常孔(某岩性极厚/极薄)'],
         ['全局岩性比例', '总厚度加权比例→约束p_target→保证模型不偏离地质实际'],
         ['厚度网格', '所有厚度图的原始XYZ数据→可在ArcGIS/Surfer中自定义可视化'],
         ['ASPNN 2D投影', '体素预测的2D投影原始数据→外部软件验证和对比'],
         ['评价指标汇总', 'AUC/F1等指标的统一汇总→量化比较不同矿区/模式的性能'],
         ['守恒诊断', 'Σt_l-T 偏差→验证厚度守恒约束是否满足'],
         ['铀矿接受量', 'Sheet7参考数据→外部独立验证基准']])

    # ── 保存 ──
    path = os.path.join(OUT_DIR, 'ACAWLR_评价成图说明文档.docx')
    doc.save(path)
    print(f'文档已生成: {path}')
    return path

if __name__ == '__main__':
    build()
