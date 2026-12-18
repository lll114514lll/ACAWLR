from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE

OUT = Path('B:/code/code/ACAWLR/docs/ACAWLR_成矿预测_绘图模式_体素问题与新模型路线_2026-07-19.docx')


def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name = 'Microsoft YaHei'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_text(cell, text, bold=False, size=8.5):
    cell.text = str(text)
    for p in cell.paragraphs:
        for r in p.runs:
            set_run_font(r, size=size, bold=bold)


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement('w:hyperlink')
    hyperlink.set(qn('r:id'), r_id)
    new_run = OxmlElement('w:r')
    rPr = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '0563C1')
    underline = OxmlElement('w:u')
    underline.set(qn('w:val'), 'single')
    rPr.append(color)
    rPr.append(underline)
    new_run.append(rPr)
    t = OxmlElement('w:t')
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style='List Bullet')
        r = p.add_run(item)
        set_run_font(r, size=10)


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style='List Number')
        r = p.add_run(item)
        set_run_font(r, size=10)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True, size=8.8)
        if widths:
            table.rows[0].cells[i].width = Inches(widths[i])
    for rowdata in rows:
        row = table.add_row().cells
        for i, val in enumerate(rowdata):
            set_cell_text(row[i], val, size=8.3)
            if widths:
                row[i].width = Inches(widths[i])
    return table


doc = Document()
section = doc.sections[0]
section.orientation = WD_ORIENT.PORTRAIT
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
section.left_margin = Inches(0.75)
section.right_margin = Inches(0.75)

styles = doc.styles
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3']:
    try:
        styles[name].font.name = 'Microsoft YaHei'
        styles[name]._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    except Exception:
        pass
styles['Normal'].font.size = Pt(10.5)

# Title
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('ACAWLR 成矿预测、绘图模式、体素问题与新模型路线综合报告')
set_run_font(r, 17, True)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run('整理日期：2026-07-19｜代码位置：B:/code/code/ACAWLR｜方式：只读代码分析 + 联网文献检索 + 模型路线综合')
set_run_font(r, 9.5)

# Executive summary
doc.add_heading('一、执行摘要', level=1)
add_bullets(doc, [
    'ACAWLR 当前成矿预测主线是：岩性段直接导入 → ASPNN 三维体素概率场 → Voxel-to-Tabular 桥接 → GeologicalGNNWR/ACAWLR_Tabular 空间变权预测 → 二维/三维找矿远景图。',
    '当前主监督目标是二元“是否矿化/成矿前景概率”：mineralized > 0 记为 target=1；厚度不是主标签，而是作为体素特征通道、守恒约束和图件表达对象参与。',
    '绘图体系以 Matplotlib 离屏输出为主：二维概率图是 pcolormesh 栅格热力图；厚度/岩性图是 pcolormesh + contour + 钻孔点；三维图包括散点体素、实心体素、Marching Cubes 等值面、钻孔分段和剖面。',
    '当前体素模型破坏厚度的根源不是单一 bug，而是固定体素尺寸、自动放大体素、防崩降采样、高斯平滑、标签 maximum_filter 膨胀和 patch 训练共同造成的结构性问题。',
    '最推荐的技术路线是：原始岩性段作为主表示，体素作为空间上下文和可视化输出；短期加入 interval/thickness 守恒损失，中期加入 IntervalGraphGNN，长期引入 GeoINR/Neural Field 连续地质场。'
])

# Existing prediction mode
doc.add_heading('二、ACAWLR 当前成矿预测方式', level=1)
doc.add_heading('2.1 主入口与主流程', level=2)
p = doc.add_paragraph()
r = p.add_run('主入口：')
set_run_font(r, bold=True)
p.add_run('ACAWLR/run_example.py:2308-2315。启动信息明确给出流程：岩性段直接导入 → ASPNN 各向异性体素 → Voxel→Tabular 桥接 → GeologicalGNNWR 训练 → ASPNN 铀矿对比 → Shapley。')
add_table(doc, ['阶段', '代码位置', '说明'], [
    ('数据加载', 'run_example.py:2318-2321；load_interval_data()', '直接从 Excel 读取岩性段；每个岩性段作为一个 tabular 样本；不再做密集采样。'),
    ('ASPNN 体素模型', 'run_example.py:2328-2335；voxel_prediction.py:4635-4716', '将岩性段、岩性/氧化还原/异常距离等特征转换为三维体素网格，训练 ASPNN 输出三维成矿概率体。'),
    ('空间场精化', 'run_example.py:2342-2354', 'ASPNN 2D 场经 SpatialFieldRefiner 做空间平滑/精化。'),
    ('ASPNN 特征增强', 'run_example.py:2357-2361；augment_with_aspnn()', '从体素场采样 aspnn_aniso_*、aspnn_direction_*、aspnn_prospect 注入表格数据。'),
    ('GeologicalGNNWR 训练', 'run_example.py:2427-2438；models.py:418-546', 'ASPNN 先验 + 地质注意力门控 + 空间变权逻辑回归，输出点级/网格级成矿概率。'),
    ('结果导出', 'run_example.py:2484-2490；2553-2683', '导出 test_predictions、all_predictions、known_ore_predictions、model_metrics、prospect_grid、voxel_results 等。'),
])

doc.add_heading('2.2 输入数据、标签与特征', level=2)
add_bullets(doc, [
    '必需字段包括 hole_id、x、y、depth_from、depth_to、rock_type；可选字段包括 elevation、mining_area、mineralized 等。',
    '主标签 target 由 mineralized > 0 二值化而来，代表“是否矿化/找矿概率”，不是品位或厚度回归。',
    '空间字段固定为 x、y、z；z_absolute 通常由 elevation - depth_center 得到。',
    '特征包括岩性颜色 one-hot、岩性组 one-hot、碳质标记、redox_index、dist_to_iron、dist_to_radon、radon_value 以及 ASPNN 注入的各向异性/方向/前景先验。'
])

doc.add_heading('2.3 ASPNN 与 GeologicalGNNWR 的作用分工', level=2)
add_table(doc, ['模型/模块', '核心作用', '关键代码', '输出'], [
    ('ASPNN', 'Anisotropic Spatial-Pyramid Neural Network；学习三维体素成矿概率场，同时估计各向异性、岩性比例和氧化还原状态。', 'networks.py:1085-1316', 'prospectivity = sigmoid(logits)，形状约为 (D,H,W)。'),
    ('VoxelToTabularBridge', '把 ASPNN 体素场采样回岩性段点位或二维网格点。', 'voxel_prediction.py:1268-1343', 'aspnn_aniso_mag、aspnn_aniso_*、aspnn_direction_*、aspnn_prospect。'),
    ('GeologicalGNNWR', '空间变权逻辑回归 + 地质注意力门控 + ASPNN prospect prior anchor。', 'models.py:418-546', '段级与网格级成矿概率。'),
    ('ACAWLR_Tabular', 'ASPNN 增强不可用时的回退模型，仍是空间权重网络驱动的加权逻辑回归。', 'models.py:162-255', '段级/网格级成矿概率。'),
])
p = doc.add_paragraph('GeologicalGNNWR 的核心形式可概括为：')
p = doc.add_paragraph('logit = Σ(feature_weights(x,y,z, aniso) × features) + bias + softplus(anchor_scale) × aspnn_prospect')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph('probability = sigmoid(logit)')
p.alignment = WD_ALIGN_PARAGRAPH.CENTER

# Plotting modes
doc.add_heading('三、ACAWLR 当前绘图模式', level=1)
add_table(doc, ['图件类型', '主要入口/位置', '绘图模式', '输出/用途'], [
    ('二维成矿前景图', 'visual/prospect_mapper.py:93；plot_2d_prospect_slice()', 'pcolormesh 色块图；vmin=0、vmax=1；alpha=0.9；可叠加 target 着色钻孔点。', 'prospect_map_2d.png；表达二维成矿概率。'),
    ('岩性/厚度平面图', 'visual/lithology_mapper.py:1396；_render_lithology_map()', 'pcolormesh + gaussian_filter 平滑 + contour 等值线 + 钻孔点 + 统一色标。', 'lithology_*；表达实测厚度、守恒厚度、模型潜势等。'),
    ('四路径厚度图', 'lithology_mapper.py；make_thickness_cmap_and_norm()', 'measured、conserved_total/conserved_lith、model_potential、refined_potential 分路径色标。', '避免实测厚度、守恒厚度、潜势厚度混义。'),
    ('三维概率体', 'visual/prospect_mapper.py；plot_3d_prospect_volume()', '高概率体素下采样后 scatter；可选简易等值面。', 'prospect_volume_3d.png。'),
    ('实心体素/红绿体素', 'plot_mineralized_voxel_3d(); plot_3d_voxel_red_green()', 'ax.voxels 展示阈值体素或连续概率体素。', 'mineralized_voxel_3d.png；prospect_volume_3d_red_green.png。'),
    ('矿体等值面', 'plot_orebody_isosurface()', 'skimage.measure.marching_cubes；默认 0.8/0.9/0.95 多阈值等值面。', 'orebody_isosurface.png；表达高值靶体边界。'),
    ('钻孔与剖面', 'drillhole_3d_viz.py；orebody_3d_viz.py', '钻孔中心线、岩性分段、矿化粗线、3D 剖面板、2D 剖面日志。', '用于三维解释与剖面对照。'),
    ('指标图', 'visual/metrics_viz.py', 'ROC/PR、混淆矩阵、概率分布、阈值分析、可靠性图、校准图。', '用于模型评价，不直接作为远景靶区图。'),
])

# Problem diagnosis
doc.add_heading('四、体素模型破坏厚度与不能完整导入岩性段的问题诊断', level=1)
doc.add_heading('4.1 厚度破坏来源', level=2)
add_table(doc, ['来源', '代码位置', '机制', '后果'], [
    ('固定体素尺寸', 'voxel_prediction.py:3120-3126', '不同矿区使用固定 dx/dy/dz，例如 dz=20–50 m。', '薄层、夹层、尖灭体会被量化为 0 或 n×dz。'),
    ('防崩自动放大体素', 'voxel_prediction.py:3127-3139', '当总 voxel > 500000 或维度过大时自动放大 dx/dy/dz。', '为节省显存牺牲厚度分辨率，薄层更容易消失。'),
    ('段顶段底 floor 到索引', 'voxel_prediction.py:2707-2734', 'z_top/z_bottom 被转换为 iz_from/iz_to。', '连续边界被离散化，界面误差最高可接近一个 dz。'),
    ('全通道高斯平滑', 'voxel_prediction.py:2737-2758', '每个特征通道填充后 gaussian_filter。', '岩性 one-hot、redox、厚度和边界被跨界面扩散。'),
    ('目标 maximum_filter 膨胀', 'voxel_prediction.py:2760-2772', 'target_grid = maximum_filter(t_max, size=5)。', '矿化段向邻域扩张，矿化厚度/范围被系统性放大。'),
    ('单尺度 patch 训练', 'voxel_prediction.py:3314-3331', '训练只看局部 patch，当前单尺度 patch 约 min(8,D)×min(12,H)×min(8,W)。', '难以完整感知整根钻孔柱和长尺度地层厚度约束。'),
])

doc.add_heading('4.2 “岩性段直接导入”仍不等于“岩性段保真导入”', level=2)
add_bullets(doc, [
    'build_voxel_from_intervals() 已经绕过密集采样，直接让每个岩性段填充其跨度内体素，见 voxel_prediction.py:2581-2608。',
    '但进入体素后，岩性段仍被固定 dz 离散化，段顶/段底不再是连续坐标。',
    '一个体素内多个岩性段会被平均或覆盖；薄层若小于 dz，则只能落入一个体素甚至被平滑消解。',
    '高斯平滑和 maximum_filter 会进一步破坏原始段边界。',
    '因此当前代码是“段输入体素化”，不是“原始岩性段作为一等对象参与模型”。'
])

# Literature/model routes
doc.add_heading('五、可解决问题的新模型/方法路线', level=1)
doc.add_heading('5.1 隐式神经表示 INR / Neural Field / SDF / Occupancy Field', level=2)
add_bullets(doc, [
    '核心思想：学习连续函数 F(x,y,z) → 地层标量场/岩性概率/界面 SDF/成矿概率，而不是直接学习固定体素。',
    '厚度由连续界面差或积分得到，不再由 n×dz 近似。',
    '岩性段可作为 segment interior、segment endpoint、interface point、orientation 等连续约束完整进入训练。',
    '适合作为 ACAWLR 长期替代固定体素的主干：原始岩性段 → 连续地质场 → 可选采样为体素/二维图。'
])
add_table(doc, ['来源', '核心贡献', '与 ACAWLR 的关系'], [
    ('GeoINR 1.0, 2023, DOI 10.5194/gmd-16-6987-2023', '使用 MLP 隐式神经表示从离散界面点、地层单元、构造产状和井数据学习三维地质结构。', '最适合替代固定体素表达地层界面，减少厚度量化误差。'),
    ('Implicit structural modeling with deep learning, 2021, DOI 10.1190/segam2021-3583427.1', '将深度学习用于隐式构造建模。', '可为 ACAWLR 的构造/界面连续场提供参考。'),
    ('Regular voxel splitting implicit modeling, 2022, DOI 10.1038/s41598-022-17231-x', '结合钻孔、剖面、分层插值和规则体素分裂构建三维隐式地质模型。', '说明“体素表达”也应围绕层状插值和界面细分，而不是简单均匀体素。'),
    ('Informed Local Smoothing, 2021, DOI 10.3390/min11111281', '针对隐式地质建模中采样不均导致的伪影，引入局部平滑。', '提示 ACAWLR 平滑应局部、分语义、受地层约束，而非全通道高斯平滑。'),
    ('Variational Gaussian Processes for implicit geological modeling, 2023, DOI 10.1016/j.cageo.2023.105323', '用变分高斯过程进行隐式地质建模。', '可作为不确定性表达与连续界面建模替代路线。'),
])

doc.add_heading('5.2 IntervalGraphGNN / 钻孔柱图 / 地层图网络', level=2)
add_bullets(doc, [
    '核心思想：每个岩性段作为图节点，保留 x、y、z_top、z_bottom、thickness、lithology、redox、mineralized 等属性。',
    '图边包括同孔上下相邻段、空间近邻段、同岩性近邻、物源方向边、断层/构造方向边。',
    '厚度作为节点原始属性保留，不被转化为 n×dz；所有岩性段天然完整导入。',
    '适合 ACAWLR 中期主线：先做段级预测，再投影为二维/三维图。'
])
add_table(doc, ['来源', '核心贡献', '与 ACAWLR 的关系'], [
    ('Kriging-informed graph stochastic neural network, 2026, DOI 10.1007/s11440-026-03111-5', '结合克里金信息与图随机神经网络进行地层划分并考虑空间变异性。', '为“钻孔/地层关系图 + 空间统计先验”提供直接参考。'),
    ('Generalized Borehole Autoregressive Neural Network, 2026, DOI 10.3390/a19020128', '用钻孔数据进行三维地质建模，将空间点地层分类自动化。', '说明钻孔序列/自回归建模可替代纯体素分类。'),
])

doc.add_heading('5.3 Sparse Conv / MinkowskiEngine / SparseUNet', level=2)
add_bullets(doc, [
    '核心思想：只在非空/有效体素坐标上计算稀疏卷积，避免 dense C×D×H×W 全网格显存爆炸。',
    '它不能从理论上保证厚度守恒，但能允许更小 dz，从工程上减少薄层被粗体素吞掉的风险。',
    '如果保留 ASPNN 体素路线，建议把 Dense ASPNN 改为 SparseASPNN 或 SparseUNet，并结合 interval/thickness loss。'
])
add_table(doc, ['来源', '核心贡献', '与 ACAWLR 的关系'], [
    ('Minkowski Convolutional Neural Networks, arXiv 1904.08755', '提出广义稀疏卷积与稀疏张量坐标管理。', '可降低体素显存压力，让 ACAWLR 提高 dz 分辨率。'),
    ('SPVNAS / Sparse Point-Voxel ConvNet, arXiv 2007.16100', '点-体素稀疏网络，用于高效三维语义分割。', '可作为 ACAWLR hybrid point-voxel 架构参考。'),
])

doc.add_heading('5.4 Point / Segment / Hybrid Point-Voxel 模型', level=2)
add_bullets(doc, [
    '核心思想：把岩性段或段采样点作为 point/segment token 输入，再通过 Transformer/GNN/PointNet 编码；体素只用于上下文或输出。',
    '段顶、段底、厚度作为连续坐标与属性保留，避免固定体素量化。',
    '适合作为 ACAWLR 的“Segment Encoder + NeuralField/Voxel Decoder”路线。'
])
add_table(doc, ['来源', '核心贡献', '与 ACAWLR 的关系'], [
    ('PointNet++, arXiv 1706.02413', '经典层级点云特征学习网络。', '可作为岩性段中点/端点点云编码基础。'),
    ('Graph-Voxel Joint CNN, 2020, DOI 10.1109/ACCESS.2020.3013293', '图与体素联合卷积进行点云分割。', '提示 ACAWLR 可融合 interval graph 与 voxel branch。'),
    ('Automated Lithology Segmentation of 3D Point Clouds, 2025, DOI 10.3390/rs17233835', '用深度学习进行三维点云岩性分割。', '证明点云深度学习可用于岩性识别/分割。'),
    ('IMMC-Geo probabilistic geological body modeling, 2026, DOI 10.1016/j.enggeo.2026.108603', '基于点云的概率地质体建模。', '为点云概率地质体表达提供参考。'),
])

doc.add_heading('5.5 Adaptive / Octree Voxel / 多分辨率网格', level=2)
add_bullets(doc, [
    '核心思想：不要全区使用同一个 dz，而是在薄层、界面、矿化段、钻孔附近和高不确定性区域局部加密。',
    '一般区域可保持粗网格，关键区域使用细网格，从而兼顾显存与薄层保真。',
    '对 ACAWLR 可先做 segment-aware z grid：把所有 depth_from/depth_to 纳入局部 z 刻度，再投影到 sparse/adaptive grid。'
])


doc.add_heading('5.6 3D U-Net / UNet++ / Attention U-Net', level=2)
add_bullets(doc, [
    '这类模型能通过 encoder-decoder、skip connection 和 attention 改善边界恢复，是较成熟的三维分割 backbone。',
    '但如果输入体素已经丢失薄层，U-Net 无法恢复原始厚度；它只能缓解，不是根本解决方案。',
    '建议仅作为 SparseASPNN 或 Hybrid branch 的 backbone 候选，不应单独作为厚度守恒方案。'
])

doc.add_heading('5.7 物理/地质约束神经网络与守恒损失', level=2)
add_bullets(doc, [
    '核心思想：把厚度守恒、段内一致性、边界端点、接触顺序作为 loss 或 hard constraint，而不是只依赖输出后处理。',
    '可直接迁移 exactly conservative PINN / hard constraint 的思想到地层厚度守恒。',
    '这是 ACAWLR 短期最应该实现的路线，因为不必彻底替换现有 ASPNN。'
])
add_table(doc, ['来源', '核心贡献', '与 ACAWLR 的关系'], [
    ('Exactly conservative PINNs and DeepONets, 2025, DOI 10.1016/j.neunet.2024.106826', '研究精确守恒的物理约束神经网络和算子网络。', '可借鉴“守恒硬约束”思想到厚度积分守恒。'),
    ('PINN with weighted loss and hard constraints, 2026, DOI 10.1038/s41598-025-34263-1', '用加权损失和硬约束处理守恒律问题。', '可借鉴为厚度/接触关系构造 hard constraint。'),
])

# Recommendations
doc.add_heading('六、对 ACAWLR 的改造建议与优先级', level=1)
add_table(doc, ['优先级', '建议', '解决问题', '落地方式'], [
    ('P0 立即做', '分离 target_grid_raw 与 target_grid_train；禁止用膨胀标签评价厚度。', '解决 maximum_filter 扩大矿化厚度。', '把 maximum_filter 变成可配置 label_dilation_size；保存 raw/train 两套标签。'),
    ('P0 立即做', '按通道语义控制平滑。', '解决 one-hot、target、厚度被高斯扩散。', '连续异常可平滑；岩性 one-hot、target、厚度禁止普通高斯平滑；redox 只做层内/方向约束平滑。'),
    ('P0 立即做', '加入 IntervalConsistencyLoss、ThicknessIntegralLoss、BoundaryEndpointLoss。', '让原始岩性段直接约束模型，防止厚度漂移。', '训练时读取 interval_df，按每段 z_top/z_bottom 对预测体做积分/边界监督。'),
    ('P1 中期', '实现 IntervalGraphGNN。', '完整导入所有岩性段，保留厚度与上下接触关系。', '每段为节点，同孔相邻、空间近邻、同岩性、物源方向构边。'),
    ('P1 中期', '加入 Segment/Point Encoder + Voxel/Map Decoder。', '兼顾段保真与二维/三维输出。', '用 segment token 编码，再查询任意空间点输出概率。'),
    ('P2 中长期', '实现 GeoINR/Neural Field 分支。', '从根本上摆脱固定 dz 的厚度量化。', 'Fθ(x,y,z) 输出 lithology/prospectivity/SDF；体素只作为采样显示。'),
    ('P2 中长期', 'Dense ASPNN 改 SparseASPNN/SparseUNet。', '降低显存、提高分辨率，减少薄层丢失。', 'active voxel coords + features；结合 MinkowskiEngine 或稀疏卷积思想。'),
    ('P2 中长期', 'Adaptive/octree grid 或 segment-aware z grid。', '关键界面和薄层区域局部加密。', '钻孔附近、段端点、矿化段、高不确定性区域局部细分。'),
])

doc.add_heading('七、推荐最终架构', level=1)
p = doc.add_paragraph('建议 ACAWLR 从“体素是唯一真实表示”改为“原始岩性段是主表示，体素是空间上下文和可视化采样”。推荐三分支融合架构：')
add_bullets(doc, [
    'Branch A：IntervalGraphGNN —— 保留全部岩性段、厚度、上下接触关系和钻孔柱序列。',
    'Branch B：Neural Field / Implicit Geological Field —— 连续表达界面、岩性概率、成矿概率和 SDF。',
    'Branch C：Sparse / Adaptive ASPNN —— 保留三维空间上下文、各向异性学习和体素可视化能力。',
    'Fusion：GeologicalGNNWR / Attention Fusion —— 融合段级、连续场和体素先验，输出段级预测、二维远景图、三维靶体和厚度守恒诊断。'
])
p = doc.add_paragraph('短期可落地版本：')
p.runs[0].bold = True
add_bullets(doc, [
    '保留现有 ASPNN；',
    '增加 target_grid_raw / target_grid_train 分离；',
    '禁止 one-hot、target、厚度通道普通高斯平滑；',
    '加入 IntervalConsistencyLoss + ThicknessIntegralLoss；',
    '新增 IntervalGraphGNN 并行分支；',
    '二维/三维图同时输出厚度守恒误差图、段覆盖率图和薄层保真诊断图。'
])

# Formula/loss suggestions
doc.add_heading('八、建议新增损失函数定义', level=1)
add_table(doc, ['损失项', '形式示意', '目的'], [
    ('IntervalConsistencyLoss', 'BCE(mean(P_target[x_h,y_h,z_top:z_bottom]), target_segment)', '保证每个原始岩性段的预测与段标签一致。'),
    ('ThicknessIntegralLoss', '|Σ_z P_lith(x_h,y_h,z)·dz - measured_thickness_lith| / measured_thickness_lith', '保证预测厚度积分接近实测厚度。'),
    ('BoundaryEndpointLoss', '|z_pred_top - z_obs_top| + |z_pred_bottom - z_obs_bottom|', '约束段顶/段底界面位置。'),
    ('ContactOrderLoss', 'penalty if predicted order violates observed above/below relation', '保护地层上下接触顺序。'),
    ('NoCrossBoundarySmoothingLoss', 'penalty for high gradient leakage across observed boundary', '避免平滑跨岩性界面扩散。'),
])

# Literature references with hyperlinks
doc.add_heading('九、参考文献与来源', level=1)
refs = [
    ('Bonham-Carter, Agterberg & Wright (1990)', 'Weights of evidence modelling: a new approach to mapping mineral potential', 'https://doi.org/10.4095/128059'),
    ('de Quadros et al. (2006)', 'Mineral-Potential Mapping: A Comparison of Weights-of-Evidence and Fuzzy Methods', 'https://doi.org/10.1007/s11053-006-9010-9'),
    ('Porwal, Carranza & Hale (2006)', 'A Hybrid Fuzzy Weights-of-Evidence Model for Mineral Potential Mapping', 'https://doi.org/10.1007/s11053-006-9012-7'),
    ('Yousefi & Carranza (2015)', 'Fuzzification of continuous-value spatial evidence for mineral prospectivity mapping', 'https://doi.org/10.1016/j.cageo.2014.10.014'),
    ('Zuo (2020)', 'Geodata Science-Based Mineral Prospectivity Mapping: A Review', 'https://doi.org/10.1007/s11053-020-09700-9'),
    ('Hoggard et al. (2020)', 'Global distribution of sediment-hosted metals controlled by craton edge stability', 'https://doi.org/10.1038/s41561-020-0593-2'),
    ('Li et al. (2014)', 'Metallogeny in response to lithospheric thinning and craton destruction', 'https://doi.org/10.1016/j.oregeorev.2012.10.008'),
    ('GeoINR 1.0 (2023)', 'An implicit neural network approach to three-dimensional geological modelling', 'https://doi.org/10.5194/gmd-16-6987-2023'),
    ('Bi & Wu (2021)', 'Implicit structural modeling of geological structures with deep learning', 'https://doi.org/10.1190/segam2021-3583427.1'),
    ('Li et al. (2022)', '3D geological implicit modeling method of regular voxel splitting based on layered interpolation data', 'https://doi.org/10.1038/s41598-022-17231-x'),
    ('von Harten et al. (2021)', 'Informed Local Smoothing in 3D Implicit Geological Modeling', 'https://doi.org/10.3390/min11111281'),
    ('Variational Gaussian Processes (2023)', 'Variational Gaussian processes for implicit geological modeling', 'https://doi.org/10.1016/j.cageo.2023.105323'),
    ('Liu, Zhang & Yin (2026)', 'Kriging-informed graph stochastic neural network for stratigraphic delineation considering spatial variability', 'https://doi.org/10.1007/s11440-026-03111-5'),
    ('Li, Zhang & He (2026)', 'A Generalized Borehole Autoregressive Neural Network for 3D Geological Modeling', 'https://doi.org/10.3390/a19020128'),
    ('Minkowski CNN (2019)', '4D Spatio-Temporal ConvNets: Minkowski Convolutional Neural Networks', 'https://arxiv.org/abs/1904.08755'),
    ('SPVNAS (2020)', 'Searching Efficient 3D Architectures with Sparse Point-Voxel Convolution', 'https://arxiv.org/abs/2007.16100'),
    ('PointNet++ (2017)', 'Deep Hierarchical Feature Learning on Point Sets in a Metric Space', 'https://arxiv.org/abs/1706.02413'),
    ('Graph-Voxel Joint CNN (2020)', 'A Graph-Voxel Joint Convolution Neural Network for ALS Point Cloud Segmentation', 'https://doi.org/10.1109/access.2020.3013293'),
    ('Automated Lithology Segmentation (2025)', 'Automated Lithology Segmentation of 3D Point Clouds from Highwalls Using Deep Learning', 'https://doi.org/10.3390/rs17233835'),
    ('IMMC-Geo (2026)', 'Probabilistic geological body modeling of point cloud based on IMMC-Geo and application', 'https://doi.org/10.1016/j.enggeo.2026.108603'),
    ('Exactly conservative PINNs (2025)', 'Exactly conservative physics-informed neural networks and deep operator networks for dynamical systems', 'https://doi.org/10.1016/j.neunet.2024.106826'),
    ('Weighted loss and hard constraints PINN (2026)', 'Physics-informed neural network with weighted loss and hard constraints for hyperbolic conservation laws', 'https://doi.org/10.1038/s41598-025-34263-1'),
]
for author, title, url in refs:
    p = doc.add_paragraph(style='List Number')
    r = p.add_run(f'{author}. {title}. ')
    set_run_font(r, size=9.2, bold=True)
    r = p.add_run('URL/DOI: ')
    set_run_font(r, size=9.2)
    add_hyperlink(p, url, url)

# Final conclusion
doc.add_heading('十、最终判断', level=1)
add_bullets(doc, [
    '如果只替换为 3D U-Net/Attention U-Net，无法从根本上解决厚度破坏，因为输入体素本身已经丢失连续段边界。',
    '如果保留体素路线，Sparse Conv + Adaptive Grid 能显著改善分辨率和显存，但仍必须配合 interval/thickness 守恒损失。',
    '真正能解决“全部岩性段完整导入”的模型是 IntervalGraphGNN、Segment/Point Encoder 和 Neural Field。',
    '真正能解决“厚度不被体素破坏”的关键是：以原始岩性段/界面作为监督约束，体素只作为输出采样，而不是唯一真实表示。'
])

# Save
OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(str(OUT))
