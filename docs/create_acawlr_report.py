from pathlib import Path
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE

out = Path('B:/code/code/ACAWLR/docs/ACAWLR_成矿预测方式_绘图模式_文献对照_2026-07-19.docx')

def set_font(run, size=None, bold=None):
    run.font.name = 'Microsoft YaHei'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold

def set_cell_text(cell, text):
    cell.text = str(text)
    for p in cell.paragraphs:
        for r in p.runs:
            set_font(r, 9)

def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement('w:hyperlink')
    hyperlink.set(qn('r:id'), r_id)
    new_run = OxmlElement('w:r')
    rPr = OxmlElement('w:rPr')
    color = OxmlElement('w:color'); color.set(qn('w:val'), '0563C1')
    underline = OxmlElement('w:u'); underline.set(qn('w:val'), 'single')
    rPr.append(color); rPr.append(underline)
    new_run.append(rPr)
    t = OxmlElement('w:t'); t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)

def add_bullets(items):
    for item in items:
        doc.add_paragraph(item, style='List Bullet')

doc = Document()
styles = doc.styles
for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3']:
    try:
        styles[name].font.name = 'Microsoft YaHei'
        styles[name]._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    except Exception:
        pass
styles['Normal'].font.size = Pt(10.5)

title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = title.add_run('ACAWLR 成矿预测方式、绘图模式与文献对照综合说明')
set_font(r, 18, True)
sub = doc.add_paragraph('整理日期：2026-07-19｜代码位置：B:/code/code/ACAWLR｜分析方式：只读静态代码分析 + 联网文献检索')
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading('一、核心结论', level=1)
add_bullets([
    'ACAWLR 的成矿预测不是单一模型，而是“岩性段直接导入 → ASPNN 三维体素概率场 → Voxel-to-Tabular 桥接 → GeologicalGNNWR/ACAWLR_Tabular 空间变权预测 → 二维/三维找矿远景图”的多阶段管道。',
    '当前主监督目标是二元“是否矿化/成矿前景概率”：mineralized > 0 记为 target=1，否则为 0；厚度不是主标签，而是作为体素特征通道、守恒约束和图件表达对象参与。',
    '绘图体系以 Matplotlib 离屏输出为主：二维概率图采用 pcolormesh 栅格热力图；厚度/岩性图采用 pcolormesh + contour + 钻孔点；三维图采用点云、体素、Marching Cubes 等值面和钻孔分段叠加；指标图包括 ROC/PR、混淆矩阵、阈值分析、校准图等。',
    '与传统 GIS 成矿预测相比，ACAWLR 没有显式实现 Weights of Evidence 的贝叶斯权重公式，而是用 ASPNN 与 GeologicalGNNWR 学习空间非平稳权重、三维各向异性和成矿先验。'
])

doc.add_heading('二、ACAWLR 的成矿预测方式', level=1)
doc.add_heading('2.1 主流程', level=2)
p = doc.add_paragraph('主入口位于 ')
r = p.add_run('ACAWLR/run_example.py:2308-2315'); set_font(r, bold=True)
p.add_run('。启动信息明确给出流程：岩性段直接导入 → ASPNN 各向异性体素 → Voxel→Tabular 桥接 → GeologicalGNNWR 训练 → ASPNN 铀矿对比 → Shapley。')
steps = [
    ('数据加载', 'load_interval_data() 直接从 Excel 读取岩性段；每段为一个 tabular 样本，不再进行密集采样。'),
    ('标签生成', 'target = 1 表示 mineralized > 0；target = 0 表示非矿化。主流程固定为 binary 分类。'),
    ('ASPNN 体素模型', '将岩性段、岩性/氧化还原/异常距离等特征转换为三维体素网格，训练 ASPNN 输出三维成矿概率体。'),
    ('ASPNN 特征桥接', '从 ASPNN 体素场在岩性段点位或网格点采样 aspnn_aniso_*、aspnn_direction_*、aspnn_prospect。'),
    ('GeologicalGNNWR/Tabular', '用空间坐标、原始地质特征和 ASPNN 增强特征进行空间变权逻辑回归，输出点级预测和二维 prospect_map。'),
    ('结果导出', '输出 test_predictions、all_predictions、known_ore_predictions、model_metrics、prospect_grid、voxel_results 等 Excel sheet。'),
]
t = doc.add_table(rows=1, cols=2); t.style = 'Table Grid'
set_cell_text(t.rows[0].cells[0], '阶段'); set_cell_text(t.rows[0].cells[1], '说明')
for a,b in steps:
    row = t.add_row().cells; set_cell_text(row[0], a); set_cell_text(row[1], b)

doc.add_heading('2.2 ASPNN：三维体素成矿概率模型', level=2)
doc.add_paragraph('ASPNN 定义在 ACAWLR/networks.py:1085-1316。代码注释称其为 Anisotropic Spatial-Pyramid Neural Network，用于地质约束数据驱动建模。其主要部件包括：')
add_bullets(['AnisotropyEstimator：估计局部各向异性强度与方向编码。','GeologicalEncoder3D：多尺度三维地质特征编码。','ASPPDecoder：方向偏置约束下的多尺度空间金字塔解码。','Spatial coordinate encoder：为每个体素引入位置编码，避免全图共享权重。','pred_head：输出二元矿化 logits/probability。','proportion_head 与 redox_head：分别预测岩性比例和氧化还原状态。'])
doc.add_paragraph('ASPNN 输出可概括为：prospectivity = sigmoid(logits)，即 0–1 的三维体素成矿概率。')

doc.add_heading('2.3 GeologicalGNNWR：ASPNN 增强的空间变权逻辑回归', level=2)
doc.add_paragraph('GeologicalGNNWR 定义在 ACAWLR/models.py:418-546。它把 ASPNN 各向异性特征、方向偏置和 ASPNN 前景概率注入空间变权网络。代码注释中的核心关系可概括为：')
doc.add_paragraph('logit = Σ(feature_weights(x,y,z, aniso) × features) + bias + softplus(anchor_scale) × aspnn_prospect')
doc.add_paragraph('probability = sigmoid(logit)')
doc.add_paragraph('因此，ACAWLR 的最终二维预测不是简单插值，而是三维 ASPNN 先验 + 地质注意力门控 + 空间非平稳权重共同形成的成矿概率图。')

doc.add_heading('三、ACAWLR 的绘图模式', level=1)
plot_rows = [
    ('二维成矿前景图', 'visual/prospect_mapper.py:93', 'pcolormesh 色块图，vmin=0, vmax=1，alpha=0.9，可叠加钻孔点；默认 prospect_map_2d.png。'),
    ('岩性/厚度平面图', 'visual/lithology_mapper.py:1396', '统一渲染：pcolormesh + gaussian_filter 平滑 + contour 等值线 + 钻孔点 + 统一色标。'),
    ('四路径厚度图', 'visual/lithology_mapper.py', '区分 measured、conserved_total/conserved_lith、model_potential、refined_potential，避免不同“厚度”混淆。'),
    ('三维概率体/体素图', 'visual/prospect_mapper.py', '3D scatter、ax.voxels、红绿连续体素、Marching Cubes 等值面，用于高值靶体展示。'),
    ('钻孔/剖面图', 'visual/drillhole_3d_viz.py；visual/orebody_3d_viz.py', '钻孔中心线、岩性分段、矿化粗线、剖面板、二维剖面日志。'),
    ('指标图', 'visual/metrics_viz.py', 'ROC/PR、混淆矩阵、概率分布、阈值分析、可靠性图、空间性能图、概率校准图。'),
]
t = doc.add_table(rows=1, cols=3); t.style = 'Table Grid'
for i,h in enumerate(['图件类型','主要位置','模式']): set_cell_text(t.rows[0].cells[i], h)
for rowdata in plot_rows:
    row = t.add_row().cells
    for i,v in enumerate(rowdata): set_cell_text(row[i], v)

doc.add_heading('四、与传统成矿预测文献方法的对应', level=1)
doc.add_paragraph('ACAWLR 与传统 GIS 成矿远景预测共享“证据层→概率/潜势图→靶区圈定”的总体思想，但其权重学习由深度学习与空间变权模型完成，而不是显式的证据权重公式。')
terms = [
    ('evidence layer / predictor map', '岩性、氧化还原、铁染距离、氡气距离、断层距离、ASPNN 特征'),
    ('mineral occurrence label', 'target = mineralized > 0'),
    ('prospectivity map', 'prospect_map / prospect_2d'),
    ('raster grid', 'grid_x / grid_y / prospect_map'),
    ('spatial weights', 'SpatialWeightNetwork / GeologicalGNNWR feature weights'),
    ('fuzzy membership / continuous evidence', '0–1 成矿概率、aspnn_prospect'),
    ('3D prospectivity volume', 'prospect_volume / prospect_volume_raw'),
]
t = doc.add_table(rows=1, cols=2); t.style='Table Grid'
set_cell_text(t.rows[0].cells[0], '文献/GIS 术语'); set_cell_text(t.rows[0].cells[1], 'ACAWLR 对应')
for a,b in terms:
    row=t.add_row().cells; set_cell_text(row[0], a); set_cell_text(row[1], b)

doc.add_heading('五、可引用文献与方法背景', level=1)
refs = [
    ('Bonham-Carter, Agterberg & Wright (1990)', 'Weights of evidence modelling: a new approach to mapping mineral potential', '经典证据权重矿产潜力制图。', 'https://doi.org/10.4095/128059'),
    ('de Quadros et al. (2006)', 'Mineral-Potential Mapping: A Comparison of Weights-of-Evidence and Fuzzy Methods', '比较 Weights-of-Evidence 与 Fuzzy 方法。', 'https://doi.org/10.1007/s11053-006-9010-9'),
    ('Porwal, Carranza & Hale (2006)', 'A Hybrid Fuzzy Weights-of-Evidence Model for Mineral Potential Mapping', '混合模糊证据权重模型。', 'https://doi.org/10.1007/s11053-006-9012-7'),
    ('Yousefi & Carranza (2015)', 'Fuzzification of continuous-value spatial evidence for mineral prospectivity mapping', '连续空间证据的模糊化处理。', 'https://doi.org/10.1016/j.cageo.2014.10.014'),
    ('Yousefi & Carranza (2016)', 'Data-Driven Index Overlay and Boolean Logic Mineral Prospectivity Modeling in Greenfields Exploration', '数据驱动 index overlay 与 Boolean logic。', 'https://doi.org/10.1007/s11053-014-9261-9'),
    ('Zuo (2020)', 'Geodata Science-Based Mineral Prospectivity Mapping: A Review', '地学数据科学成矿远景预测综述。', 'https://doi.org/10.1007/s11053-020-09700-9'),
    ('Hoggard et al. (2020)', 'Global distribution of sediment-hosted metals controlled by craton edge stability', '沉积容矿金属分布与克拉通边缘稳定性。', 'https://doi.org/10.1038/s41561-020-0593-2'),
    ('Li et al. (2014)', 'Metallogeny in response to lithospheric thinning and craton destruction', '岩石圈减薄、克拉通破坏与华北克拉通金矿成矿。', 'https://doi.org/10.1016/j.oregeorev.2012.10.008'),
    ('Zhai & Santosh (2013)', 'Metallogeny of the North China Craton', '华北克拉通成矿作用与演化背景。', 'https://doi.org/10.1016/j.gr.2013.02.007'),
    ('Li & Santosh (2017)', 'Geodynamics of heterogeneous gold mineralization in the North China Craton', '华北克拉通金矿非均一成矿与岩石圈破坏。', 'https://doi.org/10.1016/j.gr.2017.05.007'),
    ('Yang et al. (2021)', 'Geodynamics of decratonization and related magmatism and mineralization in the North China Craton', '去克拉通化、岩浆作用与成矿作用。', 'https://doi.org/10.1007/s11430-020-9732-6'),
    ('Teng et al. (2014)', 'Moho depth, seismicity and seismogenic structure in China mainland', 'Moho 深度与中国大陆深部结构背景。', 'https://doi.org/10.1016/j.tecto.2013.11.008'),
]
for author,title_,note,url in refs:
    p = doc.add_paragraph(style='List Number')
    rr = p.add_run(f'{author}. {title_}. '); set_font(rr, bold=True)
    p.add_run(note + ' DOI: ')
    add_hyperlink(p, url, url)

doc.add_heading('六、对 ACAWLR 的方法定位', level=1)
doc.add_paragraph('ACAWLR 可以被定位为“地质约束深度学习 + 空间非平稳回归 + GIS 栅格/体素制图”的混合成矿预测框架。其优势是能在钻孔岩性段、异常距离、氧化还原、方向先验和三维空间结构之间建立非线性关系；主要风险则在于体素化、CNN 平滑、标签膨胀和 patch 训练可能破坏薄层、厚度守恒和原始岩性段边界。')

doc.add_heading('七、建议后续重点', level=1)
add_bullets([
    '把“厚度守恒”从事后评价提升为模型结构约束：例如按钻孔柱/地层柱加入 thickness integral loss、interval coverage loss。',
    '保留原始岩性段作为一等输入，不应只依赖体素栅格：可引入 interval graph、point/segment encoder 或 hybrid voxel-point 架构。',
    '对薄层和尖灭体使用 adaptive/octree 或隐式神经场，避免固定体素分辨率导致薄层丢失。',
    '二维/三维绘图应同时输出概率图、厚度守恒误差图、段覆盖率图和薄层保真图，以便判断模型是否破坏地质实体。'
])

doc.save(out)
print(out)
