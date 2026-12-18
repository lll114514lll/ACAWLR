from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE

BASE = Path('B:/code/code/ACAWLR/docs/ACAWLR_成矿预测_绘图模式_体素问题与新模型路线_2026-07-19.docx')
OUT = Path('B:/code/code/ACAWLR/docs/ACAWLR_成矿预测_绘图模式_体素问题_新模型与GNNWR对接_2026-07-19.docx')


def set_run_font(run, size=None, bold=None, italic=None):
    run.font.name = 'Microsoft YaHei'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_text(cell, text, bold=False, size=8.3):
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


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True, size=8.7)
        if widths:
            table.rows[0].cells[i].width = Inches(widths[i])
    for rowdata in rows:
        row = table.add_row().cells
        for i, val in enumerate(rowdata):
            set_cell_text(row[i], val, size=8.1)
            if widths:
                row[i].width = Inches(widths[i])
    return table


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style='List Bullet')
        r = p.add_run(item)
        set_run_font(r, size=10)


def add_numbered_ref(doc, author, title, url):
    p = doc.add_paragraph(style='List Number')
    r = p.add_run(f'{author}. {title}. ')
    set_run_font(r, size=9.2, bold=True)
    r = p.add_run('URL/DOI: ')
    set_run_font(r, size=9.2)
    add_hyperlink(p, url, url)


doc = Document(BASE)

# Add page break before appended section
p = doc.add_paragraph()
r = p.add_run('\n')
set_run_font(r)

# Section 11
h = doc.add_heading('十一、哪些新模型能够对接 ACAWLR 的 GNNWR 模块', level=1)
doc.add_paragraph('本节在前述模型路线基础上，专门评估其与 ACAWLR 现有 GeologicalGNNWR / GNNWR 模块的接口兼容性、工程改造难度和优先级。核心判断是：只要外部模型能够在任意岩性段点位或规则网格点 (x,y,z) 上输出“成矿先验概率 + 结构/方向/上下文编码”，就可以通过现有 AugmentedTabularDataset 与 GeologicalGNNWR 对接。')

# 11.1 current interface
doc.add_heading('11.1 当前 GNNWR 对接接口', level=2)
add_bullets(doc, [
    'GeologicalGNNWR.forward() 位于 ACAWLR/models.py:499-546，输入为 x_features、spatial_coords、aniso_encoding、aspnn_prospect。',
    'AugmentedTabularDataset 位于 ACAWLR/datasets.py:362-500，当前期望 DataFrame 含 aspnn_prospect、aspnn_aniso_0..、aspnn_direction_0.. 等增强列。',
    'VoxelToTabularBridge 位于 ACAWLR/voxel_prediction.py:1268-1343，通过 sample_aniso_at_points() 和 sample_prospect_at_points() 从 ASPNN 体素场采样增强特征。',
    'ACAWLR_TabularTrainer._split_geological_features() 位于 ACAWLR/utils.py:423-442，默认将增强特征矩阵第一列当作 aspnn_prospect，其余列当作 aniso_encoding。',
    '因此，新模型短期最安全的接法是继续输出兼容字段名：aspnn_prospect、aspnn_aniso_0..k、aspnn_direction_0..2；中期可重构为通用 prior_prospect / prior_context / prior_direction 字段。'
])

add_table(doc, ['GNNWR 所需输入', '当前字段/对象', '新模型需要提供什么', '说明'], [
    ('成矿先验概率', 'aspnn_prospect', 'model_prospect 或 prior_prospect，范围 0–1', '作为 GeologicalGNNWR bias anchor，并可参与 anchor loss。'),
    ('结构/各向异性编码', 'aspnn_aniso_0..7、aspnn_aniso_mag', '模型中间 embedding、局部结构编码、地层上下文编码', '拼接到 spatial_coords 后进入 SpatialWeightNetwork。'),
    ('方向编码', 'aspnn_direction_0..2', '物源方向、构造方向、SDF 梯度方向、图边方向编码', '调制空间权重和 GeologicalAttentionGate。'),
    ('点位查询能力', 'sample_*_at_points(points, area_key)', '任意 (x,y,z) 查询或 KNN/插值查询', '训练段点位与规则网格预测都需要。'),
    ('Tabular 写回能力', 'build_tabular_dataset(df, area_key, spatial_columns)', '把模型输出写回 DataFrame 增强列', '保持与 AugmentedTabularDataset 兼容。'),
])

# 11.2 feasibility table
doc.add_heading('11.2 各模型对接 GNNWR 的可行性评分', level=2)
add_table(doc, ['模型路线', '能否对接 GNNWR', '对接方式', '厚度保真', '岩性段完整导入', '工程难度', '综合推荐'], [
    ('IntervalGraphGNN / 岩性段图网络', '很适合', '每个岩性段为图节点；输出段级 graph_prospect + graph_embedding + graph_direction，再写入 aspnn_* 兼容列。', '高', '最高', '中', '最高'),
    ('Neural Field / GeoINR / SDF', '很适合', 'Fθ(x,y,z) 任意点 query，输出 continuous prospect + hidden embedding + SDF/gradient direction。', '最高', '高', '中高', '最高'),
    ('Segment / Point Encoder', '适合', '岩性段 token 或点云编码，输出 segment_prospect + segment_embedding，再 KNN/attention 到网格点。', '高', '高', '中', '高'),
    ('SparseASPNN / SparseUNet', '适合', '替代 dense ASPNN，仍通过 SparseVoxelBridge 采样 prospect volume 和 encoder feature field。', '中', '中', '中高', '中高'),
    ('Adaptive / Octree Voxel Field', '适合但接口要改', 'query 点定位 leaf cell 或 KNN 聚合 adaptive cells，输出 prior/context。', '中高', '中', '高', '中高'),
    ('3D U-Net / Attention U-Net', '可接但不优先', '输出体素概率场与中间特征场，再按现有 bridge 采样。', '低-中', '低', '中', '中'),
    ('PINN / 守恒损失', '不是独立 bridge', '作为 IntervalGraphGNN、Neural Field 或 SparseASPNN 的训练约束。', '高', '中', '低-中', '必须加入'),
], widths=[1.25, 1.0, 2.5, 0.65, 0.75, 0.65, 0.75])

# IntervalGraph details
doc.add_heading('11.3 第一优先级：IntervalGraphGNN → GeologicalGNNWR', level=2)
add_bullets(doc, [
    '可行性最高。ACAWLR 的原始输入本来就是岩性段表，GNNWR 当前也是段级 tabular 输入，因此二者数据粒度天然一致。',
    '每个岩性段作为图节点，可完整保留 depth_from、depth_to、z_top、z_bottom、thickness、lithology、redox、mineralized 等字段。',
    '图边可包括：同孔上下相邻段、空间近邻段、同岩性近邻、物源方向边、断层/构造方向边。',
    '模型输出 graph_prospect、graph_embedding、graph_direction，写回 DataFrame 为 aspnn_prospect、aspnn_aniso_*、aspnn_direction_* 后即可进入现有 GeologicalGNNWR。',
    '它最能解决“全部岩性段完整导入”问题，因为每个岩性段都是一个节点，不会被体素 dz 吞掉。'
])
add_table(doc, ['接口项', '推荐实现'], [
    ('Dataset', 'IntervalGraphDataset：从原始 interval_df 构造节点、边和节点属性。'),
    ('Model', 'IntervalGraphEncoder / GeologicalIntervalGNN：输出 node_embedding 与 node_prospect。'),
    ('Bridge', 'IntervalGraphBridge：为训练段直接按 segment_id 写回增强列；为规则网格使用 KNN/attention 聚合邻近段 embedding。'),
    ('对 GNNWR 字段', 'aspnn_prospect = graph_prospect；aspnn_aniso_0..k = graph_embedding；aspnn_direction_0..2 = graph_direction。'),
    ('风险', '网格点预测需要从段节点泛化到空间 query，可先用 KNN/RBF，再升级为 decoder。'),
])

# Neural Field details
doc.add_heading('11.4 第一优先级：Neural Field / GeoINR → GeologicalGNNWR', level=2)
add_bullets(doc, [
    '可行性很高。Neural Field 本质是可查询连续函数 Fθ(x,y,z)，与 GNNWR 需要 sample_prospect_at_points / sample_aniso_at_points 的接口天然兼容。',
    '它可以直接以岩性段端点和段内点作为约束训练，避免固定体素 dz 导致的厚度量化。',
    '可输出连续 prospectivity、hidden feature embedding，以及由 SDF 梯度或地层标量场梯度推导的 direction encoding。',
    '相比 IntervalGraphGNN，它更适合生成规则二维网格和三维连续靶体；缺点是训练和损失设计更复杂。'
])
add_table(doc, ['接口项', '推荐实现'], [
    ('Dataset', 'NeuralFieldSamples：段内点、段端点、界面点、负样本点、方向/产状约束点。'),
    ('Model', 'Fθ(x,y,z, area_embedding) → prospect, lithology_logits, sdf/interface_scalar, hidden_embedding。'),
    ('Bridge', 'NeuralFieldBridge.sample_prospect_at_points(points) 与 sample_aniso_at_points(points)。'),
    ('方向编码', '使用 SDF 梯度、界面法向、物源方向或 hidden layer projection 输出 direction_0..2。'),
    ('对 GNNWR 字段', 'aspnn_prospect = neural_field_prospect；aspnn_aniso_* = hidden_embedding；aspnn_direction_* = gradient/direction。'),
])

# Segment/Point details
doc.add_heading('11.5 第二优先级：Segment / Point Encoder → GeologicalGNNWR', level=2)
add_bullets(doc, [
    'Segment / Point Encoder 可视为 IntervalGraphGNN 的轻量版：不显式建复杂地层图，先把每个岩性段编码为 token。',
    '段 token 包含 x、y、z_top、z_bottom、z_mid、thickness、lithology、redox、异常距离等。',
    '它能完整保留岩性段属性，但上下接触关系、物源方向和同层关联需要通过位置编码或 attention 学习，解释性弱于图网络。',
    '适合做原型验证：先输出 segment_embedding 接 GNNWR，再决定是否升级为 IntervalGraphGNN。'
])

# Sparse/Adaptive details
doc.add_heading('11.6 第三优先级：SparseASPNN / Adaptive Voxel → GeologicalGNNWR', level=2)
add_bullets(doc, [
    'SparseASPNN 与 Adaptive Voxel 都能对接 GNNWR，但它们本质仍是体素/网格场，只是比 dense ASPNN 更高效或更细。',
    'SparseASPNN 的对接方式与现有 ASPNN 几乎一致：输出 prospect volume 与 encoder feature field，再由 bridge 按点采样。',
    'Adaptive/Octree Voxel 需要替换当前 RegularGridInterpolator，因为自适应网格不是规则 (z,y,x) 网格。',
    '二者能改善显存和分辨率，但不能单独保证厚度守恒，必须配合 interval/thickness loss。'
])

# proposed common bridge interface
doc.add_heading('11.7 建议统一抽象：GeologicalPriorBridge', level=2)
doc.add_paragraph('建议不要为每个新模型单独改 GNNWR，而是把它们都封装成 GeologicalPriorBridge。短期可继续输出 aspnn_* 字段以兼容现有代码；中期再将 ASPNN 专有命名改为通用 prior/context 命名。')
code = doc.add_paragraph()
run = code.add_run("""
class GeologicalPriorBridge:
    def build_tabular_dataset(self, df, area_key, spatial_columns):
        # return df_aug, added_cols
        ...

    def sample_prospect_at_points(self, spatial_coords_utm, area_key):
        # return (N,) probability in [0, 1]
        ...

    def sample_context_at_points(self, spatial_coords_utm, area_key):
        # return dict: prior_context_0..k or aspnn_aniso_0..k
        ...

    def sample_direction_at_points(self, spatial_coords_utm, area_key):
        # return dict: prior_direction_0..2 or aspnn_direction_0..2
        ...
""")
set_run_font(run, size=8.5)
add_table(doc, ['Bridge 实现', '背后模型', 'GNNWR 接入方式'], [
    ('ASPNNBridge', '现有 dense ASPNN', '保持当前 VoxelToTabularBridge 逻辑。'),
    ('IntervalGraphBridge', 'IntervalGraphGNN', '段级直接写回；网格点 KNN/attention 聚合。'),
    ('NeuralFieldBridge', 'GeoINR / Neural Field', '任意点 MLP query。'),
    ('PointSegmentBridge', 'PointNet++ / Segment Transformer', '段 token embedding；网格点邻域聚合。'),
    ('SparseVoxelBridge', 'SparseASPNN / SparseUNet', '稀疏体素特征转规则/近邻采样。'),
    ('AdaptiveVoxelBridge', 'Octree / adaptive grid', '定位 leaf cell 或 KNN adaptive cells。'),
])

# Feasibility checks
doc.add_heading('11.8 可行性检测结论', level=2)
add_table(doc, ['检测维度', '结论'], [
    ('接口兼容性', 'GeologicalGNNWR 只依赖 x_features、spatial_coords、aniso_encoding、aspnn_prospect；外部模型不必是 ASPNN，只要提供点位可采样 prior 与 encoding 即可。'),
    ('代码改造量', '最小改造是新模型输出 aspnn_* 兼容列，复用 AugmentedTabularDataset 和 GeologicalGNNWR；中期再抽象 GeologicalPriorBridge。'),
    ('厚度问题', 'IntervalGraphGNN 与 Neural Field 最能从表示层解决厚度破坏；Sparse/Adaptive 只能缓解。'),
    ('岩性段完整导入', 'IntervalGraphGNN 最强，因为每个段都是节点；Segment Encoder 次之；Neural Field 可用段端点/段内点约束保真。'),
    ('二维/三维预测图', 'Neural Field 和 Sparse/Adaptive Voxel 最适合任意点/网格查询；IntervalGraphGNN 需要 KNN/decoder 投影到网格。'),
    ('优先落地', 'P0：IntervalGraphGNN bridge；P1：NeuralFieldBridge；P2：SparseASPNN + interval/thickness loss。'),
])

# Update references add GNNWR related
h = doc.add_heading('11.9 本节新增参考来源', level=2)
for author, title, url in [
    ('Study on Geographically Attribute Neural Network Weighted Regression (2022)', 'GNNWR / geographically attribute neural network weighted regression 相关研究', 'https://doi.org/10.1109/icgmrs55602.2022.9849396'),
    ('GeoINR 1.0 (2023)', 'An implicit neural network approach to three-dimensional geological modelling', 'https://doi.org/10.5194/gmd-16-6987-2023'),
    ('Kriging-informed graph stochastic neural network (2026)', 'Stratigraphic delineation considering spatial variability', 'https://doi.org/10.1007/s11440-026-03111-5'),
    ('A Generalized Borehole Autoregressive Neural Network (2026)', '3D Geological Modeling from borehole data', 'https://doi.org/10.3390/a19020128'),
    ('Minkowski Convolutional Neural Networks (2019)', 'Sparse convolution / MinkowskiEngine foundation', 'https://arxiv.org/abs/1904.08755'),
    ('PointNet++ (2017)', 'Deep hierarchical feature learning on point sets', 'https://arxiv.org/abs/1706.02413'),
]:
    add_numbered_ref(doc, author, title, url)

# Final appended conclusion
doc.add_heading('11.10 对接 GNNWR 的最终推荐', level=2)
add_bullets(doc, [
    '第一梯队：IntervalGraphGNN 与 Neural Field。前者最适合完整导入岩性段，后者最适合连续空间查询和厚度保真。',
    '第二梯队：Segment/Point Encoder 与 SparseASPNN。前者可作为图网络轻量版，后者适合保留现有 ASPNN/体素绘图体系。',
    '不建议单独用普通 3D U-Net / Attention U-Net 作为主方案，因为其只是体素 backbone，不能根治体素化导致的厚度破坏。',
    '最稳妥的工程路线是：先实现 IntervalGraphBridge，输出 aspnn_* 兼容列接现有 GeologicalGNNWR；再实现 NeuralFieldBridge；最后把所有 bridge 统一抽象为 GeologicalPriorBridge。'
])

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(str(OUT))
