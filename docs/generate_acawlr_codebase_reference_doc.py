#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""参照指定技术报告的内容组织、版式和叙述习惯生成 ACAWLR 代码库描述文档。"""

from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

REFERENCE = Path(r"B:\code\新建 Microsoft Word 文档.docx")
OUTPUT = Path(__file__).with_name("ACAWLR_代码库描述文档_参照版.docx")


def set_font(run, name="宋体", size=12, bold=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def body(doc, text, *, first_line=True):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.33) if first_line else None
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    return p


def chapter(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r, name="黑体", size=18, bold=True)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.line_spacing = 1.5
    return p


def section(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r, name="黑体", size=16, bold=True)
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    return p


def formula(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r, name="Cambria Math", size=12)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    return p


def clone_paragraph(doc, xml):
    container = doc._body._element
    container.insert(len(container) - 1, deepcopy(xml))
    return doc.paragraphs[-1]


def clear_body(doc):
    container = doc._body._element
    for child in list(container):
        if child.tag != qn("w:sectPr"):
            container.remove(child)


def add_page_number(section_obj):
    p = section_obj.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("— ")
    set_font(r, size=9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    p._p.append(field)
    r2 = p.add_run(" —")
    set_font(r2, size=9)


def build():
    if not REFERENCE.exists():
        raise FileNotFoundError(f"参考文档不存在：{REFERENCE}")

    doc = Document(REFERENCE)
    source = list(doc.paragraphs)

    # 按用户要求直接复用参考文档中的地质条件和数据提取/地质先验段落。
    geology = [deepcopy(source[i]._p) for i in range(2, 15)]
    extraction = [deepcopy(source[i]._p) for i in range(16, 30)]

    clear_body(doc)
    page = doc.sections[0]
    page.top_margin = Inches(1.0)
    page.bottom_margin = Inches(1.0)
    page.left_margin = Inches(1.25)
    page.right_margin = Inches(1.25)
    add_page_number(page)

    normal = doc.styles["Normal"]
    normal.font.name = "宋体"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)

    chapter(doc, "第六章  ACAWLR代码库及AI赋能铀成矿预测")

    section(doc, "第一节  地质要素遴选与分布")
    for xml in geology:
        clone_paragraph(doc, xml)

    body(doc, "上述地质资料构成了ACAWLR代码库开展铀成矿预测的基础。需要说明的是，原始资料中提取的各类地质要素在当前代码中具有不同用途：钻孔分段、岩性、岩石地球化学类型、空间坐标和矿化标记用于模型训练与评价；铁染和氡气在相应工作表存在时作为辅助空间特征；Sheet7中的铀矿接受量则作为外部参考编码场使用，不参与模型参数训练。因而，地质资料的完整性与模型实际输入之间需要通过字段识别、特征筛选和模块调用关系进行对应，不能将原报告列出的所有要素都视为当前模型的直接输入。")

    section(doc, "第二节  特征提取与空间分析")
    for xml in extraction:
        clone_paragraph(doc, xml)

    body(doc, "在上述地质条件和数据提取成果基础上，当前ACAWLR主流程由run_example.py中的load_interval_data()直接读取钻孔编录Excel，不再采用历史版本中0.05 m或2 m间隔的密集采样，也不依赖预先生成的训练CSV。data_utils.py中的read_drillhole_data()负责识别钻孔编号hole_id、平面坐标x与y、孔口标高elevation、段顶深depth_from、段底深depth_to、岩石类型rock_type、矿区mining_area和矿化厚度mineralized等字段，并将每个原始岩性段作为一条基础记录。这样既保留了原始分段边界和厚度，又避免了重复采样造成的数据量膨胀。")
    body(doc, "垂向位置由孔口标高和分段深度统一计算。代码生成段顶绝对高程z_top_absolute、段底绝对高程z_bottom_absolute和段中心绝对高程z_center_absolute，并将z_absolute与兼容字段z都赋值为段中心绝对高程；随后以每个矿区最高孔口标高为reference_elevation，计算depth_ref_top、depth_ref_bottom和depth_ref_center。这里需要特别强调，load_interval_data()实际返回的空间字段名称是x、y、z，但其中z保存的是段中心绝对高程，并不是正向向下的埋深。当前代码中绝对高程、相对深度和部分体素metadata仍存在名称与语义不完全一致的情况，因此凡是涉及160—320 m有利深度、深度切片或Z向投影的解释，都必须先确认所用坐标轴的实际含义。")
    body(doc, "岩性特征首先由parse_lithology()将复合岩性名称拆分为颜色和粒度，再通过_compress_lithology()压缩为炭、碳质泥岩、粉砂岩类、砂岩类和泥岩类五个允许组。未列入允许范围的蚀变岩、花岗岩、火山岩、变质岩及无法识别记录在主数据准备阶段被过滤。颜色和岩性组分别采用drop-first one-hot编码，含“炭”或“碳质”的记录另生成lith_carbonaceous二元特征。encode_redox_color()依据氧化色和还原色集合识别岩石地球化学状态，主流程随后计算redox_index=redox_oxidized-redox_reduced，并删除两个中间指示列，最终以具有正负符号的redox_index表达氧化还原条件。")
    body(doc, "矿化标签由mineralized字段构造。代码先在同一钻孔内检查相邻矿化段的首尾深度是否连续，并在矿化厚度能够代表对应段厚的条件下合并连续矿化段，再以mineralized大于0生成二元target。target是监督学习标签而不是地质输入。铁染和氡气属于可选辅助特征：Sheet4铁染点通过最近邻距离形成空间距离量，Sheet5氡气点除最近距离外，还利用邻近点反距离加权计算radon_value。旧文档中出现的自动栅格影像提取和三维断层面模块已经不属于当前run_example.py的必经流程。")
    body(doc, "完成特征编码后，程序从数值型字段中自动识别模型特征，并排除hole_id、空间坐标、深度边界、矿区、原始文本岩性、mineralized和target等标识或监督字段。数值特征中的缺失值以本列中位数填充，布尔字段以0填充，同时通过feature_independence_report()检查特征独立性和共线性。数据集按hole_id划分，使同一钻孔的所有岩性段只能进入训练、验证或测试中的一个集合；当前默认test_ratio为0.25、valid_ratio为0.10、seed为42，并在矿区内部尽量按含矿孔分层。这种钻孔级划分比随机打散岩性段更能避免同孔信息泄漏，但验证样本不足时仍存在退化处理路径，评价时需要注明实际使用的数据集合。")
    body(doc, "三维空间表达以build_voxel_from_intervals()为主。该函数按照每个岩性段从depth_from到depth_to的跨度，将该段属性直接填入相应的Z向体素层，输出多通道地质特征体geo_features、二元矿化目标体target_grid和包含坐标、间距、有效掩膜与通道索引的voxel_meta。geo_features采用(C,D,H,W)顺序，其中C为特征通道，D为Z向层数，H为Y方向网格数，W为X方向网格数；target_grid与valid_mask均为(D,H,W)。build_voxel_from_tabular()仍保留为采样点或兼容数据路径，但不是当前无采样段直接建模的首选方式。")
    body(doc, "体素尺寸根据矿区和计算规模动态确定。矿区1以150 m×150 m平面分辨率和50 m垂向分辨率为初始值，矿区2为50 m×50 m和25 m，其余区域为100 m×100 m和20 m。当预计体素数量超过500000时，程序逐步增大空间步长，以控制显存和运算量。valid_mask用于限定钻孔邻域内具有数据支撑的区域，并参与patch候选位置筛选、预测后处理和部分守恒约束。当前实现尚未把patch内部的valid_mask逐体素带入分类损失，这意味着有效区外的填充体素仍可能影响局部BCE或Focal Loss。")
    body(doc, "体素通道按照core、derived、thickness和lith_thick四组组织。core主要保存岩性、颜色、redox和其他经过筛选的数值特征，derived保存距离或空间派生特征，lith_thick分别记录泥岩、粉砂岩和砂岩厚度。thickness组中还存在由mineralized或target派生的矿化厚度及软分级通道。该设计能够强化已知矿化段的体素表达，但也使监督标签派生信息进入ASPNN输入，构成当前代码最重要的数据独立性风险。因此，这些通道只能被描述为当前实现中的监督相关输入，不能当作未知区生产预测所需的独立地质证据。")

    section(doc, "第三节  AI找矿模型构建")
    body(doc, "传统的空间插值和全局逻辑回归通常假设控矿因素与矿化之间的关系在研究区内保持稳定，而砂岩型铀矿受沉积方向、砂体连通性、氧化还原分带、深度层位和钻孔控制程度共同影响，同一岩性在不同空间位置可能具有完全不同的成矿意义。当前ACAWLR代码库围绕这一空间非平稳性，形成了ASPNN三维体素模型、GeologicalGNNWR岩性段模型、SpatialFieldRefiner二维空间场模型和DrillholeGNNWR钻孔级模型四个相互衔接的建模层级。完整主流程不再是旧文档中单一Tabular与Voxel并列训练，而是先通过ASPNN建立三维地质认识，再将其各向异性和前景信息传递给表格与空间精化模型。")
    body(doc, "当前代码的真实调用顺序为：load_interval_data()读取和编码岩性段；demo_voxel_mode()使用build_voxel_from_intervals()构建体素并训练ASPNN；run_spatial_refinement()提取ASPNN二维场并训练SpatialFieldRefiner；augment_with_aspnn()通过VoxelToTabularBridge把三维各向异性和前景信息采样回岩性段；run_optimizer_comparison()为每个矿区选择优化器和调度器；run_final_training_and_viz()使用本区最佳组合训练GeologicalGNNWR；run_drillhole_gnnwr()建立钻孔级模型；generate_deferred_viz()生成四路径厚度图和矿体精化结果；compare_with_uranium_reference()完成Sheet7外部参考对比；最后由export_to_excel.py和run_example.py分别输出综合数据与分矿区结果。")

    body(doc, "ASPNN(Anisotropic Spatial-Pyramid Neural Network)是三维预测主模型，其输入头为geo_grid，形状为(B,C,D,H,W)，其中B为批次，C为地质通道数；可选输入包括空间坐标spatial_coords和物源方向direction_prior，二者通常为(B,3)。网络首先通过AnisotropyEstimator提取各通道加权梯度，构建六分量结构张量，并由张量的迹和Frobenius范数等不变量得到各向异性强度、结构特征、三维方向偏置和八维各向异性嵌入。与直接特征值分解相比，这种方法在空白体素和退化张量上具有更好的数值稳定性。")
    formula(doc, "p(x,y,z)=σ[l(x,y,z)]")
    body(doc, "ASPNN由以下几个相互衔接的组件构成。(1) GeologicalEncoder3D采用编码器—解码器结构和跳跃连接，以3、5、7三个尺度的各向异性卷积分别沿X、Y、Z方向提取地质变化；方向和尺度的重要性由softmax注意力自动学习。(2) ASPPDecoder设置膨胀率1、6、12、18的方向条件卷积分支和全局池化分支，使局部岩性变化、中尺度矿化连续性和区域构造背景在同一解码阶段融合。(3) spatial_coord_encoder把归一化XYZ坐标场映射为逐体素空间特征，避免整个地质体共享单一空间权重。(4) GeologicalAttentionFusion构建位置坐标、深度、矿段指示和局部特征组成的六通道空间网格，通过Geo→Spatial和Spatial→Geo双向交叉注意力实现地质特征与空间特征的相互查询，并将物源方向编码为空间注意力偏置。(5) 多个预测头在共享特征基础上分别完成矿化、岩性比例和氧化还原状态预测。")
    body(doc, "ASPNN的输出头包括pred_head、proportion_head和redox_head。pred_head输出(B,1,D,H,W)矿化logit；当return_logits=False时，代码对其应用sigmoid并得到同形状的连续概率。完整网格推理去除批次与通道维后形成prospect_volume_raw(D,H,W)，经阈值化后形成prospect_volume(D,H,W)。proportion_head输出(B,3,D,H,W)三岩性logit，对应泥岩、粉砂岩和砂岩；redox_head通过Tanh输出(B,1,D,H,W)且值域为[-1,1]。旧报告提到的var_head学生化后验方差并不存在于当前ASPNN类中，不再作为当前输出头描述。")

    body(doc, "GeologicalGNNWR是当前岩性段级最终模型。其输入头包括x_features(N,F)、spatial_coords(N,3)、aniso_encoding以及可选aspnn_prospect(N,1)。aniso_encoding来自ASPNN的八维各向异性特征和三维方向偏置，实际维度由模型构造和Bridge对齐。SpatialWeightNetwork根据空间坐标和各向异性编码生成每个特征的位置相关权重及截距，GeologicalAttentionGate再依据地质特征、各向异性和ASPNN前景调制这些权重。模型最终输出(N,1)矿化logit或sigmoid概率，其基本形式为：")
    formula(doc, "p_i=σ[Σ_k w_k(x_i,y_i,z_i)X_ik+b_i+softplus(a)P_i^ASPNN]")
    body(doc, "VoxelToTabularBridge负责ASPNN与GeologicalGNNWR之间的信息传递。它的输入为已训练体素模型、voxel_meta和任意岩性段的真实XYZ坐标，内部通过三线性插值提取aspnn_aniso_mag、八维aspnn_aniso、三维aspnn_direction和aspnn_prospect，输出增强后的DataFrame和新增特征列。ASPNN结果不存在时，主流程回退至普通ACAWLR_Tabular；该模型只接收地质特征与空间坐标，通过空间权重网络完成位置相关逻辑回归。ACAWLR_Voxel和ACAWLR_Hybrid仍作为包级兼容接口保留，但完整体素主管线实际使用ASPNN。")

    body(doc, "SpatialFieldRefiner服务于ASPNN二维场精化。其输入头为aspnn_fields(N,K)和归一化二维坐标spatial_coords(N,2)，默认场包括前景概率、泥岩比例、粉砂岩比例、砂岩比例和redox。空间权重网络为各场生成位置相关权重和偏置，模型在ASPNN前景的logit上叠加可学习残差，再经sigmoid输出(N,1)精化概率。DrillholeGNNWR则把同一钻孔的分段聚合为一行，其输入包括总层段厚度、矿化厚度、三类岩性厚度与比例、redox统计、空间坐标以及可用的ASPNN统计量，输出整孔含矿logit或概率。钻孔级输出适合评价整孔找矿响应，但不直接给出矿化层位。")

    body(doc, "为保证岩性厚度的物理一致性，conservation_layer.py建立了三层厚度守恒架构。Layer 1的输入为钻孔平面坐标、钻孔实测总厚度以及输出网格，采用IDW、Gaussian平滑和钻孔锚点修正输出T_grid(H,W)。Layer 2的输入为ASPNN proportion_head经Z向汇聚后的raw_scores(B,3,H,W)，通过椭球调制和softmax输出泥岩、粉砂岩和砂岩比例p_l(B,H,W)。Layer 3同时接收T_grid和p_l，输出各岩性厚度t_l(B,H,W)及厚度和。")
    formula(doc, "Σ_l p_l(x,y)=1，t_l(x,y)=T(x,y)p_l(x,y)，Σ_l t_l(x,y)=T(x,y)")

    body(doc, "模型训练采用分类损失与全网格地质约束分阶段优化。ASPNN局部patch阶段主要使用AdaptiveFocalLoss，它首先计算BCEWithLogitsLoss，再利用难度因子(1-p_t)^γ和动态alpha加强难分类体素。当前主路径设置γ=1.5，alpha初始值与下限为0.35、上限为1.0，并根据正负样本损失比的指数滑动平均进行更新。无守恒元数据时，训练器回退为BCEWithLogitsLoss。代码中还保留MultiTaskLoss接口，将Focal分类损失与仅在矿化体素上计算的SmoothL1厚度回归相加，但它不是当前ASPNN主管线的默认训练形式。")
    formula(doc, "L_focal=α_t(1-p_t)^γL_BCE")
    body(doc, "每个epoch的patch分类训练结束后，ACAWLR_VoxelTrainer在完整网格上执行一次守恒梯度步骤。该步骤包括：(1) L_anchor，以钻孔位置总厚度与实测总厚度的L1差异约束T场；(2) L_smooth，以Laplacian惩罚比例场的局部突变；(3) L_prop，以逐岩性L1差异监督预测比例；(4) L_KL，以目标比例为先验约束整体分布；(5) L_inflate，只惩罚泥岩和粉砂岩预测比例高于目标的部分；(6) L_ore-sand，以1减去矿化概率与砂岩比例的Pearson相关系数鼓励二者空间一致；(7) L_redox，以L1损失监督redox_head；(8) L_aniso-smooth，沿物源方向与垂直方向使用不同权重控制厚度场连续性。比例和L_sum以及重建守恒L_frac由softmax和t_l=T×p_l的构造保证接近零，当前主要作为诊断记录而不是持续提供有效梯度。")
    formula(doc, "L_cons=L_smooth+L_prop+L_KL+L_inflate+L_ore-sand+L_redox+L_aniso-smooth+0.5L_anchor")
    body(doc, "表格模型在二元模式下采用BCEWithLogitsLoss，并以pos_weight=n_neg/n_pos处理类别不平衡；启用AdaptiveFocalLoss时不再覆盖为普通带权BCE。GeologicalGNNWR还可在ASPNN前景均值大于0.01时增加预测概率与aspnn_prospect之间的MSE锚点项。SpatialFieldRefiner同样以BCEWithLogitsLoss训练。DrillholeGNNWR使用AdamW和BCEWithLogitsLoss，并以验证AUC调节学习率。由此可见，当前代码中的“损失函数”不是单一公式，而是按模型层级、数据尺度和地质约束分别配置。")

    section(doc, "第四节  模型结果评价与可解释性分析")
    body(doc, "完整训练按照明确时序执行。Step 0直接读取Excel岩性段并建立钻孔级划分；Step 1训练ASPNN体素模型；Step 1b提取ASPNN二维场并训练SpatialFieldRefiner；Step 0c通过Bridge增强表格数据；Step 2在每个矿区分别比较优化器与调度器组合；Step 3使用本区最佳组合和保存权重warm-start训练GeologicalGNNWR；Step 3b训练钻孔级GNNWR；Step 4统一生成四路径厚度图、矿体GNNWR精化和解释结果；Step 4b完成Sheet7外部对比；Step 5输出图件、CSV和Excel。该流程中的SpatialFieldRefiner、岩性段GeologicalGNNWR、钻孔级GNNWR和矿体高值体素GNNWR属于不同尺度的四种空间精化方式，不能合并描述为一个GNNWR模型。")
    body(doc, "ASPNN采用局部三维patch训练。当前主流程每个epoch抽取800个训练patch和200个验证patch，正样本中心、负样本环带和随机采样概率分别为0.30、0.50和0.20；训练patch按通道标准差注入约2%的Gaussian噪声，验证patch不加噪声。体素尺寸和patch尺度在显存不足时还会触发自动降级。Step 2支持SGD、Adam、AdamW、RMSprop、Adagrad和Adadelta六类优化器，以及MultiStep、Cosine、CosineWarmRestarts、ReduceLROnPlateau、Lambda、Step和Constant等调度器。各矿区独立比较组合，单组合最多训练40个epoch、early stop为15，并缓存最佳权重供Step 3使用。当前缓存哈希尚未完整绑定数据内容、标签状态和split，输入数据变化后应重新建立缓存。")
    body(doc, "模型预测需要区分连续概率和二值决策。ASPNN完整网格推理先生成prospect_volume_raw，即sigmoid后的连续概率体；随后扫描阈值并形成prospect_volume二值体。连续概率体用于排序、P-V曲线、二维投影、Sheet7对比和概率分布分析，二值体用于矿体范围、连通域、体素计数和混淆矩阵。当前体素训练结束后主要对训练geo_features执行predict_grid()，并用对应target_grid扫描最佳MCC阈值和汇报AUC、F1等指标，所以这些指标更接近训练网格诊断，不能直接解释为独立测试性能。验证patch参与early stopping，但验证体素构建时val_meta被丢弃，验证数据集仍使用训练metadata，这也会影响验证结果的严格性。")
    body(doc, "三维概率体转换为二维前景图时，当前主管线显式采用connected_area_weighted。程序在每个深度层以默认阈值0.5识别高值区，计算8邻域最大连通域面积，以最大连续面所在深度为锚点，并将各层的相对连续面积、距锚点深度的Gaussian邻近度和0.02最低权重组合为深度权重，默认深度尺度为80 m。最终二维图是各层连续概率的归一化加权平均，而不是简单Z-max，也不是始终固定采用160—320 m权重。只有没有有效连续面或权重异常时才回退至geological_weighted深度先验；兼容配置中的tune_from_target允许用真实target_grid调整深度权重，正式预测和导出应避免使用这种标签调权。")
    formula(doc, "P_2D(x,y)=Σ_zw(z)P(x,y,z)/Σ_zw(z)")

    body(doc, "当前厚度与矿体成果按照四条路径组织。路径1以钻孔实测厚度为基线，每矿区实际生成七类图：全部砂岩、氧化砂岩和还原砂岩采用IDW开放插值；全部泥岩、全部粉砂岩、氧化泥粉组合形成的红色泥岩和还原泥粉组合形成的暗色泥岩采用椭球核封闭表达。路径2使用ASPNN守恒结果，输出总厚度T和泥岩、粉砂岩、砂岩的t_l=T×p_l。路径3包括表格概率乘矿化段中位厚度得到的模型潜势厚度、钻孔实测矿体厚度及可用时的矿体—砂岩耦合图。路径4对ASPNN候选高值体素进行GNNWR空间重加权，输出二维精化前景和Σ(dz×prob)潜势厚度。路径3与路径4中的“潜势厚度”用于表达模型成矿强度，不等同于钻孔实测物理厚度。")
    body(doc, "高值体素阈值需要随具体调用点解释。generate_deferred_viz()调用矿体分析时使用0.85，voxel_prediction.py内部其他便捷路径仍保留0.8和0.5等默认值，三维点云显示还可能使用0.15。部分后处理从二值prospect_volume选择候选，另一些路径优先使用prospect_volume_raw。因此，文档不能继续统一写成“ASPNN概率大于0.9”，而应在每项输出旁注明来源、阈值和使用的是连续概率还是二值体。")

    body(doc, "分类评价包括ROC-AUC、PR/AP、F1、Precision、Recall、Accuracy、MCC、混淆矩阵和阈值扫描。P-V曲线以累计预测体积分数为横轴、累计矿化捕获率为纵轴，用于评价较小候选体积对已知矿化的覆盖效率。厚度与守恒诊断包括钻孔锚点误差、比例和误差、重建误差、空间平滑度、连续性、集中度和边界梯度。所有评价图和Excel结果都应同时说明使用的数据split、有效掩膜、阈值及raw或binary来源。")
    body(doc, "Shapley模块用于解释GeologicalGNNWR或高值体素预测。其输入为训练后的表格模型、特征矩阵和空间坐标，输出每个样本、每个特征的概率空间贡献以及基准概率，并生成全局重要性、单点瀑布图和空间贡献图。Shapley值表示模型内部关联贡献，不等于地质因果关系；颜色one-hot与redox_index可能具有共线性，空间坐标贡献过高可能反映位置记忆，标签派生厚度通道则会使对应贡献失去独立解释意义。")
    body(doc, "Sheet7铀矿接受量对比属于外部参考评价。X、Y和grid_code经线性插值形成200×200参考网格；模型侧优先采用ASPNN原始连续概率的connected-area二维投影，显式允许时可使用SpatialFieldRefiner结果，否则回退至Tabular prospect map。两张图先裁剪到共同XY范围，再重采样为100×100网格，并在模型值大于0.01或参考值大于0.02的像元上计算Pearson相关、Spearman秩相关、MAE和RMSE。grid_code应称为铀矿接受量/参考编码场而不是概率真值；Spearman主要衡量空间高低排序，MAE和RMSE只有在量纲和归一化方式明确一致时才具有严格误差意义。")

    body(doc, "当前代码形成了较完整的输出体系。figure/voxel/areaN保存三维体素、矿体等值面、评价图、二维投影、范围统计、深度间断和切片；figure/tabular_areaN保存表格前景、P-V和Shapley；figure/thickness保存四路径厚度成果；figure/ore_body/areaN保存高值体素、GNNWR精化和解释结果；figure/uranium保存Sheet7对比。export_to_excel.py生成acawlr_all_data.xlsx，包含钻孔岩性厚度、全局比例、ASPNN weighted与zmean投影、二维和三维矿体范围、深度间断、占据率、评价指标、守恒诊断、Sheet7参考和参数配置；run_example.py还会在results目录生成带时间戳的分矿区结果与summary文件。")

    section(doc, "第五节  当前实现边界与下一步工作")
    body(doc, "当前ACAWLR已经具备从钻孔岩性段读取、地质特征编码、三维体素构建、ASPNN概率预测、二维空间精化、GeologicalGNNWR段级预测、钻孔级预测、厚度守恒、四路径图件、Shapley解释、Sheet7外部对比到Excel导出的完整代码链。代码中仍保留ACAWLR_Voxel、ACAWLR_Hybrid、HybridProspectDataset、build_voxel_from_tabular、ASPNN别名和spatial_priors等包级API或兼容接口，它们不能仅因当前主入口未直接调用而删除。已确认无内部依赖且具有重复实现或导入即执行副作用的旧绘图、厚度统计和TIF提取脚本已从源码树移除；data_statistics.py及地区复现实验脚本继续作为显式独立工具保留。旧文档中的data_pipeline.py、build_drillhole_data.py、fault_plane.py和raster_features.py不属于现行源码链。")
    body(doc, "2026年8月复核显示，多项2026年7月审计问题已经由后续代码修复：标签派生矿化厚度仅保存在评价metadata；train/validation/test网格及meta分离；valid_mask进入patch损失；固定0.20阈值和split指标来源被记录；空验证集只从训练孔留出；优化器fingerprint包含数据内容、split和配置；Step2/Step3复用统一增强维度函数。正式投影现在拒绝隐式target_grid调权，只有显式calibration_only实验可开启；不明确垂向坐标不套用160—320 m先验；路径4和矿体精化优先使用prospect_volume_raw；best checkpoint保存产生对应validation loss的守恒更新前参数快照。")
    body(doc, "后续质量工作应集中在独立数据验证、完整训练烟雾测试、依赖锁定和兼容API的版本化退场，而不是重复修补已经由单元测试覆盖的旧问题。Sheet7和Shapley的文字解释仍应保持克制；连续raw概率用于排序和投影，二值体只用于决策展示或明确兼容回退。上述边界决定了现阶段结果适合用于方法验证、空间模式分析和候选区排序，不能直接作为资源量估算或未经验证的勘查定论。")
    body(doc, "在实际勘查应用中，应把ASPNN连续概率体、深度切片、GeologicalGNNWR段级结果、钻孔级GNNWR、四路径厚度场和Sheet7参考场进行联合判读。对多个模型共同指示、空间上连续、位于合理层位且现有钻孔控制较弱的区域，可列为优先复核对象；对远离钻孔、处于valid_mask边缘、只在单一深度层出现或主要由标签派生特征驱动的异常，应降低解释等级。验证钻孔设计还应依据三维概率体确定目标层位和穿透深度，而不是只根据二维平面高值区布孔。")
    body(doc, "下一阶段应在完成数据独立性和评价链修复后，进一步引入新增钻孔、地面伽马能谱、土壤氡气、高精度磁测、重力和水文地质资料，建立统一的字段来源与特征血缘记录。对于新矿区，可利用已训练ASPNN和GeologicalGNNWR进行迁移学习，但必须重新校准空间坐标、岩性编码、redox范围和深度轴。随着独立验证数据积累，模型才能由当前的综合解释性原型逐步转化为可复现、可比较和可持续更新的勘查辅助系统。")
    body(doc, "本代码库包入口__init__.py当前标记版本为0.9.3，而run_example.py和voxel_prediction.py中已包含v0.9.4、v0.9.5行为注释，说明版本号与功能演化尚未完全同步。本章依据的是当前源代码实际行为而不是单一版本标签。后续每次模型输入、输出头、损失组合、投影方法或数据split发生变化时，都应同步更新本文档，确保技术报告中的模型描述、运行结果和代码实现保持一致。")

    # 文末只保留与参考技术报告相近的简短来源说明，不再增加接口式附录或表格。
    p = doc.add_paragraph(style="Caption")
    r = p.add_run("本章依据当前ACAWLR源代码、2026年7月静态审计及指定参考技术报告整理")
    set_font(r, size=10)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.line_spacing = 1.5

    doc.save(OUTPUT)
    print(f"已生成：{OUTPUT}")


if __name__ == "__main__":
    build()
