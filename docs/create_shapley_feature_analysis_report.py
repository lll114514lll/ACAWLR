from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
FIGURE_ROOT = ROOT / 'figure'
OUTPUT = ROOT / 'docs' / 'ACAWLR_矿区1_矿区2_Shapley与FeatureValue分析_2026-10-21.docx'


def set_cell_shading(cell, fill):
    properties = cell._tc.get_or_add_tcPr()
    shading = properties.find(qn('w:shd'))
    if shading is None:
        shading = OxmlElement('w:shd')
        properties.append(shading)
    shading.set(qn('w:fill'), fill)


def set_cell_text(cell, text, bold=False, color=None, size=9.5):
    cell.text = ''
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(str(text))
    run.bold = bold
    run.font.name = 'Microsoft YaHei'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def style_document(document):
    styles = document.styles
    normal = styles['Normal']
    normal.font.name = 'Microsoft YaHei'
    normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)
    for style_name, size, color in (
        ('Title', 20, RGBColor(24, 50, 75)),
        ('Heading 1', 15, RGBColor(24, 50, 75)),
        ('Heading 2', 12.5, RGBColor(45, 87, 115)),
    ):
        style = styles[style_name]
        style.font.name = 'Microsoft YaHei'
        style._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
        style.font.size = Pt(size)
        style.font.color.rgb = color


def add_caption(document, text):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.italic = True
    run.font.name = 'Microsoft YaHei'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(90, 100, 110)


def add_picture(document, path, caption, width=Inches(6.6)):
    if path.exists():
        paragraph = document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.add_run().add_picture(str(path), width=width)
        add_caption(document, caption)


def add_bullet(document, text):
    paragraph = document.add_paragraph(style='List Bullet')
    paragraph.add_run(text)
    return paragraph


def add_area_table(document):
    table = document.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    headers = ['区域', '主要特征排序（按平均绝对 SHAP）', '关键 feature value—SHAP 关系', '解释状态']
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell_text(cell, header, bold=True, color=(255, 255, 255))
        set_cell_shading(cell, '18324B')
    rows = [
        ('矿区1', '砂岩类、氡气值（IDW）、灰色、灰绿色、段厚度',
         '砂岩类取值为 1 时贡献约 +0.10～+0.18；氡气值从约 5,315/5.8k 升至 9,264～10,080 时，贡献由约 −0.03～−0.06 加深至 −0.12～−0.20。',
         '砂岩类是主要正向证据；高氡气值在该区域表现为抑制性关联。'),
        ('矿区2', '砂岩类、氡气值（IDW）、氡气距离、灰色、红色/粉砂岩类',
         '砂岩类取值为 1 时贡献约 +0.01～+0.35；氡气值约 6,783.73 时贡献约 0～+0.14，约 6,838.21 时多为 +0.05～+0.30。',
         '砂岩类和较高氡气值共同推高预测；氡气距离提供第二层空间调节。'),
    ]
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            set_cell_text(cells[index], value, size=9)
            if len(table.rows) % 2 == 0:
                set_cell_shading(cells[index], 'EEF3F7')
    widths = [Inches(.65), Inches(1.85), Inches(3.0), Inches(1.8)]
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = width


def build_report():
    document = Document()
    style_document(document)
    section = document.sections[0]
    section.top_margin = Inches(.65)
    section.bottom_margin = Inches(.65)
    section.left_margin = Inches(.75)
    section.right_margin = Inches(.75)

    title = document.add_paragraph(style='Title')
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run('ACAWLR 矿区1与矿区2\nShapley Value 与 Feature Value 分析')
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run('基于 2026-10-20 生成的 tabular test-split 解释图件').italic = True

    document.add_heading('一、两个量分别表示什么', level=1)
    document.add_heading('1.1 Shapley value（特征贡献值）', level=2)
    document.add_paragraph(
        'Shapley value 用来回答“在当前样本中，某个特征把模型预测往哪个方向推了多少”。本项目图件把模型输出解释为矿化概率贡献：正值表示该特征在当前样本条件下提高预测矿化概率，负值表示降低预测矿化概率；绝对值越大，说明该特征对该样本的局部预测影响越强。summary 图中的 mean(|Shapley value|) 是跨测试样本的平均绝对贡献，用于衡量全局重要性，但它不表示因果强度，也不等于地质因素的真实控矿权重。')
    document.add_heading('1.2 Feature value（特征值）', level=2)
    document.add_paragraph(
        'Feature value 是进入模型的实际输入值。例如“砂岩类”通常是 0/1 编码的岩性类别指示变量；“氡气值（IDW）”和“氡气距离”是连续数值特征；“段厚度”反映对应岩性段或样本段的厚度。summary 图右侧的颜色表示特征值相对高低：通常红色为高值、蓝色为低值，颜色本身不是 Shapley 大小。对分类特征，红色往往代表类别存在（值接近 1），蓝色代表类别缺失（值接近 0）。')
    document.add_heading('1.3 两者如何联合判读', level=2)
    add_bullet(document, '先看 mean(|Shapley value|) 排名：判断模型总体最依赖哪些输入。')
    add_bullet(document, '再看 feature value 的颜色或 dependence 横坐标：判断高值、低值或类别出现时贡献如何变化。')
    add_bullet(document, '看 Shapley 符号：同一特征可以在不同样本中既正又负，说明存在空间异质性、非线性或与其他特征的交互。')
    add_bullet(document, '最终只能解释“模型使用了哪些输入及其方向”，不能单独证明某因素具有地质因果关系。')

    document.add_heading('二、矿区1分析', level=1)
    document.add_paragraph(
        '矿区1的全局 Shapley 排名显示，砂岩类和氡气值（IDW）明显高于其他变量，是模型判别矿化的两类主导证据。砂岩类的 dependence 图中，feature value 从 0 变为 1 后，Shapley contribution 集中在约 +0.10～+0.18，说明模型把“砂岩类出现”识别为明显的正向矿化信号；这是一种模型关联，不能直接解释为砂岩必然成矿。氡气值（IDW）则表现出相反方向：在约 5,315～5.8k 的低到中等取值下，贡献大致为 −0.03～−0.06；当取值达到约 9,264 和 10,080 时，贡献进一步降低到约 −0.12～−0.20。因此，在矿区1当前训练出的空间模型中，高氡气 IDW 与较低矿化概率相联系，且抑制作用强于低值区。灰色、灰绿色、段厚度和氡气距离的平均绝对贡献明显小于前两项，主要承担局部修正作用。该结论应结合矿区1的氡气空间分布、样本支持范围和岩性编码频率复核，不能把负 SHAP 直接等同于“氡异常不利于成矿”。')
    add_picture(document, FIGURE_ROOT / 'tabular_area1' / 'tabular_area1_test_shapley_summary.png', '图1  矿区1测试集 Shapley 全局重要性与 feature value 颜色分布')
    add_picture(document, FIGURE_ROOT / 'tabular_area1' / 'tabular_area1_test_shapley_dependence_lith_group_砂岩类.png', '图2  矿区1：砂岩类 feature value 与 Shapley contribution')
    add_picture(document, FIGURE_ROOT / 'tabular_area1' / 'tabular_area1_test_shapley_dependence_radon_value.png', '图3  矿区1：氡气值（IDW）feature value 与 Shapley contribution')

    document.add_heading('三、矿区2分析', level=1)
    document.add_paragraph(
        '矿区2同样由砂岩类和氡气值（IDW）占据前两位，但其贡献方向与矿区1不同。砂岩类取值为 1 时，Shapley contribution 约分布在 +0.01～+0.35，说明砂岩类在矿区2不仅是最重要特征，而且在多数测试样本中明显推高矿化概率；贡献幅度的离散性较大，提示其作用会受到空间位置或其他输入组合影响。氡气值（IDW）在矿区2呈正向关系：当 feature value 约为 6,783.73 时，贡献从接近 0 到约 +0.14；当取值约为 6,838.21 时，贡献主要位于 +0.05～+0.30，整体高于前一组。也就是说，矿区2模型把较高的氡气 IDW 与更高矿化概率联系起来，与矿区1的负向关系不同，反映出两个区域的空间非平稳性或样本分布差异。氡气距离排名第三，说明距离相关变量对矿区2的空间修正比矿区1更重要；灰色、红色、粉砂岩类和段厚度的贡献较小，更多表现为局部分类或边界调整。矿区2样本量和钻孔支持范围相对有限，因此“高氡气值为正向证据”应视为当前模型内的区域性关联，需要通过新增钻孔或独立孔组验证。')
    add_picture(document, FIGURE_ROOT / 'tabular_area2' / 'tabular_area2_test_shapley_summary.png', '图4  矿区2测试集 Shapley 全局重要性与 feature value 颜色分布')
    add_picture(document, FIGURE_ROOT / 'tabular_area2' / 'tabular_area2_test_shapley_dependence_lith_group_砂岩类.png', '图5  矿区2：砂岩类 feature value 与 Shapley contribution')
    add_picture(document, FIGURE_ROOT / 'tabular_area2' / 'tabular_area2_test_shapley_dependence_radon_value.png', '图6  矿区2：氡气值（IDW）feature value 与 Shapley contribution')

    document.add_heading('四、两个区域对比与解释结论', level=1)
    add_area_table(document)
    document.add_paragraph(
        '综合来看，两个区域共享“砂岩类是首要正向模型证据”的结构，但氡气值（IDW）的方向发生反转：矿区1中高氡气值对应更强的负向贡献，矿区2中较高氡气值对应更强的正向贡献。这种差异不应被简单解释为地球化学规律在两个区域相反，而应优先理解为模型在不同空间背景、钻孔控制密度、特征取值范围和类别组合下学习到了不同的区域性关联。Feature value 决定样本处于哪一类或哪一数值区间，Shapley value 则反映该实际取值在模型中产生的方向和强度；只有把二者放在同一张 dependence 图中，才能判断“高值是否推高预测”或“高值是否压低预测”。')

    document.add_heading('五、使用边界', level=1)
    add_bullet(document, '这些图件来自 `figure/tabular_area1/` 和 `figure/tabular_area2/` 的 test-split tabular/GNNWR 解释结果，不是原生三维 ASPNN 的 Shapley 分解。')
    add_bullet(document, 'Shapley 是模型内部关联解释，不是地质因果证明；高重要性也不代表该因素一定是首要控矿因素。')
    add_bullet(document, '类别特征的 feature value 需要结合编码规则理解，不能把颜色深浅直接当成物理量大小。')
    add_bullet(document, '矿区1与矿区2的氡气方向差异说明区域迁移需要重新校准，不能将一个区域的特征—贡献关系直接套用到另一个区域。')
    document.add_paragraph('资料来源：ACAWLR 当前源代码、`docs/FIGURE_ANALYSIS_GUIDE.md`、`docs/visual_shapley_explanation.md` 及两个区域的 Shapley 图件。')
    document.save(OUTPUT)
    print(OUTPUT)


if __name__ == '__main__':
    build_report()
