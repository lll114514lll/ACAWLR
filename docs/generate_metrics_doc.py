#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""生成量化指标解释文档"""

from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
import os

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'ACAWLR_量化指标详解.docx')

doc = Document()

style = doc.styles['Normal']
style.font.name = '微软雅黑'
style.font.size = Pt(10.5)
style.paragraph_format.line_spacing = 1.5
style.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

for level in range(1, 5):
    hs = doc.styles[f'Heading {level}']
    hs.font.name = '微软雅黑'
    hs.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)
    hs.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

code_style = doc.styles.add_style('CodeBlock2', 1)  # paragraph style
code_style.font.name = 'Consolas'
code_style.font.size = Pt(8.5)
code_style.paragraph_format.space_before = Pt(2)
code_style.paragraph_format.space_after = Pt(2)
code_style.paragraph_format.line_spacing = 1.0

def h(text, level=1):
    hh = doc.add_heading(text, level=level)
    for r in hh.runs:
        r.font.name = '微软雅黑'
        r.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

def p(text, bold=False):
    pp = doc.add_paragraph()
    rr = pp.add_run(text)
    rr.bold = bold
    rr.font.name = '微软雅黑'
    rr.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

def code(text):
    for line in text.strip().split('\n'):
        pp = doc.add_paragraph(style='CodeBlock2')
        rr = pp.add_run(line)
        rr.font.name = 'Consolas'

def formula(name, eq, desc):
    pp = doc.add_paragraph()
    rr = pp.add_run(f'{name}: ')
    rr.bold = True
    rr.font.name = '微软雅黑'
    rr.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    rr2 = pp.add_run(f'{eq}')
    rr2.font.name = 'Consolas'
    rr2.font.size = Pt(9)
    pp2 = doc.add_paragraph()
    rr3 = pp2.add_run(f'    {desc}')
    rr3.font.size = Pt(9)
    rr3.font.name = '微软雅黑'
    rr3.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

# ============================================================
doc.add_paragraph('')
doc.add_paragraph('')
title = doc.add_heading('ACAWLR 量化评估指标详解', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = sub.add_run('各评估系数的数学定义、计算方式与地质意义')
r.font.size = Pt(12)
r.font.name = '微软雅黑'
r.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

doc.add_paragraph('')
doc.add_page_break()

# ============================================================
h('第一章 二分类指标 (Binary Classification)', 1)
p('适用于: 矿化/非矿化二分类预测。输入为预测概率 [0,1] 和真实标签 {0,1}。')

# --- AUC ---
h('1.1 AUC — Area Under the ROC Curve (ROC曲线下面积)', 2)
p('AUC 是最常用的二分类模型整体性能指标，衡量模型将随机正样本排在随机负样本前面的能力。')
formula('ROC曲线', 'FPR(t) = FP(t)/(FP(t)+TN(t)),  TPR(t) = TP(t)/(TP(t)+FN(t))',
        '横轴=假阳性率(FPR), 纵轴=真阳性率(TPR), 遍历所有可能的决策阈值 t 绘制曲线')
formula('AUC', 'AUC = ∫₀¹ TPR(FPR⁻¹(x)) dx',
        'ROC曲线下的积分面积, 值域 [0, 1]')
p('地质意义：', bold=True)
p('• AUC = 1.0: 完美分类, 模型能完全区分矿化与非矿化样本')
p('• AUC = 0.9: 优秀, 随机矿化样本有90%概率排在随机非矿化样本前面')
p('• AUC = 0.8: 良好, 模型具有实际应用价值')
p('• AUC = 0.7: 一般, 模型有一定区分能力但不够可靠')
p('• AUC = 0.5: 随机猜测, 模型没有学到任何有效信息')
p('• AUC < 0.5: 模型预测方向错误 (不如随机)')
p('')
p('实现方式: sklearn.metrics.roc_auc_score(y_true, y_pred)')

# --- F1 ---
h('1.2 F1 Score — 精确率与召回率的调和平均', 2)
p('F1 Score 是精确率(Precision)和召回率(Recall)的调和平均数，综合考量"预测的矿化点中有多少是真的"和"真实的矿化点中有多少被预测出来"。')
formula('Precision (精确率)', 'P = TP / (TP + FP)', '预测为正的样本中真正为正的比例。高精确率=模型"不乱报"')
formula('Recall (召回率)', 'R = TP / (TP + FN)', '真正的正样本中被预测出来的比例。高召回率=模型"不漏报"')
formula('F1 Score', 'F1 = 2 × P × R / (P + R) = 2TP / (2TP + FP + FN)',
        'P和R的调和平均, 对不平衡数据鲁棒。值域 [0, 1]')
p('地质意义：', bold=True)
p('• F1 同时惩罚"漏报矿化"和"误报矿化"，适合矿产勘探中两种错误代价都很高的场景')
p('• F1 ≈ 1.0: 模型在精确率和召回率上都表现优异')
p('• F1 ≈ 0.8: 模型有一定漏报或误报, 但仍可接受')
p('• F1 ≈ 0.5: 精确率和召回率失衡或都较低')
p('')
p('实现方式: sklearn.metrics.f1_score(y_true, y_pred_bin, zero_division=0)')

# --- Precision ---
h('1.3 Precision — 精确率', 2)
p('精确率衡量模型预测为"矿化"的样本中有多少是真的矿化。')
formula('Precision', 'P = TP / (TP + FP)', '分子=真正例, 分母=所有预测为正的样本')
p('地质意义：', bold=True)
p('• 高精确率 = 模型预测的矿化区域"打钻见矿率"高 → 减少无效钻探成本')
p('• 低精确率 = 模型经常把非矿化区域误报为矿化 → 浪费勘探资源')

# --- Recall ---
h('1.4 Recall — 召回率 (敏感性)', 2)
p('召回率衡量所有真实的矿化样本中有多少被模型成功识别出来。')
formula('Recall', 'R = TP / (TP + FN)', '分子=真正例, 分母=所有真实正样本')
p('地质意义：', bold=True)
p('• 高召回率 = 模型能发现绝大多数已知矿化 → 不容易漏掉矿体')
p('• 低召回率 = 模型漏掉了很多矿化段 → 矿体边界识别不完整')

# --- Accuracy ---
h('1.5 Accuracy — 准确率', 2)
formula('Accuracy', 'Acc = (TP + TN) / (TP + TN + FP + FN)', '正确预测占总样本的比例')
p('地质意义：', bold=True)
p('• 准确率在类别不平衡时(如矿化率仅5%)有误导性: 模型将所有样本预测为非矿化也可以获得95%准确率')
p('• 因此 Accuracy 通常仅作参考, 不作为主要评估指标')

# --- Confusion Matrix ---
h('1.6 Confusion Matrix — 混淆矩阵', 2)
p('混淆矩阵直观展示模型在四类预测结果上的分布：')
code('''                    预测非矿化(0)    预测矿化(1)
真实非矿化(0)        TN (真阴)        FP (假阳)
真实矿化  (1)        FN (假阴)        TP (真阳)''')
p('地质意义：', bold=True)
p('• TN (真阴): 正确排除的非矿化区域 → 不需要打钻的区域')
p('• FP (假阳/误报): 模型说含矿但实际不含矿 → 浪费的钻探')
p('• FN (假阴/漏报): 模型说不含矿但实际含矿 → 遗漏的矿体')
p('• TP (真阳): 正确识别的矿化 → 成功预测')

# --- AP ---
h('1.7 AP — Average Precision (平均精度)', 2)
formula('AP', 'AP = Σₙ (Rₙ - Rₙ₋₁) × Pₙ',
        'Precision-Recall曲线下的面积, 使用梯形积分')
p('地质意义：', bold=True)
p('• 对不平衡数据比AUC更有信息量')
p('• AP=1.0 表示完美精确率-召回率平衡')
p('')
p('实现方式: sklearn.metrics.average_precision_score(y_true, y_pred)')

# --- Threshold ---
h('1.8 Best Threshold — 最佳决策阈值', 2)
p('模型输出的是概率 [0,1], 需要选一个阈值将概率转为二分类决策 (矿化/非矿化)。')
formula('搜索方法', '遍历 t ∈ [0.05, 0.95], 步长0.01, 计算每个t的F1(t)',
        '选择使 F1(t) 最大的 t 作为最佳阈值')
p('地质意义：', bold=True)
p('• 阈值越高 → 精确率越高(只报高确信度的矿化) → 但召回率降低(漏掉低品位的矿化)')
p('• 阈值越低 → 召回率越高(少漏矿化) → 但精确率降低(增加误报)')
p('• 最佳阈值是在"不乱报"和"不漏报"之间的平衡点')

doc.add_page_break()

# ============================================================
h('第二章 回归指标 (Regression)', 1)
p('适用于: 矿体厚度预测。输入为预测厚度值(米)和真实厚度值(米)。')

# --- RMSE ---
h('2.1 RMSE — Root Mean Squared Error (均方根误差)', 2)
formula('RMSE', 'RMSE = sqrt( (1/n) × Σ (yᵢ - ŷᵢ)² )',
        '预测值与真实值偏差的平方和求平均再开根号, 单位与目标变量相同(米)')
p('地质意义：', bold=True)
p('• RMSE = 0m: 完美预测, 所有预测厚度与真实厚度完全相同')
p('• RMSE = 1m: 预测厚度平均偏差约1米, 对矿体厚度估计比较精准')
p('• RMSE = 5m: 预测厚度有较大偏差, 可能影响储量估算')
p('• RMSE越大 → 越不可靠')
p('• 对大误差敏感(平方放大) → 少数极端错误会显著拉高RMSE')

# --- R2 ---
h('2.2 R² — Coefficient of Determination (决定系数)', 2)
formula('R²', 'R² = 1 - Σ(yᵢ - ŷᵢ)² / Σ(yᵢ - ȳ)²',
        '模型解释的方差占目标变量总方差的比例')
p('地质意义：', bold=True)
p('• R² = 1.0: 完美拟合, 模型解释了100%的厚度变化')
p('• R² = 0.7: 模型解释了70%的厚度空间变异, 剩余30%由未建模因素决定')
p('• R² = 0.5: 模型解释了一半的厚度变化')
p('• R² = 0.0: 模型不比用均值猜测更好')
p('• R² < 0: 模型预测不如直接用平均值, 严重失败')

# --- MAE ---
h('2.3 MAE — Mean Absolute Error (平均绝对误差)', 2)
formula('MAE', 'MAE = (1/n) × Σ |yᵢ - ŷᵢ|',
        '预测值与真实值绝对偏差的平均值, 单位与目标变量相同(米)')
p('地质意义：', bold=True)
p('• MAE比RMSE更直观: 直接表示平均每个样本预测差了几米')
p('• MAE = 0.5m: 平均每个样本预测偏差仅0.5米')
p('• MAE对大误差不如RMSE敏感 → RMSE和MAE同时看可判断是否存在极端偏差')

doc.add_page_break()

# ============================================================
h('第三章 概率校准指标', 1)

# --- ECE ---
h('3.1 ECE — Expected Calibration Error (期望校准误差)', 2)
p('ECE 衡量模型的预测概率是否可靠。例如, 模型输出0.8的矿化概率, 是否真的意味着该点有80%的概率含矿?')
formula('计算步骤',
        '1. 将 [0,1] 均分为 n_bins 个区间 (默认10个)\n'
        '2. 每个区间内计算: acc_b = 真实正样本率, conf_b = 模型预测概率均值\n'
        '3. ECE = Σ_b (n_b/N) × |acc_b - conf_b|',
        '各区间置信度误差的加权平均, 值域 [0, 1]')
p('地质意义：', bold=True)
p('• ECE < 0.05: 预测概率很可靠, 模型"说话算话"')
p('• ECE = 0.05~0.10: 校准可接受, 但有一定概率偏差')
p('• ECE > 0.15: 模型概率不可靠, 不能直接作为矿化可能性的估计')
p('')
p('实现方式: sklearn.calibration_curve() + 自定义ECE计算')

# --- Isotonic Calibration ---
h('3.2 Isotonic Calibration — 保序回归校准', 2)
p('当模型概率校准不佳时(ECE高), 可用Isotonic Regression对预测概率进行后处理校准。')
formula('原理', '学习单调非递减函数 f: [0,1]→[0,1], 使得 f(p) 的ECE最小化',
        '保序回归保持预测的排序不变, 仅调整概率绝对值')
p('校准后的预测概率更接近真实频率, 可用于矿化风险评估中的概率解释。')

doc.add_page_break()

# ============================================================
h('第四章 Shapley值解释指标', 1)

# --- Shapley Value ---
h('4.1 Shapley Value (Shapley值)', 2)
p('Shapley值源于博弈论, 用于解释每个特征对单个预测的贡献。在ACAWLR中, Shapley值在概率空间中计算。')
formula('定义', 'φₖ = Σ_{S⊆N\\{k\}} [|S|!(|N|-|S|-1)!/|N|!] × [f(S∪{k}) - f(S)]',
        '特征k对预测的边际贡献在所有可能特征子集上的加权平均')
p('快速近似 (实际使用):', bold=True)
formula('φₖ_ACAWLR', 'φₖ = σ(z) - σ(z - wₖ × xₖ)',
        '移除特征k前后sigmoid概率的变化, z=logit, wₖ=空间权重')
p('地质意义：', bold=True)
p('• φₖ > 0: 该特征在当前样本中"推高"了矿化概率 → 有利矿化因素')
p('• φₖ < 0: 该特征在当前样本中"压低"了矿化概率 → 不利矿化因素')
p('• |φₖ| 越大: 该特征对预测的影响越大')
p('• base_value: 所有特征=0时的基准预测概率 (仅空间位置的先验矿化倾向)')

# --- Global Importance ---
h('4.2 Global Feature Importance (全局特征重要性)', 2)
formula('Importance', 'Iₖ = (1/N) × Σᵢ |φₖ⁽ⁱ⁾|', '所有样本的Shapley值绝对值均值')
p('地质意义：', bold=True)
p('• 排序反映各特征对模型预测的全局影响程度')
p('• 仅矿化样本的重要性 (mineralization_importance): 仅计算target=1样本, 更聚焦于"矿化受什么控制"')

doc.add_page_break()

# ============================================================
h('第五章 Top 20% 分析指标', 1)
p('Top 20% 分析是矿产勘探中非常实用的指标, 模拟"有限预算下优先勘探最有前景区域"的现实场景。')

formula('top20_threshold', 'thresh₂₀ = percentile(y_pred, 80)', '预测概率的80分位数, 即最高的20%样本的阈值')
formula('top20_pos_rate', 'pos_rate = mean(y_true[y_pred ≥ thresh₂₀])',
        'top20%高前景区域中真实矿化样本的比例 → 如果去这些地方打钻的"命中率"')
formula('top20_recall', 'recall = sum(y_true[y_pred ≥ thresh₂₀]) / sum(y_true)',
        'top20%区域捕获了多少比例的已知矿化 → "仅勘探20%区域能发现多少矿"')
p('地质意义：', bold=True)
p('• 如果 top20_pos_rate 远高于全局矿化率, 说明模型有效: 高前景区域确实更可能含矿')
p('• 如果 top20_recall > 0.8: 仅勘探20%区域就能捕获>80%的矿化 → 节省80%勘探成本')
p('• 两者结合可评估模型的"勘探效率": 在有限预算下的找矿能力')

doc.add_page_break()

# ============================================================
h('第六章 厚度图量化指标 (Colorbar计算)', 1)
p('岩性厚度图和矿体前景图的颜色条(Colorbar)数值是自动计算的, 以下是计算逻辑详解。')

h('6.1 厚度图 Colorbar vmax 计算', 2)
p('适用图表: lith_mudstone_reduced_thick_idw.png, lith_sandstone_thick_idw.png, lith_siltstone_thick_idw.png, lith_ore_thick_idw.png')
code('''# 步骤1: 提取真实厚度 (米)
subset['thickness'] = abs(seg_to - seg_from)         # 每段岩性厚度
grouped = subset.groupby(['x','y'])['thickness'].sum() # 同坐标累加
values = grouped['thickness'].values                  # 累计厚度 (米)

# 步骤2: IDW插值 → 规则网格
grid = IDW_interpolate(points, values, grid_x, grid_y, power=2.0, radius=x_span/4)
grid = np.nan_to_num(grid, nan=0.0)

# 步骤3: 自适应高斯平滑
adapt_sigma = max(1.0, min(3.5, 200.0 / max(grid_nx, grid_ny)))
grid = gaussian_filter(grid, sigma=adapt_sigma)

# 步骤4: 零值区域恢复为白色 (v0.5.1新增)
zero_mask = (grid <= 0)
grid[zero_mask] = 0.0   # 强制为0 → 白色

# 步骤5: 颜色条上限 = ceil_to_5(raw_max)
raw_max = np.nanmax(grid)                             # 例如: 23.2m
vmax = int(np.ceil(raw_max / 5.0) * 5)               # → 25
# ceil_to_5(23.2) = ceil(23.2/5)×5 = ceil(4.64)×5 = 25

# 步骤6: 颜色条刻度
cbar.set_ticks(np.linspace(vmin=0, vmax, 6))          # [0, 5, 10, 15, 20, 25]
cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))  # 一位小数格式''')

h('6.2 矿体不规则环形图 Colorbar 计算', 2)
p('适用图表: lith_ore_body.png')
code('''# 步骤1: 多角度椭球核混合 → 不规则环形
angles = [theta, theta+45, theta+90]
for ang in angles:
    g = ellipsoidal_density(points, sp, a_ratio=2.5, theta_deg=ang)
    g = g / g.max()  # 每个角度归一化
grid = np.maximum.reduce(grids)  # 三角度取最大

# 步骤2: 归一化到 [0, 1]
grid = grid / grid.max()

# 步骤3: 换算为等效厚度 (米)
ref_thickness = median(abs(seg_to - seg_from))  # 矿化段中位厚度, 例如 3.2m
grid = grid * ref_thickness                      # 最高值 = 3.2m

# 步骤4: 平滑 + 零值恢复
grid = gaussian_filter(grid, sigma=1.5)
zero_mask = (grid <= 0); grid[zero_mask] = 0.0

# 步骤5: Colorbar
raw_max = np.nanmax(grid)     # 例如: 3.2
vmax = ceil_to_5(3.2)         # → 5
cbar.set_ticks(linspace(0, 5, 6))  # [0, 1, 2, 3, 4, 5]''')

h('6.3 岩性前景图 Colorbar 计算', 2)
p('适用图表: 各岩性的前景图 (非厚度图模式的图)')
code('''# 步骤1: 核密度估计 → 归一化
grid = gaussian_filter(IDW_grid, sigma=1.5)
grid = grid / grid.max()                             # → [0, 1]

# 步骤2: 换算为等效厚度 (米)
ref_thickness = median(abs(seg_to - seg_from))       # 参考中位厚度
grid = grid * ref_thickness                          # 概率→米

# 步骤3: Colorbar (与厚度图相同公式)
vmax = ceil_to_5(np.nanmax(grid))                    # 向上取5的倍数''')

h('6.4 0值→白色的实现原理', 2)
p('所有岩性图的自定义 Colormap 的第一个颜色均为白色 (#ffffff):')
code('''_CMAP_ORE_OXIDIZED = ['#ffffff', '#fff7bc', '#fec44f', '#d95f0e', '#993404']
# 值=0 → 索引0 → #ffffff (白色)
# 值≈vmax/4 → 索引1 → #fff7bc (浅黄)
# 值≈vmax/2 → 索引2 → #fec44f (金黄)
# 值≈3*vmax/4 → 索引3 → #d95f0e (橙色)
# 值=vmax → 索引4 → #993404 (深棕)''')
p('关键机制:', bold=True)
p('1. vmin 始终设为 0 — 确保颜色映射从0开始')
p('2. zero_mask 保护 — 高斯平滑后的非零值被恢复为真正的0')
p('3. LinearSegmentedColormap 是连续插值的 — 0和vmax之间的值在颜色之间平滑过渡')
p('4. extend="max" — 颜色条只向上扩展(max), 0以下不扩展(因为最小值就是0)')

doc.add_page_break()

# ============================================================
h('第七章 2D前景图 Colorbar 计算', 1)
p('适用图表: prospect_map_2d*.png (由 plot_2d_prospect_slice 生成)')

code('''# 情况A: values_are_meters=True (厚度模式, 直接使用米值)
thickness_map = prospect_2d                    # 已经是米值
raw_max = np.nanmax(thickness_map)             # 例如: 18.3
max_thickness = _ceil_to_5(raw_max)            # → 20
vmax = max_thickness + 5                        # → 25 (留余量)

# 情况B: values_are_meters=False (概率模式, 需要换算)
thickness_map = prospect_2d * max_thickness    # 概率×换算系数
raw_max = np.nanmax(prospect_2d)               # 例如: 0.73
max_thickness = _ceil_to_5(raw_max * 100)      # 73 → 75
vmax = max_thickness + 5                        # → 80

# Colorbar 刻度: 每5m一个
cbar.set_ticks(np.arange(0, max_thickness+5, 5))
# 例: [0, 5, 10, 15, 20, 25]

# 格式: 整数显示
cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))
cbar.set_label('矿体厚度 (m)' if values_are_meters else '等效矿体厚度 (m)')''')

doc.add_page_break()

# ============================================================
h('第八章 指标选择建议', 1)

p('矿产勘探中推荐指标组合：', bold=True)
p('')
p('1. 模型训练阶段: 主要看 AUC 和 Val Loss')
p('   • AUC ≥ 0.85 才能进入厚度回归模式')
p('   • Val Loss 下降趋势判断是否过拟合')
p('')
p('2. 模型评估阶段: F1 + AP + ECE 三件套')
p('   • AP 比 AUC 对不平衡数据更敏感')
p('   • ECE < 0.10 才能信任预测概率')
p('   • F1 在最佳阈值下评估实际分类能力')
p('')
p('3. 勘探应用阶段: Top 20% 指标 + Shapley 解释')
p('   • Top 20% 召回率衡量勘探效率')
p('   • Shapley 值解释矿化控制因素 → 指导野外勘探方向')
p('')
p('4. 厚度预测阶段: RMSE + R² + MAE')
p('   • RMSE 评估整体预测精度')
p('   • MAE 直观反映平均偏差米数')
p('   • R² 判断模型能否解释厚度空间变异')

# ============================================================
doc.save(OUTPUT_PATH)
print(f'量化指标文档已生成: {OUTPUT_PATH}')
print(f'文件大小: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB')
