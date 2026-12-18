#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
生成 ACAWLR 可视化流程 Word 文档
包含所有图片的绘图流程、核心代码及代码意义解释
"""

from docx import Document
from docx.shared import Pt, Inches, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
import os

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), 'ACAWLR_可视化绘图流程详解.docx')

doc = Document()

# ============================================================
# 样式设置
# ============================================================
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

# 代码样式
code_style = doc.styles.add_style('CodeBlock', WD_STYLE_TYPE.PARAGRAPH)
code_style.font.name = 'Consolas'
code_style.font.size = Pt(8)
code_style.paragraph_format.space_before = Pt(2)
code_style.paragraph_format.space_after = Pt(2)
code_style.paragraph_format.line_spacing = 1.0
code_font = code_style.font
code_font.color.rgb = RGBColor(0x1A, 0x1A, 0x2E)

def add_heading(text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = '微软雅黑'
        run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    return h

def add_para(text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.name = '微软雅黑'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
    return p

def add_code(code_text):
    """添加代码块"""
    for line in code_text.strip().split('\n'):
        p = doc.add_paragraph(style='CodeBlock')
        run = p.add_run(line)
        run.font.name = 'Consolas'
    return p

def add_flow(steps):
    """添加流程图（文本形式）"""
    for i, (step_name, step_desc) in enumerate(steps):
        p = doc.add_paragraph()
        if i < len(steps) - 1:
            arrow = ' │\n ▼'
        else:
            arrow = ''
        run = p.add_run(f'[{i+1}] {step_name}')
        run.bold = True
        run.font.name = '微软雅黑'
        run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        run2 = p.add_run(f'\n    {step_desc}{arrow}')
        run2.font.size = Pt(9)
        run2.font.name = '微软雅黑'
        run2.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

def add_note(text):
    p = doc.add_paragraph()
    run = p.add_run(f'⚠ {text}')
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0xCC, 0x55, 0x00)
    run.font.name = '微软雅黑'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

def add_keypoint(text):
    p = doc.add_paragraph()
    run = p.add_run(f'★ {text}')
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x1A, 0x6E, 0x3C)
    run.font.name = '微软雅黑'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

# ============================================================
# 封面
# ============================================================
doc.add_paragraph('')
doc.add_paragraph('')
title = doc.add_heading('ACAWLR 可视化绘图流程详解', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.name = '微软雅黑'
    run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = subtitle.add_run('各向异性卷积注意力加权逻辑回归\n矿产前景预测模型 — 全部图表绘制流程、核心代码与意义解析')
run.font.size = Pt(12)
run.font.name = '微软雅黑'
run.element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

info = doc.add_paragraph()
info.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = info.add_run('\n\n版本: v0.5.0 | 文档生成日期: 2026年6月')
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

doc.add_page_break()

# ============================================================
# 第1章: 可视化系统总览
# ============================================================
add_heading('第一章 可视化系统总览', 1)

add_para('ACAWLR 项目的可视化系统分为 5 大类，共生成 30+ 张图表：')

add_para('一、量化评估类 (metrics_viz.py)', bold=True)
add_para('  • ROC + Precision-Recall 曲线\n'
         '  • 混淆矩阵热力图\n'
         '  • 预测概率分布直方图 + Top 20% 分析\n'
         '  • 阈值-性能分析\n'
         '  • Reliability Diagram (校准曲线) + ECE\n'
         '  • Probability Calibration (Isotonic校准)\n'
         '  • 分矿区空间性能分解')

add_para('二、前景图类 (prospect_mapper.py)', bold=True)
add_para('  • 2D 矿产前景图 + 钻孔叠加\n'
         '  • 深度切片面板\n'
         '  • 3D 前景体渲染 (多视角)\n'
         '  • 矿化体素 3D 红白渲染\n'
         '  • 空间预测 vs 真值对比\n'
         '  • 3D 钻孔轨迹对比')

add_para('三、Shapley 解释类 (shapley_viz.py)', bold=True)
add_para('  • 特征重要性全局总结图\n'
         '  • 特征 Shapley 值空间分布\n'
         '  • 单样本 Waterfall 瀑布图\n'
         '  • 特征依赖图 (Dependence Plot)')

add_para('四、岩性厚度/前景类 (lithology_mapper.py)', bold=True)
add_para('  • 泥岩/砂岩/粉砂岩/矿体厚度图 (IDW插值)\n'
         '  • 还原/氧化岩性前景图\n'
         '  • 矿体不规则环形前景图\n'
         '  • 综合岩性面板 (Dashboard)')

add_para('五、地层可视化类 (stratigraphy_viz.py)', bold=True)
add_para('  • 标高感知 3D 钻井轨迹\n'
         '  • 矿区对比分析面板\n'
         '  • 单井/多井地层柱状图')

doc.add_page_break()

# ============================================================
# 第2章: 数据加载与预处理流程
# ============================================================
add_heading('第二章 全局空间参数计算', 1)

add_heading('2.1 compute_spatial_params() — 空间参数计算', 2)

add_para('这是所有可视化图表的公共入口，所有绘图函数都依赖此函数的输出来确定：坐标系范围、网格密度、标记大小、图形尺寸。')

add_heading('绘图流程图', 3)
add_flow([
    ('输入: pd.DataFrame (含 x, y, z 列)',
     '接收钻孔采样点数据, 含空间坐标和目标标签'),
    ('坐标异常检测与修正 (5倍IQR规则)',
     '检测小数点错误: ratio=val/median, 0.05<ratio<0.2 → ×10; 5<ratio<20 → /10\n仅对 x, y 列进行, z 列不修正'),
    ('计算空间范围',
     'x_min, x_max = df["x"].min(), df["x"].max()\ny_min, y_max = df["y"].min(), df["y"].max()\nx_span = x_max - x_min  (单位: 米)'),
    ('计算网格密度 (50~100格)',
     'grid_nx = max(50, min(100, ceil(x_span / 50)))\ngrid_ny = max(50, min(100, ceil(y_span / 50)))\n目标格距50m, 限制在50~100格内'),
    ('生成网格坐标',
     'grid_x = linspace(x_min, x_max, grid_nx) — 网格中心X坐标\ngrid_y = linspace(y_min, y_max, grid_ny) — 网格中心Y坐标\ngrid_xx, grid_yy = meshgrid(grid_x, grid_y) — (ny, nx)'),
    ('计算图例参数',
     'marker_size = max(25, min(150, 12000/max(grid_nx, grid_ny)))\nfig_width = max(10, min(28, grid_nx/7))\nfig_height = max(8, min(22, grid_ny/7))'),
    ('生成Z坐标 (均值)',
     'grid_z_flat = full(grid_nx×grid_ny, (z_min+z_max)/2) — 所有网格点使用平均深度'),
    ('构建钻孔位置汇总',
     "groupby('hole_id') → x, y, z_mean, target_max, n_samples\n用于在地图上叠加显示钻孔位置和矿化状态"),
    ('返回空间参数字典',
     '包含所有计算好的网格坐标、图例参数、钻孔位置等, 供后续所有绘图函数使用'),
])

add_heading('核心代码', 3)
add_code('''
def compute_spatial_params(df, target_cell_meters=50, target_z_meters=10):
    """根据数据坐标范围计算网格和可视化参数, 自动修正坐标异常."""
    df = df.copy()
    # ── 步骤1: 坐标异常修正 (5倍IQR规则) ──
    for col in ['x', 'y']:
        col_med = df[col].median()
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            outlier = (df[col] < q1 - 5*iqr) | (df[col] > q3 + 5*iqr)
            if outlier.any():
                for idx in df.index[outlier]:
                    val = df.at[idx, col]
                    ratio = val / col_med
                    if 0.05 < ratio < 0.2:      # 少一位数字 → ×10
                        df.at[idx, col] = int(val * 10)
                    elif 5 < ratio < 20:          # 多一位数字 → /10
                        df.at[idx, col] = int(val / 10)

    # ── 步骤2: 空间范围 ──
    x_min, x_max = df['x'].min(), df['x'].max()
    y_min, y_max = df['y'].min(), df['y'].max()
    x_span, y_span = x_max - x_min, y_max - y_min

    # ── 步骤3: 网格密度 (50~100格) ──
    grid_nx = max(50, min(100, int(np.ceil(x_span / target_cell_meters))))
    grid_ny = max(50, min(100, int(np.ceil(y_span / target_cell_meters))))

    # ── 步骤4: 网格坐标 ──
    grid_x = np.linspace(x_min, x_max, grid_nx)
    grid_y = np.linspace(y_min, y_max, grid_ny)
    grid_xx, grid_yy = np.meshgrid(grid_x, grid_y)

    # ── 步骤5: 图例参数 ──
    marker_size = max(25, min(150, 12000 / max(grid_nx, grid_ny)))
    fig_width = max(10, min(28, grid_nx / 7))
    fig_height = max(8, min(22, grid_ny / 7))

    return { ... }  # 完整参数字典
''')

add_para('代码意义解析：', bold=True)
add_para('1. 坐标异常修正：UTM坐标是6~7位整数，录入时可能出现小数点错误（多一位或少一位数字），5倍IQR规则检测离群值后用比例判断修正方向。')
add_para('2. 网格密度自适应：研究区跨度可能从几百米到几公里，通过target_cell_meters(默认50m)控制网格分辨率，同时限制在50~100格内确保可读性。')
add_para('3. 标记大小 = 12000/网格密度：网格越密(格数越多) → 每个像素越小 → 标记也越小，避免散点重叠覆盖。限制在25~150像素。')
add_para('4. 图形尺寸 = 网格密度/7：每个网格约7像素宽 → 保持等比例尺时的自然尺寸。')

add_keypoint('marker_size 和 figsize 是所有后续绘图函数中标记大小和画布尺寸的来源。')

doc.add_page_break()

# ============================================================
# 第3章: 2D前景图
# ============================================================
add_heading('第三章 plot_2d_prospect_slice() — 2D矿产前景图', 1)

add_para('文件位置: visual/prospect_mapper.py')
add_para('这是整个项目中最核心、调用最频繁的可视化函数，被 run_example.py 和 voxel_prediction.py 多处调用。')

add_heading('3.1 绘图流程图', 2)
add_flow([
    ('输入参数解析',
     'grid_x(nx,), grid_y(ny,), prospect_2d(ny,nx), train_points可选, max_thickness可选, values_are_meters标记'),
    ('步骤1: 判断数据模式',
     'values_are_meters=True → thickness_map = prospect_2d (直接使用米值)\n'
     'values_are_meters=False → thickness_map = prospect_2d × max_thickness (概率×100→等效米)\n'
     'max_thickness=None时自动计算: ceil_to_5(raw_max) 或 ceil_to_5(raw_max×100)'),
    ('步骤2: 计算网格边缘坐标',
     '从网格中心(grid_x, grid_y)推算边缘:\n'
     'dx_half = (grid_x[1]-grid_x[0])/2; x_edges = linspace(x0-dx_half, xn+dx_half, nx+1)\n'
     'pcolormesh需要 nx+1 个边缘, 而 grid_x 只有 nx 个中心点'),
    ('步骤3: 绘制热力图 (pcolormesh)',
     'cmap=白→黄绿→深绿 (LinearSegmentedColormap)\n'
     'vmin=0, vmax=max_thickness+5\n'
     'shading="flat", alpha=0.9'),
    ('步骤4: 绘制等值线 (contour)',
     '默认8条均匀间隔等值线, 黑色, 线宽0.6\n'
     '标注格式: "%d m" (整数+米)\n'
     '高厚度区域(>70%max)用斜线填充标记'),
    ('步骤5: 叠加钻孔样本点 (可选)',
     '颜色: 红色=矿化(target=1), 蓝色=非矿化(target=0)\n'
     '大小=marker_size (由compute_spatial_params计算)\n'
     '标注hole_id (5号字体, 偏移4px)'),
    ('步骤6: 设置坐标轴',
     'X/Y标签: "X" / "Y"\n'
     'ticklabel_format(style="plain") — 不科学计数法\n'
     'set_aspect("equal") — 等比例尺'),
    ('步骤7: 添加颜色条 + 图例',
     '颜色条: shrink=0.85, ticks每5m一个, 标签="矿体厚度 (m)"\n'
     '图例: 红点=矿化, 蓝点=非矿化, markersize=8固定'),
    ('步骤8: 保存输出',
     'dpi=200, bbox_inches="tight"'),
])

add_heading('3.2 核心代码', 2)
add_code('''
def plot_2d_prospect_slice(grid_x, grid_y, prospect_2d,
    train_points=None, contour_levels=8, title='...',
    save_path=None, figsize=None, marker_size=None,
    max_thickness=None, values_are_meters=False):

    # ═══════════ 步骤1: 厚度模式判断 ═══════════
    if values_are_meters:
        thickness_map = prospect_2d
        if max_thickness is None:
            raw_max = np.nanmax(prospect_2d)
            max_thickness = _ceil_to_5(raw_max) if raw_max > 0 else 5
    else:
        if max_thickness is None:
            raw_max = np.nanmax(prospect_2d)
            max_thickness = _ceil_to_5(raw_max * 100)
        thickness_map = prospect_2d * max_thickness

    # ═══════════ 步骤2: 网格边缘坐标 ═══════════
    # prospect_2d 形状为 (ny, nx), pcolormesh 期望 C 形状 (nrows, ncols)
    # X边缘: ncols+1 (来自grid_x), Y边缘: nrows+1 (来自grid_y)
    dx_half = (grid_x[1] - grid_x[0]) / 2.0 if len(grid_x) >= 2 else 0.5
    dy_half = (grid_y[1] - grid_y[0]) / 2.0 if len(grid_y) >= 2 else 0.5
    x_edges = np.linspace(grid_x[0]-dx_half, grid_x[-1]+dx_half, len(grid_x)+1)
    y_edges = np.linspace(grid_y[0]-dy_half, grid_y[-1]+dy_half, len(grid_y)+1)

    # ═══════════ 步骤3: 热力图 pcolormesh ═══════════
    vmin_t = 0
    vmax_t = max_thickness + 5
    im = ax.pcolormesh(x_edges, y_edges, thickness_map,
        vmin=vmin_t, vmax=vmax_t,
        cmap=_CMAP_PROSPECT,  # 白→黄绿→深绿
        shading='flat', alpha=0.9)

    # ═══════════ 步骤4: 等值线 ═══════════
    contour = ax.contour(gx, gy, thickness_map,
        levels=contour_levels, colors='black',
        linewidths=0.6, alpha=0.7)
    ax.clabel(contour, inline=True, fontsize=7, fmt='%d m')

    # ═══════════ 步骤5: 高厚度区域突出 ═══════════
    high_level = max_thickness * 0.7
    ax.contourf(gx, gy, thickness_map,
        levels=[high_level, max_thickness],
        colors=['none'], hatches=['///'], alpha=0.3)

    # ═══════════ 步骤6: 颜色条 ═══════════
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, extend='neither')
    cbar.solids.set_edgecolor("face")  # 去除颜色条白边
    cbar.set_ticks(np.arange(0, max_thickness + 5, 5))  # 每5m一个刻度
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%d'))

    # ═══════════ 步骤7: 坐标轴格式 ═══════════
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.ticklabel_format(style='plain', axis='both', useOffset=False)
    ax.set_aspect('equal')

    # ═══════════ 步骤8: 保存 ═══════════
    fig.savefig(save_path, dpi=200, bbox_inches='tight')
''')

add_heading('3.3 代码意义解析', 2)

add_para('1. 网格边缘 vs 中心坐标问题：', bold=True)
add_para('grid_x 和 grid_y 是网格中心坐标（每个格子中心点的坐标），共 nx 个。但 pcolormesh 函数需要的是网格边缘坐标（格子边界的坐标），需要 nx+1 个。因此需要从中心坐标向外各扩展半个格距来生成边缘坐标。这是 Matplotlib pcolormesh 的一个常见陷阱。')

add_para('2. values_are_meters 标记：', bold=True)
add_para('当 values_are_meters=True 时，prospect_2d 中的值已经是真实的米值（如厚度图中的数据），直接使用。\n'
         '当 values_are_meters=False 时，prospect_2d 是概率值[0,1]，需要乘以 max_thickness 换算为"等效米"。\n'
         'max_thickness 的默认计算: ceil_to_5(max_prob × 100)，例如 max_prob=0.73 → max_thickness=75m。')

add_para('3. _ceil_to_5() 函数：', bold=True)
add_para('将数值向上取整到 5 的整数倍。20.1→25, 25→25, 26→30。目的是让颜色条刻度为整齐的 5m 间隔。')

add_para('4. 颜色条白边去除：', bold=True)
add_para('cbar.solids.set_edgecolor("face") — 将颜色条每个色块的边缘颜色设为与填充色一致，消除默认的白边/灰边。')

add_para('5. ticklabel_format(style="plain")：', bold=True)
add_para('UTM坐标是6~7位整数，Matplotlib默认可能用科学计数法显示（如 3.845e+6）。设置 style="plain" 强制显示完整整数。')

doc.add_page_break()

# ============================================================
# 第4章: 量化评估图
# ============================================================
add_heading('第四章 量化评估图表 (metrics_viz.py)', 1)
add_para('文件位置: visual/metrics_viz.py')
add_para('核心入口函数: plot_all_quantitative() — 一键生成 7 张评估图。')

# 4.1 ROC+PR
add_heading('4.1 ROC + Precision-Recall 曲线', 2)

add_heading('绘图流程图', 3)
add_flow([
    ('输入: y_true (N,) 真实标签, y_pred (N,) 预测概率',
     '类型: ndarray, 值域 y_true∈{0,1}, y_pred∈[0,1]'),
    ('左图: ROC 曲线',
     'sklearn.metrics.roc_curve() → fpr, tpr\nsklearn.metrics.auc() → roc_auc\nplot(fpr, tpr) 蓝色线 + AUC标注\nplot([0,1],[0,1]) 黑色虚线 = 随机基线'),
    ('右图: PR 曲线 (对不平衡数据更有信息量)',
     'sklearn.precision_recall_curve() → precision, recall\naverage_precision_score() → AP\nplot(recall, precision) 红色线\naxhline(baseline=正样本比例) = 随机基线'),
    ('坐标轴设置',
     'X/Y范围[-0.02, 1.02] — 留2%边距\ngrid(alpha=0.3) — 浅灰色网格'),
    ('保存: dpi=150, figsize=(14, 5.5)',
     '两图并排, 宽14英寸×高5.5英寸'),
])

add_keypoint('PR曲线对不平衡数据（如矿化率<30%）比ROC更有参考价值。')

# 4.2 混淆矩阵
add_heading('4.2 混淆矩阵热力图', 2)
add_flow([
    ('二值化预测: y_pred >= threshold → 0/1', '默认threshold=0.5, 也可使用 compute_best_threshold() 搜索最佳阈值'),
    ('sklearn.confusion_matrix() → [[TN, FP], [FN, TP]]', '2×2矩阵, YlOrRd配色'),
    ('标注数值: 白色(深色背景) / 黑色(浅色背景)', '自动判断: cm[i,j] > cm.max()/2 → 白色文字 → 深色格子\n否则 → 黑色文字 → 浅色格子'),
    ('标题下方显示 Accuracy', 'ax.set_xlabel("Predicted Label | Accuracy={:.4f}")'),
])

# 4.3 预测分布
add_heading('4.3 预测概率分布 + Top 20% 分析', 2)
add_flow([
    ('左图: 按正/负样本分色的直方图',
     'bins=linspace(0,1,41) — 40个区间\n蓝色=非矿化, 红色=矿化, alpha=0.6半透明\n标记: 0.5阈值线(黑虚) + top20%阈值线(绿实) + 绿色填充区'),
    ('右图: 累积分布 + 统计标注',
     'sorted预测值 → CDF曲线\n标注: 高前景(>0.7)占比, top20%的正样本率和召回率\n文本框: 小麦色=高前景, 浅绿色=top20%'),
    ('Top 20% 分析',
     'top20_thresh = percentile(y_pred, 80) — 80分位数\n'
     'top20_pos_rate = y_true[top20_mask].mean() — top20%中矿化比例\n'
     'top20_recall = sum(y_true[top20_mask]) / sum(y_true) — 召回率'),
])

# 4.4 阈值分析
add_heading('4.4 阈值-性能分析', 2)
add_flow([
    ('扫描50个阈值: linspace(0.05, 0.95, 50)', '每个阈值计算 F1, Precision, Recall, Accuracy'),
    ('4条曲线绘制', 'F1=蓝色实线, Precision=绿色实线, Recall=红色实线, Accuracy=黑色虚线'),
    ('标记最优F1阈值', 'argmax(f1_scores) → best_t, 蓝色竖虚线 + 文本框标注'),
])

add_keypoint('最优F1阈值是后续混淆矩阵和Shapley分析中二值化的参考值。')

# 4.5 Reliability Diagram
add_heading('4.5 Reliability Diagram (校准曲线)', 2)
add_flow([
    ('sklearn.calibration_curve(n_bins=10)', '将[0,1]均分10箱, 每箱计算: 预测概率均值 vs 真实正样本率'),
    ('左图: 校准曲线 + ECE', '对角线=完美校准\ndot连线=实际校准, 每点标注n=样本数\nECE = Σ(n_bin/N × |acc_bin - conf_bin|)'),
    ('右图: 分箱样本量柱状图', '绿色→红色渐变: 正样本率高→绿, 低→红'),
    ('理想情况', '曲线贴近对角线, ECE ≈ 0.00~0.05'),
])

# 4.6 Probability Calibration
add_heading('4.6 Probability Calibration (Isotonic校准)', 2)
add_code('''
# Isotonic 保序回归校准
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip')
y_calibrated = iso.fit_transform(y_pred, y_true)

# 对比校准前后:
# 左图: 校准前(红色) vs 校准后(蓝色) Reliability曲线
# 右图: 校准前后概率分布直方图叠加
# ECE: 校准前 → 校准后, 期望下降
''')

doc.add_page_break()

# ============================================================
# 第5章: 岩性厚度图/前景图
# ============================================================
add_heading('第五章 岩性厚度图/前景图 (lithology_mapper.py)', 1)
add_para('文件位置: visual/lithology_mapper.py')
add_para('核心函数: draw_lithology_thickness(), draw_lithology_prospectivity(), draw_ore_body()')

add_heading('5.1 draw_lithology_thickness() — 岩性厚度图', 2)

add_heading('绘图流程图', 3)
add_flow([
    ('步骤1: 按岩性/氧化类型筛选数据',
     'filter_lithology(df, grains, oxidation) → 筛选后的 subset\n'
     '如: filter_lithology(df, MUDSTONE_GRAINS, "reduced") → 还原泥岩样本'),
    ('步骤2: 提取真实厚度值',
     "subset['thickness'] = abs(seg_to - seg_from)  → 每段厚度(米)\n"
     "groupby(['x','y'])['thickness'].sum()  → 同坐标累加厚度\n"
     'points(xy坐标), values(累计厚度, 米)'),
    ('步骤3: IDW 反距离加权插值',
     'cKDTree + power=2.0 + 搜索半径=x_span/4\n'
     'w = 1/distance²; grid = Σ(w×value)/Σ(w)'),
    ('步骤4: 自适应高斯平滑',
     'adapt_sigma = max(1.0, min(3.5, 200/max(nx,ny)))\n'
     'gaussian_filter(grid, sigma=adapt_sigma)'),
    ('步骤5: 泥岩/粉砂岩椭球形状叠加 (可选)',
     '_estimate_structure_direction() → 主轴方向\n'
     '_ellipsoidal_density() → 椭球核密度\n'
     'grid = thickness_grid × ellipsoidal_density'),
    ('步骤6: 统一渲染 _render_lithology_map()',
     'pcolormesh(shading="gouraud") + contour(18层密集等值线)\n'
     'vmin=0, vmax=ceil_to_5(raw_max)\n'
     'colorbar: 6个均匀刻度, 格式%.1f'),
])

add_heading('5.2 颜色映射规则', 2)
add_para('三种 colormap，根据氧化类型自动选择：')
add_code('''
# 矿体/氧化 (白→黄→橙→棕)
_CMAP_ORE_OXIDIZED = ['#ffffff', '#fff7bc', '#fec44f', '#d95f0e', '#993404']

# 还原 (白→浅绿→蓝)
_CMAP_REDUCED = ['#ffffff', '#e0f3db', '#a8ddb5', '#43a2ca', '#0868ac']

# 默认 (白→黄绿→绿)
_CMAP_DEFAULT = ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443']
''')

add_heading('5.3 draw_ore_body() — 矿体不规则环形前景图', 2)

add_heading('绘图流程图', 3)
add_flow([
    ('步骤1: 筛选矿化样本',
     "ore_samples = df[df['target'] == 1]"),
    ('步骤2: 估算构造方向',
     '_estimate_structure_direction() — 密度场加权PCA → 主轴角度theta'),
    ('步骤3: 多角度椭球核混合 → 不规则环形',
     'angles = [theta, theta+45°, theta+90°]\n'
     '每个角度: _ellipsoidal_density(a_ratio=2.5) → 归一化\n'
     'grid = max(grids) — 三个密度场的逐像素最大值'),
    ('步骤4: 归一化 + 厚度换算',
     'grid /= grid.max() → [0,1]\n'
     'ref_thickness = median(abs(seg_to-seg_from)) — 矿化段中位厚度\n'
     'grid *= ref_thickness — 换算为等效米'),
    ('步骤5: 渲染 (独特配色)',
     'pcolormesh(shading="gouraud") + contour(18层, darkred等值线)\n'
     'colorbar标签: "矿体厚度 (m)"'),
])

add_heading('5.4 _ellipsoidal_density() — 椭球核密度估计', 2)
add_para('这是泥岩/粉砂岩/矿体前景图的核心算法。')
add_code('''
def _ellipsoidal_density(points, sp, a_ratio=2.0, theta_deg=30):
    # ── 带宽: Scott规则 ──
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=min(5, len(points)))
    bandwidth = np.median(dists[:, -1]) * 2.0
    bandwidth = max(bandwidth, sp['x_span'] / 40)

    # ── 椭球协方差矩阵 ──
    theta = np.radians(theta_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cov_xx = (bandwidth*a_ratio*cos_t)**2 + (bandwidth*sin_t)**2
    cov_yy = (bandwidth*cos_t)**2 + (bandwidth*a_ratio*sin_t)**2
    cov_xy = (bandwidth**2 * (a_ratio**2 - 1)) * sin_t * cos_t
    det = cov_xx * cov_yy - cov_xy**2

    # ── 马氏距离核 ──
    for each sample point (px, py):
        dx = xi - px  # (nx,) X偏移
        dy = yi - py  # (ny,) Y偏移
        mahal = (cov_yy*dx² - 2*cov_xy*dx*dy + cov_xx*dy²) / det
        grid += exp(-0.5 * mahal)  # 高斯核
    return grid
''')

add_para('代码意义解析：', bold=True)
add_para('1. 带宽：用 Scott 规则（5个最近邻的中位距离×2）自适应估计。最小值限制为 x_span/40 避免过小。')
add_para('2. 椭球形状：通过 a_ratio（长轴/短轴比）控制椭球拉伸程度。a_ratio=2.0 意味着长轴是短轴的2倍。')
add_para('3. 马氏距离：椭球高斯核 = exp(-0.5 × 马氏距离)，协方差矩阵的特征向量和特征值决定了椭球的方向和拉伸。')
add_para('4. 方向角度theta：来源于 _estimate_structure_direction() 的密度场加权PCA。')

doc.add_page_break()

# ============================================================
# 第6章: Shapley可视化
# ============================================================
add_heading('第六章 Shapley 值可视化 (shapley_viz.py)', 1)
add_para('文件位置: visual/shapley_viz.py')

add_heading('6.1 Shapley 值计算流程', 2)
add_flow([
    ('输入: ACAWLR_Tabular 已训练模型, X特征矩阵, spatial_coords',
     'compute_acawlr_shapley_fast() — 快速近似版(实际使用)'),
    ('步骤1: 前向传播获取空间权重和预测值',
     'weights_all = spatial_weight_net(spatial_coords) → (n, p+1)\n'
     'feature_weights = weights_all[:, :p] — 每个特征的空间权重 w_k\n'
     'bias = weights_all[:, p] — 截距\n'
     'logits = model(X, spatial) — 完整logit'),
    ('步骤2: 计算每个特征的logit贡献',
     'contributions = feature_weights × X — (n, p)\n'
     '每个特征k对logit的独立贡献 = w_k(x,y,z) × x_k'),
    ('步骤3: 精确Shapley值 (逐一移除特征)',
     '对每个特征k:\n'
     '  logit_without_k = logits - contributions[:,k]\n'
     '  prob_without_k = sigmoid(logit_without_k)\n'
     '  shap_values[:,k] = prob_full - prob_without_k'),
    ('步骤4: 归一化到总和=预测-基准',
     'ratio = (probs - base_probs) / shap_values.sum(axis=1)\n'
     'shap_values *= ratio'),
    ('输出',
     'shap_values: (n, p) 概率空间中的Shapley值, 正值=推高, 负值=压低\n'
     'base_values: (n,) 所有特征=0时的基准预测概率'),
])

add_heading('6.2 plot_shapley_summary() — 重要性摘要图', 2)
add_flow([
    ('左图: 矿化特异性特征重要性',
     'importance = |shap_values[mask==1]|.mean(axis=0) — 仅矿化样本\n'
     '水平条形图, 颜色=重要性值(RdYlGn配色)'),
    ('右图: Beeswarm 散点分布',
     '每个特征一行, 散点X=Shapley值, 颜色=归一化特征值(RdBu_r)\n'
     '蓝色=低特征值, 红色=高特征值 → 可看出特征值高低与Shapley正负的关系'),
    ('特征名过滤和翻译',
     '_HIDDEN_NAMES: 隐藏 dist_to_mineralization 等冗余特征\n'
     '_STRIP_PREFIXES: lith_color_红色→红色, lith_grain_粗砂岩→粗砂岩\n'
     '_FEATURE_NAME_CN: depth_norm→深度(归一化)'),
])

add_heading('6.3 plot_shapley_spatial() — 空间分布图', 2)
add_flow([
    ('左图: Shapley值空间分布',
     "scatter(x, y, c=shap_values, cmap='RdBu_r')\n"
     'vmin=-|vals|.max(), vmax=|vals|.max() — 对称配色(以0为中心)\n'
     '颜色条标签: "Shapley value (灰色=0)"'),
    ('右图: 特征值空间分布',
     "scatter(x, y, c=feature_values, cmap='viridis')\n"
     '用于对比: 特征值高/低的地方是否对应Shapley值高/低'),
    ('坐标轴格式',
     'ticklabel_format(style="plain") — 完整整数显示\n'
     'FormatStrFormatter("%d") — 强制整数\n'
     'set_aspect("equal") — 等比例尺'),
])

add_heading('6.4 plot_shapley_waterfall() — 瀑布图', 2)
add_flow([
    ('从 base_value (基准预测) 开始',
     '灰色条 = 基准预测概率 (所有特征=0时)'),
    ('逐个特征叠加贡献',
     '红色条(+值) = 该特征推高预测\n'
     '蓝色条(-值) = 该特征压低预测\n'
     '每行标注: Shapley值 + (特征原始值)'),
    ('最终预测 = 基准 + Σ所有特征贡献',
     '黑色条 = 最终预测概率'),
    ('图尺寸自适应特征数',
     'figsize=(10, 4 + n_features × 0.25) — 特征越多图越高'),
])

doc.add_page_break()

# ============================================================
# 第7章: 3D体渲染
# ============================================================
add_heading('第七章 3D体渲染 (prospect_mapper.py)', 1)

add_heading('7.1 plot_3d_prospect_volume() — 3D前景体', 2)

add_heading('绘图流程图', 3)
add_flow([
    ('步骤1: 下采样 (减少渲染点数)',
     'vol_ds = prospect_3d[::step, ::step, ::step] — 默认step=2, 8倍减少'),
    ('步骤2: 坐标转换 (体素索引→实测坐标)',
     '如果有 voxel_meta:\n'
     '  ix = clip(xx[mask]×step, 0, len(x_coords)-1)\n'
     '  x_valid = x_coords[ix] — 真实米坐标\n'
     '如果无 voxel_meta: x_valid = xx[mask] × step — 体素索引'),
    ('步骤3: 体素散点渲染',
     'scatter(x_valid, y_valid, z_valid, c=probs, cmap=红白渐变色)\n'
     'vmin=threshold(0.3), vmax=1.0\n'
     's=10×step (体素越大点越大), alpha=0.3 (半透明)'),
    ('步骤4: 高前景等值面 (>0.7)',
     '_plot_isosurface_fast() — 面元近似\n'
     '检查每个2×2×2立方体的8个顶点, 有穿越等值面的→添加面元\n'
     '红色面, alpha=0.4'),
    ('步骤5: 多视角控制',
     "top(elev=90,azim=0): XY俯视, 隐藏Z轴标签\n"
     "front(elev=0,azim=-90): XZ正视, 隐藏Y轴\n"
     "side(elev=0,azim=0): YZ侧视, 隐藏X轴"),
    ('步骤6: Z轴反转 + 视角设置',
     'ax.invert_zaxis() — 地表在上, 深处在下\n'
     'ax.view_init(elev, azim) — 设定观察角度'),
])

add_heading('7.2 plot_mineralized_voxel_3d() — 矿化体素红白渲染', 2)
add_flow([
    ('二值化: vol > threshold → 1(含矿) / 0(无矿)', 'threshold默认0.5'),
    ('无矿体素 = 白色散点', "scatter(c='white', alpha=0.15, s=2×step, edgecolors='lightgray')"),
    ('含矿体素 = 红色散点', "scatter(c='red', alpha=0.7, s=15×step, edgecolors='darkred')"),
    ('标题显示含矿比例', '含矿=n_ore/n_total = {:.2f}%'),
    ('和7.1共用的特性', '坐标转换(voxel_meta)、Z轴反转、视角设置完全相同'),
])

doc.add_page_break()

# ============================================================
# 第8章: 空间对比图 + 3D钻孔对比
# ============================================================
add_heading('第八章 空间对比 + 3D钻孔对比 (prospect_mapper.py)', 1)

add_heading('8.1 plot_spatial_comparison() — 真值 vs 预测空间对比', 2)
add_flow([
    ('三列并排: figsize=(18, 5.5)',
     '左: 真实矿化分布 (coolwarm, vmin=0, vmax=1)\n'
     '中: 预测成矿前景 (RdYlGn, vmin=0, vmax=1)\n'
     '右: 预测误差 = 预测-真实 (RdBu_r, vmin=-1, vmax=1)'),
    ('散点大小: s=12, 无边缘', '数据点较多时用较小标记避免重叠'),
    ('坐标轴: 等比例尺, 完整整数', 'set_aspect("equal") + ticklabel_format(style="plain")'),
])

add_heading('8.2 plot_3d_drillhole_comparison() — 3D钻孔轨迹对比', 2)
add_flow([
    ('步骤1: 按 hole_id 分组排序 (按z)', '每个钻孔一条轨迹线'),
    ('步骤2: 绘制钻孔轨迹线', 'tab20配色, 线宽2, alpha=0.5'),
    ('步骤3: 标记已知矿化段',
     "scatter(target==1): 红色三角(^), s=40, edgecolors='black'"),
    ('步骤4: 标记预测高前景 (>0.5)',
     "scatter(prediction>0.5): 黄色圆点(o), s=25, edgecolors='black'"),
    ('步骤5: 图例 + 坐标轴',
     '红色三角=已知矿化 (markersize=10)\n'
     '黄色圆点=预测高前景 (markersize=8)\n'
     'Z轴反转 + 视角 elev=20°, azim=-45°'),
])

doc.add_page_break()

# ============================================================
# 第9章: 深度切片
# ============================================================
add_heading('第九章 plot_depth_slices() — 深度切片面板', 1)
add_para('文件位置: visual/prospect_mapper.py')

add_heading('绘图流程图', 2)
add_flow([
    ('步骤1: 等间隔选取切片深度',
     'slice_indices = linspace(0, nz-1, n_slices).astype(int) — 默认4个切片'),
    ('步骤2: 创建 n×m 子图网格',
     'ncols=min(n_slices, 4), nrows=ceil(n_slices/ncols)\nfigsize=(4×ncols, 3.5×nrows)'),
    ('步骤3: 每个切片绘制热力图',
     'pcolormesh(prospect_3d[:,:,si], cmap=白→黄绿→绿, vmin=0, vmax=1)\n'
     '叠加等值线: [0.5(黑虚线), 0.7(红实线)]'),
    ('步骤4: 标注深度',
     "标题: '深度 = {z_levels[si]} m'"),
    ('步骤5: 每个子图独立的颜色条',
     'shrink=0.85, 格式%.2f'),
    ('步骤6: 隐藏多余空子图',
     'axes[idx].set_visible(False)'),
])

doc.add_page_break()

# ============================================================
# 第10章: 地层可视化
# ============================================================
add_heading('第十章 地层可视化 (stratigraphy_viz.py)', 1)
add_para('文件位置: visual/stratigraphy_viz.py')

add_heading('10.1 plot_elevation_drillholes() — 标高感知3D钻井', 2)
add_flow([
    ('使用 z_absolute (绝对高程) 而非 z (深度)',
     'z_absolute = elevation - depth\n地表高→深处低, 更符合地质直觉'),
    ('每个钻孔一条彩色轨迹线', 'tab20配色, 最多20色循环'),
    ('矿化段 = 红色三角标记', "s=40, marker='^', zorder=5 (最上层)"),
    ('图例: 钻孔≤10口时显示', '超过10口不显示图例, 避免拥挤'),
])

add_heading('10.2 plot_mining_area_comparison() — 矿区对比', 2)
add_flow([
    ('2×2面板: figsize=(12, 10)',
     '左上: AUC柱状图 (每矿区AUC值标注在柱顶)\n'
     '右上: F1柱状图\n'
     '左下: Precision/Recall双柱 (蓝色/珊瑚色)\n'
     '右下: 样本量柱状图 (灰色=总样本, 金色=正样本)'),
])

add_heading('10.3 plot_stratigraphic_column() — 单井地层柱', 2)
add_flow([
    ('岩性颜色映射: 17种岩性的固定配色', 'gold=砂岩, gray=泥岩, saddlebrown=砾岩, black=炭, ...'),
    ('矿化段 = 红色 + 斜线填充(hatch="//")', '直观区分矿化段和非矿化段'),
    ('从左到右: 柱子(.bar) + 岩性标签(.text)', 'bar宽度0.6, 标签在x=0.35处'),
    ('Y轴: 绝对高程 Z (m)', '从地下深处→地表, 标高感知'),
])

doc.add_page_break()

# ============================================================
# 第11章: 坐标系与图例统一规范
# ============================================================
add_heading('第十一章 坐标系与图例统一规范', 1)

add_heading('11.1 坐标参考系', 2)
add_para('所有图使用统一的坐标系统：')
add_code('''
X轴 (Easting):  UTM投影坐标, 6位数, 单位: 米 (如 384000~386000)
Y轴 (Northing): UTM投影坐标, 7位数, 单位: 米 (如 4231000~4233000)
Z轴 (2D图中):   网格点使用平均深度 (z_min+z_max)/2
Z轴 (3D图中):   体素模式下使用实测坐标 z_absolute (绝对高程, m)

坐标轴显示规范:
  - 2D图: ticklabel_format(style='plain', useOffset=False) — 完整整数
  - 3D图: ScalarFormatter(useOffset=False) — 同样完整显示
  - 等比例尺: ax.set_aspect('equal') — 2D图必须
  - 网格: grid(True, alpha=0.2~0.3) — 浅灰网格辅助线
''')

add_heading('11.2 网格边缘 vs 中心 (pcolormesh关键问题)', 2)
add_para('这是所有使用 pcolormesh 的绘图函数中最重要的技术细节：')
add_code('''
# 问题: grid_x 有 nx 个点 (网格中心), 但 pcolormesh 需要 nx+1 个点 (网格边缘)
# 解决: 从中心坐标向外扩展半个格距

dx_half = (grid_x[1] - grid_x[0]) / 2.0
x_edges = np.linspace(grid_x[0] - dx_half, grid_x[-1] + dx_half, len(grid_x) + 1)

# 为什么要这样?
# grid_x = [384000, 384050, 384100]  ← 3个中心点
# 每个格子的半宽 = 25m
# x_edges = [383975, 384025, 384075, 384125] ← 4个边缘点
# pcolormesh 将第i个格子涂在 edges[i] ~ edges[i+1] 之间
''')

add_heading('11.3 标记大小计算逻辑', 2)
add_code('''
marker_size = max(25, min(150, 12000 / max(grid_nx, grid_ny)))
#              ↑最小值   ↑最大值     ↑核心公式

# 例1: grid=100×100 → 12000/100 = 120 → marker_size=120
# 例2: grid=50×50   → 12000/50  = 240 → marker_size=150 (上限)
# 例3: grid=200×200 → 12000/200 = 60  → marker_size=60

# 核心思想: 网格越密 → 每个格子的像素越少 → 标记也缩小 → 避免重叠
''')

add_heading('11.4 颜色条上限计算逻辑', 2)
add_code('''
def _ceil_to_5(x):
    """向上取到5的整数倍: 20.1→25, 25→25, 26→30"""
    return int(np.ceil(x / 5.0) * 5)

# 厚度图 (values_are_meters=True):
max_thickness = _ceil_to_5(np.nanmax(thickness_map))
vmax = max_thickness + 5  # 显示余量
# 例: raw_max=23.2 → ceil→25 → vmax=30

# 概率图 (values_are_meters=False):
max_thickness = _ceil_to_5(np.nanmax(prospect_2d) * 100)
vmax = max_thickness + 5
# 例: max_prob=0.73 → 0.73×100=73 → ceil→75 → vmax=80

# 颜色条刻度: np.arange(0, max_thickness+5, 5) → [0,5,10,15,20,25]
# 格式: FormatStrFormatter('%d') → 整数显示
''')

add_heading('11.5 图形尺寸计算逻辑', 2)
add_code('''
fig_width = max(10, min(28, grid_nx / 7))
fig_height = max(8, min(22, grid_ny / 7))

# 默认 dpi=100 时, 每个网格约7像素宽
# 限制在: 宽10~28英寸, 高8~22英寸
# 确保图形不会太小(看不清)也不会太大(文件过大)
''')

add_heading('11.6 DPI 设置规范', 2)
add_code('''
# 不同图类型使用不同 DPI:
#   2D前景图/厚度图: dpi=200  (高分辨率, 需看清等值线和散点)
#   量化评估图:      dpi=150  (标准分辨率)
#   3D体渲染:        dpi=200  (3D散点需要高分辨率)
#   深度切片:        dpi=150  (小面板)
#   Shapley图:       dpi=150  (散点密集)
#   地层柱状图:      dpi=150
''')

doc.add_page_break()

# ============================================================
# 第12章: Colormap 配色方案汇总
# ============================================================
add_heading('第十二章 Colormap 配色方案汇总', 1)

add_para('以下列出项目中所有自定义 colormap 及其使用场景：')

add_code('''
# ═══════════ 前景图/厚度图 ═══════════

# 默认前景 (白→黄绿→深绿)
_CMAP_PROSPECT = ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443']
# 使用场景: plot_2d_prospect_slice() 前景图

# 默认厚度 (白→黄绿→绿)
_CMAP_DEFAULT = ['#ffffff', '#ffffcc', '#c2e699', '#78c679', '#238443']
# 使用场景: lithology_mapper 默认配色

# 矿体/氧化 (白→黄→橙→棕)
_CMAP_ORE_OXIDIZED = ['#ffffff', '#fff7bc', '#fec44f', '#d95f0e', '#993404']
# 使用场景: 矿体厚度图, 氧化色岩性图

# 还原 (白→浅绿→蓝)
_CMAP_REDUCED = ['#ffffff', '#e0f3db', '#a8ddb5', '#43a2ca', '#0868ac']
# 使用场景: 还原色岩性图 (泥岩等)

# ═══════════ 3D体渲染 ═══════════

# 红白前景 (白→浅红→红→深红→暗红)
red_white = ['#ffffff', '#ffaaaa', '#ff4444', '#cc0000', '#660000']
# 使用场景: plot_3d_prospect_volume() 3D前景体

# ═══════════ Shapley可视化 ═══════════

# 红-白-蓝 (对称于0): 'RdBu_r'
# 使用场景: Shapley空间分布, 特征值着色

# 蓝-绿-黄: 'viridis'
# 使用场景: 特征值空间分布

# ═══════════ 评估图 ═══════════

# 黄-橙-红: 'YlOrRd'
# 使用场景: 混淆矩阵热力图

# 红-蓝: 'coolwarm'
# 使用场景: 真实矿化分布

# 红-黄-绿: 'RdYlGn'
# 使用场景: 预测前景分布

# 红-白-蓝 (对称): 'RdBu_r'
# 使用场景: 预测误差分布
''')

doc.add_page_break()

# ============================================================
# 第13章: 各图表调用路径汇总
# ============================================================
add_heading('第十三章 图表调用路径汇总', 1)

add_para('以下列出 run_example.py 中所有图表的生成调用路径：')

add_code('''
run_example.py
│
├── Step 3: run_final_training_and_viz()
│   ├── 岩性面板: draw_lithology_dashboard(df, sp)
│   │   ├── 还原泥岩厚度图 (IDW)
│   │   ├── 还原泥岩前景图 (IDW)
│   │   ├── 砂岩厚度图 (IDW)
│   │   ├── 还原砂岩前景图 (IDW)
│   │   ├── 粉砂岩厚度图 (IDW)
│   │   ├── 矿体厚度图 (IDW)
│   │   └── 矿体前景图 (不规则环形)
│   │
│   ├── 量化评估: plot_all_quantitative()
│   │   ├── ROC + PR 曲线
│   │   ├── 混淆矩阵
│   │   ├── 预测分布 + Top20%
│   │   ├── 阈值分析
│   │   ├── Reliability Diagram (ECE)
│   │   ├── Spatial Performance (分矿区)
│   │   └── Probability Calibration
│   │
│   ├── 2D前景图: plot_2d_prospect_slice()
│   ├── 空间对比: plot_spatial_comparison()
│   ├── 3D钻孔对比: plot_3d_drillhole_comparison()
│   │
│   └── Shapley分析: ShapleyExplainer + plot_all_shapley()
│       ├── 摘要图 (特征重要性 + beeswarm)
│       ├── 空间分布 (top-3特征)
│       ├── 瀑布图 (top-2样本)
│       └── 依赖图 (top-2特征)
│
├── Step 1: demo_voxel_mode() → VoxelPredictionPipeline
│   ├── 3D前景体 (多视角: top/front/side)
│   ├── 矿化体素红白渲染
│   ├── 体素评价图 (ROC/PR/混淆矩阵/分布/阈值)
│   ├── 2D投影图 (Z-max + 钻孔叠加)
│   └── 深度切片 (4层)
│
└── Step 4: generate_deferred_viz()
    ├── 厚度图 (泥岩/砂岩/粉砂岩/矿体)
    ├── 矿体前景图 (不规则环形)
    └── 矿体GNNWR精化分析
        ├── 阈值-性能分析
        ├── Shapley摘要图
        ├── Shapley瀑布图 (top-3体素)
        ├── Shapley空间分布
        ├── 矿体GNNWR前景图
        └── 矿体GNNWR厚度图
''')

doc.add_page_break()

# ============================================================
# 保存
# ============================================================
doc.save(OUTPUT_PATH)
print(f'Word文档已生成: {OUTPUT_PATH}')
print(f'文件大小: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB')
