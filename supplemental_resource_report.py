"""Figures and a Word supplement for the explicitly interpretive scenarios."""
import matplotlib.pyplot as plt
import numpy as np
import shapely

from .visual.style import CMAP_ORE_PROB, apply_acawlr_style


def draw_boundary(axis, geometry, origin, **kwargs):
    from .supplemental_resource_scenarios import polygon_parts
    for polygon in polygon_parts(geometry):
        for ring in [polygon.exterior, *polygon.interiors]:
            coordinates = np.asarray(ring.coords) - origin
            axis.plot(coordinates[:, 0], coordinates[:, 1], **kwargs)


def plot_outputs(output, rows, geometries, bases, controls, fields, samples):
    from .supplemental_resource_scenarios import integrate_geometry
    apply_acawlr_style()
    figure, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    upper = geometries.get('A1_O4_full_prediction_upper_bound_p50')
    for area, axis in zip((1, 2), axes):
        own = controls[area]
        origin = own[['x', 'y']].min().to_numpy(float)
        name = f'A{area}_O{4 if area == 1 else 1}_extension_100m'
        geometry = geometries[name]
        local = samples[area]
        near = shapely.intersects_xy(geometry.buffer(50), local.x.to_numpy(), local.y.to_numpy())
        if not (area == 1 and upper is not None):
            local = local[near]
        if area == 1 and upper is not None:
            draw_boundary(axis, upper, origin, color='#7f2704', linewidth=1.1,
                          linestyle=':')
        scatter = axis.scatter(local.x - origin[0], local.y - origin[1], c=local.layer_probability,
                               cmap=CMAP_ORE_PROB, vmin=0, vmax=1, marker='s', s=38)
        draw_boundary(axis, geometry, origin, color='#d94801', linewidth=1.7)
        draw_boundary(axis, bases[area], origin, color='#4b5563', linewidth=1.2, linestyle='--')
        axis.scatter(own.x - origin[0], own.y - origin[1], marker='^', color='#111827', s=50)
        for hole in own.itertuples():
            axis.annotate(hole.hole_id_norm, (hole.x - origin[0], hole.y - origin[1]),
                          xytext=(4, 5), textcoords='offset points', fontsize=8)
        axis.set(title=f'Area{area} O{4 if area == 1 else 1}: 100 m scenario',
                 xlabel='Local X (m)', ylabel='Local Y (m)', aspect='equal')
        figure.colorbar(scatter, ax=axis, label='Own-layer raw prediction probability', shrink=.7)
    figure.suptitle('Scenario only | dashed: source/candidate boundary; orange: extension; '
                    'Area1 dotted: full prediction upper bound')
    figure.savefig(output / 'scenario_footprints.png', dpi=170)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for area, axis in zip((1, 2), axes):
        subset = rows[(rows.area == area) & rows.extension_m.notna()]
        axis.plot(subset.extension_m, subset.contained_metal_t, 'o-', color='#d94801')
        for row in subset.itertuples():
            axis.annotate(f'{row.contained_metal_t:.2f}', (row.extension_m, row.contained_metal_t),
                          xytext=(0, 6), textcoords='offset points', ha='center', fontsize=8)
        axis.margins(y=.18)
        axis.set(title=f'Area{area} supplemental body sensitivity', xlabel='Maximum lateral extension (m)',
                 ylabel='Contained metal (t; scenario only)')
        axis.grid(True)
    figure.savefig(output / 'scenario_sensitivity.png', dpi=170)
    plt.close(figure)
    figure = plt.figure(figsize=(13, 6), layout='constrained')
    for position, area in enumerate((1, 2), start=1):
        axis = figure.add_subplot(1, 2, position, projection='3d')
        name = f'A{area}_O{4 if area == 1 else 1}_extension_100m'
        _, vertices, triangles = integrate_geometry(geometries[name], fields[area], 40.)
        origin = controls[area][['x', 'y']].min().to_numpy(float)
        face = triangles[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
        axis.plot_trisurf(vertices.x - origin[0], vertices.y - origin[1], vertices.top_z_m,
                          triangles=face, color='#fc8d59', alpha=.85, linewidth=0)
        axis.plot_trisurf(vertices.x - origin[0], vertices.y - origin[1], vertices.bottom_z_m,
                          triangles=face, color='#fdd49e', alpha=.6, linewidth=0)
        axis.set(xlabel='Local X (m)', ylabel='Local Y (m)', zlabel='Elevation (m)',
                 title=f'Area{area} scenario surface | thickness not voxel fill')
        axis.set_box_aspect((1, .7, .45))
    figure.savefig(output / 'scenario_surfaces_3d.png', dpi=170)
    plt.close(figure)
    if upper is not None:
        figure = plt.figure(figsize=(7.5, 6), layout='constrained')
        axis = figure.add_subplot(projection='3d')
        _, vertices, triangles = integrate_geometry(upper, fields[1], 40.)
        origin = controls[1][['x', 'y']].min().to_numpy(float)
        face = triangles[['vertex0', 'vertex1', 'vertex2']].to_numpy(int)
        axis.plot_trisurf(vertices.x - origin[0], vertices.y - origin[1], vertices.top_z_m,
                          triangles=face, color='#fc8d59', alpha=.85, linewidth=0)
        axis.plot_trisurf(vertices.x - origin[0], vertices.y - origin[1], vertices.bottom_z_m,
                          triangles=face, color='#fdd49e', alpha=.6, linewidth=0)
        axis.scatter(controls[1].x - origin[0], controls[1].y - origin[1],
                     controls[1].top_z_m, color='#111827', marker='^', s=40)
        axis.set(xlabel='Local X (m)', ylabel='Local Y (m)', zlabel='Elevation (m)',
                 title='Area1 O4 full prediction upper bound (p>=0.5)')
        axis.set_box_aspect((1, .7, .45))
        figure.savefig(output / 'scenario_upper_bound_3d.png', dpi=170)
        plt.close(figure)


def write_word(output, rows, totals):
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt
    document = Document()
    section = document.sections[0]
    section.left_margin = section.right_margin = Cm(1.7)
    style = document.styles['Normal']
    style.font.name = 'Microsoft YaHei'
    style.font.size = Pt(10)
    style._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    document.add_heading('矿体补充情景估算：范围适度放宽', 0)
    document.add_paragraph('日期：2026年10月22日。原确认版 Area1 756.50 t、Area2 171.63 t 不覆盖。'
                           '新增 Area1 矿体4和 Area2 矿体1的解释情景，不是经济可采储量。')
    sections = [
        ('1. 数据、单位和公式',
         '读取源Excel的Sheet1、Sheet2/3、Sheet10/11以及预测voxel_predictions.xlsx；不读取NPZ。'
         '密度2100 kg/m³=2.1 t/m³，品位为源表百分数，未作U/U₃O₈换算、未计回收率。'
         '体积 V=∫(顶界−底界)dA；矿石量=2.1V；含金属量=2.1∫h(x,y)g(x,y)dA/100。'
         '采用保边界三角网积分，不使用XYZ包围盒、整颗体素体积或概率填充率。'),
        ('2. Area1 矿体4：适度放宽',
         'block11的Y坐标46665792.15→4665792.15、466038.80→4666038.80，仅作待确认修正候选。'
         '不改源Excel。修正后两个子块非自交、求并集后覆盖3口本矿体孔；顶底界和品位由这3孔插值。'
         '提供0/50/100/150 m横向扩展，100 m为展示情景，150 m作更宽松敏感性；不根据吨数倒推参数。'),
        ('3. Area2 矿体1：两孔与邻体趋势',
         '两孔厚度2.1 m和4.5 m，整个解释边界取平均3.3 m。借用矿体2五孔顶界面坡度，'
         '再用矿体1两孔顶界残差插值重新锚定；底界始终=顶界−3.3 m。'
         '品位只用矿体1两孔的距离平方反比插值，绝不借用邻体品位。'
         '原6点边界未覆盖zks2-0，因此保留原边界对照，并单列“原边界+两孔”的最小局部凸包种子。'
         '此种子是解释假设，不是全区预测凸包。固定平均厚度有意不同时吻合两孔各自厚度。'),
        ('4. Area1 full prediction upper bound',
         'All own-layer, non-padding prediction cells with probability >= 0.5 are retained, including disconnected components. '
         'This is a diagnostic upper bound only and is not added to the baseline or the 100 m scenario.',),
        ('4. 预测形态仅补足横向范围',
         '仅使用推理域内、非padding预测，取本矿体顶底界附近±5 m的最大层位概率。'
         'XY单元概率≥0.5且在规定米数缓冲内，精确裁剪单元边缘；只保留和种子有面积连通的部分，'
         '不全域凸包、不自动填洞。0.5是本情景筛选参数，不改变生产和报告冻结阈值0.6。'
         '这里的100 m展示选择尚未经独立数据验证。'),
    ]
    for heading, text in sections:
        document.add_heading(heading, 1)
        document.add_paragraph(text)
    document.add_heading('5. 分矿体情景结果', 1)
    table = document.add_table(rows=1, cols=6)
    table.style = 'Table Grid'
    headers = ['矿体/情景', '面积(m²)', '体积(m³)', '均厚(m)', '品位(%)', '含金属(t)']
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
    for row in rows.itertuples():
        if getattr(row, 'scenario_kind', '') == 'prediction_upper_bound':
            label = f'A{row.area} O{row.orebody} full prediction upper bound'
        else:
            label = f'A{row.area}矿体{row.orebody} 原边界' if np.isnan(row.extension_m) else f'A{row.area}矿体{row.orebody} +{row.extension_m:.0f}m'
        values = [label, f'{row.footprint_area_m2:,.1f}', f'{row.volume_m3:,.1f}',
                  f'{row.mean_thickness_m:.3f}', f'{row.mean_grade_pct:.6f}', f'{row.contained_metal_t:,.2f}']
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    document.add_heading('6. 与已确认基准的关系', 1)
    for row in totals.itertuples():
        document.add_paragraph(f'Area{row.area}：基准{row.baseline_metal_t:.2f} t；'
            f'新增100 m情景{row.supplemental_metal_t:.2f} t；合计情景{row.combined_scenario_metal_t:.2f} t。'
            '这是基准支持部分加新增假设部分，不是升级后的储量认证，也没有补齐其他矿体缺失边界。')
        upper_rows = rows[(rows.area == row.area) & rows.scenario_kind.eq('prediction_upper_bound')]
        if not upper_rows.empty:
            upper_row = upper_rows.iloc[0]
            document.add_paragraph(
                f'Area{row.area} ?????????{upper_row.contained_metal_t:.2f} t?'
                '???????p>=0.5????????????????100m?????')
    document.add_heading('7. 范围与不确定性', 1)
    for row in rows[rows.extension_m.eq(100)].itertuples():
        document.add_paragraph(f'{row.scenario}：X={row.x_min_m:.2f}–{row.x_max_m:.2f} m，跨度{row.x_span_m:.2f} m；'
            f'Y={row.y_min_m:.2f}–{row.y_max_m:.2f} m，跨度{row.y_span_m:.2f} m；'
            f'Z={row.z_min_m:.2f}–{row.z_max_m:.2f} m，跨度{row.z_span_m:.2f} m。'
            f'相对原边界新增面积比例{row.added_area_fraction:.1%}；孔凸包外面积比例{row.outside_control_hull_fraction:.1%}。')
    document.add_paragraph('上述比例是几何外推比例，不是置信概率；范围敏感性不是统计置信区间。'
        'Area1仅3孔、Area2仅2孔，品位外推和界面未独立验证；需确认O4坐标并增加化验与边界控制。'
        'XY范围重叠不等于三维体积重叠，各矿体应保持独立身份。')
    document.add_paragraph('特别说明：两孔的凸包是一条线，其面积为0，因此Area2“孔凸包外面积比例100%”'
        '是几何定义导致的结果，不意味着100%错误，也不是可靠性评分。Area2的100 m情景约89.5%面积'
        '在原6点边界以外，对横向假设高度敏感；不能将该情景增量描述为模型精度提升或已探明储量。'
        '借用邻体界面坡度并不证明两矿体平行，残差插值也不能替代新增观测。')
    for figure in ['scenario_footprints.png', 'scenario_sensitivity.png', 'scenario_surfaces_3d.png',
                   'scenario_upper_bound_3d.png']:
        document.add_picture(str(output / figure), width=Cm(17))
    document.add_heading('8. 计算链路留存', 1)
    document.add_paragraph('calculation_chain.xlsx保存汇总、顶底界顶点、三角形积分、源孔、坐标修正、'
        '边界环、层位预测与数值收敛；manifest.json保存参数和SHA256；recompute.py独立复核Excel积分。'
        '25 m与12.5 m三角网的对照仅用于数值收敛，不代表地质精度。')
    target = output / '矿体补充情景估算_范围适度放宽.docx'
    document.save(target)
    reopened = Document(target)
    if not reopened.tables or len(reopened.inline_shapes) != 4:
        raise ValueError('Word structural verification failed')
    return target
