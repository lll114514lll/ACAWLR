import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.ndimage import label

from ACAWLR.geo_modeling.voxel_grid import load_area_volume_from_excel
from ACAWLR.standalone.publish_production_thresholds import calculate_thresholds
from ACAWLR.standalone.recompute_production_resources import aligned_masks, clean_json, fingerprint
from ACAWLR.standalone.render_production_slices import threshold_body
from ACAWLR.visual.prospect_mapper import plot_depth_slices
from ACAWLR.visual.style import apply_acawlr_style
from ACAWLR.voxel_output_contract import output_domains
from ACAWLR.voxel_prediction_config import AREA_VOXEL_CONFIG, REPORT_FROZEN_THRESHOLD


def largest_component(mask):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('A matching XY plane is required')
    labels, count = label(mask, structure=np.ones((3, 3), bool))
    if not count:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def xy_bounds(mask, meta):
    indices = np.argwhere(mask)
    bounds = {}
    for axis, position in (('x', 1), ('y', 0)):
        spacing = float(meta['spacing']['xyz'.index(axis)])
        if len(indices):
            centers = np.asarray(meta[axis + '_coords'])[indices[:, position]]
            minimum, maximum = float(centers.min()), float(centers.max())
            low, high = minimum - spacing / 2, maximum + spacing / 2
        else:
            minimum = maximum = low = high = np.nan
        bounds.update({axis + '_center_min': minimum, axis + '_center_max': maximum,
                       axis + '_min': low, axis + '_max': high, axis + '_span_m': high - low})
    return bounds


def slice_statistics(body, prediction, geometry, meta, selected_indices=()):
    body, prediction, geometry = (np.asarray(values, dtype=bool) for values in (body, prediction, geometry))
    if body.ndim != 3 or prediction.shape != body.shape or geometry.shape != body.shape:
        raise ValueError('Matching DHW body, inference and geometry required')
    if (body & ~(prediction & geometry)).any():
        raise ValueError('Body outside production geometry/inference')
    plane_cells = int(np.prod(body.shape[1:]))
    xy_domain = prediction.any(axis=0)
    valid_xy_cells = int(xy_domain.sum())
    cell_area = float(np.prod(np.asarray(meta['spacing'])[:2]))
    rows = []
    for index, mask in enumerate(body):
        component = largest_component(mask)
        count, largest = int(mask.sum()), int(component.sum())
        bounds = xy_bounds(component, meta)
        bbox_area = bounds['x_span_m'] * bounds['y_span_m'] if largest else 0.
        valid_cells = int(prediction[index].sum())
        geometry_cells = int(geometry[index].sum())
        rows.append({'area': int(meta['area_id']), 'threshold': .60, 'index': index,
                     'z': float(meta['z_coords'][index]), 'selected_for_figure': index in selected_indices,
                     'ore_cells': count, 'largest_component_cells': largest,
                     'whole_plane_cells': plane_cells, 'whole_plane_area_m2': plane_cells * cell_area,
                     'valid_xy_cells': valid_xy_cells, 'inference_slice_cells': valid_cells,
                     'geometry_slice_cells': geometry_cells, 'ore_area_m2': count * cell_area,
                     'largest_component_area_m2': largest * cell_area,
                     'ore_fraction_whole_plane': count / plane_cells,
                     'largest_fraction_whole_plane': largest / plane_cells,
                     'ore_fraction_valid_xy': count / valid_xy_cells if valid_xy_cells else np.nan,
                     'ore_fraction_inference_slice': count / valid_cells if valid_cells else np.nan,
                     'ore_fraction_geometry_slice': count / geometry_cells if geometry_cells else np.nan,
                     'largest_fraction_of_ore': largest / count if count else np.nan,
                     'bbox_area_m2': bbox_area, 'bbox_fraction_whole_plane': bbox_area / (plane_cells * cell_area),
                     **bounds})
    maximum = min(rows, key=lambda row: (-row['largest_component_cells'], -row['ore_cells'], row['index']))
    return rows, maximum


def occupied_space(probability, meta, geometry, threshold):
    prediction = output_domains(probability, meta)['prediction']
    domain = prediction & np.asarray(geometry, bool)
    body = domain & (probability >= threshold)
    cell_volume = float(np.prod(meta['spacing']))
    cell_area = float(np.prod(np.asarray(meta['spacing'])[:2]))
    count, valid, candidate = int(body.sum()), int(prediction.sum()), int(domain.sum())
    xy_count, xy_valid = int(body.any(axis=0).sum()), int(prediction.any(axis=0).sum())
    return {'area': int(meta['area_id']), 'threshold': threshold, 'body_voxels': count,
            'body_volume_m3': count * cell_volume, 'inference_domain_voxels': valid,
            'inference_domain_volume_m3': valid * cell_volume,
            'production_geometry_voxels': candidate, 'production_geometry_volume_m3': candidate * cell_volume,
            'fraction_inference_volume': count / valid if valid else np.nan,
            'fraction_production_geometry': count / candidate if candidate else np.nan,
            'full_grid_voxels': int(probability.size), 'fraction_full_grid_volume': count / probability.size,
            'projected_ore_cells': xy_count, 'projected_ore_area_m2': xy_count * cell_area,
            'valid_xy_cells': xy_valid, 'projected_fraction_valid_xy': xy_count / xy_valid if xy_valid else np.nan,
            'whole_plane_cells': int(np.prod(probability.shape[1:])),
            'projected_fraction_whole_plane': xy_count / np.prod(probability.shape[1:])}


def plot_largest_slice(body, meta, row, path):
    apply_acawlr_style()
    plane = body[row['index']]
    component = largest_component(plane)
    display = np.ma.masked_where(~plane, np.where(component, 2., 1.))
    low_x, high_x = float(meta['x_coords'][0]), float(meta['x_coords'][-1])
    low_y, high_y = float(meta['y_coords'][0]), float(meta['y_coords'][-1])
    half_x, half_y = np.asarray(meta['spacing'])[:2] / 2
    figure, axis = plt.subplots(figsize=(14, 5))
    axis.imshow(display, origin='lower', interpolation='nearest', aspect='equal',
                extent=(low_x - half_x, high_x + half_x, low_y - half_y, high_y + half_y),
                cmap=ListedColormap(['#9bd8ad', '#147d45']), vmin=1, vmax=2)
    if row['largest_component_cells']:
        axis.add_patch(Rectangle((row['x_min'], row['y_min']), row['x_span_m'], row['y_span_m'],
                                 facecolor='none', edgecolor='#c2410c', linewidth=1.5, linestyle='--'))
    axis.set_title('Area{} | P ≥ 0.60 | Z = {:.2f} m\n深绿：最大连通区 {} 像元，占整平面 {:.2%}；全部矿化像元 {}，占 {:.2%}'.format(
        row['area'], row['z'], row['largest_component_cells'], row['largest_fraction_whole_plane'],
        row['ore_cells'], row['ore_fraction_whole_plane']))
    axis.set_xlabel('X (m)')
    axis.set_ylabel('Y (m)')
    axis.ticklabel_format(style='plain', useOffset=False)
    figure.text(.5, .03, '橙色虚线仅为最大连通区包围框；占比按实际像元面积计算，不按包围框面积计算。', ha='center')
    figure.subplots_adjust(bottom=.20, top=.80)
    figure.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(figure)


def chapter_inventory(path):
    from docx import Document

    document = Document(path)
    texts = [node.text or '' for node in document.element.xpath('//w:t')]
    terms = ('储量', '资源量', '金属量')
    return {'title': next((paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()), ''),
            'paragraphs': len(document.paragraphs), 'tables': len(document.tables),
            'resource_term_matches': {term: sum(term in text for text in texts) for term in terms},
            'original_modified': False, 'original_backed_up': False}


def report_blocks(resources, maxima, spaces, selected, inventory):
    primary = [row for row in resources if np.isclose(row['threshold'], .82)]
    blocks = [('title', '第5章资源量更新材料：Area1、Area2统一P≥0.82'),
              ('paragraph', '本文件为拟新增或替换的文字、表格及核查说明，不改动、不备份原第5章。'
               '原件标题为“{}”，正文及表格中未检索到“储量、资源量、金属量”段落，故不虚构已有替换位置或表号。'
               'Area1/Area2沿用模型矿区编号，尚未核实与原章节盆地名称的对应关系，合稿前需核对。'.format(inventory['title'])),
              ('heading', '一、可用于正文的计算口径与结果'),
              ('paragraph', '为区分矿体形态展示与资源量核算，两矿区的三维形态和概率切片继续采用P≥0.60，'
               '资源量统一在各自保存的生产几何域内采用P≥0.82。0.82为指定生产核算情景，不是独立验证得出的最优门槛。'
               '模型概率、条件品位和原始观测均保持不变，不重新训练，也不将几何域外高概率体素自动纳入。'),
              ('paragraph', '按50 m×50 m×5 m体素进行满单元核算，单体素体积12,500 m³，密度取2.1 t/m³。'
               '体积V=ΣΔV，矿石量T=ρV，含金属量M=Σ[ΔV×ρ×g/100]，g为模型预测条件品位（%）。'
               '不再额外乘以成矿概率，不以实测厚度填充系数缩减体素，也不进行U与U₃O₈换算。')]
    for row in primary:
        blocks.append(('paragraph', 'Area{area}在P≥0.82条件下纳入{body_voxels:,}个体素，模型体积为'
                       '{orebody_volume_m3:,.0f} m³，矿石量为{ore_tonnage_t:,.0f} t，体积加权平均预测条件品位为'
                       '{mean_grade_pct:.8f}%，估算含金属量为{contained_metal_t:,.2f} t。'.format(**row)))
    blocks.append(('paragraph', '两区模型估算含金属量算术合计为{:,.2f} t。该合计仅汇总各自生产情景，'
                   '不代表统一重新训练的结果或已验证经济储量。Area1使用2026年11月21日正式重训的生产推理；'
                   'Area2沿用历史预测与更新后的地质几何域，两者统一门槛并不意味着独立预测能力相同。'.format(
                       sum(row['contained_metal_t'] for row in primary))))
    blocks.append(('table', ('表A 两矿区统一P≥0.82的模型核算结果',
                   ['矿区', '门槛', '体素数', '体积/万m³', '矿石量/万t', '平均品位/%', '含金属量/t'],
                   [[str(row['area']), '.82', str(row['body_voxels']), '{:.2f}'.format(row['orebody_volume_m3'] / 1e4),
                     '{:.2f}'.format(row['ore_tonnage_t'] / 1e4), '{:.8f}'.format(row['mean_grade_pct']),
                     '{:.2f}'.format(row['contained_metal_t'])] for row in primary])))
    comparisons = [row for row in resources if np.isclose(row['threshold'], .6) or
                   (row['area'] == 1 and np.isclose(row['threshold'], .8)) or np.isclose(row['threshold'], .82)]
    blocks.append(('table', ('表B 阈值情景对比（非新增资源）',
                   ['矿区', 'P门槛', '体素数', '金属量/t', '用途'],
                   [[str(row['area']), '{:.2f}'.format(row['threshold']), str(row['body_voxels']),
                     '{:.2f}'.format(row['contained_metal_t']), '采用的核算门槛' if np.isclose(row['threshold'], .82)
                     else '历史/对照门槛，不用于本次合计'] for row in comparisons])))
    blocks.append(('paragraph', 'Area2旧单区资源表采用0.60，本次先复现其1,682个体素和6,088.15 t结果，再仅将门槛改为0.82，'
                   '得到900个体素和3,340.09 t。旧全区汇总CSV存在较早的部分品位覆盖结果，不作为本次基准。'
                   'Area2分类判别门槛0.53与生产核算门槛不是同一概念。'))
    blocks.append(('heading', '二、满单元及外推限制'))
    for row in primary:
        blocks.append(('paragraph', 'Area{}估算金属量中，{:,.2f} t位于导出经验钻孔支持掩膜之外，占该区估算量{:.2%}。'
                       '该掩膜不等于地质边界；模型品位覆盖率100%仅说明所选体素均有预测值，'
                       '不代表全部体素有实测品位验证。'.format(row['area'], row['outside_drillhole_support_metal_t'],
                           row['outside_drillhole_support_metal_t'] / row['contained_metal_t'])))
    blocks.append(('paragraph', '连接走廊、地质缓冲和未验证外推均可能进入生产解释域。'
                   '本文结果应称“地质约束下模型估算资源量/含金属量（满体素情景）”，不能直接称为已查明或经济可采储量；'
                   '亦未实施边界品位、最小可采厚度、采矿损失和贫化等经济技术修正。'))
    blocks.append(('heading', '三、P≥0.60切片最大连通区与平面占比'))
    blocks.append(('paragraph', '连通性采用XY平面的8邻域，逐个Z层统计，最大层以最大连通区像元数排序，并列时按当层总矿化像元数排序。'
                   'X/Y范围按最外侧体素边界给出；面积按实际占据的像元数×2,500 m²计算，不能用外接矩形面积替代。'
                   '“整平面”指切片图完整网格范围，包含图中空白和可能的填充边缘；另在Excel中列出排除填充后的有效推理平面占比。'))
    for row in maxima:
        blocks.append(('paragraph', 'Area{area}最大连通区位于Z={z:.2f} m，含{largest_component_cells}个像元，'
                       '面积{largest_component_area_m2:,.0f} m²；X={x_min:.2f}—{x_max:.2f} m，'
                       'Y={y_min:.2f}—{y_max:.2f} m，跨度为{x_span_m:.0f} m×{y_span_m:.0f} m。'
                       '该连通区占整平面{largest_fraction_whole_plane:.2%}，'
                       '该层全部矿化区域共{ore_cells}个像元，占整平面{ore_fraction_whole_plane:.2%}。'
                       '包围框占整平面{bbox_fraction_whole_plane:.2%}，此数仅为范围指标，不是含矿面积占比。'.format(**row)))
    blocks.append(('table', ('表C 代表性P≥0.60切片的实际平面占比',
                   ['矿区', 'Z/m', '最大连通区像元', '全层矿化像元', '整平面像元', '最大区/整平面', '矿化/整平面'],
                   [[str(row['area']), '{:.2f}'.format(row['z']), str(row['largest_component_cells']), str(row['ore_cells']),
                     str(row['whole_plane_cells']), '{:.2%}'.format(row['largest_fraction_whole_plane']),
                     '{:.2%}'.format(row['ore_fraction_whole_plane'])] for row in selected])))
    blocks.append(('heading', '四、Area1三概率图P≥0.50的空间占比'))
    space = next(row for row in spaces if row['area'] == 1 and np.isclose(row['threshold'], .5))
    blocks.append(('paragraph', '图中P≥0.50区域为{body_voxels:,}个体素，体积{body_volume_m3:,.0f} m³。'
                   '相对于有效非填充推理域{inference_domain_voxels:,}个体素，占{fraction_inference_volume:.4%}；'
                   '相对于生产几何域{production_geometry_voxels:,}个体素，占{fraction_production_geometry:.4%}。'
                   '两者分母不同，不能把后一个比例当作整个研究空间的含矿率。'
                   '若连无效/填充边缘在内的完整数组也计入分母，占{fraction_full_grid_volume:.4%}。'.format(**space)))
    blocks.append(('paragraph', '该P≥0.50体的XY并集投影占整张切片网格平面{projected_fraction_whole_plane:.2%}，'
                   '占有效推理XY投影平面{projected_fraction_valid_xy:.2%}；这是所有高程的投影并集，'
                   '不是某一个切片的占比，也不是三维体积占比。曲面三角形数和绘图平滑后的壳体体积不参与资源量计算。'.format(**space)))
    blocks.append(('paragraph', '切片图中“含矿”指阈值筛选后的模型预测区域，并非实测矿体。'
                   '所有计算表、逐层坐标范围、精确掩膜和源文件哈希见同批导出的Excel/CSV/JSON。'
                   '资源核算门槛统一为0.82不会改变0.60形态与切片的显示范围。'))
    return blocks


def write_material(blocks, docx_path, markdown_path):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(29.7), Cm(21.)
    section.left_margin = section.right_margin = Cm(1.8)
    section.top_margin = section.bottom_margin = Cm(1.6)
    normal = document.styles['Normal']
    normal.font.name, normal.font.size = '宋体', Pt(10)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    markdown = []
    for kind, content in blocks:
        if kind == 'title':
            document.add_heading(content, 0)
            markdown.append('# ' + content)
        elif kind == 'heading':
            document.add_heading(content, 1)
            markdown.append('## ' + content)
        elif kind == 'paragraph':
            document.add_paragraph(content)
            markdown.append(content)
        else:
            caption, headers, rows = content
            document.add_paragraph(caption)
            table = document.add_table(rows=1, cols=len(headers))
            table.style = 'Table Grid'
            for cell, text in zip(table.rows[0].cells, headers):
                cell.text = text
            repeat = OxmlElement('w:tblHeader')
            table.rows[0]._tr.get_or_add_trPr().append(repeat)
            for values in rows:
                for cell, text in zip(table.add_row().cells, values):
                    cell.text = str(text)
            for row in table.rows:
                for cell in row.cells:
                    for paragraph in cell.paragraphs:
                        for run in paragraph.runs:
                            run.font.size = Pt(9)
            markdown.extend([caption, '| ' + ' | '.join(headers) + ' |',
                             '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
            markdown.extend('| ' + ' | '.join(map(str, values)) + ' |' for values in rows)
        markdown.append('')
    document.save(docx_path)
    markdown_path.write_text('\n'.join(markdown), encoding='utf-8')


def audit(area1_run, area2_directory, chapter, output, document_output):
    area1_run, area2_directory, chapter, output, document_output = (
        Path(path).resolve() for path in (area1_run, area2_directory, chapter, output, document_output))
    if output.exists() or document_output.exists():
        raise FileExistsError('Use new output paths; original documents and scientific artifacts are read-only')
    if document_output == chapter or document_output.suffix.lower() != '.docx':
        raise ValueError('A distinct new .docx is required; never overwrite the original chapter')
    for area in (1, 2):
        if AREA_VOXEL_CONFIG[area]['resource_policy'] != {'domain': 'production_geometry', 'threshold': .82}:
            raise ValueError('Both resource policies must be production_geometry P0.82')
        if AREA_VOXEL_CONFIG[area]['production_display_threshold'] != .60:
            raise ValueError('Display must remain P0.60')
    production = area1_run / 'production'
    triptych = production / 'production_3d/isosurface_comparison_20261124'
    paths = [chapter, production / 'voxel_predictions.xlsx', production / 'production_interpretation_domains.npz',
             production / 'production_3d/threshold_render_20261124/p060/depth_slices_audit.json',
             triptych / 'isosurface_threshold_masks.npz', triptych / 'isosurface_render_audit.json',
             area2_directory / 'voxel_predictions.xlsx', area2_directory / 'current_interpretation_masks.npz',
             area2_directory / 'asppn_probability_inference_raw.npz', area2_directory / 'orebody_resource_summary.xlsx',
             Path(__file__).parents[1] / 'voxel_prediction_config.py']
    inputs = [fingerprint(path) for path in paths]
    inventory = chapter_inventory(chapter)
    if any(inventory['resource_term_matches'].values()):
        raise ValueError('Chapter contents changed: review original resource text before generating replacement material')
    output.mkdir(parents=True, exist_ok=False)
    all_resources, all_slices, maxima, spaces, projections, selected = [], [], [], [], [], []
    for area, directory in ((1, production), (2, area2_directory)):
        print('Loading Area{} original Excel and saved geometry'.format(area), flush=True)
        volume = load_area_volume_from_excel(area, directory / 'voxel_predictions.xlsx')
        probability, meta = volume['probability_raw'], volume['voxel_meta']
        prediction = output_domains(probability, meta)['prediction']
        if area == 1:
            saved = aligned_masks(directory / 'production_interpretation_domains.npz', meta, ('geometry', 'excluded'))
            geometry, excluded = saved['geometry'], saved['excluded']
        else:
            saved = aligned_masks(directory / 'current_interpretation_masks.npz', meta, ('effective_geo_mask',))
            geometry, excluded = saved['effective_geo_mask'], np.zeros_like(prediction)
            with np.load(directory / 'asppn_probability_inference_raw.npz', allow_pickle=False) as archived:
                np.testing.assert_array_equal(probability, archived['probability_raw'])
        rows, masks, projected = calculate_thresholds(volume, geometry, excluded, 2.1,
                                                      (.82, .80, .60) if area == 1 else (.82, .60))
        if area == 2:
            baseline = pd.read_excel(directory / 'orebody_resource_summary.xlsx').iloc[0]
            old = next(row for row in rows if row['threshold'] == .60)
            assert baseline.threshold == .60
            for key in ('body_voxels', 'orebody_volume_m3', 'contained_metal_t', 'mean_grade_pct', 'grade_coverage_fraction'):
                np.testing.assert_allclose(old[key], baseline[key], rtol=1e-10, atol=1e-8)
        else:
            with np.load(triptych / 'isosurface_threshold_masks.npz') as archived:
                np.testing.assert_array_equal(prediction & geometry & ~excluded & (probability >= .5), archived['p500'])
        domain, body, displayed = threshold_body(probability, meta, geometry, excluded, .60)
        if not np.array_equal(body, masks['production_p600']):
            raise RuntimeError('Display body differs between renderer and resource comparison')
        area_output = output / 'area{}'.format(area)
        plot_depth_slices(meta['x_coords'], meta['y_coords'], meta['z_coords'], displayed,
                          input_order='DHW', threshold=.60, voxel_meta=meta, save_dir=str(area_output),
                          figure_title='Area{} 生产域概率切片 | P ≥ 0.60\n资源量另按P ≥ 0.82核算；左下：最大连通区'.format(area))
        slice_audit = json.loads((area_output / 'depth_slices_audit.json').read_text(encoding='utf-8'))
        if area == 1:
            old_slices = json.loads(paths[3].read_text(encoding='utf-8'))
            if old_slices['selected'] != slice_audit['selected']:
                raise RuntimeError('Adopted P0.60 slice selections changed')
        records, maximum = slice_statistics(body, prediction, domain, meta,
                                            [row['index'] for row in slice_audit['selected']])
        for record in slice_audit['selected']:
            assert records[record['index']]['ore_cells'] == record['threshold_voxels']
            assert records[record['index']]['largest_component_cells'] == record['largest_connected_voxels']
        plot_largest_slice(body, meta, maximum, area_output / 'largest_slice_xy_audit.png')
        np.savez_compressed(area_output / 'selected_masks.npz', production_geometry=domain, **masks,
                            **{key: meta[key] for key in ('x_coords', 'y_coords', 'z_coords', 'spacing')})
        for row in rows:
            chosen = masks[row['scenario']]
            if (chosen & ~domain).any() or (chosen & excluded).any():
                raise RuntimeError('Resource selection outside adopted production geometry')
            total = projected.loc[projected.scenario.eq(row['scenario']), 'covered_metal_t'].sum()
            np.testing.assert_allclose(total, row['contained_metal_t'], rtol=1e-10)
        assert not (masks['production_p820'] & ~body).any()
        projected.insert(0, 'area', area)
        projections.append(projected)
        all_resources.extend(rows)
        all_slices.extend(records)
        selected.extend(row for row in records if row['selected_for_figure'])
        maxima.append(maximum)
        spaces.extend(occupied_space(probability, meta, domain, threshold) for threshold in (.50, .60, .82))
        print('Area{} P.82: {} cells, {:.8f} t'.format(area, rows[0]['body_voxels'], rows[0]['contained_metal_t']), flush=True)
    tables = {'resources': pd.DataFrame(all_resources), 'space_fractions': pd.DataFrame(spaces),
              'largest_slices': pd.DataFrame(maxima), 'selected_slices': pd.DataFrame(selected),
              'all_slices': pd.DataFrame(all_slices), 'projections': pd.concat(projections, ignore_index=True),
              'source_hashes': pd.DataFrame(inputs)}
    for name, frame in tables.items():
        frame.to_csv(output / (name + '.csv'), index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(output / '统一P082资源量与空间占比核查.xlsx', engine='xlsxwriter') as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            writer.sheets[name].freeze_panes(1, 0)
            writer.sheets[name].set_column(0, len(frame.columns) - 1, 19)
    blocks = report_blocks(all_resources, maxima, spaces, selected, inventory)
    local_docx = output / '第5章_资源量更新文字与表格_统一P082.docx'
    write_material(blocks, local_docx, output / '第5章_资源量更新文字与表格_统一P082.md')
    if inputs != [fingerprint(path) for path in paths]:
        raise RuntimeError('Original document or scientific inputs changed during calculation')
    document_output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local_docx, document_output)
    if fingerprint(chapter) != inputs[0]:
        raise RuntimeError('Original chapter changed')
    primary = [row for row in all_resources if row['threshold'] == .82]
    report = {'status': 'complete', 'resource_threshold': .82, 'display_threshold': .60,
              'independent_threshold': REPORT_FROZEN_THRESHOLD, 'inputs': inputs, 'input_hashes_unchanged': True,
              'original_chapter_inventory': inventory, 'original_chapter_modified': False,
              'original_chapter_backed_up': False, 'new_document': str(document_output),
              'new_document_fingerprint': fingerprint(document_output),
              'training_performed': False, 'inference_performed': False, 'base_geometry_modified': False,
              'probability_modified': False, 'grade_modified': False, 'area2_old_threshold': .60,
              'area2_baseline_reproduced': True, 'area1_p050_exact_figure_mask_reproduced': True,
              'resources': all_resources, 'primary_total_metal_t': sum(row['contained_metal_t'] for row in primary),
              'largest_slices': maxima, 'space_fractions': spaces,
              'slice_denominator': 'whole displayed XY grid; valid XY and per-Z inference/geometry denominators also exported',
              'space_denominators': 'valid nonpadding inference volume and production geometry volume, explicitly separate',
              'quantity_role': 'full_voxel_model_estimate_including_unvalidated_extrapolation_not_economic_reserves'}
    (output / 'unified_resource_audit.json').write_text(
        json.dumps(clean_json(report), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    shutil.copy2(__file__, output / Path(__file__).name)
    shutil.copy2(Path(__file__).parents[1] / 'voxel_prediction_config.py', output / 'configuration_source.py')
    print('Saved: {}'.format(output), flush=True)
    print('New Word material: {}'.format(document_output), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description='Unified Area1/Area2 P0.82 resources, slice XY audit and separate chapter material')
    parser.add_argument('--area1-run', type=Path, required=True)
    parser.add_argument('--area2-directory', type=Path, required=True)
    parser.add_argument('--chapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--document-output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.area1_run, args.area2_directory, args.chapter, args.output, args.document_output)


if __name__ == '__main__':
    main()
