"""Read-only source-boundary diagnostics, separate from resource calculations."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

from ACAWLR.geo_modeling.sources_observed import load_drillhole_frames
from ACAWLR.orebody_grade import build_closed_orebody_mesh, _valid_intersections
from ACAWLR.orebody_continuity import _collapse_hole_intersections
from ACAWLR.visual.style import apply_acawlr_style


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crossings(group):
    """Only inspect original edges with two valid endpoints; never bridge gaps."""
    records = []
    rows = list(group.sort_values('vertex_order').itertuples())
    edges = [(rows[i], rows[(i + 1) % len(rows)]) for i in range(len(rows))]
    for i, (a, b) in enumerate(edges):
        if a.qc_status != 'valid' or b.qc_status != 'valid':
            continue
        first = LineString([(a.x_clean, a.y_clean), (b.x_clean, b.y_clean)])
        for c, d in edges[i + 1:]:
            if len({a.source_row, b.source_row, c.source_row, d.source_row}) < 4:
                continue
            if c.qc_status != 'valid' or d.qc_status != 'valid':
                continue
            second = LineString([(c.x_clean, c.y_clean), (d.x_clean, d.y_clean)])
            if first.crosses(second):
                point = first.intersection(second)
                records.append({'edge1_rows': f'{a.source_row}-{b.source_row}',
                                'edge2_rows': f'{c.source_row}-{d.source_row}',
                                'x': point.x, 'y': point.y})
    return records


def run(workbook, output):
    output.mkdir(parents=True, exist_ok=True)
    before = digest(workbook)
    _, data = load_drillhole_frames(workbook)
    vertices = data['vertices'].copy()
    groups, bodies, cross_rows, support_rows, duplicate_rows = [], [], [], [], []
    mesh_cache, holes_cache = {}, {}
    for (area, ore), body_vertices in vertices.groupby(['area_id', 'orebody_id']):
        area, ore = int(area), int(ore)
        mesh = build_closed_orebody_mesh(data, area, ore)
        holes, ambiguous = _collapse_hole_intersections(_valid_intersections(data, area, ore))
        mesh_cache[area, ore], holes_cache[area, ore] = mesh, holes
        hull = MultiPoint(holes[['x', 'y']].to_numpy()).convex_hull if len(holes) else None
        polygons = [p for p in data['polygons'] if p['area_id'] == area and p['orebody_id'] == ore]
        part_status = {}
        for part in mesh.get('parts', []) + mesh.get('rejected_parts', []):
            idx = part.get('polygon_index')
            if idx is not None:
                part_status[polygons[idx]['subblock_id']] = part['status']
        accepted_shapes = []
        for part in mesh.get('parts', []):
            if part['status'] != 'ok':
                continue
            shape = Polygon(part['polygon_ring'])
            accepted_shapes.append(shape)
            poly = polygons[part['polygon_index']]
            support_rows.append({
                'area_id': area, 'orebody_id': ore, 'subblock_id': poly['subblock_id'],
                'footprint_area_m2': shape.area,
                'outside_own_hole_hull_area_m2': shape.difference(hull).area,
                'outside_own_hole_hull_fraction': shape.difference(hull).area / shape.area,
                'max_boundary_nearest_hole_m': part['boundary_nearest_hole_distance_m'],
                'code_adaptive_limit_m': part['max_triangle_edge_m'],
            })
        accepted_union = unary_union(accepted_shapes)
        bodies.append({'area_id': area, 'orebody_id': ore, 'status': mesh['status'],
                       'boundary_status': mesh.get('boundary_status', mesh['status']),
                       'n_holes': len(holes),
                       'n_unique_hole_xy': len(holes[['x', 'y']].drop_duplicates()),
                       'n_source_subblocks': body_vertices.subblock_id.nunique(),
                       'n_supported_subblocks': len(accepted_shapes),
                       'supported_footprint_area_m2': accepted_union.area,
                       'outside_hole_hull_fraction': (accepted_union.difference(hull).area / accepted_union.area
                                                      if accepted_union.area else np.nan)})
        for (block, subblock, grade), group in body_vertices.groupby(['block_id', 'subblock_id', 'grade_pct']):
            common = {'area_id': area, 'orebody_id': ore, 'block_id': int(block),
                      'subblock_id': subblock, 'source_sheet': group.source_sheet.iloc[0]}
            cr = crossings(group)
            cross_rows.extend([{**common, **r} for r in cr])
            valid = group[group.qc_status == 'valid']
            bad = group[group.qc_status != 'valid']
            for _, same in valid.groupby(['x_clean', 'y_clean']):
                if len(same) > 1:
                    duplicate_rows.append({**common, 'rows': ','.join(map(str, same.source_row)),
                                           'x': same.x_clean.iloc[0], 'y': same.y_clean.iloc[0]})
            issues = []
            if len(bad):
                issues.append('coordinate_quarantine')
            if cr:
                issues.append('self_crossing_valid_edges')
            status = part_status.get(subblock, mesh['status'] if len(holes) < 3 else 'excluded_by_loader')
            if status == 'unsupported_insufficient_holes':
                issues.append('fewer_than_3_own_holes')
            if not issues and status != 'ok':
                issues.append(status)
            groups.append({**common, 'grade_pct': grade, 'status': status,
                           'issues': ';'.join(issues), 'source_rows': ','.join(map(str, group.source_row)),
                           'bad_rows': ','.join(map(str, bad.source_row)), 'n_crossings_valid_edges': len(cr),
                           'valid_vertex_x_min': valid.x_clean.min(), 'valid_vertex_x_max': valid.x_clean.max(),
                           'valid_vertex_y_min': valid.y_clean.min(), 'valid_vertex_y_max': valid.y_clean.max()})

    body_df, group_df = pd.DataFrame(bodies), pd.DataFrame(groups)
    cross_df, support_df = pd.DataFrame(cross_rows), pd.DataFrame(support_rows)
    vertices['nearest_own_hole'] = ''
    vertices['nearest_own_hole_distance_m'] = np.nan
    vertices['outside_own_hole_hull_distance_m'] = np.nan
    for (area, ore), group in vertices.groupby(['area_id', 'orebody_id']):
        holes = holes_cache[int(area), int(ore)]
        if not len(holes):
            continue
        xy = holes[['x', 'y']].to_numpy(float)
        hull = MultiPoint(xy).convex_hull
        for idx, row in group[group.qc_status == 'valid'].iterrows():
            distance = np.linalg.norm(xy - [row.x_clean, row.y_clean], axis=1)
            vertices.loc[idx, 'nearest_own_hole'] = holes.iloc[distance.argmin()].hole_id_norm
            vertices.loc[idx, 'nearest_own_hole_distance_m'] = distance.min()
            vertices.loc[idx, 'outside_own_hole_hull_distance_m'] = Point(row.x_clean, row.y_clean).distance(hull)

    tables = {'bodies': body_df, 'subblocks': group_df,
              'bad_coordinates': vertices[vertices.qc_status != 'valid'],
              'crossings': cross_df, 'duplicate_vertices': pd.DataFrame(duplicate_rows),
              'supported_extrapolation': support_df, 'all_vertices': vertices,
              'hole_intervals': data['intersections'], 'polygon_qc': data['polygon_qc']}
    with pd.ExcelWriter(output / 'boundary_support_audit.xlsx') as writer:
        for name, frame in tables.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            frame.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig')

    apply_acawlr_style()
    for area in (1, 2):
        ids = sorted(vertices.loc[vertices.area_id == area, 'orebody_id'].unique())
        fig, axes = plt.subplots(2, 2, figsize=(17, 11), layout='constrained')
        for ax, ore in zip(axes.flat, ids):
            v = vertices[(vertices.area_id == area) & (vertices.orebody_id == ore)]
            holes = holes_cache[area, int(ore)]
            hull = MultiPoint(holes[['x', 'y']].to_numpy()).convex_hull
            if hull.geom_type == 'Polygon':
                hx, hy = hull.exterior.xy
                ax.fill(hx, hy, color='#2563eb', alpha=.10)
                ax.plot(hx, hy, '--', color='#2563eb', lw=1)
            elif hull.geom_type == 'LineString':
                ax.plot(*hull.xy, '--', color='#2563eb', lw=1)
            for sub, group in v.groupby('subblock_id'):
                info = group_df[(group_df.area_id == area) & (group_df.orebody_id == ore) & (group_df.subblock_id == sub)].iloc[0]
                color = '#15803d' if info.status == 'ok' else '#dc2626'
                coords = group[['x_clean', 'y_clean']].to_numpy(float)
                coords[group.qc_status.to_numpy() != 'valid'] = np.nan
                ring = np.vstack([coords, coords[0]])
                ax.plot(ring[:, 0], ring[:, 1], '-o', ms=3, lw=1.2, color=color)
                valid = group[group.qc_status == 'valid']
                if info.status != 'ok':
                    for row in valid.itertuples():
                        ax.annotate(str(row.source_row), (row.x_clean, row.y_clean),
                                    xytext=(3, 4), textcoords='offset points', fontsize=7, color=color)
                if len(valid):
                    ax.annotate(f'block {sub}', (valid.x_clean.mean(), valid.y_clean.mean()), fontsize=9,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=.7), color=color)
            cr = cross_df[(cross_df.area_id == area) & (cross_df.orebody_id == ore)] if len(cross_df) else cross_df
            if len(cr):
                ax.scatter(cr.x, cr.y, marker='X', s=65, c='#d97706', zorder=6)
            ax.scatter(holes.x, holes.y, c='black', marker='^', s=32, zorder=5)
            for h in holes.itertuples():
                ax.annotate(h.hole_id_norm, (h.x, h.y), xytext=(4, -10), textcoords='offset points', fontsize=7)
            bad_rows = v.loc[v.qc_status != 'valid', 'source_row'].astype(str).str.cat(sep=',')
            status = mesh_cache[area, int(ore)]['status']
            ax.set_title(f'研究区{area} / 矿体{ore} — {status}\n' +
                         (f'未画异常坐标：Sheet2 行 {bad_rows}（断开相邻边）' if bad_rows else '坐标量级检查通过'))
            ax.ticklabel_format(style='plain', useOffset=False)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.grid(alpha=.25)
        for ax in list(axes.flat)[len(ids):]:
            ax.axis('off')
        legend = [Line2D([], [], color='#15803d', label='已支持分块'),
                  Line2D([], [], color='#dc2626', label='未支持分块的原始有效边'),
                  Line2D([], [], color='#2563eb', ls='--', label='本矿体钻孔凸包 / 两孔连线'),
                  Line2D([], [], marker='X', color='#d97706', ls='', label='原始有效边自交点')]
        fig.legend(handles=legend, loc='outside lower center', ncol=4)
        fig.suptitle(f'源边界支撑检查：研究区{area}（数字为Excel行号；凸包外为外推提示，非自动剔除条件）')
        fig.savefig(output / f'boundary_support_area{area}.png', dpi=180)
        plt.close(fig)

    if len(cross_df):
        keys = list(cross_df.groupby(['area_id', 'orebody_id', 'subblock_id']))
        fig, axes = plt.subplots((len(keys) + 1) // 2, 2, figsize=(15, 5.5 * ((len(keys) + 1) // 2)),
                                 squeeze=False, layout='constrained')
        for ax, ((area, ore, sub), cr) in zip(axes.flat, keys):
            group = vertices[(vertices.area_id == area) & (vertices.orebody_id == ore) & (vertices.subblock_id == sub)]
            rows = list(group.itertuples())
            involved = set()
            for r in cr.itertuples():
                involved.update(map(int, (r.edge1_rows + '-' + r.edge2_rows).split('-')))
            for i, a in enumerate(rows):
                b = rows[(i + 1) % len(rows)]
                if a.qc_status == b.qc_status == 'valid':
                    ax.plot([a.x_clean, b.x_clean], [a.y_clean, b.y_clean], color='#9ca3af', lw=1)
            for idx, r in enumerate(cr.itertuples(), 1):
                for edge in (r.edge1_rows, r.edge2_rows):
                    a, b = [group[group.source_row == int(n)].iloc[0] for n in edge.split('-')]
                    ax.plot([a.x_clean, b.x_clean], [a.y_clean, b.y_clean], color='#dc2626', lw=1.6)
                ax.scatter(r.x, r.y, c='#d97706', marker='X', s=65, zorder=5)
                ax.annotate(f'C{idx}', (r.x, r.y), xytext=(6, 5), textcoords='offset points', fontsize=9)
            selected = group[group.source_row.isin(involved)]
            for r in selected.itertuples():
                ax.scatter(r.x_clean, r.y_clean, c='black', s=18, zorder=4)
                ax.annotate(str(r.source_row), (r.x_clean, r.y_clean), xytext=(-8, -15),
                            textcoords='offset points', fontsize=10)
            span = max(selected.x_clean.max() - selected.x_clean.min(), selected.y_clean.max() - selected.y_clean.min())
            ax.set_xlim(selected.x_clean.min() - span * .12, selected.x_clean.max() + span * .12)
            ax.set_ylim(selected.y_clean.min() - span * .12, selected.y_clean.max() + span * .12)
            ax.set_aspect('equal', adjustable='box')
            ax.ticklabel_format(style='plain', useOffset=False)
            ax.grid(alpha=.25)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            pairs = '\n'.join(f'C{i}: 行{r.edge1_rows} × 行{r.edge2_rows}' for i, r in enumerate(cr.itertuples(), 1))
            ax.set_title(f'研究区{area} / 矿体{ore} / block {sub}\n{pairs}', fontsize=11)
        for ax in list(axes.flat)[len(keys):]:
            ax.axis('off')
        fig.suptitle('边界交叉局部定位：红线为交叉边，数字为Sheet2行号（未改坐标或连接顺序）')
        fig.savefig(output / 'boundary_crossing_details.png', dpi=180)
        plt.close(fig)

    lines = ['# 其他边界支撑不足位置核查', '',
             f'源文件：`{workbook}`；SHA256：`{before}`。', '',
             '本次只定位问题，不改源坐标、顶点顺序、geomask或储量。所有行号均为Excel实际行号。', '',
             '## 1. 坐标异常导致整块被隔离', '',
             '|研究区/矿体|block|Sheet2行|X原值|Y原值|', '|---|---|---|---|---|']
    for row in vertices[vertices.qc_status != 'valid'].itertuples():
        lines.append(f'|{row.area_id}/{row.orebody_id}|{row.block_id}|{row.source_row}|{row.x_raw:.2f}|{row.y_raw:.2f}|')
    lines += ['', '代码允许的坐标量级为X=650000～750000、Y=4600000～4750000。异常点会隔离整个分块；不能删除异常点后直接闭合代替原边界，也不能唯一推断正确值。', '',
              '## 2. 原始有效边交叉（含被坐标异常提前挡住的分块）', '',
              '|研究区/矿体|block|第一条边的Sheet2行|第二条边的Sheet2行|交点X|交点Y|', '|---|---|---|---|---|---|']
    for row in cross_df.itertuples():
        lines.append(f'|{row.area_id}/{row.orebody_id}|{row.block_id}|{row.edge1_rows}|{row.edge2_rows}|{row.x:.3f}|{row.y:.3f}|')
    lines += ['', '这些交叉只使用两端均有效的原始相邻边，不跨过缺失点补线。应核对顶点排列、坐标或分块归属；本检查不能判定哪一个端点有误。仅修正坐标量级不一定恢复整块。', '',
              '重复顶点详见Excel的duplicate_vertices表；重复可能是录入冗余或闭合标记，需结合顺序核对。', '',
              '## 3. 真正缺少三维钻孔控制的位置', '',
              '研究区2矿体1：Sheet3第2～7行边界；X=708186.12～708316.26，Y=4671627.50～4671730.88。',
              '有效本矿体控制仅ZKS0-1（Sheet11第27行，X=708264.330，Y=4671701.718）和ZKS2-0（第31行，X=708112.946，Y=4671603.711）。',
              '至少还需一个与现有两孔不共线、且有本矿体可靠顶底界面的控制点，或经地质验证的独立界面约束；不能用其他矿体的厚度顶替。', '',
              '## 4. 已通过代码检查，但仍存在边缘外推', '',
              '以下比例是已支持平面边界位于本矿体有效钻孔凸包外的面积比例，不是缺失储量比例，也不是新设的掩膜删除条件。凸包内也不等于独立验证通过。', '',
              '|研究区/矿体|有效孔/不同XY位置|支持分块/源分块|支持面积中凸包外比例|', '|---|---|---|---|']
    for row in body_df.itertuples():
        fraction = f'{row.outside_hole_hull_fraction:.1%}' if np.isfinite(row.outside_hole_hull_fraction) else '无支持面'
        lines.append(f'|{row.area_id}/{row.orebody_id}|{row.n_holes}/{row.n_unique_hole_xy}|{row.n_supported_subblocks}/{row.n_source_subblocks}|{fraction}|')
    lines += ['', '各边界点到最近本矿体钻孔的距离、最近孔名、凸包外距离见all_vertices；各支持分块的距离与当前自适应阈值见supported_extrapolation。',
              '研究区1矿体2的zkx0-0与zksb1-0在当前源表中XY完全相同（702002.0，4665674.3）；12个孔名只有11个独立平面位置，应核对是否真实同位置。', '',
              '## 5. 处理次序及对结果的影响', '',
              '先核对5行异常坐标及交叉边端点/顺序，再重建边界、geomask和体积/品位/储量。研究区1矿体1～3当前结果仅覆盖已支持部分；无法从坏边界可靠量化缺失部分的体积和金属量。',
              '研究区2矿体1还需补充三维控制。矿体4虽已完整成面，也仍有凸包外外推，应结合图和距离表评估。',
              '本次诊断不需要重训。若仅改Sheet2/3边界，通常先重建下游几何；若修改Sheet1孔位或Sheet10/11训练所用层位/品位，则需重新评估训练输入及重训。',
              '原始预测域新增944格缺少预测品位是另一项问题，不能用这里的凸包面积比例或源品位直接补齐。', '']
    (output / '边界支撑不足核查.md').write_text('\n'.join(lines), encoding='utf-8')
    assert digest(workbook) == before, 'Source changed during audit'
    manifest = {'source': str(workbook), 'source_sha256': before,
                'source_unchanged': True, 'bodies': len(body_df),
                'quarantined_vertices': int((vertices.qc_status != 'valid').sum()),
                'crossing_pairs': len(cross_df), 'read_only_geometry_audit': True,
                'files': {p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != 'manifest.json'}}
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(body_df.to_string(index=False))
    print(cross_df.to_string(index=False))
    print(support_df.to_string(index=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, ensure_ascii=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.workbook, args.output)
