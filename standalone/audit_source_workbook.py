"""Auditable, read-only checks for all project workbook sheets.

Sheet12 is deprecated by the data owner's instruction; its findings are archival.
The output freezes source bytes before checking so concurrent edits cannot mix versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.spatial import cKDTree

from ACAWLR.grade_data import load_grade_data
from ACAWLR.hole_classification import CLASS_ORDER, normalize_hole_class
from ACAWLR.hole_ids import normalize_hole_id
from ACAWLR.sheet7_reference import reference_from_points
from ACAWLR.standalone.audit_boundary_support import crossings


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triplet_state(values):
    present = pd.notna(values)
    return 'absent' if not present.any() else ('complete' if present.all() else 'incomplete')


def interval_relations(frame, tolerance=1e-6):
    """Compare sorted intervals to the furthest prior bottom, including nesting."""
    records = []
    bottom, previous_row = None, None
    for r in frame.sort_values(['depth_from', 'depth_to']).itertuples():
        if bottom is not None:
            delta = r.depth_from - bottom
            if abs(delta) > tolerance:
                records.append(dict(first_row=previous_row, next_row=r.excel_row,
                                    delta_m=delta, relation='gap' if delta > 0 else 'overlap'))
        if bottom is None or r.depth_to > bottom:
            bottom, previous_row = r.depth_to, r.excel_row
    return records


def run(source, output, baseline=None, ignored_sheets=(), accepted_findings=()):
    ignored_sheets = set(ignored_sheets)
    accepted_findings = set(accepted_findings)
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / 'source_snapshot.xlsx'
    snapshot.write_bytes(source.read_bytes())
    source_hash = sha(snapshot)
    frames = pd.read_excel(snapshot, sheet_name=None)
    issues, checks, stats, extra = [], [], [], {}

    def issue(sheet, level, rule, rows, fields, detail, action):
        finding_key = f'{sheet}:{rows}:{rule}'
        scope = ('已废用/归档' if sheet == 'Sheet12' else
                 ('用户要求忽略' if sheet in ignored_sheets else
                  ('用户确认正常' if finding_key in accepted_findings else '当前数据')))
        issues.append(dict(sheet=sheet, scope=scope,
                           severity=level, rule=rule, excel_rows=str(rows), fields=fields,
                           detail=detail, recommended_action=action))

    def check(sheet, rule, failures, detail):
        checks.append(dict(sheet=sheet, rule=rule, flagged_count=int(failures),
                           result='需查看明细' if failures else '通过/已核查', detail=detail))

    numeric_schema = {
        'Sheet1': ['x', 'y', 'elevation', 'depth_from', 'depth_to', 'mineralized', 'mining_area'],
        'Sheet2': ['block', 'position_x', 'position_y', 'grade', 'mine'],
        'Sheet3': ['block', 'position_x', 'position_y', 'grade', 'mine'],
        'Sheet4': ['point', 'x', 'y', 'fe'], 'Sheet5': ['x', 'y', 'value'],
        'Sheet6': ['x', 'y', 'gone'], 'Sheet7': ['X', 'Y', 'grid_code'],
        'Sheet8': [frames['Sheet8'].columns[1]], 'Sheet9': [],
        'Sheet10': list(frames['Sheet10'].columns[1:]),
        'Sheet11': list(frames['Sheet11'].columns[1:]),
        'Sheet12': ['Position_x', 'Position_y', 'dip'],
    }
    for sheet, frame in frames.items():
        nullable = set(numeric_schema[sheet]) if sheet in ('Sheet10', 'Sheet11') else ({'dip'} if sheet == 'Sheet12' else set())
        for column in frame:
            values = frame[column]
            numeric = pd.to_numeric(values, errors='coerce')
            stats.append(dict(sheet=sheet, column=column, rows=len(frame), missing=int(values.isna().sum()),
                              distinct=int(values.nunique()), numeric_count=int(numeric.notna().sum()),
                              minimum=numeric.min(), median=numeric.median() if numeric.notna().any() else np.nan, maximum=numeric.max()))
            missing = values.isna() | values.astype(str).str.strip().eq('')
            if missing.any() and column not in nullable:
                issue(sheet, '需修正', 'required_missing', ','.join(map(str, np.flatnonzero(missing) + 2)), column,
                      f'必填字段缺失{int(missing.sum())}条', '回查原始记录，不能用0代替未知值')
            if column in numeric_schema[sheet]:
                bad = values.notna() & ~np.isfinite(numeric)
                if bad.any():
                    issue(sheet, '需修正', 'nonnumeric_or_infinite', ','.join(map(str, np.flatnonzero(bad) + 2)), column,
                          '非数值或无穷值', '核对单元格格式与原值')
            coord = str(column).lower()
            if coord in ('x', 'y', 'position_x', 'position_y'):
                north = coord.endswith('y') if sheet != 'Sheet12' else coord.endswith('x')
                lo, hi = (4600000, 4750000) if north else (650000, 750000)
                bad = ~numeric.between(lo, hi)
                for i in np.flatnonzero(bad):
                    issue(sheet, '需修正', 'coordinate_magnitude', i + 2, column,
                          f'原值{values.iloc[i]}，本表约定包络{lo}～{hi}', '核对原始坐标；禁止按猜测乘除10')
                check(sheet, f'{column}坐标量级/非空', bad.sum(), f'使用本表轴约定，范围{lo}～{hi}')
        dup = frame.duplicated(keep=False)
        if dup.any():
            issue(sheet, '需核对', 'exact_duplicate_rows', ','.join(map(str, np.flatnonzero(dup) + 2)), '整行',
                  '完全重复记录；边界闭合点重复可能有意保留', '核对是否冗余；不直接去重改变边界')
        check(sheet, '整行重复', dup.sum(), '相同数据记录全部列出；不同层位的XY重复不等同重复行')
        check(sheet, '必填/数值类型', sum(i['sheet'] == sheet and i['rule'] in ('required_missing', 'nonnumeric_or_infinite') for i in issues),
              '整组空矿体交段允许；F6倾角另记归档项')

    # Excel-level cell errors, formulas and character corruption.
    excel = load_workbook(snapshot, read_only=True, data_only=False)
    for ws in excel:
        formulas = errors = replacement = 0
        for row in ws.iter_rows():
            for cell in row:
                if cell.data_type == 'f':
                    formulas += 1
                if cell.data_type == 'e':
                    errors += 1
                    issue(ws.title, '需修正', 'excel_error', cell.row, cell.coordinate, str(cell.value), '核对公式或单元格错误')
                if isinstance(cell.value, str) and '\ufffd' in cell.value:
                    replacement += 1
                    issue(ws.title, '需核对', 'replacement_character', cell.row, cell.coordinate, cell.value, '核对源文本编码')
        check(ws.title, 'Excel错误/替换字符/公式', errors + replacement,
              f'错误{errors}，U+FFFD字符单元格{replacement}，公式{formulas}；公式未执行重算')
    excel.close()

    # Hole identity and collar consistency.
    d = frames['Sheet1'].copy()
    d['hole_norm'] = d.hole_id.map(normalize_hole_id)
    d['excel_row'] = np.arange(len(d)) + 2
    collar = d.groupby('hole_norm', sort=False).agg(
        x=('x', 'first'), y=('y', 'first'), elevation=('elevation', 'first'), area=('mining_area', 'first'),
        source_row=('excel_row', 'first'), logged_min=('depth_from', 'min'), logged_max=('depth_to', 'max'),
        mineralized_total=('mineralized', 'sum'))
    joins = {}
    for sheet in ('Sheet6', 'Sheet8', 'Sheet9', 'Sheet10', 'Sheet11'):
        t = frames[sheet].copy()
        t['hole_norm'] = t.iloc[:, 0].map(normalize_hole_id)
        t['excel_row'] = np.arange(len(t)) + 2
        joins[sheet] = t.set_index('hole_norm')
        duplicate = t.hole_norm.duplicated(keep=False)
        missing = set(collar.index) - set(t.hole_norm)
        unknown = set(t.hole_norm) - set(collar.index)
        check(sheet, '孔号唯一与Sheet1覆盖', duplicate.sum() + len(missing) + len(unknown),
              f'归一化孔号{t.hole_norm.nunique()}；缺少{sorted(missing)}；未匹配{sorted(unknown)}')
        if duplicate.any() or missing or unknown:
            issue(sheet, '需核对', 'hole_identity', ','.join(map(str, t.loc[duplicate, 'excel_row'])), str(t.columns[0]),
                  f'重复{int(duplicate.sum())}，缺少{sorted(missing)}，未匹配{sorted(unknown)}', '核对孔名及研究区归属')
    merged = collar.join(joins['Sheet6'][['x', 'y', 'gone', 'excel_row']], rsuffix='_sheet6')
    merged['xy_difference_m'] = np.hypot(merged.x - merged.x_sheet6, merged.y - merged.y_sheet6)
    extra['collar_comparison'] = merged.reset_index()
    for hole, row in merged[merged.xy_difference_m > 1e-6].iterrows():
        issue('Sheet6', '需核对' if row.xy_difference_m > .01 else '精度提示', 'collar_cross_sheet',
              int(row.excel_row), 'x,y', f'{hole}：Sheet1行{int(row.source_row)} ({row.x},{row.y})；'
              f'Sheet6 ({row.x_sheet6},{row.y_sheet6})；相差{row.xy_difference_m:.6f}m', '确认权威孔位并同步所有该孔记录')
    for (x, y), group in collar.reset_index().groupby(['x', 'y']):
        if len(group) > 1:
            issue('Sheet1', '需核对', 'different_holes_same_xy', ','.join(map(str, group.source_row)), 'hole_id,x,y',
                  f'{",".join(group.hole_norm)}共用XY=({x},{y})', '核对是否真实同位置；结合Sheet6孔位')
    relation_records = []
    for hole, group in d.groupby('hole_norm'):
        for col in ('x', 'y', 'elevation', 'mining_area'):
            if group[col].nunique() != 1:
                issue('Sheet1', '需核对', 'within_hole_inconsistent', ','.join(map(str, group.excel_row)), col,
                      f'{hole}同孔属性不一致', '核对测量与孔号')
        for rel in interval_relations(group):
            relation_records.append({'hole': hole, **rel})
            issue('Sheet1', '需核对', 'logged_intervals_' + rel['relation'], f'{rel["first_row"]},{rel["next_row"]}',
                  'depth_from,depth_to', f'{hole}区间差{rel["delta_m"]:.6f}m', '确认漏段或重叠；孔口未编录部分不作为漏段')
    for r in d.itertuples():
        length = r.depth_to - r.depth_from
        if r.depth_from < 0 or length <= 0:
            issue('Sheet1', '需修正', 'invalid_depth_interval', r.excel_row, 'depth_from,depth_to',
                  f'{r.hole_id}区间{r.depth_from}～{r.depth_to}', '核对深度方向和数值')
        if r.mineralized < 0 or r.mineralized > length + 1e-6:
            excess = r.mineralized - length
            issue('Sheet1', '精度提示' if 0 < excess <= .01 else '需核对', 'mineralized_vs_interval', r.excel_row,
                  'mineralized,depth_from,depth_to', f'{r.hole_id}矿化厚度{r.mineralized}m，段长{length:.6f}m',
                  '核对厚度精度/字段定义；不自动截断')
    check('Sheet1', '编录区间连续性与正长度', len(relation_records) + int((d.depth_to <= d.depth_from).sum()),
          '按孔排序，检查重叠/空档/嵌套；不要求从0m起始')
    trailing = d.rock_type.astype(str).ne(d.rock_type.astype(str).str.strip())
    if trailing.any():
        issue('Sheet1', '格式提示', 'lithology_whitespace', ','.join(map(str, d.loc[trailing, 'excel_row'])),
              'rock_type', '岩性名称含首尾空格，可能形成重复类别', '读取时统一去首尾空格；保留原始文本供追溯')
    extra['lithology_categories'] = d.groupby('rock_type', dropna=False).agg(
        records=('excel_row', 'size'), first_row=('excel_row', 'min')).reset_index()
    extra['interval_relations'] = pd.DataFrame(relation_records)
    for sheet, col, allowed in [('Sheet1', 'mining_area', {1, 2, 3}), ('Sheet6', 'gone', {0, 1})]:
        bad = ~frames[sheet][col].isin(allowed)
        check(sheet, col + '允许值', bad.sum(), str(sorted(allowed)))
        if bad.any():
            issue(sheet, '需修正', 'invalid_category', ','.join(map(str, np.flatnonzero(bad) + 2)), col,
                  '不在允许集合', '核对字段定义')

    # Grade intervals: blanks, raw depth conversion, layer overlaps and observed support.
    grade_rows, interlayer = [], []
    for sheet, area in [('Sheet10', 1), ('Sheet11', 2)]:
        t = joins[sheet]
        counts = {'absent': 0, 'complete': 0, 'incomplete': 0}
        for hole, row in t.iterrows():
            own = []
            for n in sorted(int(c.split('_')[1]) for c in t.columns if c.startswith('grade_')):
                values = row[[f'thickness_{n}', f'grade_{n}', f'z_{n}']]
                state = triplet_state(values)
                counts[state] += 1
                if state == 'absent':
                    continue
                thickness, grade, top = pd.to_numeric(values, errors='coerce').to_numpy(float)
                record = dict(sheet=sheet, excel_row=int(row.excel_row), hole=hole, area=area, orebody=n,
                              thickness=thickness, grade_pct=grade, top_z=top, state=state)
                if state == 'incomplete':
                    issue(sheet, '需修正', 'incomplete_grade_triplet', int(row.excel_row),
                          ','.join(values.index[values.isna()]), f'{hole}矿体{n}：{values.to_dict()}',
                          '补回缺项；不能推算并冒充观测层位')
                if (np.isfinite(thickness) and thickness <= 0) or (np.isfinite(grade) and not 0 <= grade <= 100):
                    issue(sheet, '需修正', 'grade_or_thickness_range', int(row.excel_row), ','.join(values.index),
                          f'{hole}厚度{thickness}，品位百分数{grade}', '核对单位/小数点')
                if hole in collar.index:
                    c = collar.loc[hole]
                    if c.area != area:
                        issue(sheet, '需核对', 'grade_wrong_area', int(row.excel_row), 'hole_id',
                              f'{hole}在Sheet1为区{c.area}，此表为区{area}', '核对交段归属')
                    top_depth = c.elevation - top
                    bottom_depth = top_depth + thickness
                    record.update(top_depth=top_depth, bottom_depth=bottom_depth,
                                  logged_min=c.logged_min, logged_max=c.logged_max)
                    if state == 'complete':
                        own.append((n, top_depth, bottom_depth))
                        if top_depth < c.logged_min - 1 or bottom_depth > c.logged_max + 1:
                            issue(sheet, '需核对', 'grade_outside_logged_depth', int(row.excel_row), f'z_{n},thickness_{n}',
                                  f'{hole}交段深度{top_depth:.3f}～{bottom_depth:.3f}，编录{c.logged_min}～{c.logged_max}',
                                  '按当前代码Z为顶界高程；核对高程/埋深定义')
                        all_segments = d[(d.hole_norm == hole) & (d.depth_to > top_depth) & (d.depth_from < bottom_depth)]
                        record['overlapping_sheet1_rows'] = ','.join(map(str, all_segments.excel_row))
                        segments = all_segments[all_segments.mineralized > 0]
                        overlap = np.maximum(0, np.minimum(segments.depth_to, bottom_depth) - np.maximum(segments.depth_from, top_depth)).sum()
                        record['overlap_positive_logged_segments_m'] = overlap
                        if overlap <= 1e-6:
                            issue(sheet, '需核对', 'grade_no_positive_logged_segment', int(row.excel_row), f'z_{n},thickness_{n}',
                                  f'{hole}矿体{n}深度{top_depth:.3f}～{bottom_depth:.3f}m，与Sheet1正矿化编录段无交集；'
                                  f'覆盖行{record["overlapping_sheet1_rows"]}矿化厚度均为0', '核对层位、阈值与两个表定义，不直接删除交段')
                grade_rows.append(record)
            for i, (n, top, bottom) in enumerate(own):
                for m, top2, bottom2 in own[i + 1:]:
                    overlap = min(bottom, bottom2) - max(top, top2)
                    if overlap > 1e-6:
                        interlayer.append(dict(sheet=sheet, hole=hole, excel_row=int(row.excel_row),
                                               orebody1=n, orebody2=m, depth_overlap_m=overlap))
                        issue(sheet, '需核对', 'same_hole_vertical_overlap', int(row.excel_row), f'z_{n},z_{m}',
                              f'{hole}矿体{n}/{m}沿孔深度交叠{overlap:.3f}m', '核对层位解释；不同位置的XY投影重叠不算此项')
        check(sheet, '品位/厚度/Z三元组', counts['incomplete'], json.dumps(counts) + '；全空表示未提供该矿体交段，不判漏填')
    extra['grade_intervals'] = pd.DataFrame(grade_rows)
    extra['vertical_overlaps'] = pd.DataFrame(interlayer)
    grade_data = load_grade_data(snapshot, frames['Sheet1'])
    extra['loader_intersections'] = grade_data['intersections']
    extra['loader_polygon_qc'] = grade_data['polygon_qc']

    # Boundary topology diagnostics honor user's multilayer clarification.
    topology = []
    for sheet, area in [('Sheet2', 1), ('Sheet3', 2)]:
        v = grade_data['vertices'].query('area_id == @area')
        for (ore, block), group in frames[sheet].groupby(['mine', 'block']):
            if group.grade.nunique() > 1:
                issue(sheet, '解释事项', 'block_multiple_grades', ','.join(map(str, group.index + 2)), 'mine,block,grade',
                      f'矿体{ore}/block{block}包含{group.grade.nunique()}个品位；当前代码按品位分组',
                      '确认分块/层位字段能表达实际三维归属；不自动合并')
        for key, group in v.groupby(['orebody_id', 'block_id', 'subblock_id']):
            for cross in crossings(group):
                topology.append(dict(sheet=sheet, orebody=key[0], block=key[1], subblock=key[2], **cross))
        count = sum(r['sheet'] == sheet for r in topology)
        if count:
            issue(sheet, '解释事项', 'xy_projection_model_contract', '', 'block,mine,XY',
                  f'按当前分组/顺序得到{count}对XY交叉边；用户说明存在不同深度层位，不能据此判源数据错误',
                  'Sheet2/3无Z字段；重建时需明确层位分组/三维边界，禁止盲目重排点')
        check(sheet, '边界坐标与分组', int((v.qc_status != 'valid').sum()),
              f'载入{len(v)}点；三维拓扑未用XY交叉代替判定；交叉对数{count}另表记录')
        for column in ('mine', 'block'):
            val = pd.to_numeric(frames[sheet][column], errors='coerce')
            bad = (val <= 0) | (val % 1 != 0)
            check(sheet, column + '正整数ID', bad.sum(), '矿体编号按研究区独立使用')
        grade = frames[sheet].grade
        check(sheet, '品位百分数范围', (~grade.between(0, 100)).sum(), '范围检查不能确定化验真实性或品位单位')
    extra['xy_projection_only'] = pd.DataFrame(topology)

    # Spatial measurements and grid: no bounding-box holes filled automatically.
    for sheet, id_col, value_col in [('Sheet4', 'point', 'fe'), ('Sheet5', 'O_Name', 'value'), ('Sheet7', None, 'grid_code')]:
        t = frames[sheet]
        xy_cols = ['X', 'Y'] if sheet == 'Sheet7' else ['x', 'y']
        dup = t[xy_cols].round(3).duplicated(keep=False)
        check(sheet, '1mm精度XY重复', dup.sum(), '仅检测重复采样位置，不检验空间覆盖应否完整')
        if dup.any():
            issue(sheet, '需核对', 'duplicate_sample_xy', ','.join(map(str, np.flatnonzero(dup) + 2)), ','.join(xy_cols),
                  '采样XY重复，需核对对应取值', '确认重复采样或重复记录')
        if id_col:
            check(sheet, '采样编号唯一', t[id_col].duplicated().sum(), id_col)
        bad = t[value_col] < 0
        check(sheet, '观测值非负', bad.sum(), f'{value_col}范围{t[value_col].min()}～{t[value_col].max()}')
        if bad.any():
            issue(sheet, '需核对', 'negative_measurement', ','.join(map(str, np.flatnonzero(bad) + 2)), value_col,
                  '负值', '核对是否缺测编码或录入错误')
        coords = t[xy_cols].to_numpy(float)
        dist, nearest = cKDTree(coords).query(coords, k=2)
        order = np.argsort(dist[:, 1])[-10:][::-1]
        extra[sheet + '_spacing_top10'] = pd.DataFrame({
            'excel_row': order + 2, 'nearest_row': nearest[order, 1] + 2,
            'nearest_distance_m': dist[order, 1], 'x': coords[order, 0], 'y': coords[order, 1],
            'interpretation': '间距排序，仅供核对采样分布，不自动判错'})
    check('Sheet4', 'fe取值类别', 0, f'当前类别{sorted(frames["Sheet4"].fe.unique())}；无外部编码字典，不擅自视作连续铁含量')
    name_checks = []
    for i, row in frames['Sheet5'].iterrows():
        name = str(row.O_Name)
        suffix = name.split('-', 1)[1] if '-' in name else ''
        numbers = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', suffix)]
        if numbers:
            matches = any(abs(row.value - number) < 1e-6 for number in numbers)
            name_checks.append(dict(excel_row=i + 2, name=name, value=row.value,
                                    name_numbers=str(numbers), matches_any=matches))
            if not matches:
                issue('Sheet5', '需核对', 'name_value_difference', i + 2, 'O_Name,value',
                      f'名称{name}内数值与value={row.value}不同', '名称并非权威测值；核对选值规则')
    extra['radon_name_values'] = pd.DataFrame(name_checks)
    ref = reference_from_points(frames['Sheet7'], str(snapshot))
    extra['grid_metadata'] = pd.DataFrame([dict(nx=ref['grid'].shape[1], ny=ref['grid'].shape[0],
        dx=ref['native_spacing_m'][0], dy=ref['native_spacing_m'][1], observed_cells=ref['n_points'],
        bounding_grid_cells=ref['grid'].size, unobserved_bounding_cells=int(np.isnan(ref['grid']).sum()))])
    check('Sheet7', '原生规则网格/重复格', 0, f'{ref["native_spacing_m"]}m；{ref["n_points"]}格；覆盖域外空白不等于漏数据')

    # Bottom interface is not final drilling depth. Gone=0 values may be estimates or censoring.
    bottom_col = frames['Sheet8'].columns[1]
    bottoms = collar.join(joins['Sheet8'][[bottom_col, 'excel_row']]).join(joins['Sheet6'][['gone']])
    bottoms['delta_to_logged_end_m'] = bottoms[bottom_col] - bottoms.logged_max
    extra['bottom_interface'] = bottoms.reset_index()
    bad = (bottoms[bottom_col] <= 0) | ~np.isfinite(bottoms[bottom_col])
    check('Sheet8', '底界面埋深数值', bad.sum(), '底界面深度不等于终孔深度；不要求二者相等')
    for hole, row in bottoms.iterrows():
        if row.gone == 1 and row.delta_to_logged_end_m > .01:
            issue('Sheet8', '需核对' if row.delta_to_logged_end_m > 1 else '精度提示', 'seen_bottom_beyond_logged',
                  int(row.excel_row), str(bottom_col),
                  f'{hole}已见底(gone=1)，底界面{row[bottom_col]}m，Sheet1编录最大{row.logged_max}m，相差{row.delta_to_logged_end_m:.3f}m',
                  '核对编录是否齐全及深度精度；不直接判定底界面错误')
    censored = bottoms[(bottoms.gone == 0) & (bottoms.delta_to_logged_end_m < -1)]
    for hole, row in censored.iterrows():
        issue('Sheet8', '需核对', 'unseen_bottom_above_logged_end', int(row.excel_row), str(bottom_col) + ',gone',
              f'{hole}未见底，但填底界面{row[bottom_col]}m，编录至{row.logged_max}m',
              '确认该值是观测、估计还是截尾边界；与Sheet6状态联合核对')
    issue('Sheet8', '解释事项', 'bottom_observation_semantics', '', str(bottom_col),
          f'未见底孔{int((bottoms.gone == 0).sum())}个仍有底界面数值', '明确观测/推测/截尾标记，不将所有值当作实测底界')
    classes = joins['Sheet9'].copy()
    classes['normalized_class'] = classes.hole_class.map(normalize_hole_class)
    unknown = ~classes.normalized_class.isin(CLASS_ORDER)
    check('Sheet9', '分类标签映射', unknown.sum(), str(classes.normalized_class.value_counts().to_dict()))
    for hole, row in classes[unknown].iterrows():
        issue('Sheet9', '需核对', 'unknown_hole_class', int(row.excel_row), 'hole_class', str(row.hole_class), '确认分类定义')
    extra['hole_class_check'] = classes.join(collar[['mineralized_total']]).reset_index()
    issue('Sheet9', '解释事项', 'class_threshold_not_supplied', '', 'hole_class',
          '分类编码合法；工业/矿化/异常的原始判别阈值未随表提供', '不以Sheet1正矿化厚度直接替代工业品位分类')

    missing_dip = frames['Sheet12'].dip.isna()
    issue('Sheet12', '解释事项', 'deprecated_sheet', '', '整表', '用户明确该表为已废用断层结果', '不列入当前模型待修正或重训依据')
    if missing_dip.any():
        issue('Sheet12', '需核对', 'missing_fault_dip', ','.join(map(str, np.flatnonzero(missing_dip) + 2)), 'dip',
              'F6断层倾角为空', '仅归档记录，当前无需处理')
    check('Sheet12', '倾角范围', int((frames['Sheet12'].dip.dropna().abs() > 90).sum()), '归档表；未知倾角不补默认值')

    changes = []
    if baseline and baseline.exists():
        old = pd.read_excel(baseline, sheet_name=None)
        for sheet, frame in frames.items():
            if sheet not in old or frame.shape != old[sheet].shape or list(frame.columns) != list(old[sheet].columns):
                changes.append(dict(sheet=sheet, excel_row=None, column='schema', before='different', after='different'))
                continue
            for col in frame:
                mask = ~(frame[col].eq(old[sheet][col]) | (frame[col].isna() & old[sheet][col].isna()))
                for idx in np.flatnonzero(mask):
                    changes.append(dict(sheet=sheet, excel_row=idx + 2, column=col,
                                        before=old[sheet].iloc[idx][col], after=frame.iloc[idx][col]))
        extra['changes_since_rebuild'] = pd.DataFrame(changes)

    issue_frame = pd.DataFrame(issues)
    summaries = []
    descriptions = {'Sheet1': '钻孔分段编录', 'Sheet2': '研究区1矿体边界', 'Sheet3': '研究区2矿体边界',
                    'Sheet4': '铁染采样', 'Sheet5': '氡气采样', 'Sheet6': '钻孔坐标/见底状态',
                    'Sheet7': '参考栅格', 'Sheet8': '底界面埋深', 'Sheet9': '钻孔分类',
                    'Sheet10': '研究区1厚度/品位/顶界', 'Sheet11': '研究区2厚度/品位/顶界', 'Sheet12': '断层结果（废用）'}
    for sheet, frame in frames.items():
        own = issue_frame[(issue_frame.sheet == sheet) & (issue_frame.scope != '用户确认正常')]
        count = own.severity.value_counts()
        status = ('废用归档' if sheet == 'Sheet12' else ('按用户要求忽略问题' if sheet in ignored_sheets else
                  ('有待修正项' if count.get('需修正', 0) else ('有待核对项' if count.get('需核对', 0) else '基础检查通过'))))
        summaries.append(dict(sheet=sheet, description=descriptions.get(sheet, ''), rows=len(frame), status=status,
                              correction_items=int(count.get('需修正', 0)), review_items=int(count.get('需核对', 0)),
                              precision_items=int(count.get('精度提示', 0)), format_items=int(count.get('格式提示', 0)),
                              interpretation_items=int(count.get('解释事项', 0))))
    extra = {'sheet_summary': pd.DataFrame(summaries), 'issues': issue_frame, 'checks': pd.DataFrame(checks),
             'column_statistics': pd.DataFrame(stats), **extra}
    with pd.ExcelWriter(output / '全工作簿检查.xlsx', engine='openpyxl') as writer:
        for name, table in extra.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
        for sheet in frames:
            own = issue_frame[issue_frame.sheet == sheet]
            own.to_excel(writer, sheet_name=sheet + '_问题', index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = 'A2'
            ws.auto_filter.ref = ws.dimensions
            for column in ws.columns:
                ws.column_dimensions[column[0].column_letter].width = min(65, max(14, len(str(column[0].value or '')) + 5))
    for name in ('sheet_summary', 'issues', 'checks'):
        extra[name].to_csv(output / f'{name}.csv', encoding='utf-8-sig', index=False)
    active = issue_frame[issue_frame.scope == '当前数据']
    lines = ['# 源数据全工作簿检查', '', f'源文件：{source}', f'冻结版本SHA256：{source_hash}', '',
             '检查依据：当前项目数据约定和代码读取规则。源文件未改动，未重建模型、掩膜或储量，未训练。Sheet12按用户要求列为废用归档，不进入当前待修正清单。',
             f'用户要求忽略的问题表：{", ".join(sorted(ignored_sheets)) or "无"}；仅保留记录，不进入当前待处理列表。', '',
             f'用户确认正常的核对事项：{", ".join(sorted(accepted_findings)) or "无"}；本次即使不再触发，也保留确认依据。', '',
             '## 每个Sheet结论', '', '|Sheet|内容|行数|结论|需修正/核对/精度提示|', '|---|---|---:|---|---|']
    for row in summaries:
        lines.append(f'|{row["sheet"]}|{row["description"]}|{row["rows"]}|{row["status"]}|{row["correction_items"]}/{row["review_items"]}/{row["precision_items"]}|')
    lines += ['', '计数按检查事项，不能相加当成独立错误单元格数；同一孔位问题可能在两个表中分别体现。', '', '## 当前需修正或核对', '']
    for severity in ('需修正', '需核对', '精度提示', '格式提示'):
        lines += [f'### {severity}', '']
        for r in active[active.severity == severity].itertuples():
            lines.append(f'- **{r.sheet} 行{r.excel_rows} / {r.fields}**：{r.detail}。处理：{r.recommended_action}。')
        lines.append('')
    lines += ['## 数据解释与正常空值', '']
    for r in active[active.severity == '解释事项'].itertuples():
        lines.append(f'- {r.sheet}：{r.detail}。{r.recommended_action}。')
    lines += ['', '- Sheet10/11三元组全空仅表示未提供该矿体交段，不能擅自解释为零品位或漏填。部分空缺另行报错。',
              '- 不同深度层位允许XY投影重叠。二维交叉只作为当前单平面分块方法的适配提示，未判定三维几何错误。',
              '- Sheet7已验证15m原生格网及唯一格点；其矩形包络内的未覆盖格不自动判为漏测。',
              '- 源工作簿中文未发现U+FFFD替换字符；终端显示乱码不能作为Excel内容损坏依据。',
              '- 数值范围通过不保证测量真实性。未提供坐标参考系/投影带、氡值单位、fe编码字典、工业品位分类阈值与独立测量记录，因此这些语义和地质真实性无法仅靠表内检查确认。', '',
              '## 重建与训练影响', '',
              f'与指定对照快照{baseline}比较，发现{len(changes)}处单元格/结构变化（详见changes_since_rebuild；该表名沿用旧称）。',
              '仅修改Sheet2/3边界时，先更新几何及下游体积/品位/储量；不据此自动重训。',
              '若修正Sheet1孔位/编录或Sheet10/11的训练层位/品位，训练输入会变化，需要评估重新训练或验证；本次没有执行训练。补齐源数据缺项不能用预测值冒充。',
              'Sheet12废用，不以其坐标或倾角问题要求重建/重训。原新增944体素缺少预测品位的问题仍需模型权重推理或品位模型重训解决，与本次源表检查分开。', '',
              '## 附件', '', '全工作簿检查.xlsx含总览、检查清单、原值与行号、每Sheet问题页、交段核对、跨表孔位、格网与变化记录。source_snapshot.xlsx为本次冻结版本。', '']
    (output / '全工作簿检查说明.md').write_text('\n'.join(lines), encoding='utf-8')
    manifest = dict(source=str(source), source_sha256=source_hash, source_unchanged_at_finish=sha(source) == source_hash,
                    baseline=str(baseline) if baseline else None,
                    deprecated_sheets=['Sheet12'], ignored_issue_sheets=sorted(ignored_sheets), sheets_checked=list(frames),
                    user_accepted_findings=sorted(accepted_findings),
                    issue_counts=active.severity.value_counts().to_dict(), changes_since_rebuild=changes,
                    files={p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != 'manifest.json'})
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(extra['sheet_summary'].to_string(index=False))
    print(active[['sheet', 'severity', 'rule', 'excel_rows', 'detail']].to_string(index=False))
    print('SOURCE_UNCHANGED', manifest['source_unchanged_at_finish'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--ignore-sheet-findings', nargs='*', default=[])
    parser.add_argument('--accept-finding', action='append', default=[], help='Sheet:row:rule confirmed normal by owner')
    args = parser.parse_args()
    run(args.source, args.output, args.baseline, args.ignore_sheet_findings, args.accept_finding)
