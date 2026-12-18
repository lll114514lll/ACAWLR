#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""数据工具模块 — 从 build_drillhole_data.py 迁移的精简版"""

import os, re
import numpy as np
import pandas as pd

# ==============================================================================
# 常量
# ==============================================================================

OXIDIZED_COLORS = {'红色', '褐色', '紫红色', '黄色', '黄褐色', '灰褐色', '褐红色', '红棕色'}
REDUCED_COLORS = {'灰色', '灰白色', '黑色', '深灰色', '浅灰色', '绿色', '灰绿色'}
REDUCED_LITHOLOGIES = {'炭', '碳质泥岩', '炭质泥岩'}

KNOWN_GRAINS = [
    '泥岩', '粉砂岩', '细砂岩', '中砂岩', '粗砂岩', '砾岩',
    '砂砾岩', '粗砾岩', '砂岩', '砾石',
]
SPECIAL_LITHOLOGIES = ['炭', '碳质泥岩']

# 全项目岩性过滤契约：仅保留三类碎屑岩及已有碳质特殊岩性。
# 这些词只用于岩性字段，不应对普通说明文本做全局替换。
FORBIDDEN_LITHOLOGY_TERMS = (
    '蚀变', '花岗岩', '火山岩', '凝灰岩', '英安岩', '玄武岩',
    '变质岩', '石英岩', '大理岩', '片麻岩', '角砾岩', '未识别', '未知',
    '其他',
)
VALID_LITHOLOGY_GROUPS = frozenset({
    '炭', '碳质泥岩', '粉砂岩类', '砂岩类', '泥岩类',
})

PROVENANCE_CONFIG = {
    1: {'direction': (0.0, -1.0), 'label': '矿区1物源 (正北→南)'},
    2: {'direction': (0.0, -1.0), 'label': '矿区2物源 (正北→南)'},
    3: {'direction': (-1.0, 0.0), 'label': '矿区3物源 (正东→西)'},
}

DRILLHOLE_PATH = r"B:\课题组\基于地质约束的人工智能找矿\drillhole.xlsx"

# ==============================================================================
# 岩性解析
# ==============================================================================

def parse_lithology(rock_type: str):
    """将颜色+粒度组合解析为颜色和粒度两个独立字段。
    策略: 先匹配粒度(后缀), 剩余部分即为颜色(含修饰前缀)。
    """
    if not isinstance(rock_type, str):
        return ('未知', '未知')
    s = rock_type.strip()
    for sp in SPECIAL_LITHOLOGIES:
        if sp in s:
            return (sp, None)
    for grain in sorted(KNOWN_GRAINS, key=len, reverse=True):
        if s.endswith(grain):
            color = s[:-len(grain)].strip()
            return (color if color else '未识别', grain)
    return (s, '未识别')

def parse_rock_types(df):
    """解析所有 rock_type, 添加 color 和 grain_size 列。"""
    parsed = df['rock_type'].apply(parse_lithology)
    df['color'] = parsed.apply(lambda x: x[0])
    df['grain_size'] = parsed.apply(lambda x: x[1] if x[1] else x[0])
    df['grain_size'] = df['grain_size'].apply(
        lambda g: re.sub(r'[^一-鿿\w]', '', str(g)) if isinstance(g, str) else g)
    n_colors = df['color'].nunique()
    n_grains = df['grain_size'].nunique()
    print(f"  岩性解析完成: {n_colors} 种颜色, {n_grains} 种粒度/特殊岩性")
    return df

def _compress_lithology(grain_or_rock):
    """压缩为项目允许的岩性组；未允许岩性返回 ``None``。"""
    if grain_or_rock is None or (isinstance(grain_or_rock, float) and np.isnan(grain_or_rock)):
        return None
    s = str(grain_or_rock).strip()
    if not s or any(term in s for term in FORBIDDEN_LITHOLOGY_TERMS):
        return None
    if '炭' in s and '泥' not in s:
        return '炭'
    if '碳质泥岩' in s or '炭质泥岩' in s:
        return '泥岩类'
    if '粉砂岩' in s:
        return '粉砂岩类'
    if any(w in s for w in ['砾岩', '粗砾', '砾石', '砂砾',
                              '粗砂岩', '中砂岩', '细砂岩', '砂岩']):
        return '砂岩类'
    if '泥岩' in s:
        return '泥岩类'
    return None


def filter_allowed_lithologies(df, group_col='lith_group', verbose=True):
    """删除非目标岩性记录，返回只含允许岩性组的副本。"""
    if group_col not in df.columns:
        raise KeyError(f'缺少岩性组列: {group_col}')
    mask = df[group_col].isin(VALID_LITHOLOGY_GROUPS)
    removed = df.loc[~mask]
    result = df.loc[mask].copy()
    if verbose and len(removed):
        thickness_col = 'seg_thickness'
        removed_thickness = (pd.to_numeric(removed[thickness_col], errors='coerce').sum()
                             if thickness_col in removed.columns else 0.0)
        if 'mineralized' in removed.columns:
            positive = int((pd.to_numeric(removed['mineralized'], errors='coerce').fillna(0) > 0).sum())
        else:
            positive = 0
        removed_holes = removed['hole_id'].nunique() if 'hole_id' in removed.columns else 0
        print(f'  非目标岩性已删除: {len(removed)} 段, {removed_holes} 孔, '
              f'厚度={removed_thickness:.2f}m, 矿化段={positive}')
    return result

# ==============================================================================
# 数据读取
# ==============================================================================

def quarantine_confirmed_coordinate_outliers(
        df, *, area_col='mining_area', hole_col='hole_id',
        x_col='x', y_col='y', area2_x_value=708685.0,
        value_tolerance=1.0):
    """Audit the suspected Area 2 coordinate outlier without changing data."""
    if df is None:
        return df, {'applied': False, 'reason': 'dataframe_is_none'}
    previous = getattr(df, 'attrs', {}).get('coordinate_qc_audit', {})
    if previous.get('version') == 'coordinate_qc_area2_x_audit_v2':
        audit = dict(previous)
        audit.update({
            'applied': False,
            'idempotent_reuse': True,
            'reason': 'already_audited_no_removal',
        })
        return df.copy(), audit

    result = df.copy()
    audit = {
        'version': 'coordinate_qc_area2_x_audit_v2',
        'rule': 'confirmed_area2_x_value',
        'applied': False,
        'area': 2,
        'coordinate': x_col,
        'confirmed_value': float(area2_x_value),
        'tolerance': float(value_tolerance),
        'removed_rows': 0,
        'removed_holes': 0,
        'records': [],
    }
    required = {area_col, hole_col, x_col}
    if not required.issubset(result.columns) or result.empty:
        audit['reason'] = 'required_columns_missing_or_empty'
        result.attrs['coordinate_qc_audit'] = audit
        return result, audit

    area_values = pd.to_numeric(result[area_col], errors='coerce')
    x_values = pd.to_numeric(result[x_col], errors='coerce')
    candidate = (area_values.eq(2) & x_values.notna() &
                 (x_values.sub(float(area2_x_value)).abs() <=
                  float(value_tolerance)))
    area_x = x_values[area_values.eq(2)].dropna()
    if len(area_x):
        q1 = float(area_x.quantile(0.25))
        q3 = float(area_x.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 5.0 * iqr
        upper_bound = q3 + 5.0 * iqr
        audit.update({
            'q1': q1, 'q3': q3, 'iqr': float(iqr),
            'lower_bound': float(lower_bound),
            'upper_bound': float(upper_bound),
        })
        candidate &= ((x_values < lower_bound) | (x_values > upper_bound))
    if not candidate.any():
        audit['reason'] = 'confirmed_value_not_outside_area2_iqr'
        result.attrs['coordinate_qc_audit'] = audit
        return result, audit

    candidate_holes = result.loc[candidate, hole_col].map(
        lambda value: str(value).strip().casefold()).dropna().unique()
    hole_keys = result[hole_col].map(
        lambda value: str(value).strip().casefold())
    hole_mask = area_values.eq(2) & hole_keys.isin(candidate_holes)
    for hole in candidate_holes:
        hole_rows = result.index[hole_mask & hole_keys.eq(hole)]
        audit['records'].append({
            'area': 2,
            'hole_id': hole,
            'source_rows': [str(index) for index in hole_rows.tolist()],
            'x_values': [float(value) for value in pd.to_numeric(
                result.loc[hole_rows, x_col], errors='coerce').dropna().tolist()],
            'reason': 'confirmed_area2_x_outlier',
        })

    audit.update({
        'detected': True,
        'quarantined': False,
        'reason': 'detected_but_preserved_by_audit_only_policy',
        'detected_rows': int(hole_mask.sum()),
        'detected_holes': int(len(candidate_holes)),
    })
    result.attrs['coordinate_qc_audit'] = audit
    print(f'  [WARN][QC] Area 2 suspected x≈{area2_x_value:.0f}: '
          f"detected {audit['detected_holes']} holes and "
          f"{audit['detected_rows']} rows; preserving original data by audit policy.")
    return result, audit


def read_drillhole_data(path=None):
    """读取钻孔编录Excel, 执行清洗和岩性解析。"""
    if path is None: path = DRILLHOLE_PATH
    print(f"读取钻孔编录: {path}")
    df = pd.read_excel(path)
    required = ['hole_id', 'x', 'y', 'depth_from', 'depth_to', 'rock_type']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Excel缺少必需列: {missing}. 当前列: {list(df.columns)}")
    if 'mineralized' not in df.columns:
        df['mineralized'] = np.nan
    if 'elevation' in df.columns:
        print(f"  检测到 elevation (标高): 均值={df['elevation'].mean():.1f}m")
    if 'mining_area' in df.columns:
        areas = df['mining_area'].dropna().unique()
        print(f"  检测到 mining_area: {len(areas)} 个矿区 {sorted(areas)}")
    print(f"  总行数: {len(df)}, 钻孔数: {df['hole_id'].nunique()}")
    df = parse_rock_types(df)
    df['depth_from'] = pd.to_numeric(df['depth_from'], errors='coerce')
    df['depth_to'] = pd.to_numeric(df['depth_to'], errors='coerce')
    mask = df['depth_from'] > df['depth_to']
    if mask.any():
        df.loc[mask, ['depth_from', 'depth_to']] = df.loc[mask, ['depth_to', 'depth_from']].values
    if df['mineralized'].notna().sum() > 0:
        print(f"  矿化数据: {int((df['mineralized']>0).sum())}/{len(df)} 条矿化")
    else:
        df['mineralized'] = 0.0
    return df


def derive_interval_geometry(df, reference_source=None,
                             elevation_col='elevation',
                             depth_from_col='depth_from',
                             depth_to_col='depth_to',
                             mining_area_col='mining_area'):
    """根据最终区间端点原子重算厚度、绝对高程和基准深度列。"""
    required = {depth_from_col, depth_to_col}
    if not required.issubset(df.columns):
        raise ValueError(f"derive_interval_geometry 缺少列: {sorted(required-set(df.columns))}")
    result = df.copy()
    if elevation_col in result.columns:
        elevation = pd.to_numeric(result[elevation_col], errors='coerce')
    else:
        elevation = pd.Series(0.0, index=result.index, dtype=np.float64)
        result[elevation_col] = elevation
    if elevation.isna().any():
        raise ValueError(f'{elevation_col} 存在无法转换的空值')
    depth_from = pd.to_numeric(result[depth_from_col], errors='coerce')
    depth_to = pd.to_numeric(result[depth_to_col], errors='coerce')
    if depth_from.isna().any() or depth_to.isna().any():
        raise ValueError('区间深度存在无法转换的空值')

    reference_df = reference_source if reference_source is not None else result
    if elevation_col in reference_df.columns:
        reference_elevation = pd.to_numeric(
            reference_df[elevation_col], errors='coerce')
    else:
        reference_elevation = pd.Series(
            0.0, index=reference_df.index, dtype=np.float64)
    if reference_elevation.isna().all():
        raise ValueError('reference source 没有有效孔口标高')

    if mining_area_col in result.columns:
        if result[mining_area_col].isna().any():
            raise ValueError(f'{mining_area_col} 存在空值')
        if mining_area_col not in reference_df.columns:
            raise ValueError('reference source 缺少 mining_area')
        ref_table = pd.DataFrame({
            mining_area_col: reference_df[mining_area_col].values,
            '_reference_elevation': reference_elevation.values,
        }).groupby(mining_area_col)['_reference_elevation'].max()
        ref = result[mining_area_col].map(ref_table)
        if ref.isna().any():
            missing = result.loc[ref.isna(), mining_area_col].unique().tolist()
            raise ValueError(f'矿区缺少冻结参考高程: {missing}')
        ref_scope = 'per_mining_area'
    else:
        ref = pd.Series(float(reference_elevation.max()), index=result.index)
        ref_scope = 'global'

    z_top = elevation - depth_from
    z_bottom = elevation - depth_to
    z_center = (z_top + z_bottom) / 2.0
    geometry = pd.DataFrame({
        'z_top_absolute': z_top,
        'z_bottom_absolute': z_bottom,
        'z_center_absolute': z_center,
        'z_absolute': z_center,
        'z': z_center,
        'seg_thickness': (depth_to - depth_from).abs(),
        'reference_elevation': ref.astype(float),
        'reference_elevation_scope': ref_scope,
        'depth_ref_top': ref - z_top,
        'depth_ref_bottom': ref - z_bottom,
        'depth_ref_center': ref - z_center,
        'depth_from_reference': ref - z_center,
    }, index=result.index)
    for col in geometry.columns:
        result[col] = geometry[col]
    return result


def assign_orebody_event_ids(df, hole_col='hole_id', from_col='depth_from',
                              to_col='depth_to', mineralized_col='mineralized',
                              continuity_tol=0.01):
    """为原子区间标注连续矿化事件，不合并或复制分类样本。"""
    required = {hole_col, from_col, to_col, mineralized_col}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"assign_orebody_event_ids 缺少列: {missing}")
    if df[hole_col].isna().any():
        raise ValueError(f'{hole_col} 存在空值，无法标注矿体事件')

    result = df.copy()
    if 'source_interval_id' not in result.columns:
        result['source_interval_id'] = np.arange(len(result), dtype=np.int64)
    result['orebody_event_id'] = pd.Series(pd.NA, index=result.index, dtype='string')

    group_cols = (["mining_area", hole_col]
                  if 'mining_area' in result.columns else [hole_col])
    groupby_key = group_cols if len(group_cols) > 1 else group_cols[0]
    for group_key, group in result.groupby(groupby_key, sort=False):
        ordered = group.sort_values(
            [from_col, 'source_interval_id'], kind='mergesort')
        event_no = 0
        previous_to = None
        in_event = False
        for idx, row in ordered.iterrows():
            is_positive = float(row[mineralized_col]) > 0
            is_contiguous = (in_event and previous_to is not None and
                             abs(float(previous_to) - float(row[from_col])) < continuity_tol)
            if not is_positive:
                in_event = False
                previous_to = None
                continue
            if not is_contiguous:
                event_no += 1
            key_parts = group_key if isinstance(group_key, tuple) else (group_key,)
            key_text = '|'.join(str(part) for part in key_parts)
            result.at[idx, 'orebody_event_id'] = f'{key_text}|ORE{event_no:04d}'
            previous_to = row[to_col]
            in_event = True
    return result


def merge_consecutive_mineralized(df, hole_col='hole_id', from_col='depth_from',
                                  to_col='depth_to', mineralized_col='mineralized',
                                  fill_ratio=0.8, continuity_tol=0.01,
                                  set_target=True, verbose=True,
                                  attribute_columns=('rock_type', 'grain_size', 'color')):
    """
    合并同孔、连续、充分矿化且关键地质属性一致的区间。

    该函数只用于事件级聚合；分类训练应保留原子区间。存在于输入中的
    ``attribute_columns`` 必须逐列一致，以免把后续区间的地质特征吞并。

    连续条件:
      1. 当前段和下一段 mineralized > 0；
      2. 当前段 depth_to 与下一段 depth_from 在 continuity_tol 内相接；
      3. 两段矿化厚度均达到各自段厚的 fill_ratio 以上；
      4. 输入中存在的关键地质属性列逐列一致。

    返回与输入同列的 DataFrame；若 set_target=True, 合并段 target 置为 1。
    """
    if mineralized_col not in df.columns:
        return df
    required = {hole_col, from_col, to_col, mineralized_col}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"merge_consecutive_mineralized 缺少列: {missing}")

    if df[hole_col].isna().any():
        raise ValueError(f'{hole_col} 存在空值，禁止静默丢弃区间')
    if 'mining_area' in df.columns and df['mining_area'].isna().any():
        raise ValueError('mining_area 存在空值，禁止静默丢弃区间')
    group_cols = (["mining_area", hole_col]
                  if 'mining_area' in df.columns else [hole_col])
    work = df.copy().sort_values(group_cols + [from_col]).reset_index(drop=True)
    new_rows = []
    n_orig_ore = int((work[mineralized_col] > 0).sum())

    groupby_key = group_cols if len(group_cols) > 1 else group_cols[0]
    for _, group in work.groupby(groupby_key, sort=False):
        group = group.reset_index(drop=True)
        i = 0
        while i < len(group):
            row = group.iloc[i]
            if row[mineralized_col] <= 0:
                new_rows.append(row.to_dict())
                i += 1
                continue

            merged = row.to_dict()
            seg_thick = abs(row[to_col] - row[from_col])
            if row[mineralized_col] < seg_thick * fill_ratio:
                new_rows.append(merged)
                i += 1
                continue

            j = i + 1
            current = row
            comparable_attributes = [c for c in attribute_columns if c in group.columns]
            while j < len(group):
                next_row = group.iloc[j]
                next_seg = abs(next_row[to_col] - next_row[from_col])
                attributes_match = all(
                    (pd.isna(current[c]) and pd.isna(next_row[c])) or
                    current[c] == next_row[c]
                    for c in comparable_attributes)
                if (next_row[mineralized_col] > 0 and
                    abs(current[to_col] - next_row[from_col]) < continuity_tol and
                    next_row[mineralized_col] >= next_seg * fill_ratio and
                    attributes_match):
                    merged[to_col] = next_row[to_col]
                    merged[mineralized_col] += next_row[mineralized_col]
                    current = next_row
                    j += 1
                else:
                    break
            if set_target:
                merged['target'] = 1
            if 'seg_thickness' in merged:
                merged['seg_thickness'] = abs(
                    float(merged[to_col]) - float(merged[from_col]))
            new_rows.append(merged)
            i = j

    result = pd.DataFrame(new_rows)
    if verbose:
        if mineralized_col in result.columns:
            n_new_ore = int((result[mineralized_col] > 0).sum())
        else:
            n_new_ore = 0
        if len(result) < len(work) or n_new_ore != n_orig_ore:
            print(f"  连续矿化段合并: {len(work)}→{len(result)} 段 "
                  f"(矿化段 {n_orig_ore}→{n_new_ore})")
    return result

# ==============================================================================
# 氧化还原编码
# ==============================================================================


REDOX_SOURCE_CODEBOOK = {
    0: 'unknown',
    1: 'color_reduced',
    2: 'color_oxidized',
    3: 'carbon_reduced',
    4: 'agreeing_multi_source',
    5: 'conflict',
}


def derive_redox_supervision(samples_df, mode='color_proxy_binary_v1'):
    """Build explicit binary redox supervision without treating unknown as neutral."""
    if mode not in ('color_proxy_binary_v1',
                    'color_plus_carbon_sensitivity_v1'):
        raise ValueError(f'unsupported redox supervision mode: {mode}')
    result = samples_df.copy()
    color = result.get('color', pd.Series('', index=result.index)).fillna('').astype(str)
    text = color.copy()
    for col in ('rock_type', 'grain_size'):
        if col in result.columns:
            text = text + ' ' + result[col].fillna('').astype(str)
    oxidized = color.apply(lambda value: any(token in value for token in OXIDIZED_COLORS))
    reduced_color = color.apply(lambda value: any(token in value for token in REDUCED_COLORS))
    carbon = text.apply(lambda value: any(token in value for token in REDUCED_LITHOLOGIES))
    use_carbon = mode == 'color_plus_carbon_sensitivity_v1'
    reduced = reduced_color | (carbon & use_carbon)
    conflict = oxidized & reduced
    observed = (oxidized ^ reduced) & ~conflict
    target = np.zeros(len(result), dtype=np.int8)
    target[oxidized.to_numpy() & observed.to_numpy()] = 1
    source = np.zeros(len(result), dtype=np.uint8)
    source[reduced_color.to_numpy() & observed.to_numpy()] = 1
    source[oxidized.to_numpy() & observed.to_numpy()] = 2
    source[carbon.to_numpy() & observed.to_numpy() & ~reduced_color.to_numpy()] = 3
    source[(carbon & reduced_color & observed).to_numpy()] = 4
    source[conflict.to_numpy()] = 5
    result['redox_class_target'] = target
    result['redox_target_mask'] = observed.to_numpy(dtype=bool)
    result['redox_conflict'] = conflict.to_numpy(dtype=bool)
    result['redox_source_code'] = source
    result['redox_label_mode'] = mode
    print(f"  redox正式监督: observed={int(observed.sum())}/{len(result)} "
          f"reduced={int(((target == 0) & observed).sum())} "
          f"oxidized={int(((target == 1) & observed).sum())} "
          f"conflict={int(conflict.sum())} mode={mode}")
    return result


def encode_redox_color(samples_df):
    """将颜色列编码为氧化/还原数值特征, 子串匹配兼容修饰前缀。"""
    if 'color' not in samples_df.columns:
        samples_df['redox_oxidized'] = 0.0
        samples_df['redox_reduced'] = 0.0
        return samples_df
    color = samples_df['color'].fillna('').astype(str)
    text = color.copy()
    for col in ['rock_type', 'grain_size']:
        if col in samples_df.columns:
            text = text + ' ' + samples_df[col].fillna('').astype(str)
    is_carbon_reduced = text.apply(
        lambda c: any(red_lith in c for red_lith in REDUCED_LITHOLOGIES))
    is_color_reduced = color.apply(
        lambda c: any(red in c for red in REDUCED_COLORS))
    samples_df['redox_oxidized'] = color.apply(
        lambda c: 1.0 if any(ox in c for ox in OXIDIZED_COLORS) else 0.0).astype(np.float32)
    samples_df['redox_reduced'] = (is_color_reduced | is_carbon_reduced).astype(np.float32)
    # 碳质岩性优先作为还原特征, 避免与颜色修饰发生双重归类。
    samples_df.loc[is_carbon_reduced, 'redox_oxidized'] = 0.0
    n_ox = int(samples_df['redox_oxidized'].sum())
    n_red = int(samples_df['redox_reduced'].sum())
    print(f"  氧化还原编码: 氧化={n_ox} 还原={n_red}")
    return samples_df

# ==============================================================================
# 铁染/氡气
# ==============================================================================

def load_iron_staining_from_excel(excel_path, sheet_name='Sheet4'):
    iron_df = pd.read_excel(excel_path, sheet_name=sheet_name)
    print(f"  铁染 (Sheet4): {len(iron_df)}点")
    iron_anomaly = iron_df[iron_df['fe'] == 1][['x', 'y']].values.astype(np.float64)
    iron_all = iron_df[['x', 'y', 'fe']].values.astype(np.float64)
    return iron_anomaly, iron_all

def _winsorize_quantile(values, q_low=0.01, q_high=0.99):
    """Clip numeric values to robust quantile bounds while preserving NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    out = arr.copy()
    finite = np.isfinite(arr)
    if finite.sum() == 0:
        return out
    lo, hi = np.nanquantile(arr[finite], [q_low, q_high])
    if np.isfinite(lo) and np.isfinite(hi) and hi >= lo:
        out[finite] = np.clip(arr[finite], lo, hi)
    return out


def _robust_iqr_scale(values, output_clip=(-5.0, 5.0)):
    """Median/IQR scale with safe denominator and bounded output."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if finite.sum() == 0:
        return out
    vals = arr[finite]
    med = np.nanmedian(vals)
    q25, q75 = np.nanquantile(vals, [0.25, 0.75])
    iqr = q75 - q25
    if not np.isfinite(iqr) or abs(iqr) < 1e-8:
        iqr = np.nanstd(vals)
    if not np.isfinite(iqr) or abs(iqr) < 1e-8:
        iqr = 1.0
    scaled = (arr[finite] - med) / iqr
    if output_clip is not None:
        scaled = np.clip(scaled, float(output_clip[0]), float(output_clip[1]))
    out[finite] = scaled
    return out


def compute_iron_distance(samples_df, iron_anomaly_points):
    from scipy.spatial import cKDTree
    if len(iron_anomaly_points) == 0:
        samples_df['dist_to_iron'] = np.nan
        return samples_df
    tree = cKDTree(iron_anomaly_points)
    dists, _ = tree.query(samples_df[['x', 'y']].values, k=1)
    samples_df['dist_to_iron'] = np.log1p(dists)
    print(f"  铁染距离: mean={dists.mean():.1f}m")
    return samples_df

def load_radon_from_excel(excel_path, sheet_name='Sheet5'):
    radon_df = pd.read_excel(excel_path, sheet_name=sheet_name)
    print(f"  氡气 (Sheet5): {len(radon_df)}个")
    radon_points = radon_df[['x', 'y']].values.astype(np.float64)
    radon_values = radon_df['value'].values.astype(np.float64)
    return radon_points, radon_values

def compute_radon_distance(samples_df, radon_points, radon_values):
    from scipy.spatial import cKDTree
    if len(radon_points) == 0:
        samples_df['dist_to_radon'] = np.nan
        samples_df['radon_value'] = np.nan
        return samples_df
    tree = cKDTree(radon_points)
    k = min(3, len(radon_points))
    dists, idxs = tree.query(samples_df[['x', 'y']].values, k=k)
    if dists.ndim == 1:
        dists = dists[:, np.newaxis]
        idxs = idxs[:, np.newaxis]
    samples_df['dist_to_radon'] = dists[:, 0]
    eps = 1e-6
    w = 1.0 / (dists + eps)
    samples_df['radon_value'] = np.sum(np.asarray(radon_values)[idxs] * w, axis=1) / np.sum(w, axis=1)
    return samples_df
