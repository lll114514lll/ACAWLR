#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 空间先验知识模块 — 铀矿地质约束特征

铀矿化核心地质认识:
  铀矿蕴藏于砂岩等渗透性岩层中，受层间氧化带控制。
  矿体沿砂岩体连续延伸，在非砂岩中矿化概率显著降低但非零。

本模块提供四类空间先验特征:

  1. 砂岩掩膜 (sandstone_mask)
     - 识别含矿主岩: 砂岩、粗砂岩、中砂岩、细砂岩、粉砂岩、砂砾岩
     - 输出: in_sandstone (二元), sandstone_score (连续置信度)

  2. 岩性界面距离特征 (lithologic_interface_distance)
     - 识别钻孔内砂岩—非砂岩的可靠转换界面
     - 输出: dist_to_interface_log, interface_available
     - 可选: 由训练集配置产生 proximity_to_interface
     - 不把氧化—还原前锋当作几何界面，除非有独立数据

  3. 连通性特征 (connectivity)
     - 同一钻孔内砂岩段的连续性 (连续砂岩段厚度)
     - 相邻矿化段的侧向连续性标记
     - 依赖矿化标签的量仅用于诊断或严格 OOF，不作为普通输入

  4. 先验概率约束 (prior_constraint)
     - 非砂岩中显著降低先验但不设硬边界 ("不是绝对不矿化")
     - 输出: prior_weight — 仅在明确的无泄漏损失/后处理路径中使用

所有特征向后兼容: 输入/输出均为 DataFrame, 可插入 feature_engineering
流水线中任何位置。
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d


# ==============================================================================
# 砂岩定义 — 铀矿主岩类型
# ==============================================================================

# 主要含矿砂岩 (按渗透率从高到低)
SANDSTONE_TYPES = {
    '砾岩', '砂砾岩', '粗砾岩',           # 高渗透粗粒
    '粗砂岩', '中砂岩', '砂岩',            # 中渗透
    '细砂岩', '粉砂岩',                    # 低渗透细粒 (仍可含矿但概率更低)
}

# 非砂岩保留类别（低渗透盖层/隔水层）
NON_SANDSTONE_TYPES = {
    '泥岩', '炭质泥岩', '碳质泥岩', '炭',
}

# 砂岩粒度→渗透率映射 (用于加权)
GRAIN_PERMEABILITY = {
    '砾岩': 1.0, '砂砾岩': 0.95, '粗砾岩': 0.90,
    '粗砂岩': 0.80, '中砂岩': 0.65, '砂岩': 0.55,
    '细砂岩': 0.40, '粉砂岩': 0.25,
    '泥岩': 0.05, '炭质泥岩': 0.03, '碳质泥岩': 0.03,
    '炭': 0.10,
}


# ==============================================================================
# Part 1: 砂岩掩膜
# ==============================================================================

def is_sandstone(lithology_or_grain):
    """判断岩性或粒度是否属于砂岩类 (含矿主岩)。"""
    if not isinstance(lithology_or_grain, str):
        return False
    s = str(lithology_or_grain)
    # 直接匹配粒度
    if s in SANDSTONE_TYPES:
        return True
    # 包含式匹配 (如 "紫红色粗砂岩" 包含 "粗砂岩")
    for st in SANDSTONE_TYPES:
        if st in s:
            return True
    return False


def get_sandstone_permeability(lithology_or_grain):
    """获取岩性的渗透率估计值 (0-1), 非砂岩为 0.05-0.10。"""
    if not isinstance(lithology_or_grain, str):
        return 0.05
    s = str(lithology_or_grain)
    for grain, perm in sorted(GRAIN_PERMEABILITY.items(),
                              key=lambda item: (-len(item[0]), item[0])):
        if grain in s:
            return perm
    # 检查是否为已知非砂岩
    for ns in NON_SANDSTONE_TYPES:
        if ns in s:
            return 0.03
    return 0.05  # 未知类型: 保守低值


def compute_sandstone_mask(samples_df, lithology_col='lithology',
                            grain_col='grain_size',
                            permeability_smoothing=True):
    """
    计算砂岩掩膜特征。

    对每个采样点:
      - in_sandstone: 二元标记 (1=砂岩, 0=非砂岩)
      - sandstone_score: 连续渗透率分数 (0-1)
      - in_favorable_host: 是否为有利主岩 (粗砂/中砂/砂砾岩)
      - host_quality: 主岩质量 (渗透率 × in_sandstone, 0=非砂岩)

    参数:
      samples_df: 采样点 DataFrame
      lithology_col: 岩性列名
      grain_col: 粒度列名
      permeability_smoothing: 是否沿钻孔对渗透率做平滑 (消除单点噪声)

    返回:
      df: 添加了砂岩特征的 DataFrame
      new_cols: 新增列名列表
    """
    df = samples_df.copy()
    row_order_col = '__acawlr_input_row_order'
    while row_order_col in df.columns:
        row_order_col += '_'
    index_col = row_order_col + '_index'
    df[row_order_col] = np.arange(len(df), dtype=np.int64)
    df[index_col] = list(df.index)

    # ── 二元砂岩标记 ──
    if grain_col in df.columns:
        df['in_sandstone'] = df[grain_col].apply(
            lambda g: 1 if is_sandstone(str(g)) else 0).astype('uint8')
    elif lithology_col in df.columns:
        df['in_sandstone'] = df[lithology_col].apply(
            lambda l: 1 if is_sandstone(str(l)) else 0).astype('uint8')
    else:
        raise ValueError(f"需要 {lithology_col} 或 {grain_col} 列")

    # ── 连续砂岩得分 (渗透率) ──
    col_for_perm = grain_col if grain_col in df.columns else lithology_col
    df['sandstone_score'] = df[col_for_perm].apply(
        lambda x: get_sandstone_permeability(str(x))).astype(np.float32)

    # ── 有利主岩标记 (高渗透砂岩: 砾岩/粗砂岩/中砂岩/砂砾岩) ──
    favorable_hosts = {'砾岩', '砂砾岩', '粗砂岩', '中砂岩', '粗砾岩'}
    df['in_favorable_host'] = df[col_for_perm].apply(
        lambda x: 1 if any(fh in str(x) for fh in favorable_hosts) else 0
    ).astype('uint8')

    # ── 主岩质量: 砂岩得分 × 有利标记 ──
    df['host_quality'] = (df['sandstone_score'] * df['in_sandstone']).astype(np.float32)

    # ── 沿钻孔平滑 (消除粒度分类的边界跳跃) ──
    if permeability_smoothing and 'hole_id' in df.columns:
        smoothed = []
        for hid, group in df.groupby('hole_id'):
            group = group.sort_values('z' if 'z' in df.columns else 'z_absolute')
            scores = group['sandstone_score'].values
            if len(scores) >= 3:
                # 高斯平滑 σ=2 点 (≈10m 深度)
                smoothed_scores = gaussian_filter1d(scores.astype(float), sigma=2.0)
            else:
                smoothed_scores = scores
            group = group.copy()
            group['sandstone_score'] = smoothed_scores.astype(np.float32)
            # 平滑后 >0.3 视为砂岩
            group['in_sandstone_smooth'] = (
                group['sandstone_score'] > 0.3).astype('uint8')
            smoothed.append(group)
        df = pd.concat(smoothed, ignore_index=True).sort_values(
            row_order_col, kind='stable')
        restored_index = df[index_col].tolist()
        df = (df.drop(columns=[row_order_col, index_col])
              .reset_index(drop=True))
        df.index = restored_index
        new_cols = ['in_sandstone', 'sandstone_score', 'in_favorable_host',
                     'host_quality', 'in_sandstone_smooth']
    else:
        df = df.drop(columns=[row_order_col, index_col])
        new_cols = ['in_sandstone', 'sandstone_score', 'in_favorable_host',
                    'host_quality']

    n_sand = int(df['in_sandstone'].sum())
    n_total = len(df)
    print(f"  砂岩掩膜: {n_sand}/{n_total} 点 ({100*n_sand/max(n_total,1):.1f}%) 位于砂岩中")
    print(f"    有利主岩: {int(df['in_favorable_host'].sum())} 点 "
          f"({100*int(df['in_favorable_host'].sum())/max(n_total,1):.1f}%)")

    return df, new_cols


# ==============================================================================
# Part 2: 岩性界面距离特征
# ==============================================================================

INTERFACE_FEATURE_VERSION = 'lithologic_interface_v2'
INTERFACE_PREDICTOR_COLUMNS = (
    'dist_to_interface_log',
    'interface_available',
)
INTERFACE_LABEL_DERIVED_COLUMNS = (
    'dist_to_min_center',
    'min_continuity_score',
    'lateral_connectivity',
    'prior_weight',
)


def _lithologic_interface_class(value):
    """Return 1/0 for known sandstone/non-sandstone lithologies, else None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    if is_sandstone(text):
        return 1
    if any(name in text for name in NON_SANDSTONE_TYPES):
        return 0
    return None


def _interface_group_columns(df):
    """Keep repeated hole IDs from different mining areas separate."""
    return (['mining_area', 'hole_id']
            if 'mining_area' in df.columns else ['hole_id'])


def compute_channel_distances(samples_df, z_col='z',
                              lithology_col='lithology',
                              grain_col='grain_size',
                              depth_from_col='depth_from',
                              depth_to_col='depth_to',
                              include_label_diagnostics=False,
                              mineralized_col='mineralized'):
    """Compute prediction-safe distances to lithologic permeability interfaces.

    An interface is a *within-hole* transition between a known sandstone interval
    and a known non-sandstone interval (normally mudstone/carbonaceous mudstone).
    It is not an oxidation-reduction front unless an independent, locatable
    geochemical boundary is supplied by a separate feature path.

    The default predictor output is ``dist_to_interface_log = log1p(d)`` plus
    ``interface_available``.  A hole without a reliable transition keeps a NaN
    distance and ``interface_available=0``; it is not silently represented as a
    very distant interface.  No fixed exponential half-life is applied here.

    ``dist_to_min_center`` is label-derived and is therefore available only as
    an explicitly requested diagnostic; callers must not add it to model inputs.
    """
    df = samples_df.copy()
    if 'hole_id' not in df.columns:
        raise ValueError('计算岩性界面距离需要 hole_id 列')
    col_for_type = grain_col if grain_col in df.columns else lithology_col
    if col_for_type not in df.columns:
        raise ValueError(f'计算岩性界面距离需要 {grain_col} 或 {lithology_col} 列')

    interface_distance = pd.Series(np.nan, index=df.index, dtype=np.float32)
    interface_available = pd.Series(0, index=df.index, dtype=np.uint8)
    min_center_distance = pd.Series(np.nan, index=df.index, dtype=np.float32)
    group_columns = _interface_group_columns(df)
    group_key = group_columns if len(group_columns) > 1 else group_columns[0]

    has_endpoints = {depth_from_col, depth_to_col}.issubset(df.columns)
    for _, group in df.groupby(group_key, sort=False, dropna=False):
        group = group.copy()
        if has_endpoints:
            top = pd.to_numeric(group[depth_from_col], errors='coerce')
            bottom = pd.to_numeric(group[depth_to_col], errors='coerce')
            group['_interface_center'] = (top + bottom) / 2.0
            group['_interface_sort'] = np.minimum(top, bottom)
        else:
            if z_col not in group.columns:
                continue
            center = pd.to_numeric(group[z_col], errors='coerce')
            group['_interface_center'] = center
            group['_interface_sort'] = center
        group = group[np.isfinite(group['_interface_center'])].sort_values(
            '_interface_sort', kind='mergesort')
        if len(group) < 2:
            continue

        states = group[col_for_type].map(_lithologic_interface_class).to_numpy()
        interfaces = []
        for pos in range(len(group) - 1):
            if states[pos] is None or states[pos + 1] is None:
                continue
            if states[pos] == states[pos + 1]:
                continue
            if has_endpoints:
                left_bottom = float(pd.to_numeric(
                    group.iloc[pos][depth_to_col], errors='coerce'))
                right_top = float(pd.to_numeric(
                    group.iloc[pos + 1][depth_from_col], errors='coerce'))
                if np.isfinite(left_bottom) and np.isfinite(right_top):
                    interfaces.append((left_bottom + right_top) / 2.0)
                    continue
            interfaces.append(float((group['_interface_center'].iloc[pos] +
                                     group['_interface_center'].iloc[pos + 1]) / 2.0))

        if interfaces:
            centers = group['_interface_center'].to_numpy(dtype=float)
            distances = np.min(np.abs(centers[:, np.newaxis] -
                                      np.asarray(interfaces)[np.newaxis, :]), axis=1)
            interface_distance.loc[group.index] = distances.astype(np.float32)
            interface_available.loc[group.index] = 1

        if include_label_diagnostics and mineralized_col in group.columns:
            mineralized = pd.to_numeric(
                group[mineralized_col], errors='coerce').fillna(0).to_numpy() > 0
            centers = group['_interface_center'].to_numpy(dtype=float)
            if mineralized.any():
                min_centers = centers[mineralized]
                min_center_distance.loc[group.index] = np.min(
                    np.abs(centers[:, np.newaxis] - min_centers[np.newaxis, :]),
                    axis=1).astype(np.float32)

    df['dist_to_interface'] = interface_distance
    df['dist_to_interface_log'] = np.log1p(interface_distance).astype(np.float32)
    df['interface_available'] = interface_available
    new_cols = ['dist_to_interface', *INTERFACE_PREDICTOR_COLUMNS]
    if include_label_diagnostics:
        df['dist_to_min_center'] = min_center_distance
        new_cols.append('dist_to_min_center')

    n_available = int(interface_available.sum())
    if n_available:
        values = interface_distance.dropna()
        print(f'  岩性界面距离: reliable={n_available}/{len(df)} '
              f'mean={values.mean():.1f}m median={values.median():.1f}m '
              f'max={values.max():.1f}m')
    else:
        print(f'  岩性界面距离: reliable=0/{len(df)} (无可识别砂岩—非砂岩转换)')
    return df, new_cols


def add_interface_proximity(samples_df, half_life_m):
    """Add an explicit, auditable exponential interface proximity feature.

    This optional transform is deliberately separate from raw-distance
    construction.  The supplied half-life must be fitted/selected using only
    training composite holes or derived from the approved voxel resolution.
    """
    half_life_m = float(half_life_m)
    if not np.isfinite(half_life_m) or half_life_m <= 0:
        raise ValueError(f'half_life_m 必须为正有限米制值，收到 {half_life_m!r}')
    if 'dist_to_interface' not in samples_df.columns:
        raise KeyError('add_interface_proximity 需要 dist_to_interface 列')
    df = samples_df.copy()
    distance = pd.to_numeric(df['dist_to_interface'], errors='coerce')
    available = df.get('interface_available', distance.notna()).astype(bool)
    proximity = np.exp(-np.log(2.0) * distance / half_life_m)
    df['proximity_to_interface'] = proximity.where(available).astype(np.float32)
    return df, ['proximity_to_interface']


def interface_half_life_candidates(vertical_resolution_m=None,
                                   factors=(0.5, 1.0, 2.0, 3.0),
                                   minimum_m=2.0, maximum_m=40.0):
    """Return resolution-aware candidate half-lives in metres."""
    if vertical_resolution_m is None:
        raise ValueError('必须提供 vertical_resolution_m，不能隐式采用固定半衰期')
    else:
        base = float(vertical_resolution_m)
    if not np.isfinite(base) or base <= 0:
        raise ValueError('vertical_resolution_m 必须为正有限值')
    values = np.asarray([base * float(factor) for factor in factors], dtype=float)
    values = np.clip(values, float(minimum_m), float(maximum_m))
    return sorted(set(float(round(value, 6)) for value in values
                      if np.isfinite(value) and value > 0))


def fit_interface_half_life(train_df, target_column='target',
                            vertical_resolution_m=None,
                            candidates_m=None, min_positive=5,
                            shrinkage_strength=10.0):
    """Fit a train-only, auditable half-life from positive interface distances.

    The estimate uses only rows in ``train_df`` and only rows with an observed
    interface and positive target.  It is intentionally robust for the small
    spatial samples typical of this project: the positive-distance median is
    shrunk toward the resolution-aware default when support is limited, then
    snapped to the nearest candidate.  This helper never inspects validation or
    test rows and never creates a label-derived predictor by itself.
    """
    candidates = (list(map(float, candidates_m)) if candidates_m is not None
                  else interface_half_life_candidates(vertical_resolution_m))
    candidates = sorted(set(value for value in candidates
                            if np.isfinite(value) and value > 0))
    if not candidates:
        raise ValueError('candidates_m 必须包含正有限半衰期')
    default = float(vertical_resolution_m) if vertical_resolution_m is not None else 5.0
    if not np.isfinite(default) or default <= 0:
        default = float(np.median(candidates))
    fallback = float(min(candidates, key=lambda value: abs(value - default)))

    distance = pd.to_numeric(
        train_df.get('dist_to_interface', pd.Series(np.nan, index=train_df.index)),
        errors='coerce')
    available = train_df.get(
        'interface_available', distance.notna()).astype(bool)
    if target_column in train_df.columns:
        target = pd.to_numeric(train_df[target_column], errors='coerce').fillna(0)
    else:
        target = pd.Series(0.0, index=train_df.index)
    positive_distances = distance[available & (target > 0)].dropna().to_numpy(float)
    positive_distances = positive_distances[np.isfinite(positive_distances) &
                                            (positive_distances >= 0)]
    if len(positive_distances) < int(min_positive):
        return {
            'half_life_m': fallback,
            'half_life_source': 'resolution_fallback_insufficient_positive_support',
            'candidate_half_lives_m': candidates,
            'n_positive_interface_rows': int(len(positive_distances)),
            'fit_source': 'train_composite_holes',
        }

    empirical = float(np.median(positive_distances))
    n = float(len(positive_distances))
    shrinkage = n / (n + max(float(shrinkage_strength), 0.0))
    estimate = shrinkage * empirical + (1.0 - shrinkage) * default
    selected = float(min(candidates, key=lambda value: abs(value - estimate)))
    return {
        'half_life_m': selected,
        'half_life_source': 'train_positive_distance_median_shrunk_to_resolution',
        'empirical_half_life_m': empirical,
        'shrinkage_estimate_m': float(estimate),
        'candidate_half_lives_m': candidates,
        'n_positive_interface_rows': int(len(positive_distances)),
        'fit_source': 'train_composite_holes',
    }


# ==============================================================================
# Part 3: 连通性特征
# ==============================================================================

def compute_connectivity_features(samples_df, z_col='z',
                                    lithology_col='lithology',
                                    grain_col='grain_size',
                                    mineralized_col='mineralized'):
    """
    计算连通性特征 — 矿化沿同一砂体连续延伸。

    三个连通性度量:
      sandstone_thickness: 该点所在砂岩段的厚度 (m)
      in_continuous_sandbody: 是否位于厚度 > 阈值 的连续砂岩体内
      lateral_connectivity: 侧向连通性得分 (考虑相邻钻孔中同一砂体)
      min_continuity_score: 矿化连续性得分 (附近矿化段的密度)

    地质依据:
      铀矿体沿渗透性砂岩层横向延伸数公里。厚的连续砂岩体
      提供更稳定的流体通道，矿化概率更高。薄层或透镜体中
      矿化可能不连续。

    参数:
      samples_df: 采样点 DataFrame
      z_col: 深度/高程列
      lithology_col, grain_col: 岩性列
      mineralized_col: 矿化标记列

    返回:
      df: 添加了连通性特征的 DataFrame
      new_cols: 新增列名列表
    """
    df = samples_df.copy()
    position_col = '__acawlr_connectivity_position'
    while position_col in df.columns:
        position_col += '_'
    df[position_col] = np.arange(len(df), dtype=np.int64)

    col_for_type = grain_col if grain_col in df.columns else lithology_col

    seg_thickness = np.full(len(df), np.nan, dtype=np.float32)
    in_cont_sand = np.zeros(len(df), dtype='uint8')
    min_continuity = np.full(len(df), np.nan, dtype=np.float32)

    # 连续砂岩段的最小厚度阈值 (米)
    THICK_SAND_THRESHOLD = 10.0
    # 矿化连续性搜索半径 (沿钻孔方向, 米)
    MIN_CONTINUITY_RADIUS = 20.0

    for hid, group in df.groupby('hole_id'):
        group = group.sort_values(z_col)
        positions = group[position_col].to_numpy(dtype=np.int64)
        z_vals = group[z_col].to_numpy(dtype=float)
        is_sand = group[col_for_type].apply(
            lambda x: 1 if is_sandstone(str(x)) else 0).values
        is_min = (group[mineralized_col].to_numpy(dtype=float)
                  if mineralized_col in group.columns
                  else np.zeros(len(group), dtype=float))
        is_min = np.nan_to_num(is_min, nan=0.0)

        n = len(z_vals)

        # ── 识别连续砂岩段 ──
        sand_segments = []
        seg_start = None
        for i in range(n):
            if is_sand[i] and seg_start is None:
                seg_start = i
            elif not is_sand[i] and seg_start is not None:
                sand_segments.append((seg_start, i - 1))
                seg_start = None
        if seg_start is not None:
            sand_segments.append((seg_start, n - 1))

        # ── 为每个点分配所在砂岩段厚度 ──
        for (s, e) in sand_segments:
            thickness = z_vals[e] - z_vals[s]
            seg_thickness[positions[s:e + 1]] = thickness
            if thickness >= THICK_SAND_THRESHOLD:
                in_cont_sand[positions[s:e + 1]] = 1

        # ── 矿化连续性: 附近矿化点的密度 ──
        scores = np.zeros(n, dtype=np.float32)
        finite = np.isfinite(z_vals)
        if finite.any():
            prefix = np.concatenate(([0.0], np.cumsum(is_min, dtype=np.float64)))
            finite_z = z_vals[finite]
            left = np.searchsorted(
                z_vals, finite_z - MIN_CONTINUITY_RADIUS, side='left')
            right = np.searchsorted(
                z_vals, finite_z + MIN_CONTINUITY_RADIUS, side='right')
            nearby_min = prefix[right] - prefix[left]
            nearby_total = right - left
            scores[finite] = (nearby_min / np.maximum(nearby_total, 1)).astype(
                np.float32)
        min_continuity[positions] = scores

    df = df.drop(columns=[position_col])
    df['sandstone_thickness'] = seg_thickness.astype(np.float32)
    df['in_continuous_sandbody'] = in_cont_sand
    df['min_continuity_score'] = min_continuity.astype(np.float32)

    # ── 侧向连通性得分: 厚砂岩 × 矿化连续性 ──
    df['lateral_connectivity'] = (
        (df['in_continuous_sandbody'].astype(np.float32)) *
        df['min_continuity_score'].fillna(0)
    ).astype(np.float32)

    new_cols = ['sandstone_thickness', 'in_continuous_sandbody',
                'min_continuity_score', 'lateral_connectivity']

    n_thick = int(in_cont_sand.sum())
    n_total = len(df)
    thick_vals = seg_thickness[~np.isnan(seg_thickness)]
    if len(thick_vals) > 0:
        print(f"  连通性: 砂岩段厚度 mean={thick_vals.mean():.1f}m "
              f"median={np.median(thick_vals):.1f}m "
              f">={THICK_SAND_THRESHOLD}m连续段: {n_thick}/{n_total}点 "
              f"({100*n_thick/max(n_total,1):.1f}%)")
        print(f"    矿化连续性: mean={min_continuity[~np.isnan(min_continuity)].mean():.3f} "
              f"(半径={MIN_CONTINUITY_RADIUS}m)")

    return df, new_cols


# ==============================================================================
# Part 4: 先验概率约束
# ==============================================================================

def compute_prior_constraint(samples_df,
                               sandstone_score_col='sandstone_score',
                               mineralized_col='mineralized',
                               lithology_col='lithology'):
    """
    计算先验概率约束 — 非砂岩中软惩罚而非硬排除。

    核心思想:
      铀矿化几乎全部赋存在砂岩中，但地质上不能断言非砂岩
      "绝对不矿化"。本函数计算一个先验权重:
        - 砂岩中: prior_weight → 1.0 (正常先验)
        - 边界/过渡岩性: prior_weight → 0.3-0.7 (弱化先验)
        - 非砂岩: prior_weight → 0.1-0.2 (大幅降低但不为零)

    用途:
      1. 损失函数加权: loss *= prior_weight (非砂岩中降低误分类惩罚)
      2. 后处理修正: prob_adjusted = prob_raw * prior_weight
      3. 体素聚合: 非砂岩体素中的高概率需更高证据

    参数:
      samples_df: 采样点 DataFrame (应已含 sandstone_score)
      sandstone_score_col: 砂岩得分列名
      mineralized_col: 矿化标记列名
      lithology_col: 岩性列名 (用于统计报告)

    返回:
      df: 添加了 prior_weight 列的 DataFrame
      new_cols: ['prior_weight']
    """
    df = samples_df.copy()

    # ── 确定砂岩得分 ──
    if sandstone_score_col in df.columns:
        ss = df[sandstone_score_col].values.astype(np.float64)
    elif 'in_sandstone' in df.columns:
        ss = df['in_sandstone'].values.astype(np.float64)
    else:
        # 回退: 从岩性计算
        col = lithology_col if lithology_col in df.columns else 'grain_size'
        col = col if col in df.columns else 'lithology'
        ss = np.array([get_sandstone_permeability(str(x))
                       for x in df[col]], dtype=np.float64)

    # ── 先验权重映射 ──
    # 使用 sigmoid 平滑过渡, 避免硬边界
    # center=0.3: sandstone_score=0.3 时 prior_weight=0.5
    # sharpness=15: 过渡带宽度约 0.2
    center = 0.30
    sharpness = 15.0

    # logistic 函数: prior_weight ∈ (min_prior, 1.0)
    min_prior = 0.08  # 非砂岩中最小的先验权重 (非零!)
    max_prior = 1.0    # 纯砂岩中先验权重

    logistic = 1.0 / (1.0 + np.exp(-sharpness * (ss - center)))
    prior_weight = min_prior + (max_prior - min_prior) * logistic

    df['prior_weight'] = prior_weight.astype(np.float32)

    # ── 统计报告 ──
    n_sand = int((ss >= 0.5).sum())
    n_transition = int(((ss >= 0.15) & (ss < 0.5)).sum())
    n_non_sand = int((ss < 0.15).sum())

    print(f"  先验约束: 砂岩{n_sand}点 (prior→1.0) "
          f"过渡{n_transition}点 (prior→0.3-0.7) "
          f"非砂岩{n_non_sand}点 (prior→{min_prior})")
    print(f"    平均先验权重: {prior_weight.mean():.3f}")
    print(f"    非砂岩中最大权重: {prior_weight[ss < 0.15].max():.3f} "
          f"(硬排除=False)")

    # ── 矿区级先验统计 (如果有) ──
    if 'mining_area' in df.columns:
        for area in sorted(df['mining_area'].dropna().unique()):
            mask = df['mining_area'] == area
            if mask.any():
                pw_area = prior_weight[mask]
                print(f"      矿区{area}: prior_weight mean={pw_area.mean():.3f}")

    return df, ['prior_weight']


# ==============================================================================
# Part 5: 一站式集成接口
# ==============================================================================

def add_spatial_priors(samples_df,
                        z_col='z',
                        lithology_col='lithology',
                        grain_col='grain_size',
                        mineralized_col='mineralized',
                        include_mask=True,
                        include_distances=True,
                        include_connectivity=True,
                        include_prior=True,
                        permeability_smoothing=True,
                        interface_half_life_m=None):
    """
    一站式接口: 为采样点 DataFrame 添加所有空间先验特征。

    用法:
      >>> df, new_cols = add_spatial_priors(samples_df)
      >>> # df 现在包含所有新增特征
      >>> # new_cols 列出了所有新增列名

    参数:
      samples_df: 采样点 DataFrame (来自 build_samples_from_drillholes)
      z_col: 深度或绝对高程列名
      lithology_col, grain_col: 岩性/粒度列
      mineralized_col: 矿化标记列
      include_*: 是否包含各组件
      permeability_smoothing: 砂岩得分是否沿钻孔平滑
      interface_half_life_m: 可选指数邻近度半衰期；必须由训练集配置，
                             None 时仅返回 log 距离和 available 标志

    返回:
      df: 添加了空间先验特征的 DataFrame
      all_new_cols: 所有新增列名列表
    """
    print("  空间先验知识特征计算")

    df = samples_df.copy()
    all_new_cols = []

    # 1. 砂岩掩膜 (基础 — 后续特征依赖)
    if include_mask:
        print("\n[1/4] 砂岩掩膜...")
        df, cols = compute_sandstone_mask(
            df,
            lithology_col=lithology_col,
            grain_col=grain_col,
            permeability_smoothing=permeability_smoothing
        )
        all_new_cols.extend(cols)

    # 2. 通道距离
    if include_distances:
        print("\n[2/4] 通道距离特征...")
        df, cols = compute_channel_distances(
            df,
            z_col=z_col,
            lithology_col=lithology_col,
            grain_col=grain_col,
            mineralized_col=mineralized_col
        )
        all_new_cols.extend(cols)
        if interface_half_life_m is not None:
            df, proximity_cols = add_interface_proximity(
                df, half_life_m=interface_half_life_m)
            all_new_cols.extend(proximity_cols)

    # 3. 连通性
    if include_connectivity:
        print("\n[3/4] 连通性特征...")
        df, cols = compute_connectivity_features(
            df,
            z_col=z_col,
            lithology_col=lithology_col,
            grain_col=grain_col,
            mineralized_col=mineralized_col
        )
        all_new_cols.extend(cols)

    # 4. 先验约束
    if include_prior:
        print("\n[4/4] 先验概率约束...")
        df, cols = compute_prior_constraint(
            df,
            sandstone_score_col='sandstone_score',
            mineralized_col=mineralized_col,
            lithology_col=lithology_col
        )
        all_new_cols.extend(cols)

    print(f"\n  空间先验特征完成 — 新增 {len(all_new_cols)} 列:")
    for c in all_new_cols:
        dtype_str = str(df[c].dtype)
        n_nan = int(df[c].isna().sum())
        print(f"    {c}: {dtype_str}" + (f" ({n_nan} NaN)" if n_nan > 0 else ""))

    return df, all_new_cols


# ==============================================================================
# Part 6: 体素级别先验统计 (用于体素模型的 prior_weight 通道)
# ==============================================================================

def compute_voxel_sandstone_prior(voxel_features, voxel_meta,
                                    samples_df=None,
                                    z_col='z_absolute'):
    """
    为体素网格计算砂岩先验通道。

    如果提供了 samples_df, 从采样点聚合砂岩得分到体素;
    否则从体素特征中已有的砂岩相关通道计算。

    返回:
      sandstone_prior: (D, H, W) float32 — 0=非砂岩, 1=纯砂岩
    """
    nz, ny, nx = voxel_features.shape[1:]
    if samples_df is not None and 'sandstone_score' in samples_df.columns:
        # 从采样点聚合
        origin = voxel_meta['origin']
        dx, dy, dz = voxel_meta['spacing']

        points = samples_df[['x', 'y', z_col]].values
        scores = samples_df['sandstone_score'].values

        prior_grid = np.zeros((nz, ny, nx), dtype=np.float64)
        cnt_grid = np.zeros((nz, ny, nx), dtype=np.float32)

        # 向量化索引
        ix = np.floor((points[:, 0] - origin[0]) / dx).astype(np.int32)
        iy = np.floor((points[:, 1] - origin[1]) / dy).astype(np.int32)
        iz = np.floor((points[:, 2] - origin[2]) / dz).astype(np.int32)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        valid &= np.isfinite(scores)

        np.add.at(prior_grid, (iz[valid], iy[valid], ix[valid]), scores[valid])
        np.add.at(cnt_grid, (iz[valid], iy[valid], ix[valid]), 1.0)
        cnt_grid[cnt_grid == 0] = 1.0
        prior_grid /= cnt_grid

        # 高斯平滑 (sigma 单位: 体素格数, ~1.5 XY / 2.0 Z)
        from scipy.ndimage import gaussian_filter
        sig_x = 1.5
        sig_y = 1.5
        sig_z = 2.0
        prior_grid = gaussian_filter(prior_grid, sigma=(sig_z, sig_y, sig_x))

        return prior_grid.astype(np.float32)

    else:
        # 从体素特征中提取: 寻找 sandstone 相关通道
        # 若无, 返回均匀先验
        print("  体素砂岩先验: 无采样点数据, 使用均匀先验")
        return np.full((nz, ny, nx), 0.5, dtype=np.float32)
