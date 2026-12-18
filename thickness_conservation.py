#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 厚度守恒约束计算模块

核心约束:
  1. 钻井点守恒: 在钻井位置, T(x_h,y_h) = T_obs[h] (总厚度等于钻孔实测总厚度)
  2. 岩性加和守恒: Σ_l t_l(x,y) = T(x,y) (三种岩性厚度之和等于总厚度)

数学模型:
  定义总厚度场:     T(x,y) = IDW 插值 (带锚点约束)
  定义岩性比例:     p_l(x,y) = softmax(r_l'(x,y))
                    其中 r_l'(x,y) = r_l(x,y) * ellipsoid_l(x,y)  (各向异性仅作用于比例得分)
  重建岩性厚度:     t_l(x,y) = T(x,y) * p_l(x,y)
  加和守恒保证:     Σ_l t_l(x,y) = T(x,y) * Σ_l p_l(x,y) = T(x,y) * 1 = T(x,y)

三层输出:
  Layer 0 (Truth):   truth_thickness — 钻孔原始厚度, 不插值
  Layer 1 (Total):   total_thickness_grid T(x,y) — 守恒总厚度场
  Layer 2 (Lithology): t_mud, t_silt, t_sand — 各岩性厚度, 加和等于 T
  Layer 3 (Display):  display_grid — 仅用于可视化, 不当作真实厚度
"""

import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from collections import defaultdict


# The full conservation step-by-step diagnostics ([1/5]..[5/5], MAE, LOO-CV,
# per-lithology proportions) are chatty when run_example calls them for every
# area and anisotropy setting.  They are hidden by default and only printed for
# debugging when ACAWLR_VERBOSE_CONSERVATION=1 is set.
import functools
from contextlib import redirect_stdout

_VERBOSE_CONSERVATION = os.environ.get(
    'ACAWLR_VERBOSE_CONSERVATION', '0').strip().lower() in {'1', 'true', 'yes'}


def _quiet_conservation(func):
    """Suppress step-by-step conservation stdout unless verbose is enabled."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if _VERBOSE_CONSERVATION:
            return func(*args, **kwargs)
        with open(os.devnull, 'w', encoding='utf-8') as _devnull:
            with redirect_stdout(_devnull):
                return func(*args, **kwargs)
    return wrapper


# ==============================================================================
# 岩性定义 — 必须与 lithology_mapper.py 保持一致
# ==============================================================================

SANDSTONE_GRAINS = {'粗砂岩', '中砂岩', '细砂岩', '砂岩', '砂砾岩', '粗砾岩', '砾岩'}
MUDSTONE_GRAINS = {'泥岩', '碳质泥岩', '炭质泥岩'}
SILTSTONE_GRAINS = {'粉砂岩'}
CARBON_TYPES = {'炭', '碳质泥岩', '炭质泥岩'}

# 三岩性标签 (用于 softmax)
LITHOLOGY_KEYS = ['mudstone', 'siltstone', 'sandstone']

# 岩性→粒度集合映射
LITH_GRAIN_MAP = {
    'mudstone': MUDSTONE_GRAINS,
    'siltstone': SILTSTONE_GRAINS,
    'sandstone': SANDSTONE_GRAINS,
}

# 互斥分类契约：先匹配更具体的名称，避免“粉砂岩”被通用词“砂岩”再次命中。
# 同时兼容 data_utils._compress_lithology 产生的“*类”分组值。
_LITHOLOGY_CLASS_PATTERNS = (
    # 碳质泥岩仍属于泥岩粒级；其碳质/还原属性由独立特征保留。
    ('mudstone', ('碳质泥岩', '炭质泥岩')),
    ('siltstone', ('粉砂岩类', '粉砂岩', '粉砂')),
    ('sandstone', ('砂岩类', '粗砾岩', '砂砾岩', '粗砂岩', '中砂岩',
                   '细砂岩', '砾岩', '砾石', '砂岩')),
    ('mudstone', ('泥岩类', '泥岩', '泥质')),
)
_STANDALONE_CARBON_TERMS = frozenset({'炭'})

# 岩性→中文标签
LITH_LABELS = {
    'mudstone': '泥岩',
    'siltstone': '粉砂岩',
    'sandstone': '砂岩',
}


def classify_lithology_grain(grain_value):
    """将岩性文本互斥地归入 mudstone/siltstone/sandstone；无法归类返回 None。"""
    if not isinstance(grain_value, str):
        return None
    text = grain_value.strip()
    if not text or text in _STANDALONE_CARBON_TERMS:
        return None
    for lith_key, patterns in _LITHOLOGY_CLASS_PATTERNS:
        if any(pattern in text for pattern in patterns):
            return lith_key
    return None


def _grain_matches(grain_str, grain_set):
    """判断文本是否属于给定三类岩性集合，保证每条记录最多命中一类。"""
    lith_class = classify_lithology_grain(grain_str)
    for key, known_set in LITH_GRAIN_MAP.items():
        if grain_set is known_set or grain_set == known_set:
            return lith_class == key
    if not isinstance(grain_str, str):
        return False
    return any(grain in grain_str for grain in grain_set)


# ==============================================================================
# Step 1: 钻井总厚度计算
# ==============================================================================

def compute_total_thickness_per_hole(df, hole_id_col='hole_id',
                                      depth_from_col='depth_from',
                                      depth_to_col='depth_to',
                                      verbose=True):
    """
    计算每个钻孔所有岩性段的总厚度 (严格 sum)。

    T_obs[h] = Σ |seg_to - seg_from|  对所有段

    参数:
      df: DataFrame, 钻孔区间数据
      hole_id_col: 钻孔 ID 列名
      depth_from_col: 段顶深列名
      depth_to_col: 段底深列名
      verbose: 是否打印统计信息

    返回:
      hole_totals: dict {hole_id: total_thickness_m}
      hole_xy: dict {hole_id: (x, y)}
      hole_n_segments: dict {hole_id: n_segments}
    """
    # ★ 段级去重: 优先 depth_from/depth_to, 回退 seg_from/seg_to
    _from = depth_from_col if depth_from_col in df.columns else 'seg_from'
    _to = depth_to_col if depth_to_col in df.columns else 'seg_to'
    seg_cols = [hole_id_col, _from, _to]
    has_all = all(c in df.columns for c in seg_cols)
    if has_all:
        df_unique = df.drop_duplicates(subset=seg_cols)
    else:
        df_unique = df

    hole_totals = defaultdict(float)
    hole_xy = {}
    hole_n_segments = defaultdict(int)

    for _, row in df_unique.iterrows():
        hid = row[hole_id_col]
        thick = abs(row[_to] - row[_from])
        hole_totals[hid] += thick
        hole_n_segments[hid] += 1
        if hid not in hole_xy:
            hole_xy[hid] = (float(row['x']), float(row['y']))

    n_holes = len(hole_totals)
    if verbose:
        thicknesses = list(hole_totals.values())
        if thicknesses:
            print(f"  钻井总厚度: {n_holes} 孔, "
                  f"range=[{min(thicknesses):.1f}, {max(thicknesses):.1f}] m, "
                  f"mean={np.mean(thicknesses):.1f} m")
        else:
            print(f"  钻井总厚度: 0 孔 (无有效数据)")
    return dict(hole_totals), hole_xy, dict(hole_n_segments)


# ==============================================================================
# Step 2: 总厚度场构建 (IDW + 锚点约束 + 平滑)
# ==============================================================================

def build_total_thickness_field(hole_totals, hole_xy, grid_x, grid_y,
                                 power=2.0, smooth_sigma=1.5,
                                 k_nearest=12, verbose=True):
    """
    从钻孔总厚度构建守恒总厚度场 T(x,y)。

    T(x,y) = Σ_i w_i(x,y) * T_obs[h_i] / Σ_i w_i(x,y)
    其中 w_i = 1 / d(x,y; h_i)^power, k_nearest 个最近邻。
    IDW 在 d=0 处自然保证 T(x_h,y_h) = T_obs[h]。
    """
    nx, ny = len(grid_x), len(grid_y)
    hole_ids = list(hole_totals.keys())
    hole_pts = np.array([hole_xy[hid] for hid in hole_ids])
    hole_thick = np.array([hole_totals[hid] for hid in hole_ids], dtype=np.float64)

    tree = cKDTree(hole_pts)

    T_grid = np.zeros((ny, nx), dtype=np.float64)

    for iy in range(ny):
        for ix in range(nx):
            q = np.array([grid_x[ix], grid_y[iy]])
            k = min(k_nearest, len(hole_pts))
            dists, idxs = tree.query(q, k=k)
            if np.isscalar(dists):
                dists = np.array([dists])
                idxs = np.array([idxs])
            dists = np.maximum(dists, 1e-6)
            w = 1.0 / (dists ** power)
            T_grid[iy, ix] = np.sum(w * hole_thick[idxs]) / np.sum(w)

    # 高斯平滑 (保持全局光滑, 但钻井点可能略有偏离)
    T_grid = gaussian_filter(T_grid, sigma=smooth_sigma)

    # ── 锚点修正: 强制钻井位置等于原始总厚度 ──
    # v0.9.2 修复: 旧版仅把单个最近格点覆写为 T_obs, 在平滑场上制造单格尖峰,
    # 邻格仍偏离, 导致后续 t_l = T×p_l 在钻孔附近空间不一致。
    # 改为将平滑残差 (T_obs - T_smooth) 以局部高斯权重分配到锚点邻域:
    #   T += residual * w / w[anchor]
    # w[anchor] 为窗口峰值 → 钻孔格点精确等于 T_obs, 邻格按 w/w[anchor]≤1 平滑过渡。
    anchor_sigma = max(smooth_sigma, 1.0)
    radius = max(1, int(np.ceil(anchor_sigma * 2)))
    for hid in hole_ids:
        hx, hy = hole_xy[hid]
        ix = int(np.argmin(np.abs(grid_x - hx)))
        iy = int(np.argmin(np.abs(grid_y - hy)))
        cell_dx = (grid_x[1] - grid_x[0]) if nx >= 2 else 1.0
        cell_dy = (grid_y[1] - grid_y[0]) if ny >= 2 else 1.0
        if abs(grid_x[ix] - hx) > cell_dx or abs(grid_y[iy] - hy) > cell_dy:
            continue
        residual = float(hole_totals[hid]) - float(T_grid[iy, ix])
        if abs(residual) < 1e-9:
            continue
        y0, y1 = max(0, iy - radius), min(ny, iy + radius + 1)
        x0, x1 = max(0, ix - radius), min(nx, ix + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        w = np.exp(-(((yy - iy) ** 2 + (xx - ix) ** 2)
                     / (2.0 * anchor_sigma ** 2)))
        w_anchor = w[iy - y0, ix - x0]
        if w_anchor > 1e-9:
            T_grid[y0:y1, x0:x1] += residual * (w / w_anchor)

    T_grid = T_grid.astype(np.float32)

    if verbose:
        print(f"  总厚度场: shape=({ny},{nx}), "
              f"range=[{T_grid.min():.1f}, {T_grid.max():.1f}] m, "
              f"mean={T_grid.mean():.1f} m")

    return T_grid


# ==============================================================================
# Step 3: 岩性比例得分计算 (各向异性椭球仅作用于比例)
# ==============================================================================

def compute_lithology_proportion_scores(df, hole_totals, hole_xy,
                                         grid_x, grid_y, sp,
                                         lithology_keys=None,
                                         power=2.0, k_nearest=12,
                                         use_anisotropic=True):
    """
    计算各岩性的原始分配得分 r_l(x,y)。

    算法:
      1. 每钻孔计算该岩性占比: p_l[h] = T_obs_l[h] / T_obs[h]
      2. IDW 插值各岩性比例到全网格
      3. (可选) 各向异性椭球调制比例得分: r_l' = r_l * ellipsoid_l
         — 仅修改比例分配, 不修改总厚度

    参数:
      df: 钻孔区间 DataFrame
      hole_totals: dict {hole_id: total_thickness}
      hole_xy: dict {hole_id: (x, y)}
      grid_x, grid_y: 网格坐标
      sp: 空间参数字典
      lithology_keys: 岩性键列表, 默认 ['mudstone', 'siltstone', 'sandstone']
      power: IDW 幂次
      k_nearest: IDW 最近邻数
      use_anisotropic: 是否使用各向异性椭球调制

    返回:
      raw_scores: dict {lith_key: (ny,nx) grid} — 原始得分 (调制后)
      raw_proportions: dict {lith_key: (ny,nx) grid} — IDW 插值比例 (调制前)
    """
    if lithology_keys is None:
        lithology_keys = LITHOLOGY_KEYS

    # ── 每钻孔每岩性的总厚度 ──
    # ★ 段级去重: 避免采样点重复累加
    seg_cols = ['hole_id', 'seg_from', 'seg_to']
    if all(c in df.columns for c in seg_cols):
        df_unique = df.drop_duplicates(subset=seg_cols)
    else:
        df_unique = df

    hole_lith_thick = {lk: defaultdict(float) for lk in lithology_keys}

    for _, row in df_unique.iterrows():
        hid = row['hole_id']
        grain = str(row.get('grain_size', row.get('lithology', '')))
        thick = abs(row.get('depth_to', row.get('seg_to', 0)) -
                    row.get('depth_from', row.get('seg_from', 0)))

        for lk in lithology_keys:
            if _grain_matches(grain, LITH_GRAIN_MAP[lk]):
                hole_lith_thick[lk][hid] += thick

    # ── 转为 numpy (每个岩性一个数组) ──
    hole_ids = list(hole_totals.keys())
    hole_pts = np.array([hole_xy[hid] for hid in hole_ids])
    n_holes = len(hole_ids)

    raw_proportions = {}
    raw_scores = {}

    for lk in lithology_keys:
        # 钻孔级比例
        proportions = np.zeros(n_holes, dtype=np.float64)
        for i, hid in enumerate(hole_ids):
            T_total = hole_totals[hid]
            T_l = hole_lith_thick[lk].get(hid, 0.0)
            if T_total > 0:
                proportions[i] = T_l / T_total
            else:
                proportions[i] = 1.0 / len(lithology_keys)  # fallback: uniform

        # IDW 插值比例到网格
        prop_grid = _idw_grid(hole_pts, proportions, grid_x, grid_y,
                              power=power, k_nearest=k_nearest)

        # 未见底修正: gone=0 的钻孔比例降低信任度 (而非直接乘系数)
        # 这里不做硬修正, 保持原始比例 (min(1,*))

        raw_proportions[lk] = prop_grid.astype(np.float32)

        # ── 各向异性椭球调制比例得分 (v0.9.3: 乘法→加法) ──
        if use_anisotropic:
            # 旧版: score = max(prop, 0.01) × max(ellip, 0.01)
            #   ellip≈0.01 远离钻孔 → 三岩性全≈0.0001 → softmax→1/3, 摧毁比例
            # 新版: score = prop + 0.1×(ellip-0.5), ellip clamp[0.3,1.0]
            #   仅±0.05微调, 不改变比例量级, 钻孔实测比例主导
            ellip = _get_ellipsoid_for_lithology(
                lk, df, hole_pts, sp, grid_x, grid_y)
            ellip_safe = np.clip(ellip, 0.3, 1.0)
            score_grid = np.maximum(prop_grid, 0.01) + 0.1 * (ellip_safe - 0.5)
        else:
            score_grid = np.maximum(prop_grid, 0.01)  # 保证 > 0 for softmax

        raw_scores[lk] = score_grid.astype(np.float32)

    # 统计
    for lk in lithology_keys:
        n_has_lith = sum(1 for hid in hole_ids
                        if hole_lith_thick[lk].get(hid, 0) > 0)
        pct = 100 * n_has_lith / max(n_holes, 1)
        print(f"  {LITH_LABELS.get(lk, lk)}: {n_has_lith}/{n_holes} 孔含该岩性 "
              f"({pct:.1f}%), "
              f"比例range=[{raw_proportions[lk].min():.3f}, "
              f"{raw_proportions[lk].max():.3f}]")

    return raw_scores, raw_proportions


def _idw_grid(points, values, grid_x, grid_y, power=2.0, k_nearest=12):
    """IDW 插值 (内部辅助)。"""
    nx, ny = len(grid_x), len(grid_y)
    tree = cKDTree(points)
    grid = np.zeros((ny, nx), dtype=np.float64)

    for iy in range(ny):
        for ix in range(nx):
            q = np.array([grid_x[ix], grid_y[iy]])
            k = min(k_nearest, len(points))
            dists, idxs = tree.query(q, k=k)
            if np.isscalar(dists):
                dists = np.array([dists])
                idxs = np.array([idxs])
            dists = np.maximum(dists, 1e-6)
            w = 1.0 / (dists ** power)
            grid[iy, ix] = np.sum(w * values[idxs]) / np.sum(w)

    return grid


def _get_ellipsoid_for_lithology(lith_key, df, hole_pts, sp, grid_x, grid_y):
    """
    获取指定岩性的各向异性椭球密度场 (0-1)。

    方向来源:
      - 泥岩/粉砂岩: PCA 结构方向估计
      - 砂岩: 物源方向 (PROVENANCE_CONFIG)
    """
    from .visual.lithology_mapper import (
        _ellipsoidal_density,
        _estimate_structure_direction,
        _get_provenance_theta,
    )

    points_2d = hole_pts

    if lith_key in ('mudstone', 'siltstone'):
        theta = _estimate_structure_direction(df, points_2d)
        bw_ratio = 200
    elif lith_key == 'sandstone':
        theta = _get_provenance_theta(df)
        bw_ratio = 40
    else:
        theta = 30.0
        bw_ratio = 80

    ellip = _ellipsoidal_density(points_2d, sp, a_ratio=2.0, theta_deg=theta,
                                 bandwidth_floor_ratio=bw_ratio)
    if ellip.max() > 0:
        ellip = ellip / ellip.max()
    return ellip


# ==============================================================================
# Step 4: Softmax 归一化 (保证 Σ p_l = 1)
# ==============================================================================

def softmax_normalize_proportions(score_grids, temperature=1.0):
    """
    对多岩性得分做 softmax 归一化, 保证 Σ p_l(x,y) = 1 处处成立。

    p_l(x,y) = exp(r_l(x,y) / τ) / Σ_j exp(r_j(x,y) / τ)

    参数:
      score_grids: dict {lith_key: (ny,nx) grid}
      temperature: softmax 温度 (默认 1.0, >1 更均匀, <1 更尖锐)

    返回:
      proportion_grids: dict {lith_key: (ny,nx) grid} — Σ = 1
    """
    lith_keys = list(score_grids.keys())
    if not lith_keys:
        return {}

    # 堆叠为 (n_lith, ny, nx)
    ny, nx = score_grids[lith_keys[0]].shape
    stack = np.stack([score_grids[lk] for lk in lith_keys], axis=0)

    # Softmax along lithology axis
    stack_scaled = stack / max(temperature, 1e-6)
    # 数值稳定: 减去 max
    stack_scaled -= stack_scaled.max(axis=0, keepdims=True)
    exp_stack = np.exp(stack_scaled)
    sum_exp = exp_stack.sum(axis=0, keepdims=True)
    sum_exp = np.maximum(sum_exp, 1e-10)
    softmax_stack = exp_stack / sum_exp

    proportion_grids = {}
    for i, lk in enumerate(lith_keys):
        proportion_grids[lk] = softmax_stack[i].astype(np.float32)

    # 验证
    sum_check = np.stack(list(proportion_grids.values())).sum(axis=0)
    max_dev = np.abs(sum_check - 1.0).max()
    print(f"  Softmax 归一化: Σp_l ∈ [{sum_check.min():.6f}, {sum_check.max():.6f}], "
          f"max|Σp-1|={max_dev:.2e}  (温度={temperature})")

    return proportion_grids


def nonnegative_normalize_proportions(proportion_grids, eps=1e-8,
                                      return_diagnostics=False, log_details=True):
    """归一化已经具有比例语义的非负空间场，不进行 softmax 压缩。"""
    lith_keys = list(proportion_grids.keys())
    if not lith_keys:
        empty_diag = {
            'nonfinite_values': 0,
            'negative_values': 0,
            'uniform_fallback_pixels': 0,
            'normalization': 'nonnegative_ratio',
        }
        return ({}, empty_diag) if return_diagnostics else {}

    arrays = [np.asarray(proportion_grids[lk], dtype=np.float64)
              for lk in lith_keys]
    first_shape = arrays[0].shape
    if any(arr.shape != first_shape for arr in arrays):
        shapes = {lk: arr.shape for lk, arr in zip(lith_keys, arrays)}
        raise ValueError(f'岩性比例网格 shape 不一致: {shapes}')
    if len(first_shape) != 2:
        raise ValueError(f'岩性比例网格必须是二维，收到 shape={first_shape}')

    stack = np.stack(arrays, axis=0)
    nonfinite_mask = ~np.isfinite(stack)
    negative_mask = np.isfinite(stack) & (stack < 0)
    stack = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0)
    stack = np.maximum(stack, 0.0)

    sums = stack.sum(axis=0, keepdims=True)
    fallback_mask = sums[0] <= float(eps)
    normalized = np.divide(
        stack, sums,
        out=np.zeros_like(stack),
        where=sums > float(eps),
    )
    if fallback_mask.any():
        normalized[:, fallback_mask] = 1.0 / len(lith_keys)

    # 消除浮点累计误差，保证逐格 Σp 精确回到 1（容差范围内）。
    final_sums = normalized.sum(axis=0, keepdims=True)
    normalized = normalized / np.maximum(final_sums, float(eps))

    result = {
        lk: normalized[i].astype(np.float32)
        for i, lk in enumerate(lith_keys)
    }
    diagnostics = {
        'nonfinite_values': int(nonfinite_mask.sum()),
        'negative_values': int(negative_mask.sum()),
        'uniform_fallback_pixels': int(fallback_mask.sum()),
        'normalization': 'nonnegative_ratio',
    }

    sum_check = np.stack(list(result.values()), axis=0).sum(axis=0)
    max_dev = float(np.abs(sum_check - 1.0).max())
    from .cli_logging import vprint
    log = print if log_details else vprint
    log(f"  非负比例归一化: Σp_l ∈ [{sum_check.min():.6f}, "
          f"{sum_check.max():.6f}], max|Σp-1|={max_dev:.2e}; "
          f"invalid={diagnostics['nonfinite_values']} "
          f"negative={diagnostics['negative_values']} "
          f"fallback={diagnostics['uniform_fallback_pixels']}")

    return (result, diagnostics) if return_diagnostics else result


# ==============================================================================
# Step 5: 岩性厚度重建
# ==============================================================================

def reconstruct_lithology_thickness(T_grid, proportion_grids):
    """
    从总厚度场和岩性比例重建各岩性的厚度场。

    t_l(x,y) = T(x,y) * p_l(x,y)

    由构造保证: Σ_l t_l(x,y) = T(x,y) * Σ_l p_l(x,y) = T(x,y)

    参数:
      T_grid: (ny, nx) 总厚度场
      proportion_grids: dict {lith_key: (ny,nx) proportion_grid}

    返回:
      thickness_grids: dict {lith_key: (ny,nx) grid} — 单位米
    """
    thickness_grids = {}
    for lk, p_grid in proportion_grids.items():
        thickness_grids[lk] = (T_grid * p_grid).astype(np.float32)

    # 验证加和守恒
    sum_grid = np.zeros_like(T_grid)
    for t_grid in thickness_grids.values():
        sum_grid += t_grid
    max_dev = np.abs(sum_grid - T_grid).max()
    mean_dev = np.abs(sum_grid - T_grid).mean()
    print(f"  岩性厚度重建: max|Σt_l - T| = {max_dev:.2e} m, "
          f"mean|Σt_l - T| = {mean_dev:.2e} m")

    return thickness_grids


# ==============================================================================
# 诊断
# ==============================================================================

def compute_conservation_diagnostics(T_grid, proportion_grids,
                                      thickness_grids, hole_totals,
                                      hole_xy, grid_x, grid_y):
    """
    计算守恒约束诊断指标。

    返回:
      diagnostics: dict {
        'anchor_errors': {hole_id: error_m},
        'max_anchor_error': float,
        'mean_anchor_error': float,
        'sum_conservation_error': float,   # max|Σt_l - T|
        'proportion_sum_error': float,     # max|Σp_l - 1|
      }
    """
    # ── 锚点误差 ──
    anchor_errors = {}
    nx, ny = len(grid_x), len(grid_y)
    cell_dx = (grid_x[1] - grid_x[0]) if nx >= 2 else 1.0
    cell_dy = (grid_y[1] - grid_y[0]) if ny >= 2 else 1.0

    for hid, T_obs in hole_totals.items():
        hx, hy = hole_xy[hid]
        ix = np.argmin(np.abs(grid_x - hx))
        iy = np.argmin(np.abs(grid_y - hy))
        if abs(grid_x[ix] - hx) <= cell_dx and abs(grid_y[iy] - hy) <= cell_dy:
            T_pred = float(T_grid[iy, ix])
            anchor_errors[hid] = T_pred - T_obs
        else:
            anchor_errors[hid] = float('nan')

    valid_errors = [e for e in anchor_errors.values() if not np.isnan(e)]
    max_anchor = max(abs(e) for e in valid_errors) if valid_errors else float('nan')
    mean_anchor = np.mean([abs(e) for e in valid_errors]) if valid_errors else float('nan')

    # ── 加和误差 ──
    sum_grid = np.zeros_like(T_grid)
    for t_grid in thickness_grids.values():
        sum_grid += t_grid
    sum_error = np.abs(sum_grid - T_grid).max()

    # ── 比例误差 ──
    p_sum = np.zeros_like(T_grid)
    for p_grid in proportion_grids.values():
        p_sum += p_grid
    prop_error = np.abs(p_sum - 1.0).max()

    diagnostics = {
        'anchor_errors': anchor_errors,
        'max_anchor_error': max_anchor,
        'mean_anchor_error': mean_anchor,
        'sum_conservation_error': float(sum_error),
        'proportion_sum_error': float(prop_error),
        'n_anchors': len(valid_errors),
        'n_total_holes': len(hole_totals),
    }

    print(f"\n  守恒诊断:")
    print(f"    锚点误差: max={max_anchor:.2e} m, mean={mean_anchor:.2e} m "
          f"({len(valid_errors)}/{len(hole_totals)} 孔)")
    print(f"    加和误差: max|Σt_l - T| = {sum_error:.2e} m")
    print(f"    比例误差: max|Σp_l - 1| = {prop_error:.2e}")

    return diagnostics


# ==============================================================================
# v0.8.2: 钻孔点 MAE + 留一钻孔交叉验证 (路径2纯数学基线硬指标)
# ==============================================================================

def compute_drillhole_mae(T_grid, hole_totals, hole_xy, grid_x, grid_y):
    """
    计算钻孔点平均绝对误差 (MAE)。

    MAE = (1/N) Σ |T_grid(hx, hy) - T_obs[h]|

    这是路径2纯数学基线的核心硬指标——IDW+锚点修正后,
    在钻井位置网格值与实测值的偏差。

    参数:
      T_grid: (ny, nx) 总厚度场
      hole_totals: dict {hole_id: T_obs}
      hole_xy: dict {hole_id: (x, y)}
      grid_x, grid_y: 网格坐标

    返回:
      mae: float — 平均绝对误差 (m)
      errors: dict {hole_id: abs_error_m}
    """
    nx, ny = len(grid_x), len(grid_y)
    cell_dx = (grid_x[1] - grid_x[0]) if nx >= 2 else 1.0
    cell_dy = (grid_y[1] - grid_y[0]) if ny >= 2 else 1.0

    errors = {}
    for hid, T_obs in hole_totals.items():
        hx, hy = hole_xy[hid]
        ix = np.argmin(np.abs(grid_x - hx))
        iy = np.argmin(np.abs(grid_y - hy))
        if abs(grid_x[ix] - hx) <= cell_dx and abs(grid_y[iy] - hy) <= cell_dy:
            T_pred = float(T_grid[iy, ix])
            errors[hid] = abs(T_pred - T_obs)
        else:
            errors[hid] = float('nan')

    valid = [e for e in errors.values() if not np.isnan(e)]
    mae = float(np.mean(valid)) if valid else float('nan')
    print(f"  钻孔点 MAE: {mae:.2f} m (n={len(valid)}/{len(hole_totals)} 孔)")
    return mae, errors


def compute_loo_cross_validation(df, sp, lithology_keys=None,
                                 idw_power=2.0, smooth_sigma=1.5,
                                 softmax_temperature=1.0,
                                 use_anisotropic=True):
    """
    留一钻孔交叉验证 — 评估路径2纯数学守恒基线的泛化能力。

    对每个钻孔 h:
      1. 移除钻孔 h 的所有数据
      2. 用剩余 N-1 个钻孔重建 T_{-h}(x,y) 和 t_l_{-h}(x,y)
      3. 在钻孔 h 位置比较 T_{-h}(x_h, y_h) vs T_obs[h]
      4. 计算 LOO 误差: e_h = T_{-h}(x_h, y_h) - T_obs[h]

    返回:
      loo_result: dict {
        'loo_mae': float — 留一平均绝对误差 (m)
        'loo_rmse': float — 留一均方根误差 (m)
        'loo_errors': dict {hole_id: error_m} — 每钻孔LOO误差
        'loo_r2': float — 留一 R²
      }
    """
    if lithology_keys is None:
        lithology_keys = LITHOLOGY_KEYS

    grid_x = sp['grid_x']
    grid_y = sp['grid_y']
    hole_ids_all = sorted(df['hole_id'].unique())
    n_holes = len(hole_ids_all)

    if n_holes < 4:
        print(f"  LOO-CV: 钻孔不足 (n={n_holes}<4), 跳过")
        return {'loo_mae': float('nan'), 'loo_rmse': float('nan'),
                'loo_errors': {}, 'loo_r2': float('nan')}

    print(f"\n  LOO 留一交叉验证 (n={n_holes} 钻孔)...")
    loo_errors = {}
    T_obs_all = {}
    loo_log_lines = []  # 收集详细日志, 写入文件而非终端

    for i, left_out in enumerate(hole_ids_all):
        loo_df = df[df['hole_id'] != left_out].copy()
        if len(loo_df['hole_id'].unique()) < 2:
            continue

        hole_totals_loo, hole_xy_loo, _ = compute_total_thickness_per_hole(
            loo_df, verbose=False)
        T_grid_loo = build_total_thickness_field(
            hole_totals_loo, hole_xy_loo, grid_x, grid_y,
            power=idw_power, smooth_sigma=smooth_sigma, verbose=False)

        left_out_df = df[df['hole_id'] == left_out]
        # ★ 段级去重求和 (优先 depth_from/depth_to)
        from_c = 'depth_from' if 'depth_from' in left_out_df.columns else 'seg_from'
        to_c = 'depth_to' if 'depth_to' in left_out_df.columns else 'seg_to'
        seg_cols = ['hole_id', from_c, to_c]
        if all(c in left_out_df.columns for c in seg_cols):
            left_unique = left_out_df.drop_duplicates(subset=seg_cols)
        else:
            left_unique = left_out_df
        T_obs_left = abs(left_unique[to_c] - left_unique[from_c]).sum()
        T_obs_all[left_out] = T_obs_left
        hx = float(left_out_df['x'].iloc[0])
        hy = float(left_out_df['y'].iloc[0])

        ix = np.argmin(np.abs(grid_x - hx))
        iy = np.argmin(np.abs(grid_y - hy))
        cell_dx = (grid_x[1] - grid_x[0]) if len(grid_x) >= 2 else 1.0
        cell_dy = (grid_y[1] - grid_y[0]) if len(grid_y) >= 2 else 1.0
        if abs(grid_x[ix] - hx) <= cell_dx and abs(grid_y[iy] - hy) <= cell_dy:
            T_pred_loo = float(T_grid_loo[iy, ix])
            loo_errors[left_out] = T_pred_loo - T_obs_left
            loo_log_lines.append(
                f"LOO {left_out}: T_pred={T_pred_loo:.1f}m "
                f"T_obs={T_obs_left:.1f}m error={T_pred_loo-T_obs_left:.1f}m")

        if (i + 1) % max(1, n_holes // 4) == 0:
            print(f"    LOO 进度: {i+1}/{n_holes}")

    valid_errors = [e for e in loo_errors.values()]
    if not valid_errors:
        return {'loo_mae': float('nan'), 'loo_rmse': float('nan'),
                'loo_errors': {}, 'loo_r2': float('nan')}

    loo_mae = float(np.mean([abs(e) for e in valid_errors]))
    loo_rmse = float(np.sqrt(np.mean([e**2 for e in valid_errors])))
    T_obs_vals = [T_obs_all[hid] for hid in loo_errors.keys() if hid in T_obs_all]
    if len(T_obs_vals) >= 3 and np.std(T_obs_vals) > 1e-8:
        ss_res = sum(e**2 for e in valid_errors)
        ss_tot = sum((t - np.mean(T_obs_vals))**2 for t in T_obs_vals)
        loo_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float('nan')
    else:
        loo_r2 = float('nan')

    print(f"  LOO-CV 结果: MAE={loo_mae:.2f} m, RMSE={loo_rmse:.2f} m, "
          f"R2={loo_r2:.3f} (n={len(valid_errors)})")

    # 详细日志写入文件
    try:
        log_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'loo_cv_detail.log')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"LOO 留一交叉验证详细日志 (n={n_holes})\n")
            f.write(f"{'='*60}\n")
            for line in loo_log_lines:
                f.write(line + '\n')
            f.write(f"{'='*60}\n")
            f.write(f"MAE={loo_mae:.2f} m, RMSE={loo_rmse:.2f} m, "
                    f"R²={loo_r2:.3f}\n")
        print(f"  详细日志已保存: {log_path}")
    except OSError as e:
        print(f"  LOO-CV 日志写入失败: {e}")

    return {
        'loo_mae': loo_mae,
        'loo_rmse': loo_rmse,
        'loo_errors': loo_errors,
        'loo_r2': loo_r2,
    }


# ==============================================================================
# 一站式接口
# ==============================================================================

@_quiet_conservation
def compute_conserved_lithology_maps(df, sp,
                                      lithology_keys=None,
                                      idw_power=2.0,
                                      smooth_sigma=1.5,
                                      softmax_temperature=1.0,
                                      use_anisotropic=True):
    """
    一站式接口: 从钻孔区间数据计算守恒约束的岩性厚度图。

    流程:
      1. T_obs[h] = Σ |seg_to - seg_from|
      2. T(x,y) = IDW(T_obs) + 平滑 + 锚点修正
      3. p_l[h] = T_l[h] / T_obs[h] → IDW 插值
      4. 对已具有比例语义的 p_l 做逐格非负归一化（不做 softmax 压缩）
      5. t_l(x,y) = T(x,y) * p_l(x,y)

    参数:
      df: DataFrame, 钻孔区间数据 (含 hole_id, x, y, seg_from, seg_to, grain_size)
      sp: 空间参数字典 (含 grid_x, grid_y, x_span 等)
      lithology_keys: 岩性键列表, 默认 ['mudstone', 'siltstone', 'sandstone']
      idw_power: IDW 幂次
      smooth_sigma: 总厚度场平滑 σ
      softmax_temperature: 兼容保留；非神经比例路径不再使用该参数
      use_anisotropic: 是否使用各向异性椭球调制比例得分

    返回:
      result: dict {
        'total_thickness': T_grid,
        'proportions': {lith: p_grid},
        'thicknesses': {lith: t_grid},
        'raw_scores': {lith: r_grid},
        'raw_proportions': {lith: p_raw_grid},
        'diagnostics': {...},
        'hole_totals': {...},
        'hole_xy': {...},
      }
    """
    if lithology_keys is None:
        lithology_keys = LITHOLOGY_KEYS

    grid_x = sp['grid_x']
    grid_y = sp['grid_y']

    print("  厚度守恒约束计算")

    # ── Step 1: 钻井总厚度 ──
    print("\n[1/5] 钻井总厚度...")
    hole_totals, hole_xy, hole_n_seg = compute_total_thickness_per_hole(df)

    # ── Step 2: 总厚度场 ──
    print("\n[2/5] 总厚度场 T(x,y)...")
    T_grid = build_total_thickness_field(
        hole_totals, hole_xy, grid_x, grid_y,
        power=idw_power, smooth_sigma=smooth_sigma)

    # ── Step 3: 岩性比例得分 (含各向异性调制) ──
    print(f"\n[3/5] 岩性比例得分 (各向异性={'ON' if use_anisotropic else 'OFF'})...")
    raw_scores, raw_proportions = compute_lithology_proportion_scores(
        df, hole_totals, hole_xy, grid_x, grid_y, sp,
        lithology_keys=lithology_keys,
        power=idw_power,
        use_anisotropic=use_anisotropic)

    # ── Step 4: 已有比例的非负归一化（不做 softmax） ──
    print(f"\n[4/5] 三类已识别岩性条件比例归一化 (no softmax)...")
    proportion_grids, proportion_diagnostics = nonnegative_normalize_proportions(
        raw_proportions, return_diagnostics=True)

    # ── Step 5: 重建岩性厚度 ──
    print(f"\n[5/5] 岩性厚度重建 t_l = T × p_l...")
    thickness_grids = reconstruct_lithology_thickness(T_grid, proportion_grids)

    # ── 诊断 (锚点/加和/比例误差) ──
    diagnostics = compute_conservation_diagnostics(
        T_grid, proportion_grids, thickness_grids,
        hole_totals, hole_xy, grid_x, grid_y)

    # ── v0.8.2: 钻孔点 MAE (硬指标) ──
    drillhole_mae, _ = compute_drillhole_mae(
        T_grid, hole_totals, hole_xy, grid_x, grid_y)
    diagnostics['drillhole_mae'] = drillhole_mae

    # ── v0.8.2: 留一钻孔交叉验证 (评价纯数学基线泛化能力) ──
    loo_result = compute_loo_cross_validation(
        df, sp, lithology_keys=lithology_keys,
        idw_power=idw_power, smooth_sigma=smooth_sigma,
        softmax_temperature=softmax_temperature,
        use_anisotropic=use_anisotropic)
    diagnostics['loo_mae'] = loo_result['loo_mae']
    diagnostics['loo_rmse'] = loo_result['loo_rmse']
    diagnostics['loo_r2'] = loo_result['loo_r2']

    return {
        'total_thickness': T_grid,
        'proportions': proportion_grids,
        'thicknesses': thickness_grids,
        'raw_scores': raw_scores,
        'raw_proportions': raw_proportions,
        'proportion_normalization': 'nonnegative_ratio',
        'proportion_temperature': None,
        'proportion_diagnostics': proportion_diagnostics,
        'diagnostics': diagnostics,
        'hole_totals': hole_totals,
        'hole_xy': hole_xy,
        'loo_result': loo_result,
        'grid_x': grid_x,
        'grid_y': grid_y,
    }


# ==============================================================================
# 报表导出
# ==============================================================================

def export_conservation_report(result, save_path):
    """
    导出厚度守恒诊断报告到文本文件。

    参数:
      result: compute_conserved_lithology_maps 的返回值
      save_path: 报告保存路径
    """
    import os
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    diag = result['diagnostics']
    hole_totals = result['hole_totals']
    thicknesses = result['thicknesses']
    hole_xy = result.get('hole_xy', {})
    grid_x = result.get('grid_x')
    grid_y = result.get('grid_y')

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("ACAWLR 厚度守恒约束诊断报告\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"钻孔总数: {diag['n_total_holes']}\n")
        f.write(f"有效锚点: {diag['n_anchors']}\n\n")

        f.write("--- 锚点误差 (T_pred - T_obs) ---\n")
        f.write(f"  最大绝对误差: {diag['max_anchor_error']:.4f} m\n")
        f.write(f"  平均绝对误差: {diag['mean_anchor_error']:.4f} m\n\n")

        f.write("--- 加和守恒 ---\n")
        f.write(f"  max|Σt_l - T| = {diag['sum_conservation_error']:.2e} m\n\n")

        f.write("--- 比例守恒 ---\n")
        f.write(f"  max|Σp_l - 1| = {diag['proportion_sum_error']:.2e}\n\n")

        f.write("--- 钻井总厚度明细 ---\n")
        f.write(f"{'hole_id':<15} {'T_obs(m)':>10} {'t_mud(m)':>10} "
                f"{'t_silt(m)':>10} {'t_sand(m)':>10} {'Σt_l(m)':>10}\n")
        f.write("-" * 65 + "\n")

        # Pre-build grid index lookup for per-hole sampling
        def _sample_grid_at(t_grid, hx, hy):
            """Sample grid value at hole (x,y) via nearest-neighbor."""
            if t_grid is None or grid_x is None or grid_y is None:
                return None
            ix = int(np.argmin(np.abs(np.asarray(grid_x) - hx)))
            iy = int(np.argmin(np.abs(np.asarray(grid_y) - hy)))
            return float(np.asarray(t_grid).squeeze()[iy, ix])

        for hid in sorted(hole_totals.keys()):
            T_obs = hole_totals[hid]
            hx, hy = hole_xy.get(hid, (np.nan, np.nan))
            t_sum = 0
            row = f"{str(hid):<15} {T_obs:>10.2f}"
            for lk in ['mudstone', 'siltstone', 'sandstone']:
                t_grid = thicknesses.get(lk)
                if t_grid is not None and grid_x is not None:
                    t_val = _sample_grid_at(t_grid, hx, hy)
                    if t_val is not None:
                        row += f" {t_val:>10.2f}"
                        t_sum += t_val
                    else:
                        row += f" {'N/A':>10}"
                else:
                    row += f" {'N/A':>10}"
            row += f" {t_sum:>10.2f}"
            f.write(row + "\n")

        f.write("\n--- 比例归一化配置 ---\n")
        normalization = result.get('proportion_normalization', 'softmax')
        f.write(f"  比例归一化: {normalization}\n")
        if normalization == 'nonnegative_ratio':
            f.write("  语义: 三类已识别岩性的条件比例；不执行 softmax 压缩\n")
            pdiag = result.get('proportion_diagnostics', {})
            f.write(f"  非有限输入值: {pdiag.get('nonfinite_values', 0)}\n")
            f.write(f"  负值裁剪: {pdiag.get('negative_values', 0)}\n")
            f.write(f"  零和均匀回退像元: {pdiag.get('uniform_fallback_pixels', 0)}\n")

        f.write("\n--- 各向异性配置 ---\n")
        f.write("  椭球调制: 保留为 raw_scores 诊断，不参与真实比例归一化\n")
        f.write("  总厚度场: IDW 插值 + 锚点修正\n")

    print(f"  守恒报告已保存: {save_path}")


def _normalized_area_hole_key(area, hole):
    """Build the canonical area-qualified drillhole key."""
    area_key = int(area) if pd.notna(area) else None
    return area_key, str(hole).strip().casefold()


def _observed_mineralized_thickness_by_hole(
        hole_df, target_column='mineralized', hole_id_col='hole_id',
        mining_area_col='mining_area', depth_from_col='depth_from',
        depth_to_col='depth_to'):
    """Sum deduplicated mineralized source intervals per area-qualified hole."""
    if hole_df is None or len(hole_df) == 0 or target_column not in hole_df.columns:
        return {}
    from_col = depth_from_col if depth_from_col in hole_df.columns else 'seg_from'
    to_col = depth_to_col if depth_to_col in hole_df.columns else 'seg_to'
    if from_col not in hole_df.columns or to_col not in hole_df.columns:
        return {}
    seen = set()
    intervals = []
    for _, row in hole_df.iterrows():
        area = row[mining_area_col] if mining_area_col in hole_df.columns else None
        key = _normalized_area_hole_key(area, row[hole_id_col])
        low = pd.to_numeric(pd.Series([row[from_col]]), errors='coerce').iloc[0]
        high = pd.to_numeric(pd.Series([row[to_col]]), errors='coerce').iloc[0]
        if not (np.isfinite(low) and np.isfinite(high)):
            continue
        interval_key = (key, round(float(low), 9), round(float(high), 9))
        if interval_key in seen:
            continue
        seen.add(interval_key)
        intervals.append((key, min(float(low), float(high)),
                          max(float(low), float(high)), row))
    conflicts = set()
    by_hole = defaultdict(list)
    for index, (key, low, high, _row) in enumerate(intervals):
        by_hole[key].append((index, low, high))
    for values in by_hole.values():
        ordered = sorted(values, key=lambda item: (item[1], item[2], item[0]))
        active = []
        for index, low, high in ordered:
            active = [item for item in active if item[2] > low]
            for other_index, other_low, other_high in active:
                if min(high, other_high) > max(low, other_low):
                    conflicts.update((index, other_index))
            active.append((index, low, high))
    totals = defaultdict(float)
    for index, (key, low, high, row) in enumerate(intervals):
        if index in conflicts:
            continue
        target = pd.to_numeric(pd.Series([row[target_column]]), errors='coerce').iloc[0]
        if bool(np.isfinite(target) and target > 0):
            totals[key] += high - low
    return dict(totals)


def integrate_mineralized_thickness_by_hole(
        prediction, voxel_meta, hole_df, *, prediction_kind=None,
        target_column='mineralized', hole_id_col='hole_id',
        mining_area_col='mining_area', include_observed=True):
    """Integrate a predicted 3-D mineralized thickness column at each hole.

    ``prediction`` may be a metre grid, a fraction grid, or the dictionary
    returned by ``ACAWLR_VoxelTrainer.predict_mineralized_thickness_grid``.
    Every vertical voxel contributes exactly ``fraction * dz`` metres; no
    source interval thickness is repeated merely because it crosses a voxel.
    """
    if voxel_meta is None:
        raise ValueError('voxel_meta is required for physical thickness integration')
    if isinstance(prediction, dict):
        if prediction_kind is None:
            prediction_kind = ('fraction' if prediction.get(
                'predicted_mineralized_occupancy_fraction') is not None
                               else 'metres')
        values = prediction.get(
            'predicted_mineralized_occupancy_fraction' if prediction_kind == 'fraction'
            else 'predicted_mineralized_thickness_m')
    else:
        values = prediction
        prediction_kind = prediction_kind or 'metres'
    if values is None:
        raise ValueError('prediction 中缺少矿化厚度网格')
    values = np.asarray(values, dtype=np.float64)
    # Accept a leading batch/channel singleton from torch, but preserve
    # one-cell spatial axes (D=1/H=1/W=1 are valid grids).
    while values.ndim > 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 3:
        raise ValueError(f'矿化厚度预测必须是 D×H×W，收到 {values.shape}')
    spacing = np.asarray(voxel_meta.get('spacing', (1.0, 1.0, 1.0)), dtype=float)
    if spacing.size != 3 or not np.isfinite(spacing).all() or spacing[2] <= 0:
        raise ValueError('voxel_meta.spacing 必须包含正的 dz')
    dz = float(spacing[2])
    if prediction_kind not in ('fraction', 'metres', 'meters'):
        raise ValueError("prediction_kind must be 'fraction' or 'metres'")
    metres = (np.clip(values, 0.0, 1.0) * dz if prediction_kind == 'fraction'
              else np.maximum(values, 0.0))
    x_coords = np.asarray(voxel_meta.get('x_coords'))
    y_coords = np.asarray(voxel_meta.get('y_coords'))
    if x_coords.ndim != 1 or y_coords.ndim != 1 or metres.shape[1:] != (len(y_coords), len(x_coords)):
        raise ValueError('预测网格 shape 与 voxel_meta 坐标不一致')
    valid = np.asarray(voxel_meta.get('valid_mask', np.ones_like(metres, dtype=bool)), dtype=bool)
    if valid.shape != metres.shape:
        raise ValueError('valid_mask shape 与预测厚度网格不一致')
    observed = (_observed_mineralized_thickness_by_hole(
        hole_df, target_column=target_column, hole_id_col=hole_id_col,
        mining_area_col=mining_area_col) if include_observed else {})

    rows = []
    if hole_df is None or len(hole_df) == 0:
        return pd.DataFrame(columns=[
            'area_id', 'hole_id', 'x', 'y', 'predicted_mineralized_thickness_m',
            'observed_mineralized_thickness_m', 'error_m', 'abs_error_m',
            'vertical_coverage'])
    group_cols = ([mining_area_col, hole_id_col]
                  if mining_area_col in hole_df.columns
                  else [hole_id_col])
    for group_key, group in hole_df.groupby(group_cols, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (None, group_key)
        area, hole = group_key
        key = _normalized_area_hole_key(area, hole)
        x = float(pd.to_numeric(group['x'], errors='coerce').median())
        y = float(pd.to_numeric(group['y'], errors='coerce').median())
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        ix = int(np.argmin(np.abs(x_coords - x)))
        iy = int(np.argmin(np.abs(y_coords - y)))
        column_valid = valid[:, iy, ix]
        predicted = float(metres[column_valid, iy, ix].sum())
        coverage = float(column_valid.mean())
        observed_value = float(observed[key]) if key in observed else np.nan
        error = predicted - observed_value if np.isfinite(observed_value) else np.nan
        rows.append({
            'area_id': area,
            'hole_id': hole,
            'hole_key': key,
            'x': x,
            'y': y,
            'predicted_mineralized_thickness_m': predicted,
            'observed_mineralized_thickness_m': observed_value,
            'error_m': error,
            'abs_error_m': abs(error) if np.isfinite(error) else np.nan,
            'vertical_coverage': coverage,
            'prediction_kind': prediction_kind,
            'voxel_dz_m': dz,
        })
    return pd.DataFrame(rows)


def evaluate_mineralized_thickness_by_hole(
        prediction, voxel_meta, hole_df, **kwargs):
    """Return per-hole integrated thickness rows and aggregate error metrics."""
    rows = integrate_mineralized_thickness_by_hole(
        prediction, voxel_meta, hole_df, **kwargs)
    valid = rows[np.isfinite(rows['error_m'])] if len(rows) else rows
    if len(valid):
        error = valid['error_m'].to_numpy(float)
        metrics = {
            'n_holes': int(len(valid)),
            'coverage_mean': float(valid['vertical_coverage'].mean()),
            'mae_m': float(np.abs(error).mean()),
            'rmse_m': float(np.sqrt(np.mean(error ** 2))),
            'bias_m': float(error.mean()),
        }
    else:
        metrics = {'n_holes': 0, 'coverage_mean': np.nan,
                   'mae_m': np.nan, 'rmse_m': np.nan, 'bias_m': np.nan}
    return {'per_hole': rows, 'metrics': metrics,
            'evaluation_semantics': 'vertical_sum_fraction_times_dz'}


def evaluate_thin_layer_voxels(probability, thickness_prediction, voxel_meta, *,
                               threshold, split_name, thin_candidates=None):
    """Evaluate observed interval voxels by physical mineralized-thickness bin.

    Target values come only from ``voxel_meta['thickness_eval']``.  Results are
    split-local; callers must supply the matching train, validation, or test
    grid so held-out reports remain independent-hole evaluations.
    """
    thickness_eval = (voxel_meta or {}).get('thickness_eval') or {}
    observed = thickness_eval.get('interval_observation_mask')
    target_m = thickness_eval.get('mineralized_overlap_m')
    bins = thickness_eval.get('mineralized_thickness_reporting_bin')
    if observed is None or target_m is None or bins is None:
        return {'supported': False, 'reason': 'thin_layer_metadata_missing',
                'split': split_name, 'bins': pd.DataFrame()}
    probability = np.asarray(probability, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    target_m = np.asarray(target_m, dtype=np.float64)
    bins = np.asarray(bins, dtype=np.int8)
    if isinstance(thickness_prediction, dict):
        fraction = thickness_prediction.get('predicted_mineralized_occupancy_fraction')
        predicted_m = thickness_prediction.get('predicted_mineralized_thickness_m')
    else:
        fraction, predicted_m = None, thickness_prediction
    if predicted_m is None and fraction is not None:
        predicted_m = np.asarray(fraction, dtype=np.float64) * float(
            (voxel_meta or {}).get('spacing', (1.0, 1.0, 1.0))[2])
    if fraction is None and predicted_m is not None:
        fraction = np.asarray(predicted_m, dtype=np.float64) / float(
            (voxel_meta or {}).get('spacing', (1.0, 1.0, 1.0))[2])
    fraction = np.asarray(fraction, dtype=np.float64)
    predicted_m = np.asarray(predicted_m, dtype=np.float64)
    if not all(value.shape == observed.shape for value in (
            probability, target_m, bins, fraction, predicted_m)):
        raise ValueError('thin-layer evaluation arrays must share one D×H×W shape')
    valid = np.asarray((voxel_meta or {}).get('valid_mask', np.ones_like(observed)), dtype=bool)
    scored = observed & valid & np.isfinite(probability) & np.isfinite(predicted_m)
    candidate_mask = ((thin_candidates or {}).get('candidate_mask')
                      if isinstance(thin_candidates, dict) else None)
    if candidate_mask is not None:
        candidate_mask = np.asarray(candidate_mask, dtype=bool)
        if candidate_mask.shape != scored.shape:
            raise ValueError('thin candidate mask must match thin-layer evaluation grid')
    labels = {-1: 'unobserved_or_conflict', 0: 'observed_zero',
              1: 'lt_2m', 2: '2m_to_lt_dz', 3: 'gte_dz'}
    rows = []
    for bin_id in (0, 1, 2, 3):
        mask = scored & (bins == bin_id)
        support = int(mask.sum())
        if not support:
            rows.append({'split': split_name, 'truth_bin': labels[bin_id],
                         'support_voxels': 0})
            continue
        error = predicted_m[mask] - target_m[mask]
        row = {
            'split': split_name,
            'truth_bin': labels[bin_id],
            'support_voxels': support,
            'mean_probability': float(probability[mask].mean()),
            'mean_predicted_fraction': float(fraction[mask].mean()),
            'mae_m': float(np.abs(error).mean()),
            'rmse_m': float(np.sqrt(np.mean(error ** 2))),
            'bias_m': float(error.mean()),
        }
        if bin_id:
            row['detection_recall'] = float((probability[mask] >= float(threshold)).mean())
            row['thin_candidate_retention'] = (
                float(candidate_mask[mask].mean()) if candidate_mask is not None else np.nan)
        else:
            row['false_positive_rate'] = float((probability[mask] >= float(threshold)).mean())
        rows.append(row)
    independent = split_name in ('validation', 'test')
    return {
        'supported': True,
        'split': split_name,
        'formal_independent': independent,
        'threshold': float(threshold),
        'bins': pd.DataFrame(rows),
        'evaluation_semantics': (
            'observed_unambiguous_interval_voxels_by_physical_thickness_bin'),
    }


def evaluate_mineralized_thickness_loho(
        df, fit_predict, *, hole_id_col='hole_id',
        mining_area_col='mining_area', **kwargs):
    """Run grouped leave-one-area-qualified-hole-out thickness evaluation.

    ``fit_predict(train_df, heldout_df, hole_key)`` must return either a
    prediction dictionary or a 3-D grid plus the matching ``voxel_meta``.
    The callback owns model fitting, so no held-out interval or prior can leak
    into training; this function only assembles and scores the folds.
    """
    if df is None or len(df) == 0:
        return {'supported': False, 'reason': 'empty_dataframe',
                'folds': [], 'metrics': {}}
    group_cols = ([mining_area_col, hole_id_col]
                  if mining_area_col in df.columns else [hole_id_col])
    keys = []
    for key in df[group_cols].drop_duplicates().itertuples(index=False, name=None):
        area, hole = key if len(key) == 2 else (None, key[0])
        keys.append(_normalized_area_hole_key(area, hole))
    folds = []
    for area, hole in keys:
        mask = ((df[mining_area_col].map(lambda value: int(value) == area)
                 if mining_area_col in df.columns else pd.Series(True, index=df.index)) &
                df[hole_id_col].map(lambda value: str(value).strip().casefold() == hole))
        train_df = df[~mask].copy()
        heldout_df = df[mask].copy()
        result = fit_predict(train_df, heldout_df, (area, hole))
        if isinstance(result, tuple) and len(result) == 2:
            prediction, voxel_meta = result
        elif isinstance(result, dict) and 'prediction' in result and 'voxel_meta' in result:
            prediction, voxel_meta = result['prediction'], result['voxel_meta']
        else:
            raise ValueError('fit_predict must return (prediction, voxel_meta)')
        scored = evaluate_mineralized_thickness_by_hole(
            prediction, voxel_meta, heldout_df, **kwargs)
        folds.append({'held_out_hole': (area, hole), **scored})
    metric_rows = [fold['metrics'] for fold in folds if fold['metrics'].get('n_holes', 0)]
    if metric_rows:
        metrics = {
            name: float(np.nanmean([row[name] for row in metric_rows]))
            for name in ('mae_m', 'rmse_m', 'bias_m', 'coverage_mean')
        }
        metrics['n_folds'] = int(len(metric_rows))
    else:
        metrics = {'n_folds': 0, 'mae_m': np.nan, 'rmse_m': np.nan,
                   'bias_m': np.nan, 'coverage_mean': np.nan}
    return {'supported': bool(folds), 'folds': folds, 'metrics': metrics,
            'evaluation_semantics': 'grouped_area_qualified_loho'}
