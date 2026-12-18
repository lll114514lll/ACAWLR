#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
ACAWLR 数据集类别

支持两种用于矿产潜力图的数据信息类型：

1. 表格（基于点）：每个样本为一个点位置，包括：
- 空间坐标（x, y, z），使用投影/地图坐标
- 地质特征（岩石类型、地球化学、地球物理等）
- 目标标签（矿化情况：0/1 或连续品位）

2. 体素（基于网格）：三维地质网格，包括：
- 多通道地质特征体素网格
- 网格位置的已知矿化标签
- 空间参考信息
数据格式要求
========================

表格数据（CSV 格式）：
--------------------------
必需的列：
- x, y, z：投影坐标系下的空间坐标（例如 UTM 米）
- feature_*：每个地质特征一列
- target：矿化标签（二进制 0/1 或连续等级 0-1）

示例：
id, x, y, z, lithology, fault_dist, au_ppm, magnetic, em_resistivity, target
1, 385000, 4235000, 1200, 2, 150, 0.05, 154.2, 320.5, 1
2, 385100, 4235100, 1150, 3, 200, 0.02, 148.7, 305.1, 0
...

体素数据（NPZ 格式）：
--------------------------
每个 .npz 文件包含：
- geo_features：(C, D, H, W) float32，地质特征通道
- target：(D, H, W) int8 或 float32，矿化标签
- mask：(D, H, W) bool，有效区域掩码（可选）
- origin：(3,) float32，网格原点的世界坐标
- spacing：(3,) float32，网格间距（米）
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info


# ==============================================================================
# 复合钻孔身份与统一划分契约 (schema v2)
# ==============================================================================

HOLE_SPLIT_SCHEMA_VERSION = 2


def _python_scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def make_hole_key_series(df, hole_col='hole_id', mining_area_col='mining_area'):
    """返回与 df 对齐的 `(mining_area, hole_id)` 复合钻孔键。"""
    if hole_col not in df.columns:
        raise KeyError(f'缺少钻孔列: {hole_col}')
    if df[hole_col].isna().any():
        raise ValueError(f'{hole_col} 存在空值，无法建立钻孔身份')
    if mining_area_col in df.columns:
        if df[mining_area_col].isna().any():
            raise ValueError(f'{mining_area_col} 存在空值，无法建立复合钻孔身份')
        areas = df[mining_area_col].map(_python_scalar)
    else:
        areas = pd.Series([None] * len(df), index=df.index)
    holes = df[hole_col].map(_python_scalar)
    return pd.Series(list(zip(areas, holes)), index=df.index, dtype=object)


def _normalize_hole_key_item(item, key_lookup, schema_version):
    if isinstance(item, dict):
        if 'hole_id' not in item:
            raise ValueError(f'复合钻孔配置缺少 hole_id: {item}')
        return (_python_scalar(item.get('mining_area')),
                _python_scalar(item['hole_id']))
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return (_python_scalar(item[0]), _python_scalar(item[1]))
    if schema_version >= HOLE_SPLIT_SCHEMA_VERSION:
        raise ValueError(f'schema v2 需要 (mining_area, hole_id)，收到: {item!r}')
    candidates = key_lookup.get(_python_scalar(item), set())
    if len(candidates) == 1:
        return next(iter(candidates))
    if len(candidates) > 1:
        areas = sorted((key[0] for key in candidates), key=lambda v: str(v))
        raise ValueError(
            f'旧裸孔号 {item!r} 同时存在于矿区 {areas}，无法无歧义升级；'
            f'请使用 schema v2 的 (mining_area, hole_id)')
    return (None, _python_scalar(item))


def normalize_split_info(df, split_info, hole_col='hole_id',
                         mining_area_col='mining_area'):
    """规范化 split_info 为 schema v2，并验证三组复合键互斥。"""
    if split_info is None:
        return None
    keys = make_hole_key_series(df, hole_col, mining_area_col)
    key_lookup = {}
    for area, hole in set(keys):
        key_lookup.setdefault(hole, set()).add((area, hole))
    schema_version = int(split_info.get(
        'schema_version', split_info.get('split_schema_version', 1)))
    if schema_version > HOLE_SPLIT_SCHEMA_VERSION:
        raise ValueError(f'不支持的 split schema: {schema_version}')
    normalized = dict(split_info)
    for name in ('train_holes', 'val_holes', 'test_holes'):
        normalized[name] = {
            _normalize_hole_key_item(item, key_lookup, schema_version)
            for item in split_info.get(name, set())
        }
    train = normalized['train_holes']
    val = normalized['val_holes']
    test = normalized['test_holes']
    overlap = (train & val) | (train & test) | (val & test)
    if overlap:
        raise ValueError(f'训练/验证/测试复合钻孔键重叠: {sorted(overlap, key=str)}')
    normalized['schema_version'] = HOLE_SPLIT_SCHEMA_VERSION
    normalized['split_schema_version'] = HOLE_SPLIT_SCHEMA_VERSION
    normalized['hole_key_columns'] = (
        (mining_area_col, hole_col) if mining_area_col in df.columns
        else (hole_col,))
    return normalized


def hole_key_mask(df, hole_keys, hole_col='hole_id',
                  mining_area_col='mining_area'):
    """按复合钻孔键返回行掩膜。"""
    keys = make_hole_key_series(df, hole_col, mining_area_col)
    return keys.isin(set(hole_keys))


def holdout_validation_by_hole_key(train_df, valid_ratio=0.2, seed=42,
                                   hole_col='hole_id',
                                   mining_area_col='mining_area'):
    """从训练集按完整复合钻孔键留出验证集，禁止同孔 segment 跨集合。"""
    keys = sorted(set(make_hole_key_series(
        train_df, hole_col, mining_area_col)), key=str)
    if len(keys) < 2:
        return train_df.copy(), train_df.iloc[0:0].copy(), set()
    rng = np.random.RandomState(seed)
    shuffled = list(rng.permutation(np.array(keys, dtype=object)))
    n_val = max(1, int(round(float(valid_ratio) * len(keys))))
    n_val = min(n_val, len(keys) - 1)
    val_keys = {tuple(key) if isinstance(key, (list, np.ndarray)) else key
                for key in shuffled[:n_val]}
    val_mask = hole_key_mask(
        train_df, val_keys, hole_col=hole_col,
        mining_area_col=mining_area_col)
    return train_df[~val_mask].copy(), train_df[val_mask].copy(), val_keys


def split_frames_by_hole_key(df, split_info, hole_col='hole_id',
                             mining_area_col='mining_area'):
    """规范化 split_info，并返回互斥的 train/val/test DataFrame。"""
    normalized = normalize_split_info(
        df, split_info, hole_col=hole_col,
        mining_area_col=mining_area_col)
    frames = []
    masks = []
    for name in ('train_holes', 'val_holes', 'test_holes'):
        mask = hole_key_mask(
            df, normalized[name], hole_col=hole_col,
            mining_area_col=mining_area_col)
        masks.append(mask)
        frames.append(df[mask].copy())
    if any((masks[i] & masks[j]).any()
           for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError('复合钻孔划分产生行级交叉')
    return (*frames, normalized)


# ==============================================================================
# 旧版分母为 (max - min + 1e-8) / (std + 1e-8)。one-hot 颜色/岩性列在训练集常恒定
# (min=max 或 std=0), 分母≈1e-8; 该特征在 val/test 一旦出现 1, 缩放后 = 1e8,
# 导致 logits ~1e7、val_loss 百万级, 摧毁 ReduceLROnPlateau 调度。
# 修复: 恒定特征分母置 1.0 (缩放后值 = x - min, 对 one-hot 恒为 0/1, 合理)。
_SCALING_EPS = 1e-8


def _scale_minmax_spatial(values, scale_info):
    minimum = np.asarray(scale_info['min'])
    maximum = np.asarray(scale_info['max'])
    scaled = (values - minimum) / _safe_minmax_denom(minimum, maximum)
    scaled[:, maximum - minimum < _SCALING_EPS] = 0.0
    return scaled


def _safe_minmax_denom(min_v, max_v):
    """minmax 分母: 恒定特征 (max-min<eps) 分母置 1.0。"""
    denom = np.asarray(max_v, dtype=np.float64) - np.asarray(min_v, dtype=np.float64)
    return np.where(denom < _SCALING_EPS, 1.0, denom)


def _safe_standard_denom(std_v):
    """standard 分母: 恒定特征 (std<eps) 分母置 1.0。"""
    std_arr = np.asarray(std_v, dtype=np.float64)
    return np.where(std_arr < _SCALING_EPS, 1.0, std_arr)


# ==============================================================================
# 特征分类工具 — 用于噪声注入时的连续/分类变量区分
# ==============================================================================

# 不可加噪的分类特征前缀 (one-hot 编码的离散变量)
# v0.9.0: 用 _ 后缀精配, 避免 lith_ 把 lith_color_*/lith_group_* 合并统计
CATEGORICAL_PREFIXES = ('lith_color_', 'lith_group_', 'lith_grain_', 'lith_carbonaceous',
                        'interface_available', 'rock_', 'redox_')

# 连续特征前缀 (可加测量误差级噪声)
CONTINUOUS_PREFIXES = ('dist_to_', 'depth_', 'thickness_', 'in_favorable')


def classify_features(feature_columns):
    """
    将特征列分为连续型、分类型和坐标型，用于噪声注入策略。

    返回:
      feature_groups: dict {
        'continuous_indices': list,   # 连续特征在特征数组中的索引
        'categorical_indices': list,  # 分类特征索引 (不可加噪)
        'coordinate_indices': list,   # 空间坐标索引 (可加较大噪声)
        'all_indices': list,
      }
    """
    continuous_idx = []
    categorical_idx = []

    for i, col in enumerate(feature_columns):
        col_lower = col.lower()
        # 检查是否为分类特征
        is_categorical = any(
            col_lower.startswith(p) for p in CATEGORICAL_PREFIXES)
        if is_categorical:
            categorical_idx.append(i)
        else:
            continuous_idx.append(i)

    return {
        'continuous_indices': continuous_idx,
        'categorical_indices': categorical_idx,
        'coordinate_indices': [],  # 坐标通过 spatial 单独处理
        'all_indices': list(range(len(feature_columns))),
    }


def inject_measurement_noise(x_features, spatial_coords, feature_groups,
                             coord_sigma=0.015, dist_sigma=0.04,
                             thickness_sigma=0.02, general_sigma=0.025,
                             rng=None):
    """
    在线注入测量误差级高斯噪声 (v2: 适配 MinMax [0,1] 归一化数据)。

    仅对连续变量加噪，不对以下变量加噪:
      - 岩性 one-hot 编码 (lith_*)
      - 颜色 one-hot 编码 (lith_color*)
      - 粒度 one-hot 编码 (lith_grain*)
      - 矿化标签 0/1

    参数:
      x_features: (n_samples, n_features) 或 (n_features,) numpy/torch 数组
      spatial_coords: (n_samples, 3) 或 (3,) numpy/torch 数组
      feature_groups: classify_features() 的输出
      coord_sigma: 归一化坐标噪声 σ (默认 0.015, ~1.5% 范围)
      dist_sigma: 大方差特征 (距离类) 噪声 σ (默认 0.04)
      thickness_sigma: 低方差特征 (厚度/比例) 噪声 σ (默认 0.02)
      general_sigma: 普通连续特征噪声 σ 基础值 (默认 0.025)
      rng: numpy RandomState 或 Generator, 用于可重复性

    返回:
      x_features_noisy: 加噪后的特征 (保持原始类型)
      spatial_noisy: 加噪后的空间坐标
    """
    if rng is None:
        rng = np.random

    # 处理输入类型
    is_torch_x = isinstance(x_features, torch.Tensor)
    is_torch_s = isinstance(spatial_coords, torch.Tensor)

    x_arr = x_features.numpy() if is_torch_x else np.asarray(x_features, dtype=np.float32)
    s_arr = spatial_coords.numpy() if is_torch_s else np.asarray(spatial_coords, dtype=np.float32)

    x_noisy = x_arr.copy()
    s_noisy = s_arr.copy()
    was_1d_x = (x_arr.ndim == 1)
    was_1d_s = (s_arr.ndim == 1)

    if was_1d_x:
        x_noisy = x_noisy.reshape(1, -1)
    if was_1d_s:
        s_noisy = s_noisy.reshape(1, -1)

    cont_idx = feature_groups.get('continuous_indices', [])
    n_samples = x_noisy.shape[0]

    # ── 加噪连续特征 (适配 MinMax [0,1] 归一化) ──
    for idx in cont_idx:
        if idx >= x_noisy.shape[1]:
            continue
        feat_val = x_noisy[:, idx]
        col_std = float(np.std(feat_val)) if len(feat_val) > 1 else 1.0

        # 噪声强度与特征方差成正比，分三档钳制
        if col_std < 0.05:
            # 近常量/稀疏特征 → 极小噪声 (厚度类、比例类)
            sigma = thickness_sigma * max(col_std / 0.05, 0.2)
        elif col_std > 0.25:
            # 大方差特征 → 稍大噪声 (距离类、坐标派生特征)
            sigma = dist_sigma
        else:
            # 普通连续特征 → 噪声与 std 成正比
            sigma = general_sigma * (col_std / 0.2)

        noise = rng.normal(0, sigma, n_samples).astype(np.float32)
        x_noisy[:, idx] = feat_val + noise

    # ── 加噪空间坐标 (归一化后 σ = 1~2% 范围) ──
    for j in range(min(3, s_noisy.shape[1])):
        sigma = coord_sigma  # 固定小扰动, ~1.5% 范围
        noise = rng.normal(0, sigma, s_noisy.shape[0]).astype(np.float32)
        s_noisy[:, j] = s_noisy[:, j] + noise

    if was_1d_x:
        x_noisy = x_noisy.reshape(-1)
    if was_1d_s:
        s_noisy = s_noisy.reshape(-1)

    if is_torch_x:
        x_noisy = torch.tensor(x_noisy, dtype=x_features.dtype)
    if is_torch_s:
        s_noisy = torch.tensor(s_noisy, dtype=spatial_coords.dtype)

    return x_noisy, s_noisy


def _worker_noise_rng(dataset, base_seed):
    """Return a deterministic noise RNG unique to the active DataLoader worker."""
    worker_info = get_worker_info()
    if worker_info is None:
        return dataset._noise_rng

    worker_id = int(worker_info.id)
    rng = dataset._worker_noise_rngs.get(worker_id)
    if rng is None:
        seed = np.random.SeedSequence([
            int(base_seed), int(worker_info.seed), worker_id]).generate_state(1)[0]
        rng = np.random.RandomState(seed)
        dataset._worker_noise_rngs[worker_id] = rng
    return rng


# ==============================================================================
# Tabular Dataset (Point-based, similar to GNNWR's baseDataset)
# ==============================================================================

class TabularProspectDataset(Dataset):
    """
基于点的矿产潜力数据集。

每个样本是一个具有地质特征和矿化标签的空间点。
与 ACAWLR_Tabular 模型兼容。

参数
----------
data: pd.DataFrame
包含特征、坐标和目标的 DataFrame
feature_columns: list of str
地质特征列的名称
target_column: str
目标列的名称（矿化指标）
spatial_columns: list of str
空间坐标列的名称（例如 ['x', 'y', 'z']）
id_column: str 或 None
ID 列的名称
scale_fn: str
缩放方法: 'minmax_scale'、'standard_scale' 或 None
    """

    def __init__(self, data, feature_columns, target_column,
                 spatial_columns=('x', 'y', 'z'), id_column=None,
                 scale_fn='minmax_scale',
                 enable_noise=False, noise_cfg=None):
        self.dataframe = data.copy()
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.spatial_columns = list(spatial_columns)
        self.id_column = id_column
        self.scale_fn = scale_fn

        self.n_features = len(feature_columns)
        self.n_spatial = len(spatial_columns)
        self.n_samples = len(data)

        # Extract numpy arrays
        self.X = data[feature_columns].astype(np.float32).values
        self.y = data[target_column].astype(np.float32).values.reshape(-1, 1)
        self.spatial = data[self.spatial_columns].astype(np.float32).values

        if id_column and id_column in data.columns:
            self.ids = data[id_column].values
        else:
            self.ids = np.arange(self.n_samples)

        # ── 噪声注入配置 ──
        self.enable_noise = enable_noise  # 训练集 True, 验证集 False
        self.noise_cfg = noise_cfg or {}
        self.feature_groups = classify_features(feature_columns)
        self._noise_seed = 42
        self._noise_rng = np.random.RandomState(self._noise_seed)
        self._worker_noise_rngs = {}

        # Scale info
        self.x_scale_info = None
        self.y_scale_info = None
        self.spatial_scale_info = None

        if scale_fn:
            self._apply_scaling()

    def _apply_scaling(self):
        """应用特征缩放并存储缩放参数。"""
        if self.scale_fn == 'minmax_scale':
            self.x_scale_info = {
                'min': self.X.min(axis=0),
                'max': self.X.max(axis=0)
            }
            self.y_scale_info = {
                'min': self.y.min(axis=0),
                'max': self.y.max(axis=0)
            }
            self.spatial_scale_info = {
                'min': self.spatial.min(axis=0),
                'max': self.spatial.max(axis=0)
            }
            self.X = (self.X - self.x_scale_info['min']) / _safe_minmax_denom(
                self.x_scale_info['min'], self.x_scale_info['max'])
            self.spatial = _scale_minmax_spatial(self.spatial, self.spatial_scale_info)
        elif self.scale_fn == 'standard_scale':
            self.x_scale_info = {
                'mean': self.X.mean(axis=0),
                'std': self.X.std(axis=0)
            }
            self.y_scale_info = {
                'mean': self.y.mean(axis=0),
                'std': self.y.std(axis=0)
            }
            self.spatial_scale_info = {
                'mean': self.spatial.mean(axis=0),
                'std': self.spatial.std(axis=0)
            }
            self.X = (self.X - self.x_scale_info['mean']) / _safe_standard_denom(
                self.x_scale_info['std'])
            self.spatial = (self.spatial - self.spatial_scale_info['mean']) / _safe_standard_denom(
                self.spatial_scale_info['std'])

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        x = self.X[index]
        spatial = self.spatial[index]
        y = self.y[index]
        sample_id = self.ids[index]

        # ── 在线噪声注入 (仅训练集) ──
        if self.enable_noise:
            coord_sigma = self.noise_cfg.get('coord_sigma', 0.015)
            dist_sigma = self.noise_cfg.get('dist_sigma', 0.04)
            thickness_sigma = self.noise_cfg.get('thickness_sigma', 0.02)
            general_sigma = self.noise_cfg.get('general_sigma', 0.025)
            x, spatial = inject_measurement_noise(
                x, spatial, self.feature_groups,
                coord_sigma=coord_sigma, dist_sigma=dist_sigma,
                thickness_sigma=thickness_sigma, general_sigma=general_sigma,
                rng=_worker_noise_rng(self, self._noise_seed))

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(spatial, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(sample_id, dtype=torch.long)
        )

    def apply_scale_to_new(self, data_df):
        """Apply stored scaling parameters to new data."""
        data_df = data_df.copy()
        X_new = data_df[self.feature_columns].astype(np.float32).values
        spatial_new = data_df[self.spatial_columns].astype(np.float32).values

        if self.scale_fn == 'minmax_scale' and self.x_scale_info:
            X_new = (X_new - self.x_scale_info['min']) / _safe_minmax_denom(
                self.x_scale_info['min'], self.x_scale_info['max'])
            spatial_new = _scale_minmax_spatial(spatial_new, self.spatial_scale_info)
        elif self.scale_fn == 'standard_scale' and self.x_scale_info:
            X_new = (X_new - self.x_scale_info['mean']) / _safe_standard_denom(
                self.x_scale_info['std'])
            spatial_new = (spatial_new - self.spatial_scale_info['mean']) / _safe_standard_denom(
                self.spatial_scale_info['std'])

        return X_new, spatial_new


# ==============================================================================
# Augmented Tabular Dataset (v0.9.1) — ASPNN-enhanced features
# ==============================================================================

class AugmentedTabularDataset(Dataset):
    """
    Tabular dataset augmented with ASPNN per-point features.

    Extends the standard tabular pipeline with anisotropy encoding,
    direction bias, and prospect prior sampled from the trained
    ASPNN voxel field at each sample's (x, y, z) location.

    Compatible with GeologicalGNNWR model.

    Expected DataFrame columns (beyond standard tabular features):
      aspnn_prospect       — ASPNN prospect value at this point [0, 1]
      aspnn_aniso_0..7     — Anisotropy feature embedding (8 channels)
      aspnn_direction_0..2 — Direction bias (3 channels)
      aspnn_aniso_mag      — Anisotropy magnitude [0, 1]

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with standard features + ASPNN augmentations.
    feature_columns : list of str
        Original geological feature column names.
    aniso_feature_columns : list of str
        ASPNN-augmented feature column names.
    target_column : str
        Target column name.
    spatial_columns : list of str
        Spatial coordinate column names.
    scale_fn : str or None
        Scaling method: 'minmax_scale', 'standard_scale', or None.
    enable_noise : bool
        Whether to inject measurement noise (training only).
    noise_cfg : dict or None
        Noise configuration.
    """

    def __init__(self, data, feature_columns, aniso_feature_columns,
                 target_column, spatial_columns=('x', 'y', 'z'),
                 scale_fn='minmax_scale', enable_noise=False, noise_cfg=None):
        self.dataframe = data.copy()
        self.feature_columns = list(feature_columns)
        self.aniso_feature_columns = list(aniso_feature_columns)
        self.target_column = target_column
        self.spatial_columns = list(spatial_columns)
        self.scale_fn = scale_fn

        self.n_features = len(feature_columns)
        self.n_aniso_features = len(aniso_feature_columns)
        self.n_spatial = len(spatial_columns)
        self.n_samples = len(data)

        # Extract numpy arrays
        self.X = data[feature_columns].astype(np.float32).values
        self.y = data[target_column].astype(np.float32).values.reshape(-1, 1)
        self.spatial = data[self.spatial_columns].astype(np.float32).values

        # ASPNN-augmented features. 概率先验保持原始 [0,1]，不得随编码缩放。
        self.aniso_features = data[aniso_feature_columns].astype(np.float32).values
        self.prior_index = (self.aniso_feature_columns.index('aspnn_prospect')
                            if 'aspnn_prospect' in self.aniso_feature_columns else None)
        self.dual_prior = 'aspnn_sheet7_prior' in self.aniso_feature_columns
        if self.dual_prior:
            required = {'aspnn_prospect', 'aspnn_sheet7_prior',
                        'aspnn_prior_available', 'aspnn_sheet7_available'}
            missing = required - set(self.aniso_feature_columns)
            if missing:
                raise ValueError(f'dual prior columns missing: {sorted(missing)}')
        self.prior_indices = [self.aniso_feature_columns.index(column) for column in
                              ('aspnn_prospect', 'aspnn_sheet7_prior')
                              if column in self.aniso_feature_columns]
        self.prior_masks = [column for column in
                            ('aspnn_prior_available', 'aspnn_sheet7_available')
                            if column in self.aniso_feature_columns]
        self.mask_indices = [self.aniso_feature_columns.index(column) for column in self.prior_masks]
        from .oof_spatial_support import PHYSICAL_ENCODING_COLUMNS, shortcut_feature
        self.physical_indices = [index for index, column in enumerate(self.aniso_feature_columns)
                                 if column in PHYSICAL_ENCODING_COLUMNS]
        self.encoding_indices = [index for index in range(self.n_aniso_features)
                                 if index not in self.prior_indices + self.mask_indices
                                 and not shortcut_feature(self.aniso_feature_columns[index])]
        if self.prior_index is not None and 'aspnn_prior_available' in data:
            unavailable = ~data['aspnn_prior_available'].fillna(False).to_numpy(dtype=bool)
            self.aniso_features[unavailable, self.prior_index] = 0.5
        if self.dual_prior:
            for index, mask in zip(self.prior_indices, self.prior_masks):
                available = data[mask].astype('boolean').fillna(False).to_numpy(bool)
                self.aniso_features[:, self.aniso_feature_columns.index(mask)] = available
                self.aniso_features[~available, index] = .5
                if not np.isfinite(self.aniso_features[:, index]).all() or np.any(
                        (self.aniso_features[:, index] < 0) | (self.aniso_features[:, index] > 1)):
                    raise ValueError('dual priors must be finite probabilities')

        # Noise injection
        self.enable_noise = enable_noise
        self.noise_cfg = noise_cfg or {}
        self.feature_groups = classify_features(feature_columns)
        self._noise_seed = 43
        self._noise_rng = np.random.RandomState(self._noise_seed)
        self._worker_noise_rngs = {}

        # Scale info
        self.x_scale_info = None
        self.spatial_scale_info = None
        self.aniso_scale_info = None

        if scale_fn:
            self._apply_scaling()

    def _apply_scaling(self):
        """Apply feature scaling and store scale parameters."""
        if self.scale_fn == 'minmax_scale':
            self.x_scale_info = {
                'min': self.X.min(axis=0),
                'max': self.X.max(axis=0),
            }
            self.spatial_scale_info = {
                'min': self.spatial.min(axis=0),
                'max': self.spatial.max(axis=0),
            }
            self.aniso_scale_info = {
                'min': self.aniso_features.min(axis=0),
                'max': self.aniso_features.max(axis=0),
                'prior_index': self.prior_index,
            }
            self.X = (self.X - self.x_scale_info['min']) / _safe_minmax_denom(
                self.x_scale_info['min'], self.x_scale_info['max'])
            self.spatial = _scale_minmax_spatial(self.spatial, self.spatial_scale_info)
            protected = self.prior_indices + self.mask_indices + self.physical_indices
            prior = self.aniso_features[:, protected].copy()
            self.aniso_features = (self.aniso_features - self.aniso_scale_info['min']) / _safe_minmax_denom(
                self.aniso_scale_info['min'], self.aniso_scale_info['max'])
            self.aniso_features[:, protected] = prior
        elif self.scale_fn == 'standard_scale':
            self.x_scale_info = {
                'mean': self.X.mean(axis=0),
                'std': self.X.std(axis=0),
            }
            self.spatial_scale_info = {
                'mean': self.spatial.mean(axis=0),
                'std': self.spatial.std(axis=0),
            }
            self.aniso_scale_info = {
                'mean': self.aniso_features.mean(axis=0),
                'std': self.aniso_features.std(axis=0),
                'prior_index': self.prior_index,
            }
            self.X = (self.X - self.x_scale_info['mean']) / _safe_standard_denom(
                self.x_scale_info['std'])
            self.spatial = (self.spatial - self.spatial_scale_info['mean']) / _safe_standard_denom(
                self.spatial_scale_info['std'])
            protected = self.prior_indices + self.mask_indices + self.physical_indices
            prior = self.aniso_features[:, protected].copy()
            self.aniso_features = (self.aniso_features - self.aniso_scale_info['mean']) / _safe_standard_denom(
                self.aniso_scale_info['std'])
            self.aniso_features[:, protected] = prior

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        x = self.X[index]
        spatial = self.spatial[index]
        y = self.y[index]
        aniso = self.aniso_features[index]
        # Online noise injection (training only)
        if self.enable_noise:
            coord_sigma = self.noise_cfg.get('coord_sigma', 0.015)
            general_sigma = self.noise_cfg.get('general_sigma', 0.025)
            x, spatial = inject_measurement_noise(
                x, spatial, self.feature_groups,
                coord_sigma=coord_sigma,
                general_sigma=general_sigma,
                rng=_worker_noise_rng(self, self._noise_seed))

        if self.dual_prior:
            return (torch.tensor(x, dtype=torch.float32),
                    torch.tensor(spatial, dtype=torch.float32),
                    torch.tensor(aniso[self.encoding_indices], dtype=torch.float32),
                    torch.tensor(aniso[self.prior_indices], dtype=torch.float32),
                    torch.tensor(aniso[self.mask_indices], dtype=torch.bool),
                    torch.tensor(y, dtype=torch.float32))

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(spatial, dtype=torch.float32),
            torch.tensor(aniso, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )

    def apply_scale_to_new(self, data_df):
        """Apply stored scaling parameters to new data."""
        data_df = data_df.copy()
        X_new = data_df[self.feature_columns].astype(np.float32).values
        spatial_new = data_df[self.spatial_columns].astype(np.float32).values
        aniso_new = data_df[self.aniso_feature_columns].astype(np.float32).values
        if self.prior_index is not None and 'aspnn_prior_available' in data_df:
            unavailable = ~data_df['aspnn_prior_available'].fillna(False).to_numpy(dtype=bool)
            aniso_new[unavailable, self.prior_index] = 0.5
        if self.dual_prior:
            for index, mask in zip(self.prior_indices, self.prior_masks):
                available = data_df[mask].astype('boolean').fillna(False).to_numpy(bool)
                aniso_new[:, self.aniso_feature_columns.index(mask)] = available
                aniso_new[~available, index] = .5

        if self.scale_fn == 'minmax_scale' and self.x_scale_info:
            X_new = (X_new - self.x_scale_info['min']) / _safe_minmax_denom(
                self.x_scale_info['min'], self.x_scale_info['max'])
            spatial_new = _scale_minmax_spatial(spatial_new, self.spatial_scale_info)
            protected = self.prior_indices + self.mask_indices + self.physical_indices
            prior = aniso_new[:, protected].copy()
            aniso_new = (aniso_new - self.aniso_scale_info['min']) / _safe_minmax_denom(
                self.aniso_scale_info['min'], self.aniso_scale_info['max'])
            aniso_new[:, protected] = prior
        elif self.scale_fn == 'standard_scale' and self.x_scale_info:
            X_new = (X_new - self.x_scale_info['mean']) / _safe_standard_denom(
                self.x_scale_info['std'])
            spatial_new = (spatial_new - self.spatial_scale_info['mean']) / _safe_standard_denom(
                self.spatial_scale_info['std'])
            protected = self.prior_indices + self.mask_indices + self.physical_indices
            prior = aniso_new[:, protected].copy()
            aniso_new = (aniso_new - self.aniso_scale_info['mean']) / _safe_standard_denom(
                self.aniso_scale_info['std'])
            aniso_new[:, protected] = prior

        return X_new, spatial_new, aniso_new


class PriorAwareTabularDataset(Dataset):
    """Tabular GNNWR data with explicitly separated OOF probability priors.

    Raw features and spatial/conditioning variables are fitted from the
    training fold. Probability priors are never min-max or standard scaled;
    missing priors carry a separate availability mask and a neutral value 0.5.
    """

    def __init__(self, data, feature_columns, target_column,
                 condition_columns=('x', 'y', 'z'), prior_columns=(),
                 prior_available_columns=(), scale_fn='minmax_scale',
                 fitted_state=None):
        self.dataframe = data.copy()
        self.feature_columns = list(feature_columns)
        self.condition_columns = list(condition_columns)
        self.prior_columns = list(prior_columns)
        self.prior_available_columns = list(prior_available_columns)
        self.target_column = target_column
        self.scale_fn = scale_fn
        self.X = data[self.feature_columns].astype(np.float32).to_numpy()
        self.conditions = data[self.condition_columns].astype(np.float32).to_numpy()
        self.y = data[target_column].astype(np.float32).to_numpy().reshape(-1, 1)
        if self.prior_columns:
            prior = data[self.prior_columns].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32)
            if self.prior_available_columns:
                availability = data[self.prior_available_columns]
                available = availability.apply(
                    lambda column: column.map(
                        lambda value: value if isinstance(value, (bool, np.bool_))
                        else (False if pd.isna(value) else
                              str(value).strip().lower() in {'1', 'true', 'yes', 'y'}))
                ).to_numpy(dtype=bool)
            else:
                available = np.isfinite(prior)
            if prior.shape != available.shape:
                raise ValueError('prior availability columns must match prior columns')
            self.prior_available = available.astype(bool)
            self.prior_probability = np.where(available & np.isfinite(prior), prior, 0.5).astype(np.float32)
            if np.any((self.prior_probability < 0) | (self.prior_probability > 1)):
                raise ValueError('prior probability must lie in [0,1]')
        else:
            self.prior_probability = np.zeros((len(data), 0), dtype=np.float32)
            self.prior_available = np.zeros((len(data), 0), dtype=bool)

        if fitted_state is None:
            self.scaling_state = self._fit_scaling()
        else:
            self.scaling_state = fitted_state
        self._apply_scaling_state()

    @staticmethod
    def _denominator(low, high):
        delta = np.asarray(high) - np.asarray(low)
        return np.where(np.abs(delta) < 1e-8, 1.0, delta)

    def _fit_scaling(self):
        state = {'version': 1, 'fit_source': 'train_composite_holes',
                 'scale_fn': self.scale_fn}
        if self.scale_fn == 'minmax_scale':
            state.update({'x_min': self.X.min(0), 'x_max': self.X.max(0),
                          'condition_min': self.conditions.min(0),
                          'condition_max': self.conditions.max(0)})
        elif self.scale_fn == 'standard_scale':
            state.update({'x_mean': self.X.mean(0), 'x_std': self.X.std(0),
                          'condition_mean': self.conditions.mean(0),
                          'condition_std': self.conditions.std(0)})
        elif self.scale_fn is not None:
            raise ValueError(f'unsupported scale_fn: {self.scale_fn}')
        return state

    def _apply_scaling_state(self):
        state = self.scaling_state
        if state.get('scale_fn') == 'minmax_scale':
            self.X = (self.X - state['x_min']) / self._denominator(state['x_min'], state['x_max'])
            self.conditions = ((self.conditions - state['condition_min']) /
                               self._denominator(state['condition_min'], state['condition_max']))
        elif state.get('scale_fn') == 'standard_scale':
            self.X = (self.X - state['x_mean']) / np.where(state['x_std'] < 1e-8, 1.0, state['x_std'])
            self.conditions = ((self.conditions - state['condition_mean']) /
                               np.where(state['condition_std'] < 1e-8, 1.0, state['condition_std']))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return (torch.as_tensor(self.X[index], dtype=torch.float32),
                torch.as_tensor(self.conditions[index], dtype=torch.float32),
                torch.as_tensor(self.prior_probability[index], dtype=torch.float32),
                torch.as_tensor(self.prior_available[index], dtype=torch.bool),
                torch.as_tensor(self.y[index], dtype=torch.float32))


# ==============================================================================
# Depth Sliding Window Dataset (深度滑动窗口数据集)
# ==============================================================================

# ==============================================================================
# ASPNNFieldDataset (v0.9.2) — ASPNN 2D field samples at drillholes
# ==============================================================================

class ASPNNFieldDataset(Dataset):
    """
    Dataset of ASPNN 2D field values at drillhole locations,
    for training the SpatialFieldRefiner.

    Each sample is a drillhole (x, y) with:
      - aspnn_fields: 5-channel ASPNN 2D field values sampled at (x, y)
        [prospect, lith_mudstone, lith_siltstone, lith_sandstone, redox]
      - spatial_coords: normalized (x, y)
      - y: ground truth binary label (0/1)

    No ASPNN inference at training time — fields are pre-extracted
    and cached from the trained ASPNN model.

    Parameters
    ----------
    df : pd.DataFrame
        Drillhole DataFrame with 'x', 'y', 'target' columns.
    aspnn_fields : dict
        Output of VoxelToTabularBridge.project_all_fields_2d().
        Must contain: prospect_2d, lith_mudstone_2d, lith_siltstone_2d,
        lith_sandstone_2d, redox_2d, grid_x, grid_y.
    scale_fn : str or None
        Scaling method for spatial coordinates ('minmax_scale' default).
    """

    def __init__(self, df, aspnn_fields, scale_fn='minmax_scale'):
        self.grid_x = np.asarray(aspnn_fields['grid_x'], dtype=np.float64)
        self.grid_y = np.asarray(aspnn_fields['grid_y'], dtype=np.float64)
        if (self.grid_x.ndim != 1 or self.grid_y.ndim != 1 or
                len(self.grid_x) < 2 or len(self.grid_y) < 2 or
                not np.isfinite(self.grid_x).all() or
                not np.isfinite(self.grid_y).all()):
            raise ValueError('ASPNN 2D field coordinates must be finite 1-D axes')

        # Build 2D field stack: (n_fields, H, W)
        field_keys = ['prospect_2d', 'lith_mudstone_2d', 'lith_siltstone_2d',
                      'lith_sandstone_2d', 'redox_2d']
        field_list = []
        self.field_names = []
        for key in field_keys:
            if key in aspnn_fields:
                field = np.asarray(aspnn_fields[key], dtype=np.float32)
                expected_shape = (len(self.grid_y), len(self.grid_x))
                if field.shape != expected_shape:
                    raise ValueError(
                        f'{key} shape {field.shape} != grid shape {expected_shape}')
                field_list.append(field)
                self.field_names.append(key)
        if not field_list:
            raise ValueError('ASPNN 2D fields are empty')
        self.field_stack = np.stack(field_list, axis=0)  # (n_fields, H, W)
        self.n_fields = self.field_stack.shape[0]

        # Bilinear interpolation to sample fields at each drillhole.  NaN in
        # the source field intentionally propagates; unsupported samples are
        # removed below rather than being relabeled as zero probability.
        from scipy.interpolate import RegularGridInterpolator
        self._interp = RegularGridInterpolator(
            (self.grid_y, self.grid_x),
            self.field_stack.transpose(1, 2, 0),  # (H, W, n_fields)
            bounds_error=False, fill_value=np.nan)

        raw_spatial = df[['x', 'y']].astype(np.float64).values
        raw_y = df['target'].astype(np.float32).values.reshape(-1, 1)
        pts = raw_spatial[:, [1, 0]]  # (N, 2) in (y, x) order
        sampled = self._interp(pts).astype(np.float32)
        finite_rows = (np.isfinite(raw_spatial).all(axis=1) &
                       np.isfinite(raw_y).all(axis=1) &
                       np.isfinite(sampled).all(axis=1))
        self.n_input_samples = int(len(df))
        self.n_dropped_samples = int((~finite_rows).sum())
        if not finite_rows.any():
            raise ValueError(
                'no_finite_refiner_samples: all ASPNN fields/coordinates/targets are invalid')
        self.spatial_raw = raw_spatial[finite_rows]
        self.y = raw_y[finite_rows]
        self.X_fields = sampled[finite_rows]
        self.n_samples = int(finite_rows.sum())
        self.dataframe = df.iloc[np.flatnonzero(finite_rows)].copy()

        # Scale spatial coordinates
        self.spatial = self.spatial_raw.copy().astype(np.float32)
        self.spatial_scale_info = None
        if scale_fn:
            self._apply_scaling(scale_fn)

    def _apply_scaling(self, scale_fn):
        if scale_fn == 'minmax_scale':
            self.spatial_scale_info = {
                'min': self.spatial.min(axis=0),
                'max': self.spatial.max(axis=0),
            }
            denom = self.spatial_scale_info['max'] - self.spatial_scale_info['min']
            denom = np.where(np.abs(denom) < 1e-8, 1.0, denom)
            self.spatial = (self.spatial - self.spatial_scale_info['min']) / denom
        elif scale_fn is not None:
            raise ValueError(f'unsupported scale_fn: {scale_fn}')

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        return (
            torch.tensor(self.X_fields[index], dtype=torch.float32),
            torch.tensor(self.spatial[index], dtype=torch.float32),
            torch.tensor(self.y[index], dtype=torch.float32),
        )

    def apply_scale_to_new(self, data_df, field_values=None):
        """
        Apply stored scaling to new spatial coordinates.
        field_values: (N, n_fields) pre-sampled field values, or None.
        """
        spatial_new = data_df[['x', 'y']].astype(np.float32).values
        if self.spatial_scale_info and self.spatial_scale_info.get('min') is not None:
            denom = self.spatial_scale_info['max'] - self.spatial_scale_info['min'] + 1e-8
            spatial_new = (spatial_new - self.spatial_scale_info['min']) / denom
        return spatial_new, field_values


class DepthWindowDataset(Dataset):
    """
    深度滑动窗口数据集 — 每个样本是一个沿钻孔深度的局部窗口。

    窗口构造:
      以某个中心深度 z0 为核心，采样偏移点构成窗口:
        z0 - 1m, z0 - 0.5m, z0, z0 + 0.5m, z0 + 1m

    窗口类型 (window_type):
      0: 矿化核心窗口 — 围绕矿化段中心采样
      1: 边界窗口 — 围绕矿化段上下边界采样
      2: 硬负样本窗口 — 在矿化段附近但不含矿的位置采样

    厚度作为窗口级连续信息保留:
      - mineralization_thickness: 矿化段厚度 (米), 非矿化=0
      - thickness_log1p: log1p 压缩后的厚度
      - thickness_class: 0=非矿化, 1=薄(<1m), 2=中(1-2m), 3=厚(>2m)

    参数
    ----------
    data: pd.DataFrame
        含特征、坐标、目标、seg_from、seg_to 的逐点采样 DataFrame
    feature_columns: list of str
    target_column: str
    spatial_columns: list of str
    hole_id_column: str
    window_offsets: tuple of float
        窗口偏移量 (米), 相对于中心深度
    window_size: int
        窗口内采样点数 (应与 len(window_offsets) 一致)
    scale_fn: str 或 None
    enable_noise: bool
        是否在线注入噪声 (仅训练集)
    noise_cfg: dict 或 None
    """

    def __init__(self, data, feature_columns, target_column,
                 spatial_columns=('x', 'y', 'z'), hole_id_column='hole_id',
                 window_offsets=(-1.0, -0.5, 0.0, 0.5, 1.0),
                 scale_fn='minmax_scale',
                 enable_noise=False, noise_cfg=None):
        self.dataframe = data.copy()
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.spatial_columns = list(spatial_columns)
        self.hole_id_column = hole_id_column
        self.window_offsets = tuple(window_offsets)
        self.window_size = len(window_offsets)
        self.scale_fn = scale_fn

        # ── 噪声配置 ──
        self.enable_noise = enable_noise
        self.noise_cfg = noise_cfg or {}
        self.feature_groups = classify_features(feature_columns)
        self._noise_seed = 42
        self._noise_rng = np.random.RandomState(self._noise_seed)
        self._worker_noise_rngs = {}

        self.n_features = len(feature_columns)
        self.n_spatial = len(spatial_columns)

        # ── 识别深度列 (用于窗口构建) ──
        z_col = spatial_columns[2] if len(spatial_columns) >= 3 else 'z'
        self.z_col = z_col

        # ── 构建窗口 ──
        self._build_windows()

        # ── 缩放 ──
        if scale_fn:
            self._apply_window_scaling()

    def _build_windows(self):
        """
        对每个钻孔构建深度滑动窗口。
        每个窗口是一个 (window_size, n_features) 的特征块。
        """
        df = self.dataframe
        hole_col = self.hole_id_column
        z_col = self.z_col

        windows_features = []
        windows_spatial = []
        windows_targets = []
        windows_types = []
        windows_thickness_raw = []
        windows_thickness_log1p = []
        windows_thickness_class = []
        windows_hole_ids = []
        windows_center_z = []

        n_core, n_boundary, n_hard_neg = 0, 0, 0

        for hole_id, hole_df in df.groupby(hole_col):
            hole_df = hole_df.sort_values(z_col).reset_index(drop=True)
            z_vals = hole_df[z_col].values.astype(np.float32)
            z_min, z_max = z_vals.min(), z_vals.max()

            # 构建矿化段信息
            min_segments = self._extract_mineralized_segments(hole_df, z_col)

            # 对每个可能的窗口中心构建窗口
            for i in range(len(hole_df)):
                z0 = z_vals[i]

                # 判断窗口类型
                window_type, thickness_raw = self._classify_window(
                    z0, min_segments, hole_df, z_col)

                # 收集窗口内各偏移点的特征
                win_feat = np.zeros((self.window_size, self.n_features),
                                   dtype=np.float32)
                win_spatial = np.zeros((self.window_size, self.n_spatial),
                                      dtype=np.float32)
                win_target = np.zeros((self.window_size, 1), dtype=np.float32)
                valid_count = 0

                for j, offset in enumerate(self.window_offsets):
                    z_target = z0 + offset
                    # 找最近的实际采样点
                    dists = np.abs(z_vals - z_target)
                    nearest_idx = int(np.argmin(dists))
                    # 只在窗口内有点且距离合理时才填充
                    if dists[nearest_idx] < abs(offset) * 2 + 0.2:
                        win_feat[j] = hole_df[self.feature_columns].iloc[nearest_idx].values.astype(np.float32)
                        win_spatial[j] = hole_df[list(self.spatial_columns)].iloc[nearest_idx].values.astype(np.float32)
                        win_target[j] = hole_df[self.target_column].iloc[nearest_idx]
                        valid_count += 1

                # 跳过没有有效点的窗口
                if valid_count < self.window_size // 2 + 1:
                    continue

                # 厚度信息
                thick_log1p = np.log1p(max(thickness_raw, 0))
                thick_class = 0
                if thickness_raw > 2.0:
                    thick_class = 3
                elif thickness_raw > 1.0:
                    thick_class = 2
                elif thickness_raw > 0:
                    thick_class = 1

                windows_features.append(win_feat)
                windows_spatial.append(win_spatial)
                windows_targets.append(win_target)
                windows_types.append(window_type)
                windows_thickness_raw.append(thickness_raw)
                windows_thickness_log1p.append(thick_log1p)
                windows_thickness_class.append(thick_class)
                windows_hole_ids.append(hole_id)
                windows_center_z.append(z0)

                if window_type == 0:
                    n_core += 1
                elif window_type == 1:
                    n_boundary += 1
                else:
                    n_hard_neg += 1

        self.windows_features = np.array(windows_features, dtype=np.float32)
        self.windows_spatial = np.array(windows_spatial, dtype=np.float32)
        self.windows_targets = np.array(windows_targets, dtype=np.float32)
        self.windows_types = np.array(windows_types, dtype=np.int32)
        self.windows_thickness_raw = np.array(windows_thickness_raw, dtype=np.float32)
        self.windows_thickness_log1p = np.array(windows_thickness_log1p, dtype=np.float32)
        self.windows_thickness_class = np.array(windows_thickness_class, dtype=np.int32)
        self.windows_hole_ids = np.array(windows_hole_ids)
        self.windows_center_z = np.array(windows_center_z, dtype=np.float32)

        self.n_windows = len(self.windows_features)
        print(f"DepthWindowDataset: {len(df[hole_col].unique())} 钻孔 → "
              f"{self.n_windows} 个窗口 "
              f"(核心={n_core} 边界={n_boundary} 硬负={n_hard_neg})")
        print(f"  窗口尺寸: {self.window_size} 点 × {self.n_features} 特征")

    def _extract_mineralized_segments(self, hole_df, z_col):
        """
        从单钻孔 DataFrame 提取矿化段列表。

        返回:
          list of dict: [{z_from, z_to, thickness, z_center}]
        """
        segments = []
        if self.target_column not in hole_df.columns:
            return segments

        min_mask = hole_df[self.target_column].values > 0.5
        if not min_mask.any():
            return segments

        # 找到连续的矿化段
        in_segment = False
        seg_start = 0.0
        for i in range(len(hole_df)):
            if min_mask[i] and not in_segment:
                seg_start = hole_df[z_col].iloc[i]
                in_segment = True
            elif not min_mask[i] and in_segment:
                seg_end = hole_df[z_col].iloc[i - 1]
                thickness = seg_end - seg_start
                segments.append({
                    'z_from': float(seg_start),
                    'z_to': float(seg_end),
                    'thickness': float(thickness),
                    'z_center': float((seg_start + seg_end) / 2),
                })
                in_segment = False
        if in_segment:
            seg_end = hole_df[z_col].iloc[-1]
            thickness = seg_end - seg_start
            segments.append({
                'z_from': float(seg_start),
                'z_to': float(seg_end),
                'thickness': float(thickness),
                'z_center': float((seg_start + seg_end) / 2),
            })

        return segments

    def _classify_window(self, z0, min_segments, hole_df, z_col):
        """
        判断窗口类型。

        返回:
          (window_type, thickness_raw)
          window_type: 0=核心, 1=边界, 2=硬负样本
          thickness_raw: 关联矿化段厚度 (米), 无关联=0
        """
        # 先检查是否为矿化核心或边界
        for seg in min_segments:
            z_from, z_to = seg['z_from'], seg['z_to']
            z_center = seg['z_center']
            thickness = seg['thickness']

            # 边界窗口: z0 在矿化段上下边界 ±2m 范围内
            margin = max(1.0, thickness * 0.2)
            if abs(z0 - z_from) < margin or abs(z0 - z_to) < margin:
                return 1, thickness  # 边界窗口

            # 核心窗口: z0 在矿化段内部, 距边界 > margin
            if z_from + margin < z0 < z_to - margin:
                return 0, thickness  # 矿化核心窗口

        # 硬负样本窗口: z0 不矿化, 但附近有矿化段
        for seg in min_segments:
            z_from, z_to = seg['z_from'], seg['z_to']
            thickness = seg['thickness']
            # 距离矿化段边界 1~10m 范围内
            nearest_dist = min(abs(z0 - z_from), abs(z0 - z_to))
            if 1.0 <= nearest_dist <= 10.0:
                return 2, 0.0  # 硬负样本窗口

        # 其余: 普通非矿化 (也标记为类型2, thickness=0)
        return 2, 0.0

    def _apply_window_scaling(self):
        """对窗口内特征应用缩放 (使用全局统计量)。"""
        # 展平所有窗口特征用于计算全局统计量
        flat_X = self.windows_features.reshape(-1, self.n_features)
        flat_spatial = self.windows_spatial.reshape(-1, self.n_spatial)

        if self.scale_fn == 'minmax_scale':
            self.x_scale_info = {
                'min': flat_X.min(axis=0),
                'max': flat_X.max(axis=0),
            }
            self.spatial_scale_info = {
                'min': flat_spatial.min(axis=0),
                'max': flat_spatial.max(axis=0),
            }
            denom_x = _safe_minmax_denom(self.x_scale_info['min'], self.x_scale_info['max'])
            denom_s = _safe_minmax_denom(self.spatial_scale_info['min'], self.spatial_scale_info['max'])
            self.windows_features = (
                (self.windows_features - self.x_scale_info['min'][None, None, :])
                / denom_x[None, None, :])
            self.windows_spatial = (
                (self.windows_spatial - self.spatial_scale_info['min'][None, None, :])
                / denom_s[None, None, :])
        elif self.scale_fn == 'standard_scale':
            self.x_scale_info = {
                'mean': flat_X.mean(axis=0),
                'std': flat_X.std(axis=0),
            }
            self.spatial_scale_info = {
                'mean': flat_spatial.mean(axis=0),
                'std': flat_spatial.std(axis=0),
            }
            self.windows_features = (
                (self.windows_features - self.x_scale_info['mean'][None, None, :])
                / _safe_standard_denom(self.x_scale_info['std'])[None, None, :])
            self.windows_spatial = (
                (self.windows_spatial - self.spatial_scale_info['mean'][None, None, :])
                / _safe_standard_denom(self.spatial_scale_info['std'])[None, None, :])

    def __len__(self):
        return self.n_windows

    def __getitem__(self, index):
        """
        返回:
          window_features: (window_size, n_features)
          window_spatial: (window_size, n_spatial)
          window_targets: (window_size, 1)
          thickness_info: (3,) [raw, log1p, class]
          window_type: int (0=核心, 1=边界, 2=硬负)
          hole_id: str
          center_z: float
        """
        x = self.windows_features[index].copy()
        spatial = self.windows_spatial[index].copy()
        y = self.windows_targets[index]
        thick_raw = self.windows_thickness_raw[index]
        thick_log1p = self.windows_thickness_log1p[index]
        thick_class = self.windows_thickness_class[index]
        win_type = self.windows_types[index]
        hole_id = self.windows_hole_ids[index]
        center_z = self.windows_center_z[index]

        # ── 在线噪声注入 (仅训练集, 对每个窗口点独立加噪) ──
        if self.enable_noise:
            coord_sigma = self.noise_cfg.get('coord_sigma', 0.015)
            dist_sigma = self.noise_cfg.get('dist_sigma', 0.04)
            thickness_sigma = self.noise_cfg.get('thickness_sigma', 0.02)
            general_sigma = self.noise_cfg.get('general_sigma', 0.025)
            for k in range(self.window_size):
                x_k, spatial_k = inject_measurement_noise(
                    x[k], spatial[k], self.feature_groups,
                    coord_sigma=coord_sigma, dist_sigma=dist_sigma,
                    thickness_sigma=thickness_sigma, general_sigma=general_sigma,
                    rng=_worker_noise_rng(self, self._noise_seed))
                x[k] = x_k
                spatial[k] = spatial_k

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(spatial, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor([thick_raw, thick_log1p, float(thick_class)],
                        dtype=torch.float32),
            torch.tensor(win_type, dtype=torch.long),
        )


# ==============================================================================
# Convenience function: build DepthWindowDataset from drillhole DataFrame
# ==============================================================================

def make_depth_window_dataset(data_df, feature_columns, target_column,
                              spatial_columns=('x', 'y', 'z'),
                              hole_id_column='hole_id',
                              window_offsets=(-1.0, -0.5, 0.0, 0.5, 1.0),
                              scale_fn='minmax_scale',
                              enable_noise=False, noise_cfg=None):
    """
    便捷函数: 从钻孔 DataFrame 创建 DepthWindowDataset。

    参数:
      data_df: pd.DataFrame, 含特征、坐标、目标、seg_from、seg_to
      feature_columns: 特征列名
      target_column: 目标列名
      spatial_columns: 空间坐标列
      hole_id_column: 钻孔ID列名
      window_offsets: 窗口偏移量 (米)
      scale_fn: 缩放方法
      enable_noise: 是否注入噪声
      noise_cfg: 噪声配置 dict

    返回:
      DepthWindowDataset 实例
    """
    return DepthWindowDataset(
        data=data_df,
        feature_columns=feature_columns,
        target_column=target_column,
        spatial_columns=spatial_columns,
        hole_id_column=hole_id_column,
        window_offsets=window_offsets,
        scale_fn=scale_fn,
        enable_noise=enable_noise,
        noise_cfg=noise_cfg,
    )


# ==============================================================================
# 体素数据集（基于三维网格，类似于SSC的地质数据集）
# ==============================================================================

class VoxelProspectDataset(Dataset):
    """
用于基于三维体素的地质数据的数据集。

每个样本是具有矿化标签的地质特征的三维网格（体素体积）。兼容 ACAWLR_Voxel 模型。

每个文件的预期 .npz 格式：
- geo_features: (C, D, H, W) float32
- target: (D, H, W) int8 或 float32
- mask: (D, H, W) bool（可选，有效区域）
- origin: (3,) float32（可选）
- spacing: (3,) float32（可选）

或者单个包含 .npz 文件的目录用于预测。

参数
----------
root: str 或 str 列表
包含 .npz 文件的目录路径
istest: bool
如果为 True，也返回 mask 和文件名
geo_feature_key: str
.npz 文件中地质特征的键名
target_key: str
.npz 文件中目标标签的键名
    """

    def __init__(self, root, istest=False,
                 geo_feature_key='geo_features',
                 target_key='target'):
        import glob

        self.istest = istest
        self.geo_feature_key = geo_feature_key
        self.target_key = target_key

        # Collect file paths
        self.filepaths = []
        if isinstance(root, list):
            for r in root:
                fps = glob.glob(os.path.join(r, '*.npz'))
                fps.sort()
                self.filepaths.extend(fps)
        else:
            self.filepaths = glob.glob(os.path.join(root, '*.npz'))
            self.filepaths.sort()

        if len(self.filepaths) == 0:
            print(f"Warning: No .npz files found in {root}")

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, index):
        fpath = self.filepaths[index]
        fname = os.path.basename(fpath)[:-4]

        with np.load(fpath) as npz:
            geo_features = npz[self.geo_feature_key].astype(np.float32)
            target = npz[self.target_key].astype(np.float32)

            if self.istest:
                mask = (npz['mask'] if 'mask' in npz.files
                        else np.ones_like(target))
                return (torch.tensor(geo_features),
                        torch.tensor(target),
                        torch.tensor(mask),
                        fname)

        return (torch.tensor(geo_features),
                torch.tensor(target),
                fname)


# ==============================================================================
# Hybrid Dataset (local 3D context + tabular features)
# ==============================================================================

class HybridProspectDataset(Dataset):
    """
数据集将三维地质上下文补丁与基于点的特征结合起来。

对于每个样本点，从完整的地质网格中提取局部的三维补丁，并与该点的表格特征配对。

参数
----------
geo_grid: np.ndarray
完整的三维地质网格 (C, D, H, W)
sample_df: pd.DataFrame
包含空间坐标、表格特征和目标值的点数据
feature_columns: list of str
表格特征列名
target_column: str
目标列名
spatial_columns: list of str
坐标列名（必须与geo_grid索引对齐）
patch_size: int或tuple
要提取的局部三维补丁的大小（必须为奇数）
geo_grid_origin: tuple
geo_grid[0, 0, 0]在每个维度的世界坐标 (x0, y0, z0)
geo_grid_spacing: tuple
网格在世界单位中的间距 (dx, dy, dz)
    """

    def __init__(self, geo_grid, sample_df, feature_columns, target_column,
                 spatial_columns=('x', 'y', 'z'), patch_size=32,
                 geo_grid_origin=(0, 0, 0), geo_grid_spacing=(1, 1, 1)):
        self.geo_grid = geo_grid  # (C, D, H, W)
        self.df = sample_df.reset_index(drop=True)
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.spatial_columns = list(spatial_columns)
        self.origin = np.array(geo_grid_origin)
        self.spacing = np.array(geo_grid_spacing)

        if isinstance(patch_size, int):
            self.patch_size = (patch_size,) * 3
        else:
            self.patch_size = tuple(patch_size)

        self.half_patch = tuple(p // 2 for p in self.patch_size)

        # Tabular features
        self.X = sample_df[feature_columns].astype(np.float32).values
        self.y = sample_df[target_column].astype(np.float32).values.reshape(-1, 1)
        self.spatial = sample_df[self.spatial_columns].astype(np.float32).values

    def __len__(self):
        return len(self.df)

    def _world_to_grid(self, world_coords):
        """将世界坐标 (x, y, z) 转换为网格索引 (iz, iy, ix) 匹配 (D, H, W)。"""
        indices = ((world_coords - self.origin) / self.spacing).astype(np.int32)
        # world_coords: (x, y, z) → indices: (ix, iy, iz)
        # geo_grid shape: (C, D, H, W) = (C, nz, ny, nx) → 需要 (iz, iy, ix)
        return np.stack([indices[:, 2], indices[:, 1], indices[:, 0]], axis=-1)

    def _extract_patch(self, center_grid):
        """提取以网格坐标为中心的三维补丁。"""
        C, D, H, W = self.geo_grid.shape
        pD, pH, pW = self.patch_size
        hD, hH, hW = self.half_patch

        cD, cH, cW = center_grid

        # Compute bounds with clamping
        d0, d1 = max(0, cD - hD), min(D, cD + hD + 1)
        h0, h1 = max(0, cH - hH), min(H, cH + hH + 1)
        w0, w1 = max(0, cW - hW), min(W, cW + hW + 1)

        patch = np.zeros((C,) + self.patch_size, dtype=np.float32)

        # Place extracted region into patch (centered)
        pd0 = hD - (cD - d0)
        ph0 = hH - (cH - h0)
        pw0 = hW - (cW - w0)

        patch[:, pd0:pd0 + (d1 - d0), ph0:ph0 + (h1 - h0), pw0:pw0 + (w1 - w0)] = \
            self.geo_grid[:, d0:d1, h0:h1, w0:w1]

        return patch

    def __getitem__(self, index):
        # Extract local 3D patch
        world_xyz = self.spatial[index]
        grid_xyz = self._world_to_grid(world_xyz)
        geo_patch = self._extract_patch(grid_xyz)

        return (
            torch.tensor(geo_patch),
            torch.tensor(self.X[index], dtype=torch.float32),
            torch.tensor(self.spatial[index], dtype=torch.float32),
            torch.tensor(self.y[index], dtype=torch.float32),
        )


# ==============================================================================
# Data splitting utilities
# ==============================================================================

def split_data(data_df, test_ratio=0.2, valid_ratio=0.1, seed=42):
    """
将 DataFrame 拆分为训练/验证/测试集。

参数：
data_df: pd.DataFrame
test_ratio: float，测试集的比例
valid_ratio: float，验证集的比例（从训练部分中划分）
seed: int，随机种子

返回：
train_df, val_df, test_df
    """
    if not 0 <= test_ratio < 1 or not 0 <= valid_ratio < 1:
        raise ValueError('test_ratio and valid_ratio must be in [0, 1)')
    rng = np.random.RandomState(seed)
    if 'hole_id' in data_df.columns:
        hole_keys = make_hole_key_series(data_df)
        groups = list(dict.fromkeys(hole_keys))
    else:
        groups = list(range(len(data_df)))
        hole_keys = pd.Series(groups, index=data_df.index)
    groups = [groups[index] for index in rng.permutation(len(groups))]
    n_test = min(max(1, int(test_ratio * len(groups))) if test_ratio else 0,
                 max(len(groups) - 1, 0))
    test_groups = set(groups[:n_test])
    rest = groups[n_test:]
    n_val = min(max(1, int(valid_ratio * len(rest))) if valid_ratio else 0,
                max(len(rest) - 1, 0))
    val_groups = set(rest[:n_val])
    test_mask = hole_keys.isin(test_groups)
    val_mask = hole_keys.isin(val_groups)
    train_df = data_df.loc[~(test_mask | val_mask)].copy().reset_index(drop=True)
    val_df = data_df.loc[val_mask].copy().reset_index(drop=True)
    test_df = data_df.loc[test_mask].copy().reset_index(drop=True)
    return train_df, val_df, test_df


def split_data_stratified(data_df, test_ratio=0.2, valid_ratio=0.1, seed=42,
                          mining_area_col='mining_area'):
    """
    矿区分层随机拆分 — 确保每个矿区的数据都出现在训练/验证/测试集中。

    每个矿区内独立随机拆分, 然后合并并打乱,
    保证训练集与验证集均包含各矿区数据。

    参数:
      data_df: pd.DataFrame (需包含 mining_area_col 列)
      test_ratio: float
      valid_ratio: float
      seed: int
      mining_area_col: 矿区列名

    返回:
      train_df, val_df, test_df
    """
    rng = np.random.RandomState(seed)

    if mining_area_col not in data_df.columns:
        return split_data(data_df, test_ratio, valid_ratio, seed)

    areas = sorted(data_df[mining_area_col].dropna().unique())
    train_parts, val_parts, test_parts = [], [], []
    if not len(areas):
        empty = data_df.iloc[:0].copy()
        return empty.copy(), empty.copy(), empty.copy()

    for area in areas:
        area_df = data_df[data_df[mining_area_col] == area].copy()
        area_train, area_val, area_test = split_data(
            area_df, test_ratio, valid_ratio, seed=int(rng.randint(0, 2 ** 31)))
        train_parts.append(area_train)
        val_parts.append(area_val)
        test_parts.append(area_test)

    train_df = pd.concat(train_parts, ignore_index=True).sample(
        frac=1, random_state=rng).reset_index(drop=True)
    val_df = pd.concat(val_parts, ignore_index=True).sample(
        frac=1, random_state=rng).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sample(
        frac=1, random_state=rng).reset_index(drop=True)

    parts = []
    for a in areas:
        t = len(train_df[train_df[mining_area_col] == a])
        v = len(val_df[val_df[mining_area_col] == a])
        e = len(test_df[test_df[mining_area_col] == a])
        parts.append(f"{a}:train={t}/val={v}/test={e}")
    area_info = ', '.join(parts)
    print(f"split_data_stratified ({len(areas)} 矿区): {area_info}")

    return train_df, val_df, test_df


def split_data_by_mining_area(data_df, test_ratio=0.2, valid_ratio=0.1, seed=42,
                               mining_area_col='mining_area'):
    """
    按矿区拆分数据 — 每个矿区内独立拆分训练/验证/测试集。

    不同矿区之间不构建连续的矿床模型，因此拆分在矿区内进行。

    参数:
      data_df: pd.DataFrame (需包含 mining_area_col 列)
      test_ratio, valid_ratio, seed: 同 split_data
      mining_area_col: 矿区列名

    返回:
      area_splits: dict {area_name: (train_df, val_df, test_df)}
      all_train, all_val, all_test: 合并后的总体拆分
    """
    np.random.seed(seed)
    area_splits = {}

    if mining_area_col not in data_df.columns:
        train_df, val_df, test_df = split_data(data_df, test_ratio, valid_ratio, seed)
        return {'default': (train_df, val_df, test_df)}, train_df, val_df, test_df

    areas = sorted(data_df[mining_area_col].dropna().unique())
    all_train_parts, all_val_parts, all_test_parts = [], [], []

    for area in areas:
        area_df = data_df[data_df[mining_area_col] == area].copy()
        train_df, val_df, test_df = split_data(area_df, test_ratio, valid_ratio, seed)
        area_splits[area] = (train_df, val_df, test_df)
        all_train_parts.append(train_df)
        all_val_parts.append(val_df)
        all_test_parts.append(test_df)

    all_train = pd.concat(all_train_parts, ignore_index=True)
    all_val = pd.concat(all_val_parts, ignore_index=True)
    all_test = pd.concat(all_test_parts, ignore_index=True)

    print(f"split_data_by_mining_area: {len(areas)} 个矿区独立拆分")
    for area, (tr, va, te) in area_splits.items():
        print(f"  {area}: train={len(tr)}, val={len(va)}, test={len(te)}")

    return area_splits, all_train, all_val, all_test


# ==============================================================================
# YAML 配置文件驱动的数据集划分 (v0.5.0)
# ==============================================================================

def load_split_config(yaml_path='split_config.yaml'):
    """从 YAML 文件加载数据集划分配置。"""
    import yaml
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    print(f"  划分配置: {yaml_path} (method={config['split']['method']})")
    return config


def apply_split_config(df, config):
    """
    根据 YAML 配置划分训练/验证/测试集。

    method=from_yaml: 读取 manual.val_holes / manual.test_holes, 其余自动归训练集
    method=stratified: 按 mining_area 分层随机划分
    method=by_mining_area: 按指定矿区划分
    method=random: 纯随机划分
    """
    split_cfg = config['split']
    method = split_cfg.get('method', 'from_yaml')
    hole_col = split_cfg.get('hole_id_column', 'hole_id')
    area_col = config.get('identity', {}).get(
        'mining_area_column', 'mining_area')
    schema_version = int(config.get('schema_version', 1))

    if method == 'from_yaml':
        manual = config.get('manual', {})
        raw_val = manual.get('val_holes', [])
        raw_test = manual.get('test_holes', [])

        if not raw_val and not raw_test:
            print("  ⚠ YAML未指定val_holes/test_holes, 回退到分层划分")
            return split_data_stratified(
                df, test_ratio=split_cfg.get('test_ratio', 0.2),
                valid_ratio=split_cfg.get('valid_ratio', 0.1),
                seed=split_cfg.get('seed', 42))

        split_info = normalize_split_info(df, {
            'schema_version': schema_version,
            'train_holes': set(),
            'val_holes': raw_val,
            'test_holes': raw_test,
        }, hole_col=hole_col, mining_area_col=area_col)
        all_holes = set(make_hole_key_series(df, hole_col, area_col))
        val_holes = split_info['val_holes']
        test_holes = split_info['test_holes']
        train_holes = all_holes - val_holes - test_holes
        split_info['train_holes'] = train_holes
        missing_val = val_holes - all_holes
        missing_test = test_holes - all_holes
        if missing_val:
            print(f"  ⚠ 验证集钻孔不存在: {missing_val}")
        if missing_test:
            print(f"  ⚠ 测试集钻孔不存在: {missing_test}")

        train_df, val_df, test_df, _ = split_frames_by_hole_key(
            df, split_info, hole_col=hole_col, mining_area_col=area_col)

        print(f"  手动划分: train={len(train_df)}({len(train_holes)}孔) "
              f"val={len(val_df)}({len(val_holes)}孔) "
              f"test={len(test_df)}({len(test_holes)}孔)")

        if config.get('output', {}).get('save_splits', False):
            out_dir = config['output'].get('output_dir', './data/splits')
            os.makedirs(out_dir, exist_ok=True)
            train_df.to_csv(os.path.join(out_dir, 'train.csv'), index=False)
            val_df.to_csv(os.path.join(out_dir, 'val.csv'), index=False)
            test_df.to_csv(os.path.join(out_dir, 'test.csv'), index=False)
            print(f"  划分结果已保存: {out_dir}/")

        return train_df, val_df, test_df

    elif method == 'stratified':
        return split_data_stratified(
            df, test_ratio=split_cfg.get('test_ratio', 0.2),
            valid_ratio=split_cfg.get('valid_ratio', 0.1),
            seed=split_cfg.get('seed', 42))

    elif method == 'random':
        return split_data(
            df, test_ratio=split_cfg.get('test_ratio', 0.2),
            valid_ratio=split_cfg.get('valid_ratio', 0.1),
            seed=split_cfg.get('seed', 42))

    elif method == 'by_mining_area':
        area_col = config.get('by_mining_area', {}).get('mining_area_column', 'mining_area')
        test_areas = config.get('by_mining_area', {}).get('test_areas', [])
        val_areas = config.get('by_mining_area', {}).get('valid_areas', [])
        if test_areas or val_areas:
            test_df = df[df[area_col].isin(test_areas)].copy() if test_areas else pd.DataFrame()
            val_df = df[df[area_col].isin(val_areas)].copy() if val_areas else pd.DataFrame()
            used = set(test_areas) | set(val_areas)
            train_df = df[~df[area_col].isin(used)].copy()
            if len(val_df) == 0:
                train_df, val_df, _ = split_data(
                    train_df, test_ratio=0.0,
                    valid_ratio=split_cfg.get('valid_ratio', 0.1),
                    seed=split_cfg.get('seed', 42))
            return train_df, val_df, test_df
        return split_data_stratified(df)

    elif method == 'by_hole':
        bh = config.get('by_hole', {})
        raw_test = bh.get('test_holes', [])
        raw_valid = bh.get('valid_holes', [])
        if raw_test or raw_valid:
            split_info = normalize_split_info(df, {
                'schema_version': schema_version,
                'train_holes': set(),
                'val_holes': raw_valid,
                'test_holes': raw_test,
            }, hole_col=hole_col, mining_area_col=area_col)
            all_holes = set(make_hole_key_series(df, hole_col, area_col))
            split_info['train_holes'] = (
                all_holes - split_info['val_holes'] - split_info['test_holes'])
            train_df, val_df, test_df, _ = split_frames_by_hole_key(
                df, split_info, hole_col=hole_col,
                mining_area_col=area_col)
            return train_df, val_df, test_df
        return split_data_stratified(df)

    raise ValueError(f"未知划分方法: {method}")


# ==============================================================================
# 条件独立性诊断报告 (v0.6.2: 受 3D_WofE 条件独立检验启发)
# ==============================================================================

def _compute_vif(X):
    """
    计算每个特征的方差膨胀因子 (VIF)。

    VIF_j = 1 / (1 - R²_j)
    其中 R²_j 是第 j 个特征对其他所有特征做 OLS 回归的决定系数。

    VIF > 10 表示严重共线性, 5-10 表示中等共线性, < 5 表示可接受。

    参数:
      X: (n_samples, n_features) numpy float32/float64

    返回:
      vif_values: (n_features,) VIF 值列表 (无效特征标记为 inf)
    """
    X = np.asarray(X, dtype=np.float64)
    n_features = X.shape[1]
    vif_values = np.full(n_features, np.inf)

    if X.shape[0] <= n_features + 1:
        # 样本不足，无法可靠计算 VIF
        return vif_values

    for j in range(n_features):
        y = X[:, j]
        X_others = np.delete(X, j, axis=1)

        # 跳过常数列 (方差为零)
        if np.std(y) < 1e-10:
            vif_values[j] = np.inf
            continue
        if np.std(X_others, axis=0).min() < 1e-10:
            vif_values[j] = np.inf
            continue

        try:
            # OLS: β = (X'X)⁻¹X'y, 使用最小二乘求解
            # 添加截距项
            X_design = np.column_stack([np.ones(X_others.shape[0]), X_others])
            # 使用 lstsq 替代直接求逆, 更数值稳定
            beta, residuals, rank, _ = np.linalg.lstsq(X_design, y, rcond=None)
            y_pred = X_design @ beta
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            if ss_tot > 1e-10:
                r_squared = 1.0 - ss_res / ss_tot
                r_squared = max(0.0, min(r_squared, 0.9999))
                vif_values[j] = 1.0 / (1.0 - r_squared)
            else:
                vif_values[j] = np.inf
        except np.linalg.LinAlgError:
            vif_values[j] = np.inf

    return vif_values


def feature_independence_report(df, feature_columns, target_column='target',
                                categorical_prefixes=None,
                                vif_threshold=10.0, corr_threshold=0.75,
                                max_print_pairs=20,
                                vif_exclude=None):
    """
    生成特征条件独立性诊断报告。

    受 3D_WofE 的条件独立性检验启发 (predictedNum = sum(ProBD))。
    在深度学习中, 高度相关的特征会导致:
      - 特征重要性失真 (Shapley 值不准确)
      - 模型对该信号方向过拟合
      - 空间权重估计不稳定

    报告内容包括:
      1. 特征间 Pearson 相关矩阵 → 识别高度相关对 (|r| > corr_threshold)
      2. 方差膨胀因子 (VIF) → 识别冗余特征 (VIF > vif_threshold)
      3. 分类特征 (one-hot) 的 Cramér's V 关联度 → 识别稀疏共线组
      4. 针对严重共线性的建议

    参数:
      df: pd.DataFrame 含特征和目标列
      feature_columns: list of str 特征列名
      target_column: str 目标列名 (仅排除, 不参与诊断)
      categorical_prefixes: list of str 或其他前缀 分类特征列名前缀
      vif_threshold: float VIF 超过此值则发出警告
      corr_threshold: float |r| 超过此值则标记为高相关
      max_print_pairs: int 打印的最大相关对数量

    返回:
      report: dict {
        'correlation_matrix': (n_features, n_features) ndarray
        'vif_values': (n_features,) ndarray
        'high_corr_pairs': list of (feat_i, feat_j, corr_value)
        'high_vif_features': list of (feat_name, vif_value)
        'categorical_associations': list of (group_name, n_redundant)
        'recommendations': list of str
      }
    """
    if categorical_prefixes is None:
        categorical_prefixes = CATEGORICAL_PREFIXES

    feature_cols = [c for c in feature_columns if c in df.columns]
    n_features = len(feature_cols)
    if n_features < 2:
        return None

    X = df[feature_cols].astype(np.float64).values
    n_samples = X.shape[0]

    # ── 特征分类 ──
    if vif_exclude is None:
        vif_exclude = set()
    else:
        vif_exclude = set(vif_exclude)
    cont_cols = []
    cat_cols = []
    for c in feature_cols:
        if c in vif_exclude:
            continue  # 跳过 VIF/相关性诊断
        col_lower = c.lower()
        is_cat = any(col_lower.startswith(p) for p in categorical_prefixes)
        if is_cat:
            cat_cols.append(c)
        else:
            cont_cols.append(c)

    # ── 1. 连续特征 Pearson 相关矩阵 ──
    high_corr_pairs = []
    corr_matrix = None
    if len(cont_cols) >= 2:
        cont_idx = [feature_cols.index(c) for c in cont_cols]
        X_cont = X[:, cont_idx]
        corr_matrix = np.corrcoef(X_cont.T)
        for i in range(len(cont_cols)):
            for j in range(i + 1, len(cont_cols)):
                r = corr_matrix[i, j]
                if abs(r) > corr_threshold:
                    high_corr_pairs.append((cont_cols[i], cont_cols[j], float(r)))
        high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    # ── 2. VIF (仅在连续特征上计算) ──
    vif_values = np.full(n_features, np.inf)
    vif_names = feature_cols
    if len(cont_cols) >= 3:
        cont_vif = _compute_vif(X[:, [feature_cols.index(c) for c in cont_cols]])
        for idx, c in enumerate(cont_cols):
            fi = feature_cols.index(c)
            vif_values[fi] = cont_vif[idx]

    high_vif_features = []
    for fi, c in enumerate(feature_cols):
        if vif_values[fi] > vif_threshold and c in cont_cols:
            high_vif_features.append((c, float(vif_values[fi])))
    high_vif_features.sort(key=lambda x: x[1], reverse=True)

    # ── 3. 分类特征 Cramér's V ──
    categorical_associations = []
    if len(cat_cols) >= 2:
        # 按前缀分组 (lith_* 为一组, lith_color* 为一组, etc.)
        prefix_groups = {}
        for c in cat_cols:
            for p in categorical_prefixes:
                if c.startswith(p):
                    key = p.rstrip('_')
                    if key not in prefix_groups:
                        prefix_groups[key] = []
                    prefix_groups[key].append(c)
                    break
        for group_name, cols in prefix_groups.items():
            if len(cols) >= 3:
                X_group = X[:, [feature_cols.index(c) for c in cols]]
                row_sums = X_group.sum(axis=1)
                # 检测是否为完整 one-hot (每行和≈1) 或 drop_first (每行和≤1)
                full_onehot = (row_sums > 0.99).mean() > 0.95   # 完整one-hot: 每行都为1
                drop_first_style = (row_sums <= 1.01).all() and (row_sums.min() < 0.01)  # drop_first: 有基准类(和为0)
                if full_onehot and not drop_first_style:
                    n_redundant = len(cols) - 1  # 完整one-hot: 可移除1列基准
                elif drop_first_style:
                    n_redundant = 0  # drop_first已移除基准类, 无冗余
                else:
                    n_redundant = 0
                if n_redundant > 0:
                    categorical_associations.append(
                        (group_name, n_redundant, len(cols)))

    # ── 4. 建议 ──
    recommendations = []
    if high_corr_pairs:
        top_pair = high_corr_pairs[0]
        recommendations.append(
            f"检测到 {len(high_corr_pairs)} 对高相关特征 (|r| > {corr_threshold}), "
            f"最强: {top_pair[0]}↔{top_pair[1]} (r={top_pair[2]:.3f})")
    if high_vif_features:
        top_vif = high_vif_features[0]
        recommendations.append(
            f"检测到 {len(high_vif_features)} 个高VIF特征 (VIF > {vif_threshold}), "
            f"最高: {top_vif[0]} (VIF={top_vif[1]:.1f})")
    if high_corr_pairs or high_vif_features:
        recommendations.append(
            "建议: 移除完全共线的 one-hot 冗余列, 合并高度相关的连续特征, "
            "或使用 PCA/特征选择降低输入维度")
    if categorical_associations:
        for gn, nr, nt in categorical_associations:
            if nr > 0:
                recommendations.append(
                    f"分类特征组 '{gn}': {nt}列 → 建议移除 {nr} 列冗余 (one-hot)")
    if not recommendations:
        recommendations.append("未发现严重共线性, 特征独立性良好 ✓")

    # ── 打印报告 ──
    print(f"  条件独立性诊断报告")
    print(f"  特征总数: {n_features} (连续={len(cont_cols)} 分类={len(cat_cols)})")
    print(f"  样本数:   {n_samples}")

    if high_corr_pairs:
        print(f"\n  ⚠ 高相关对 (|r| > {corr_threshold}):")
        n_show = min(len(high_corr_pairs), max_print_pairs)
        for i, (f1, f2, r) in enumerate(high_corr_pairs[:n_show]):
            marker = '⚠' if abs(r) > 0.9 else '•'
            print(f"    {marker} {f1} ↔ {f2}: r={r:+.4f}")
        if len(high_corr_pairs) > max_print_pairs:
            print(f"    ... +{len(high_corr_pairs) - max_print_pairs} 对 (已截断)")

    if high_vif_features:
        print(f"\n  ⚠ 高VIF特征 (VIF > {vif_threshold}):")
        n_show = min(len(high_vif_features), 15)
        for name, vif in high_vif_features[:n_show]:
            sev = '严重' if vif > 20 else ('中等' if vif > 15 else '轻微')
            marker = '⚠' if vif > 20 else '•'
            print(f"    {marker} {name}: VIF={vif:.1f} ({sev})")

    if categorical_associations:
        print(f"\n  分类特征组冗余:")
        for gn, nr, nt in categorical_associations:
            if nr > 0:
                print(f"    • {gn}: {nt}列, {nr}列冗余 (one-hot)")

    print(f"\n  建议:")
    for i, rec in enumerate(recommendations):
        print(f"    {i+1}. {rec}")

    return {
        'correlation_matrix': corr_matrix,
        'vif_values': vif_values,
        'vif_names': vif_names,
        'high_corr_pairs': high_corr_pairs,
        'high_vif_features': high_vif_features,
        'categorical_associations': categorical_associations,
        'recommendations': recommendations,
    }
