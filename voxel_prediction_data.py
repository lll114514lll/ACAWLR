#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Internal implementation module extracted from :mod:`voxel_prediction`."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, get_worker_info

from .cli_logging import vprint

from .voxel_interp import build_voxel_grid
from .voxel_prediction_config import CHANNEL_ORDER_VERSION
from .voxel_prediction_support import (
    _get_depth_coords_from_meta,
    _infer_reference_elevation_from_df,
    _infer_vertical_axis_mode,
    _pad_to_multiple,
    _prediction_safe_feature_columns,
)


def _bounded_thickness_centers(q33, q66, voxel_dz):
    voxel_dz = float(voxel_dz)
    if not np.isfinite(voxel_dz) or voxel_dz <= 0:
        raise ValueError('voxel_dz must be positive and finite')
    q33, q66 = float(q33), float(q66)
    if (not np.isfinite(q33) or not np.isfinite(q66) or
            q33 <= 0 or q66 <= q33 or q66 >= voxel_dz or
            q66 - q33 < voxel_dz * 0.05):
        q33, q66 = voxel_dz / 3.0, voxel_dz * 2.0 / 3.0
    return q33, q66, (q66 + voxel_dz) / 2.0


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


def _build_physical_hole_distance(x_coords, y_coords, z_coords, reference_df,
                                  x_col, y_col, z_col):
    """Compute Euclidean metres to nearest hole vertical interval."""
    shape = (len(z_coords), len(y_coords), len(x_coords))
    distance = np.full(shape, np.inf, dtype=np.float32)
    if reference_df is None or len(reference_df) == 0 or 'hole_id' not in reference_df:
        return distance, False
    groups = (['mining_area', 'hole_id'] if 'mining_area' in reference_df.columns
              else ['hole_id'])
    zz, yy, xx = np.meshgrid(np.asarray(z_coords, dtype=float),
                             np.asarray(y_coords, dtype=float),
                             np.asarray(x_coords, dtype=float), indexing='ij')
    available = False
    for _, group in reference_df.groupby(groups if len(groups) > 1 else groups[0], sort=False):
        x = pd.to_numeric(group[x_col], errors='coerce').to_numpy()
        y = pd.to_numeric(group[y_col], errors='coerce').to_numpy()
        if z_col in group.columns:
            z = pd.to_numeric(group[z_col], errors='coerce').to_numpy()
        elif {'z_top_absolute', 'z_bottom_absolute'}.issubset(group.columns):
            z = np.concatenate([
                pd.to_numeric(group['z_top_absolute'], errors='coerce').to_numpy(),
                pd.to_numeric(group['z_bottom_absolute'], errors='coerce').to_numpy()])
            x = np.tile(x, 2)
            y = np.tile(y, 2)
        elif {'depth_from', 'depth_to'}.issubset(group.columns):
            depth_from = pd.to_numeric(group['depth_from'], errors='coerce').to_numpy()
            depth_to = pd.to_numeric(group['depth_to'], errors='coerce').to_numpy()
            if 'elevation' in group.columns:
                elevation = pd.to_numeric(group['elevation'], errors='coerce').to_numpy()
                z = np.concatenate([elevation - depth_from, elevation - depth_to])
            else:
                z = -np.concatenate([depth_from, depth_to])
            x = np.tile(x, 2)
            y = np.tile(y, 2)
        else:
            continue
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        if not finite.any():
            continue
        available = True
        dxy = np.hypot(xx - float(np.median(x[finite])),
                       yy - float(np.median(y[finite])))
        zmin, zmax = float(z[finite].min()), float(z[finite].max())
        dz_out = np.maximum(np.maximum(zmin - zz, zz - zmax), 0.0)
        distance = np.minimum(distance, np.hypot(dxy, dz_out)).astype(np.float32)
    return distance, available

def compute_thickness_metrics(thickness_grid, target_grid, voxel_meta=None):
    """
    评估体素厚度场的质量指标。

    参数:
      thickness_grid: (D,H,W) 连续物理厚度 (米) 或分级厚度 (0/1/2/3)
      target_grid: (D,H,W) 二元 any-overlap 矿化标签
      voxel_meta: 体素元信息 (可选, 用于物理单位转换)

    返回:
      metrics: dict {
        'continuity':  厚度场平滑度 (梯度平均幅值, 越低越连续),
        'concentration': 厚矿化区的 Moran's I 近似 (越高越集中),
        'boundary_gradient': 矿化边界梯度幅值 (越高边界越清晰),
        'binned_counts': {0: n, 1: n_thin, 2: n_mid, 3: n_thick},
        'mean_thickness': 正体素平均厚度 (log1p),
      }
    """
    from scipy.ndimage import sobel
    tg = np.asarray(thickness_grid).squeeze()
    pos_mask = np.asarray(target_grid).squeeze() > 0

    # ── 连续性: 厚度场梯度幅值 (3D Sobel) ──
    if tg.ndim == 3:
        gz = sobel(tg, axis=0)
        gy = sobel(tg, axis=1)
        gx = sobel(tg, axis=2)
        grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    else:
        grad_mag = np.zeros_like(tg)

    # 仅在矿化区内计算连续性
    if pos_mask.any():
        continuity = float(grad_mag[pos_mask].mean())
    else:
        continuity = 0.0

    # ── 边界清晰度: 矿化边界上的梯度幅值 ──
    from scipy.ndimage import binary_dilation, binary_erosion
    boundary = binary_dilation(pos_mask) ^ binary_erosion(pos_mask)
    if boundary.any():
        boundary_gradient = float(grad_mag[boundary].mean())
    else:
        boundary_gradient = 0.0

    # ── 集中度: 厚矿化区聚集程度 (Moran's I 近似) ──
    if pos_mask.any() and tg[pos_mask].std() > 1e-8:
        thick_mean = tg[pos_mask].mean()
        numerator = ((tg[pos_mask] - thick_mean) * (tg[pos_mask] - thick_mean)).mean()
        denominator = ((tg - thick_mean) ** 2).mean() + 1e-8
        concentration = float(numerator / denominator)
    else:
        concentration = 0.0

    # ── 分级统计 ──
    binned_counts = {}
    if voxel_meta is not None and 'thickness_binned' in voxel_meta:
        tb = np.asarray(voxel_meta['thickness_binned'])
        thickness_mask = None
        thickness_eval = voxel_meta.get('thickness_eval') or {}
        if 'interval_observation_mask' in thickness_eval:
            thickness_mask = np.asarray(
                thickness_eval['interval_observation_mask'], dtype=bool)
        elif 'thickness_observation_mask' in voxel_meta:
            thickness_mask = np.asarray(
                voxel_meta['thickness_observation_mask'], dtype=bool)
        for k, label in [(0, '非矿化'), (1, '薄矿化'),
                         (2, '中矿化'), (3, '厚矿化')]:
            counted = (tb == k)
            if thickness_mask is not None:
                if thickness_mask.shape != tb.shape:
                    raise ValueError(
                        'thickness observation mask shape must match thickness_binned')
                counted &= thickness_mask
            binned_counts[label] = int(counted.sum())

    return {
        'continuity': continuity,
        'concentration': concentration,
        'boundary_gradient': boundary_gradient,
        'binned_counts': binned_counts,
        'mean_thickness': float(tg[pos_mask].mean()) if pos_mask.any() else 0.0,
    }


# ==============================================================================
# 体素数据集 (单网格 + patch 切分)
# ==============================================================================

class VoxelPatchDataset(Dataset):
    """
    多尺度随机 Patch 体素数据集 — 支持多尺度补丁和正/负采样策略。

    采样策略:
      - 40% 正样本中心: 以矿化概率高的体素为中心采样
      - 30% 负样本环带: 在矿化体周围采样"邻域非矿化"(硬负样本)
      - 30% 完全随机: 全局均匀随机采样

    多尺度:
      每个 __getitem__ 随机选择一个 patch_size,
      从 patch_sizes 列表中均匀采样。

    参数:
      geo_features: (C, D, H, W) numpy 数组
      target_grid: (D, H, W) numpy 数组
      patch_sizes: list of (d, h, w) 多尺度 patch 尺寸
      n_samples: 每 epoch 的随机采样次数 (默认 2000)
      voxel_meta: 体素元信息 (用于计算 patch 中心的空间坐标)
      pos_center_prob: 正样本中心采样概率 (默认 0.4)
      neg_ring_prob: 负样本环带采样概率 (默认 0.3)
    """

    def __init__(self, geo_features, target_grid,
                 patch_sizes=None, patch_size=None,
                 n_samples=2000, voxel_meta=None,
                 pos_center_prob=None, neg_ring_prob=None,
                 pos_oversample_prob=None,
                 enable_noise=True, noise_scale=0.02,
                 valid_mask=None,
                 classification_observation_mask=None,
                 thickness_fraction_target=None,
                 thickness_m_target=None,
                 thickness_observation_mask=None,
                 seed=42,
                 layer_constraints=None, constraint_sampling_probability=0.0,
                 sedimentary_fields=None, hard_negative_radius_m=(150., 150., 15.)):
        # ── 向后兼容: patch_size → patch_sizes ──
        if patch_sizes is None:
            if patch_size is not None:
                if isinstance(patch_size, int):
                    patch_sizes = [(patch_size, patch_size, patch_size)]
                elif isinstance(patch_size[0], (list, tuple)):
                    # 已经是 list of tuples
                    patch_sizes = [tuple(ps) for ps in patch_size]
                else:
                    patch_sizes = [tuple(patch_size)]
            else:
                patch_sizes = [(16, 16, 8), (24, 24, 12), (32, 32, 16)]

        # ── 向后兼容: pos_oversample_prob → pos_center_prob/neg_ring_prob ──
        if pos_center_prob is None:
            if pos_oversample_prob is not None:
                pos_center_prob = float(pos_oversample_prob)
                neg_ring_prob_v = 0.0  # 旧行为: 无环带采样
            else:
                pos_center_prob = 0.4
                neg_ring_prob_v = 0.3
        else:
            pos_center_prob = float(pos_center_prob)
            neg_ring_prob_v = float(neg_ring_prob) if neg_ring_prob is not None else 0.0
        C, D, H, W = geo_features.shape
        self.geo = geo_features
        self.target = target_grid
        self.C, self.D, self.H, self.W = C, D, H, W
        self.layer_constraints = layer_constraints
        self.sedimentary_fields = sedimentary_fields
        self._deterministic_geometry_indices = set()
        # The implicit-layer affinity is a deterministic prior, not a measurement.
        layer_index = (voxel_meta or {}).get('name_to_idx', {}).get('implicit_layer_affinity')
        if layer_index is not None:
            self._deterministic_geometry_indices.add(int(layer_index))
        if sedimentary_fields is not None:
            from .sedimentary_interface import CHANNELS
            mapping = (voxel_meta or {}).get('name_to_idx', {})
            self._deterministic_geometry_indices |= {mapping[name] for name in CHANNELS if name in mapping}
        if sedimentary_fields is not None:
            if any(np.asarray(values).shape != (D, H, W) for values in sedimentary_fields.values()):
                raise ValueError('sedimentary fields must match training grid')
        self.constraint_sampling_probability = float(constraint_sampling_probability)
        if not 0 <= self.constraint_sampling_probability <= 1:
            raise ValueError('constraint_sampling_probability must be within [0,1]')
        self._constraint_locations = (np.column_stack(np.where(
            np.asarray(layer_constraints['layer_mask'], dtype=bool) |
            np.asarray(layer_constraints['protected_gap'], dtype=bool)))
            if layer_constraints is not None else np.empty((0, 3), dtype=int))
        if layer_constraints is not None:
            for name in ('layer_mask', 'protected_gap'):
                if np.asarray(layer_constraints[name]).shape != (D, H, W):
                    raise ValueError(f'{name} shape does not match training grid')
        self.n_samples = n_samples
        self.seed = int(seed)
        self._sample_rng = np.random.RandomState(self.seed)
        self._worker_sample_rngs = {}
        self._epoch_index = 0

        # Optional physical mineralized-thickness supervision.  The legacy
        # four-item sample API remains unchanged unless all three arrays are
        # supplied (normally from voxel_meta['thickness_eval']).
        thickness_eval = (voxel_meta or {}).get('thickness_eval') or {}
        if thickness_fraction_target is None:
            thickness_fraction_target = thickness_eval.get(
                'mineralized_occupancy_fraction')
        if thickness_m_target is None:
            thickness_m_target = thickness_eval.get('mineralized_overlap_m')
        if thickness_observation_mask is None:
            thickness_observation_mask = thickness_eval.get(
                'interval_observation_mask')
        supplied = (thickness_fraction_target is not None or
                    thickness_m_target is not None or
                    thickness_observation_mask is not None)
        if supplied and any(value is None for value in (
                thickness_fraction_target, thickness_m_target,
                thickness_observation_mask)):
            raise ValueError(
                '厚度监督必须同时提供 fractional target、米制 target 和 observation mask')
        self.has_thickness_supervision = bool(supplied)
        if (layer_constraints is not None or sedimentary_fields is not None) and not self.has_thickness_supervision:
            raise ValueError('layer constraints require explicit thickness supervision')
        if self.has_thickness_supervision:
            arrays = [np.asarray(thickness_fraction_target, dtype=np.float32),
                      np.asarray(thickness_m_target, dtype=np.float32),
                      np.asarray(thickness_observation_mask, dtype=bool)]
            if any(array.shape != (D, H, W) for array in arrays):
                raise ValueError(
                    '厚度监督数组必须与 classification target 具有相同 D×H×W 形状')
            self.thickness_fraction_target = np.clip(arrays[0], 0.0, 1.0)
            self.thickness_m_target = np.maximum(arrays[1], 0.0)
            self.thickness_observation_mask = arrays[2]
        else:
            self.thickness_fraction_target = None
            self.thickness_m_target = None
            self.thickness_observation_mask = None

        # ── 多尺度 patch ──
        self.patch_sizes = []
        for ps in patch_sizes:
            pd_s = min(ps[0], D)
            ph_s = min(ps[1], H)
            pw_s = min(ps[2], W)
            # 确保 patch 尺寸能被后续下采样整除
            if pd_s >= 4 and ph_s >= 4 and pw_s >= 4:
                self.patch_sizes.append((pd_s, ph_s, pw_s))
        if not self.patch_sizes:
            self.patch_sizes = [(min(16, D), min(16, H), min(8, W))]
        self.n_scales = len(self.patch_sizes)

        # ── 采样概率 ──
        self.pos_center_prob = pos_center_prob
        self.neg_ring_prob = neg_ring_prob_v
        # random_prob = 1 - pos_center_prob - neg_ring_prob_v

        # ── 噪声注入配置 (v2: 在线数据增强) ──
        self.enable_noise = enable_noise
        self.noise_scale = noise_scale  # 相对通道 std 的噪声比例 (默认 2%)
        self._noise_seed = self.seed
        self._noise_rng = np.random.RandomState(self._noise_seed)
        self._worker_noise_rngs = {}

        # ── Epoch 级尺度切换: None=随机, int=固定尺度 ──
        self._epoch_scale_idx = None

        # ── 预计算正样本体素坐标；只从有权威分类证据的正样本取中心。 ──
        classification_mask_supplied = classification_observation_mask is not None
        if classification_observation_mask is None and voxel_meta is not None:
            classification_observation_mask = voxel_meta.get(
                'classification_observation_mask', None)
            classification_mask_supplied = classification_observation_mask is not None
        if classification_observation_mask is None:
            # Legacy callers have no separate evidence mask.  Preserve their
            # behavior, but mark the fallback so new artifacts cannot be
            # mistaken for interval-observed supervision.
            classification_observation_mask = np.ones_like(target_grid, dtype=bool)
            self.classification_observation_mask_source = 'legacy_all_true'
        else:
            classification_observation_mask = np.asarray(
                classification_observation_mask, dtype=bool)
            if classification_observation_mask.shape != target_grid.shape:
                raise ValueError(
                    'classification_observation_mask shape '
                    f'{classification_observation_mask.shape} != target shape '
                    f'{target_grid.shape}')
            self.classification_observation_mask_source = 'interval_observation'
        self._classification_observation_mask = classification_observation_mask
        self.has_classification_observation_mask = bool(classification_mask_supplied)

        pos_indices = np.column_stack(np.where(
            (target_grid > 0) & classification_observation_mask))
        self._pos_locations = pos_indices
        n_pos = len(self._pos_locations)

        # ── 预计算负样本环带候选：环带必须有可靠的观测证据。 ──
        from .spatial_training import boundary_hard_negatives
        ring = boundary_hard_negatives(
            target_grid, classification_observation_mask,
            (voxel_meta or {}).get('spacing', (1., 1., 1.)), hard_negative_radius_m,
            (voxel_meta or {}).get('reliable_negative_mask'))
        self._ring_locations = np.column_stack(np.where(ring))
        self.hard_negative_audit = {
            'source': 'observed_training_negative_near_observed_positive',
            'radius_xyz_m': list(hard_negative_radius_m),
            'candidate_count': int(ring.sum()), 'unobserved_as_negative': False,
        }
        n_ring = len(self._ring_locations)

        # ── v0.6.1: 钻孔有效掩膜 — 约束采样与 patch 损失到有效区域 ──
        if valid_mask is None and voxel_meta is not None:
            valid_mask = voxel_meta.get('valid_mask', None)
        if valid_mask is None:
            valid_mask = np.ones_like(target_grid, dtype=bool)
            self.valid_mask_source = 'implicit_all_true'
        else:
            valid_mask = np.asarray(valid_mask, dtype=bool)
            if valid_mask.shape != target_grid.shape:
                raise ValueError(
                    f'valid_mask shape {valid_mask.shape} != target shape {target_grid.shape}')
            self.valid_mask_source = 'voxel_valid_mask'
        self._valid_mask = valid_mask
        if not valid_mask.any():
            raise ValueError('valid_mask contains no valid voxel anchors')
        # Keep every sampling source inside the canonical spatial domain.
        if n_pos > 0:
            pos_valid = valid_mask[self._pos_locations[:, 0],
                                   self._pos_locations[:, 1],
                                   self._pos_locations[:, 2]]
            self._pos_locations = self._pos_locations[pos_valid]
            n_pos = len(self._pos_locations)
        if n_ring > 0:
            ring_valid = valid_mask[self._ring_locations[:, 0],
                                    self._ring_locations[:, 1],
                                    self._ring_locations[:, 2]]
            self._ring_locations = self._ring_locations[ring_valid]
            n_ring = len(self._ring_locations)
        valid_indices = np.column_stack(np.where(valid_mask))
        self._valid_locations = valid_indices
        n_valid_loc = len(self._valid_locations)

        # 保存过滤后的候选 (供 auto-reduce 循环使用)
        self._pos_locations_orig = self._pos_locations.copy()
        self._ring_locations_orig = self._ring_locations.copy() if n_ring > 0 else np.zeros((0, 3), dtype=np.int64)
        self._valid_locations_orig = (self._valid_locations.copy()
                                       if self._valid_locations is not None else None)

        # ── v0.8.0: 自动降级 — 采样中心不足时缩 patch ──
        _auto_reduce_attempts = 0
        while (n_pos == 0 and n_ring == 0 and n_valid_loc == 0
               and _auto_reduce_attempts < 5):
            _auto_reduce_attempts += 1
            old_sizes = self.patch_sizes[:]
            self.patch_sizes = [(max(4, ps[0]//2), max(4, ps[1]//2), max(4, ps[2]//2))
                                for ps in self.patch_sizes]
            # All locations remain legal anchors after shrinking; patch starts
            # are constrained when sampled, not by discarding boundary evidence.
            self._pos_locations = self._pos_locations_orig.copy()
            n_pos = len(self._pos_locations)
            if len(self._ring_locations_orig) > 0:
                self._ring_locations = self._ring_locations_orig.copy()
                n_ring = len(self._ring_locations)
            if self._valid_locations_orig is not None:
                self._valid_locations = self._valid_locations_orig.copy()
                n_valid_loc = len(self._valid_locations)
            print(f"  [auto-reduce #{_auto_reduce_attempts}] patch {old_sizes}→{self.patch_sizes}, "
                  f"pos={n_pos} ring={n_ring} valid={n_valid_loc}")
        if _auto_reduce_attempts > 0:
            self._pos_locations_orig_backup = self._pos_locations_orig.copy()

        print(f"  MultiScalePatch: {n_samples}/epoch, grid={D}x{H}x{W}, "
              f"scales={self.patch_sizes}, "
              f"pos_center={self.pos_center_prob:.0%} neg_ring={self.neg_ring_prob:.0%} "
              f"random={1-self.pos_center_prob-self.neg_ring_prob:.0%}")
        print(f"    valid_pos_locs={n_pos}, valid_ring_locs={n_ring}"
              + (f", valid_locs={n_valid_loc}" if self._valid_locations is not None else "")
              + (f" [auto-reduced x{_auto_reduce_attempts}]" if _auto_reduce_attempts else ""))

        # ── 预计算归一化空间坐标参数 ──
        self._norm_params = None
        if voxel_meta is not None:
            xc = np.asarray(voxel_meta.get('x_coords', np.arange(W)))
            yc = np.asarray(voxel_meta.get('y_coords', np.arange(H)))
            zc = np.asarray(voxel_meta.get('z_coords', np.arange(D)))
            self._norm_params = {
                'xc': xc, 'yc': yc, 'zc': zc,
                'cx': (xc[0] + xc[-1]) / 2.0,
                'cy': (yc[0] + yc[-1]) / 2.0,
                'cz': (zc[0] + zc[-1]) / 2.0,
                'nx': max(abs(xc[-1] - xc[0]) / 2.0, 1.0),
                'ny': max(abs(yc[-1] - yc[0]) / 2.0, 1.0),
                'nz': max(abs(zc[-1] - zc[0]) / 2.0, 1.0),
            }

    def set_epoch_scale(self, scale_idx):
        """设置当前 epoch 使用的固定 patch 尺度。调用后该 epoch 内所有样本同尺度。"""
        self._epoch_scale_idx = scale_idx % self.n_scales
        self._epoch_index = int(scale_idx)
        epoch_seed = np.random.SeedSequence([
            self.seed, self._epoch_index]).generate_state(1)[0]
        self._sample_rng = np.random.RandomState(int(epoch_seed))
        self._worker_sample_rngs.clear()
        noise_seed = np.random.SeedSequence([
            self._noise_seed, self._epoch_index, 1]).generate_state(1)[0]
        self._noise_rng = np.random.RandomState(int(noise_seed))
        self._worker_noise_rngs.clear()

    def _sampling_rng(self):
        worker_info = get_worker_info()
        if worker_info is None:
            return self._sample_rng
        worker_id = int(worker_info.id)
        rng = self._worker_sample_rngs.get(worker_id)
        if rng is None:
            seed = np.random.SeedSequence([
                self.seed, self._epoch_index, worker_id]).generate_state(1)[0]
            rng = np.random.RandomState(int(seed))
            self._worker_sample_rngs[worker_id] = rng
        return rng

    def _sample_patch_location(self):
        """根据采样策略确定 patch 起始位置。返回 (d0, h0, w0, scale_idx)。"""
        # ── 尺度选择: epoch 固定模式 > 随机模式 ──
        rng = self._sampling_rng()
        if self._epoch_scale_idx is not None:
            scale_idx = self._epoch_scale_idx
        else:
            scale_idx = rng.randint(0, self.n_scales)
        pd_s, ph_s, pw_s = self.patch_sizes[scale_idx]
        D, H, W = self.D, self.H, self.W

        if (len(self._constraint_locations) and self.constraint_sampling_probability > 0 and
                rng.random_sample() < self.constraint_sampling_probability):
            depth, row, column = self._constraint_locations[rng.randint(len(self._constraint_locations))]
            starts = [rng.randint(max(0, int(location) - size + 1),
                                  min(int(location), count - size) + 1)
                      for location, size, count in zip((depth, row, column),
                                                       (pd_s, ph_s, pw_s), (D, H, W))]
            return (*starts, scale_idx)
        r = rng.random_sample()

        # ── 策略 A: 正样本中心采样 (40%) ──
        if r < self.pos_center_prob and len(self._pos_locations) > 0:
            loc = self._pos_locations[rng.randint(0, len(self._pos_locations))]
            dz, dy, dx = int(loc[0]), int(loc[1]), int(loc[2])
            # 将正样本放在 patch 内部 (非边缘), 随机偏移
            d0 = rng.randint(max(0, dz - pd_s + 1), min(dz, D - pd_s) + 1)
            h0 = rng.randint(max(0, dy - ph_s + 1), min(dy, H - ph_s) + 1)
            w0 = rng.randint(max(0, dx - pw_s + 1), min(dx, W - pw_s) + 1)
            return (d0, h0, w0, scale_idx)

        # ── 策略 B: 负样本环带采样 (30%) ──
        elif r < self.pos_center_prob + self.neg_ring_prob and len(self._ring_locations) > 0:
            loc = self._ring_locations[rng.randint(0, len(self._ring_locations))]
            dz, dy, dx = int(loc[0]), int(loc[1]), int(loc[2])
            # 将环带体素放在 patch 内部
            d0 = rng.randint(max(0, dz - pd_s + 1), min(dz, D - pd_s) + 1)
            h0 = rng.randint(max(0, dy - ph_s + 1), min(dy, H - ph_s) + 1)
            w0 = rng.randint(max(0, dx - pw_s + 1), min(dx, W - pw_s) + 1)
            return (d0, h0, w0, scale_idx)

        # ── 策略 C: 随机采样 (30%, v0.6.1: 仅从有效区域采样) ──
        else:
            if self._valid_locations is not None and len(self._valid_locations) > 0:
                loc = self._valid_locations[rng.randint(0, len(self._valid_locations))]
                dz, dy, dx = int(loc[0]), int(loc[1]), int(loc[2])
                d0 = rng.randint(max(0, dz - pd_s + 1), min(dz, D - pd_s) + 1)
                h0 = rng.randint(max(0, dy - ph_s + 1), min(dy, H - ph_s) + 1)
                w0 = rng.randint(max(0, dx - pw_s + 1), min(dx, W - pw_s) + 1)
            else:
                d0 = rng.randint(0, max(1, D - pd_s + 1))
                h0 = rng.randint(0, max(1, H - ph_s + 1))
                w0 = rng.randint(0, max(1, W - pw_s + 1))
            return (d0, h0, w0, scale_idx)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        D, H, W = self.D, self.H, self.W

        d0, h0, w0, scale_idx = self._sample_patch_location()
        pd_s, ph_s, pw_s = self.patch_sizes[scale_idx]

        # 确保不越界
        d0 = min(d0, D - pd_s)
        h0 = min(h0, H - ph_s)
        w0 = min(w0, W - pw_s)
        d0, h0, w0 = max(0, d0), max(0, h0), max(0, w0)

        patch_geo = self.geo[:, d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
        patch_tgt = self.target[d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
        patch_valid = self._valid_mask[
            d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
        patch_classification_observed = self._classification_observation_mask[
            d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
        if self.has_thickness_supervision:
            patch_thickness_fraction = self.thickness_fraction_target[
                d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
            patch_thickness_m = self.thickness_m_target[
                d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()
            patch_thickness_mask = self.thickness_observation_mask[
                d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s].copy()

        # ── 在线噪声注入 (v2: 每通道相对 std 的高斯噪声) ──
        if self.enable_noise:
            for c in range(patch_geo.shape[0]):
                if c in self._deterministic_geometry_indices:
                    continue
                ch_std = float(np.std(patch_geo[c]))
                if ch_std > 1e-8:
                    noise = _worker_noise_rng(self, self._noise_seed).normal(
                        0, self.noise_scale * ch_std, patch_geo[c].shape)
                    patch_geo[c] = patch_geo[c] + noise.astype(np.float32)

        if self._norm_params is not None:
            p = self._norm_params
            ci = min(d0 + pd_s // 2, D - 1)
            cj = min(h0 + ph_s // 2, H - 1)
            ck = min(w0 + pw_s // 2, W - 1)
            sc = np.array([
                (p['xc'][ck] - p['cx']) / p['nx'],
                (p['yc'][cj] - p['cy']) / p['ny'],
                (p['zc'][ci] - p['cz']) / p['nz'],
            ], dtype=np.float32)
        else:
            sc = np.zeros(3, dtype=np.float32)

        base = (torch.tensor(patch_geo),
                torch.tensor(patch_tgt),
                torch.tensor(sc, dtype=torch.float32),
                torch.tensor(patch_valid, dtype=torch.bool))
        if not self.has_thickness_supervision:
            if not self.has_classification_observation_mask:
                return base
            return base + (torch.tensor(
                patch_classification_observed, dtype=torch.bool),)
        thickness_base = base + (
            torch.tensor(patch_thickness_fraction, dtype=torch.float32),
            torch.tensor(patch_thickness_m, dtype=torch.float32),
            torch.tensor(patch_thickness_mask, dtype=torch.bool),
        )
        if self.layer_constraints is not None or self.sedimentary_fields is not None:
            constraint_patch = {
                name: torch.tensor(np.asarray(self.layer_constraints[name])[
                    d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s], dtype=torch.bool)
                for name in ('layer_mask', 'protected_gap')} if self.layer_constraints is not None else {
                    name: torch.zeros((pd_s, ph_s, pw_s), dtype=torch.bool)
                    for name in ('layer_mask', 'protected_gap')}
            if self.sedimentary_fields is not None:
                constraint_patch['sedimentary'] = {
                    name: torch.tensor(np.asarray(values)[d0:d0 + pd_s, h0:h0 + ph_s, w0:w0 + pw_s], dtype=torch.float32)
                    for name, values in self.sedimentary_fields.items()}
                constraint_patch['sedimentary']['observed_positive'] = torch.tensor(
                    patch_classification_observed & (patch_tgt > 0), dtype=torch.bool)
            return thickness_base + (
                torch.tensor(patch_classification_observed, dtype=torch.bool), constraint_patch)
        if not self.has_classification_observation_mask:
            return thickness_base
        return thickness_base + (
            torch.tensor(patch_classification_observed, dtype=torch.bool),
        )


# ==============================================================================
# 表格 → 体素转换
# ==============================================================================

def _idw_grid_simple(points, values, grid_x, grid_y, power=2.0, k_nearest=8):
    """简单 IDW 插值 (内部辅助, 用于岩性比例目标网格)。"""
    from scipy.spatial import cKDTree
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


def _build_conservation_meta(df, x_coords, y_coords, grid_shape, voxel_meta,
                            lithology_keys=None, interval_overlap_table=None,
                            log_details=True):
    """
    v0.8.0: 从钻孔 DataFrame 构建三层厚度守恒所需的元数据。

    包含:
      - hole_xy: 每个钻孔的实际投影坐标 (x_meters, y_meters)
      - hole_totals: 每个钻孔的总厚度 T_obs = Σ|seg_to - seg_from|
      - ellipsoid_grids: 预计算的各向异性椭球密度场 (per lithology)
      - grid_x/y: 网格实际坐标

    所有索引从 voxel_meta 读取，不直接引用 tabular feature_columns。
    """
    from collections import defaultdict
    from .thickness_conservation import (
        classify_lithology_grain, nonnegative_normalize_proportions)

    if lithology_keys is None:
        lithology_keys = ['mudstone', 'siltstone', 'sandstone']

    # ── 钻孔坐标与总厚度 ──
    # Interval-built grids use the same deduplicated overlap ledger as the
    # voxel targets.  This prevents the 2-D conservation prior from silently
    # reintroducing duplicate or overlapping source thickness.
    from_c = 'depth_from' if 'depth_from' in df.columns else 'seg_from'
    to_c = 'depth_to' if 'depth_to' in df.columns else 'seg_to'
    hole_xy = {}
    hole_totals = defaultdict(float)
    hole_lith_thick = {lk: defaultdict(float) for lk in lithology_keys}

    overlap = (interval_overlap_table if interval_overlap_table is not None
               else pd.DataFrame())
    if not overlap.empty and {'hole_key', 'overlap_m'}.issubset(overlap.columns):
        # ``hole_key`` is already area-qualified and normalized by the ledger.
        ledger_to_output = {}
        for index, row in df.iterrows():
            area = row['mining_area'] if 'mining_area' in df.columns else None
            normalized_hole = str(row['hole_id']).strip().casefold()
            ledger_key = ((int(area), normalized_hole)
                          if pd.notna(area) else (None, normalized_hole))
            output_key = (ledger_key if 'mining_area' in df.columns
                          else row['hole_id'])
            ledger_to_output[ledger_key] = output_key
            if output_key not in hole_xy:
                hole_xy[output_key] = (float(row['x']), float(row['y']))
        valid_overlap = (overlap[overlap['qc_status'].astype(str).eq('valid')]
                         if 'qc_status' in overlap.columns else overlap)
        grouped_totals = valid_overlap.groupby('hole_key')['overlap_m'].sum()
        for ledger_key, value in grouped_totals.items():
            hole_totals[ledger_to_output.get(ledger_key, ledger_key)] = float(value)
        if 'lithology' in overlap.columns:
            lith_totals = valid_overlap.groupby(['hole_key', 'lithology'])[
                'overlap_m'].sum()
            for (ledger_key, lithology), value in lith_totals.items():
                if lithology in hole_lith_thick:
                    output_key = ledger_to_output.get(ledger_key, ledger_key)
                    hole_lith_thick[lithology][output_key] = float(value)
        # Drop coordinates for holes that have no retained physical overlap.
        hole_xy = {key: value for key, value in hole_xy.items()
                   if key in hole_totals}
    else:
        # Tabular/legacy path: retain its established segment de-duplication.
        seen_segments = set()
        for _, row in df.iterrows():
            hid = row['hole_id']
            area = row['mining_area'] if 'mining_area' in df.columns else None
            hole_key = ((area, hid) if 'mining_area' in df.columns else hid)
            seg_key = ((area, hid, float(row[from_c]), float(row[to_c]))
                       if 'mining_area' in df.columns
                       else (hid, float(row[from_c]), float(row[to_c])))
            if seg_key in seen_segments:
                continue
            seen_segments.add(seg_key)

            thick = abs(row[to_c] - row[from_c])
            hole_totals[hole_key] += thick
            if hole_key not in hole_xy:
                hole_xy[hole_key] = (float(row['x']), float(row['y']))
            grain = row.get('grain_size', row.get('lithology', ''))
            lith_class = classify_lithology_grain(grain)
            if lith_class in hole_lith_thick:
                hole_lith_thick[lith_class][hole_key] += thick

    # ── 预计算椭球密度场 (复用 thickness_conservation 中的椭球函数) ──
    ellipsoid_grids = {}
    try:
        from .visual.lithology_mapper import (
            _ellipsoidal_density, _estimate_structure_direction,
            _get_provenance_theta)

        # 构建空间参数字典
        sp = {
            'grid_x': x_coords, 'grid_y': y_coords,
            'x_min': x_coords[0], 'x_max': x_coords[-1],
            'y_min': y_coords[0], 'y_max': y_coords[-1],
            'x_span': x_coords[-1] - x_coords[0],
            'y_span': y_coords[-1] - y_coords[0],
        }
        hole_pts = np.array(list(hole_xy.values()))

        for lk in lithology_keys:
            if lk in ('mudstone', 'siltstone'):
                theta = _estimate_structure_direction(df, hole_pts)
                bw_ratio = 40  # v0.9.2 D4: 对称化 (原 200, 5× 于砂岩致泥岩/粉砂岩先验过广)
            elif lk == 'sandstone':
                theta = _get_provenance_theta(df)
                bw_ratio = 40
            else:
                theta = 30.0
                bw_ratio = 40

            ellip = _ellipsoidal_density(
                hole_pts, sp, a_ratio=2.0, theta_deg=theta,
                bandwidth_floor_ratio=bw_ratio)
            if ellip.max() > 0:
                ellip = ellip / ellip.max()
            ellipsoid_grids[lk] = ellip.astype(np.float32)
    except Exception as e:
        print(f"  椭球预计算跳过 (非致命): {e}")

    # ── 按复合钻孔比例生成空间目标；全局比例仅作为区域 prior ──
    n_holes = len(hole_totals)
    thicknesses = list(hole_totals.values())
    grid_shape = (len(y_coords), len(x_coords))
    T_all_lith = sum(sum(hole_lith_thick[lk].values()) for lk in lithology_keys)
    global_p = {
        lk: sum(hole_lith_thick[lk].values()) / max(T_all_lith, 0.01)
        for lk in lithology_keys
    }
    valid_hole_keys = [key for key, total in hole_totals.items()
                       if np.isfinite(total) and total > 0 and key in hole_xy]
    zero_total_holes = n_holes - len(valid_hole_keys)
    p_target_grids = None
    p_target_diagnostics = {
        'zero_total_holes': zero_total_holes,
        'source': 'per_composite_hole_idw',
    }
    if valid_hole_keys:
        target_points = np.asarray([hole_xy[key] for key in valid_hole_keys],
                                   dtype=np.float64)
        raw_targets = {}
        for lk in lithology_keys:
            hole_props = np.asarray([
                hole_lith_thick[lk].get(key, 0.0) / hole_totals[key]
                for key in valid_hole_keys
            ], dtype=np.float64)
            raw_targets[lk] = _idw_grid_simple(
                target_points, hole_props, x_coords, y_coords,
                power=2.0, k_nearest=8)
        p_target_grids, norm_diag = nonnegative_normalize_proportions(
            raw_targets, return_diagnostics=True, log_details=log_details)
        p_target_diagnostics.update(norm_diag)

    valid_mask = voxel_meta.get('valid_mask') if voxel_meta else None
    if valid_mask is not None:
        valid_arr = np.asarray(valid_mask, dtype=bool)
        p_target_valid_mask = (valid_arr.any(axis=0) if valid_arr.ndim == 3
                               else valid_arr.astype(bool))
    else:
        p_target_valid_mask = np.ones(grid_shape, dtype=bool)

    log = print if log_details else vprint
    if thicknesses:
        log(f"  [conservation_meta] {n_holes} 钻孔, "
              f"T_obs range=[{min(thicknesses):.1f}, {max(thicknesses):.1f}] m, "
              f"mean={np.mean(thicknesses):.1f} m")
    else:
        log("  [conservation_meta] 无有效钻孔总厚度")
    log("  岩性总厚度: " + ", ".join(
        f"{lk}={sum(hole_lith_thick[lk].values()):.1f}m" for lk in lithology_keys))
    log("  全局比例 prior: " + ", ".join(
        f"{lk}={global_p[lk]:.4f}" for lk in lithology_keys))
    if ellipsoid_grids:
        log(f"  椭球网格: {list(ellipsoid_grids.keys())} "
              f"shape={ellipsoid_grids[lithology_keys[0]].shape}")

    return {
        'hole_xy': dict(hole_xy),
        'hole_totals': dict(hole_totals),
        'hole_lith_thickness': hole_lith_thick,
        'lithology_keys': lithology_keys,
        'ellipsoid_grids': ellipsoid_grids if ellipsoid_grids else None,
        'p_target_grids': p_target_grids,
        'p_target_source': 'per_composite_hole_idw',
        'p_target_normalization': 'nonnegative_ratio',
        'p_target_valid_mask': p_target_valid_mask.astype(np.uint8),
        'p_target_diagnostics': p_target_diagnostics,
        'global_prior': global_p,
        'target_schema_version': 2,
        'grid_x': x_coords,
        'grid_y': y_coords,
        'idw_power': 2.0,
        'smooth_sigma': 1.5,
        'modulation_mode': 'additive',
        'modulation_beta': 0.1,
    }


def _physical_label_dilation(target_raw, spacing, radius_m=None,
                             valid_mask=None):
    """Dilate a (Z,Y,X) label by a physical radius while respecting validity."""
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError(f'spacing 必须是正有限 (dx,dy,dz)，收到 {spacing}')
    if radius_m is None:
        radius = 2.0 * spacing
    elif np.isscalar(radius_m):
        radius = np.repeat(max(float(radius_m), 0.0), 3)
    else:
        radius = np.maximum(np.asarray(radius_m, dtype=np.float64), 0.0)
        if radius.shape != (3,):
            raise ValueError(f'radius_m 必须为标量或 (rx,ry,rz)，收到 {radius_m}')
    if np.all(radius == 0):
        result = (np.asarray(target_raw) > 0).astype(np.float32)
        footprint = (1, 1, 1)
    else:
        radii_vox = np.ceil(radius / spacing).astype(int)
        footprint = tuple(int(2 * radii_vox[i] + 1) for i in (2, 1, 0))
        from scipy.ndimage import maximum_filter
        result = (maximum_filter(target_raw, size=footprint) > 0).astype(np.float32)
    if valid_mask is not None:
        result *= np.asarray(valid_mask, dtype=bool)
    return result, footprint


def build_voxel_from_tabular(df, feature_columns, target_column='target',
                             spatial_columns=('x', 'y', 'z'),
                             voxel_size=(50, 50, 35),
                             xy_bandwidth=None, z_bandwidth=None,
                             pad_to=4,
                             x_range=None, y_range=None, z_range=None,
                             thickness_quantiles=None,
                             hole_reference_df=None,
                             target_dilation_radius_m=None):
    """
    将表格钻孔数据转换为 3D 体素特征网格。

    对每个特征通道使用各向异性 3D KDE 插值到体素中心;
    目标标签使用邻域 max-pool 后阈值化。

    参数:
      df: DataFrame, 含空间坐标 + 特征 + 目标
      feature_columns: 特征列名列表
      target_column: 目标列名
      spatial_columns: (x_col, y_col, z_col)
      voxel_size: (dx, dy, dz) 米
      xy_bandwidth: XY 方向 KDE 带宽 (None=auto: voxel_size[0]*1.5)
      z_bandwidth: Z 方向 KDE 带宽 (None=auto: voxel_size[2]*2.0)
      pad_to: 空间维度填充倍数 (用于 encoder 下采样)
      x_range: (x_min, x_max) 可选, 覆盖数据驱动的X范围
      y_range: (y_min, y_max) 可选, 覆盖数据驱动的Y范围

    返回:
      geo_features: (C, D, H, W) float32
      target_grid: (D, H, W) float32
      voxel_meta: dict {x_coords, y_coords, z_coords, origin, spacing, shape, raw_shape, pad}
    """
    bandwidth_source = 'explicit_physical_m'
    if xy_bandwidth is None:
        xy_bandwidth = voxel_size[0] * 3.0
        bandwidth_source = 'legacy_auto_spacing_relative'
        print('  [WARN] xy_bandwidth=None 使用 legacy 3×dx；正式管道应传显式米制带宽')
    if z_bandwidth is None:
        z_bandwidth = voxel_size[2] * 2.0
        bandwidth_source = 'legacy_auto_spacing_relative'
        print('  [WARN] z_bandwidth=None 使用 legacy 2×dz；正式管道应传显式米制带宽')
    xy_bandwidth = float(xy_bandwidth)
    z_bandwidth = float(z_bandwidth)
    if (not np.isfinite(xy_bandwidth) or not np.isfinite(z_bandwidth)
            or xy_bandwidth <= 0 or z_bandwidth <= 0):
        raise ValueError(f'平滑带宽必须为正有限米制值: {(xy_bandwidth, z_bandwidth)}')

    df = df.copy()
    requested_feature_columns = list(feature_columns)
    feature_columns = _prediction_safe_feature_columns(
        requested_feature_columns, target_column)
    x_col, y_col, z_col = spatial_columns[:3]
    # ── 成图范围: 优先使用预定义范围, 否则使用数据驱动范围 ──
    x_min = x_range[0] if x_range is not None else df[x_col].min()
    x_max = x_range[1] if x_range is not None else df[x_col].max()
    y_min = y_range[0] if y_range is not None else df[y_col].min()
    y_max = y_range[1] if y_range is not None else df[y_col].max()
    z_min = z_range[0] if z_range is not None else df[z_col].min()
    z_max = z_range[1] if z_range is not None else df[z_col].max()

    dx, dy, dz = voxel_size
    x_range_vox = (x_min - dx, x_max + dx)
    y_range_vox = (y_min - dy, y_max + dy)
    z_range_vox = (z_min - dz, z_max + dz)
    reference_elevation = _infer_reference_elevation_from_df(df)
    z_axis_mode = _infer_vertical_axis_mode(df, z_col)

    _, grid_shape, meta = build_voxel_grid(
        x_range_vox, y_range_vox, z_range_vox, voxel_size)
    nz, ny, nx = grid_shape

    origin = meta['origin']
    dx, dy, dz = meta['spacing']

    points_3d = df[[x_col, y_col, z_col]].values.astype(np.float64)

    # 向量化索引映射 (O(n_samples), 远比逐体素 KDTree 快)
    ix = np.floor((points_3d[:, 0] - origin[0]) / dx).astype(np.int32)
    iy = np.floor((points_3d[:, 1] - origin[1]) / dy).astype(np.int32)
    iz = np.floor((points_3d[:, 2] - origin[2]) / dz).astype(np.int32)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)

    from scipy.ndimage import gaussian_filter
    sig_x = xy_bandwidth / dx
    sig_y = xy_bandwidth / dy
    sig_z = z_bandwidth / dz

    n_features = len(feature_columns)
    geo_features = np.zeros((n_features, nz, ny, nx), dtype=np.float32)

    for ci, col in enumerate(feature_columns):
        values = df[col].values.astype(np.float64)
        acc = np.zeros((nz, ny, nx), dtype=np.float64)
        cnt = np.zeros((nz, ny, nx), dtype=np.float32)
        vv = valid & np.isfinite(values)
        np.add.at(acc, (iz[vv], iy[vv], ix[vv]), values[vv])
        np.add.at(cnt, (iz[vv], iy[vv], ix[vv]), 1.0)
        cnt[cnt == 0] = 1.0
        grid = acc / cnt
        grid = gaussian_filter(grid, sigma=(sig_z, sig_y, sig_x))
        geo_features[ci] = grid.astype(np.float32)

    # 原始观测标签先保留；物理半径扩张在 valid mask 建好后执行。
    target_vals = df[target_column].values.astype(np.float64)
    t_max = np.zeros((nz, ny, nx), dtype=np.float64)
    tv = valid & np.isfinite(target_vals)
    np.maximum.at(t_max, (iz[tv], iy[tv], ix[tv]), target_vals[tv])
    target_raw = (t_max > 0).astype(np.float32)
    # Point-sample compatibility: a positive observation occupies its sampled voxel.
    target_raw_fractional = target_raw.copy()
    target_raw_conflict = np.zeros_like(target_raw, dtype=bool)
    classification_observation_mask = np.zeros_like(target_raw, dtype=bool)
    classification_observation_mask[iz[tv], iy[tv], ix[tv]] = True
    reliable_negative_mask = classification_observation_mask & (target_raw == 0)

    # ═══════════════════════════════════════════════════════════════════════════
    # 预测安全厚度通道 — 全部可观测岩性段厚度，不依据矿化标签清零。
    # 标签条件矿化厚度仅保存到 voxel_meta['thickness_eval']，不进入模型输入。
    # ═══════════════════════════════════════════════════════════════════════════
    thick_channels = []       # [log1p, thin_soft, mid_soft, thick_soft]
    thick_binned = None
    thickness_eval = None
    _from = 'depth_from' if 'depth_from' in df.columns else 'seg_from'
    _to = 'depth_to' if 'depth_to' in df.columns else 'seg_to'
    if _from in df.columns and _to in df.columns:
        thick_raw = (df[_to] - df[_from]).abs().values.astype(np.float64)
        label_thick_raw = thick_raw.copy()
        label_values = None
        if target_column in df.columns:
            label_values = df[target_column].values.astype(bool)
        elif 'mineralized' in df.columns:
            label_values = df['mineralized'].values.astype(bool)
        if label_values is not None:
            label_thick_raw[~label_values] = 0.0

        # ── 全段厚度统计（模型输入，只从训练数据拟合分位数） ──
        observed_mask = np.isfinite(thick_raw) & (thick_raw > 0)
        if observed_mask.any():
            observed_vals = thick_raw[observed_mask]
            p25 = np.percentile(observed_vals, 25)
            p50 = np.percentile(observed_vals, 50)
            p75 = np.percentile(observed_vals, 75)
            p90 = np.percentile(observed_vals, 90)
            print(f"  全段厚度统计 (预测安全, n={len(observed_vals)}): "
                  f"min={observed_vals.min():.2f}m "
                  f"P25={p25:.2f}m P50={p50:.2f}m P75={p75:.2f}m "
                  f"P90={p90:.2f}m max={observed_vals.max():.2f}m")
        else:
            p25, p50, p75 = 1.0, 3.0, 10.0

        thick_acc = np.zeros((nz, ny, nx), dtype=np.float64)
        tv_thick = valid & np.isfinite(thick_raw)
        tv_thick_grid = np.zeros_like(thick_acc, dtype=bool)
        np.maximum.at(
            thick_acc, (iz[tv_thick], iy[tv_thick], ix[tv_thick]),
            thick_raw[tv_thick])
        tv_thick_grid[iz[tv_thick], iy[tv_thick], ix[tv_thick]] = True

        mineralized_thick_acc = np.zeros((nz, ny, nx), dtype=np.float64)
        tv_label_thick = valid & np.isfinite(label_thick_raw)
        np.maximum.at(mineralized_thick_acc,
                      (iz[tv_label_thick], iy[tv_label_thick], ix[tv_label_thick]),
                      label_thick_raw[tv_label_thick])

        # 通道 0: log1p 连续厚度
        thick_log1p = np.log1p(thick_acc).astype(np.float32)
        thick_log1p = gaussian_filter(thick_log1p, sigma=(sig_z, sig_y, sig_x))
        thick_channels.append(thick_log1p)

        # ── v0.6.2: 分位数软编码 — 以训练集P33/P66为高斯中心 ──
        #   中心: log1p(P33), log1p(P66)
        #   sigma: 0.5(加宽覆盖) — 边界连续, 不硬切
        nonzero_mask = thick_acc > 0
        if thickness_quantiles is not None:
            q33 = float(thickness_quantiles['q33'])
            q66 = float(thickness_quantiles['q66'])
            quantile_source = 'train_reference'
        elif nonzero_mask.any():
            nonzero_vals = thick_acc[nonzero_mask]
            q33 = np.percentile(nonzero_vals, 33)
            q66 = np.percentile(nonzero_vals, 66)
            quantile_source = 'fitted'
        else:
            q33, q66 = p25, p75
            quantile_source = 'fallback'

        c_thin  = np.log1p(q33)          # 薄矿体中心 (P33)
        c_mid   = np.log1p(q66)          # 中厚矿体中心 (P66)
        c_thick = np.log1p(max(q66 * 1.5, q66 + 0.5))  # 厚矿体中心 (P66之上)
        sigma_t = 0.5                    # v0.6.2: 从0.6收紧到0.5

        thin_soft  = np.exp(-((thick_log1p - c_thin)  ** 2) / (sigma_t ** 2)).astype(np.float32)
        mid_soft   = np.exp(-((thick_log1p - c_mid)   ** 2) / (sigma_t ** 2)).astype(np.float32)
        thick_soft = np.exp(-((thick_log1p - c_thick) ** 2) / (sigma_t ** 2)).astype(np.float32)

        zero_mask = (thick_acc == 0)
        thin_soft[zero_mask] = 0.0
        mid_soft[zero_mask] = 0.0
        thick_soft[zero_mask] = 0.0

        thick_channels.extend([thin_soft, mid_soft, thick_soft])

        # 标签条件矿化厚度仅用于评价，不进入 geo_features。
        mineralized_log1p = np.log1p(mineralized_thick_acc).astype(np.float32)
        mineralized_log1p = gaussian_filter(
            mineralized_log1p, sigma=(sig_z, sig_y, sig_x))
        thick_binned = np.zeros((nz, ny, nx), dtype=np.int32)
        thick_binned[(mineralized_thick_acc > 0) &
                     (mineralized_thick_acc <= q33)] = 1
        thick_binned[(mineralized_thick_acc > q33) &
                     (mineralized_thick_acc <= q66)] = 2
        thick_binned[mineralized_thick_acc > q66] = 3
        thickness_eval = {
            'mineralized_thickness_grid': mineralized_thick_acc.astype(np.float32),
            'mineralized_overlap_m': mineralized_thick_acc.astype(np.float32),
            'mineralized_occupancy_fraction': np.clip(
                mineralized_thick_acc / float(dz), 0.0, 1.0).astype(np.float32),
            'mineralized_log1p_grid': mineralized_log1p,
            'thickness_binned': thick_binned,
            # Point-sampled tabular data has no interval-conflict ledger; a
            # finite positive segment is the observed thickness cell.
            'interval_observation_mask': tv_thick_grid,
            'thin_layer_observed_mask': (
                tv_thick_grid & (mineralized_thick_acc > 0) &
                (mineralized_thick_acc < float(dz))),
            'quantiles': {'q33': float(q33), 'q66': float(q66)},
            'quantile_source': quantile_source,
            'label_conditioned': True,
            'aggregation_rule': 'point_sample_max_compatibility_v1',
            'voxel_dz_m': float(dz),
            'target_semantics': 'fractional_occupancy_and_mineralized_overlap_m',
        }
        n_thin = int((thick_binned == 1).sum())
        n_mid = int((thick_binned == 2).sum())
        n_thick = int((thick_binned == 3).sum())
        print(f"  全段厚度输入: log1p + 3软编码 "
              f"thin(c={c_thin:.2f}|q33={q33:.1f}m) "
              f"mid(c={c_mid:.2f}|q66={q66:.1f}m) "
              f"thick(c={c_thick:.2f}) σ={sigma_t}")
        print(f"  矿化厚度评价: 薄={n_thin} 中={n_mid} 厚={n_thick} "
              f"(不进入模型输入)")

    # ── 将厚度通道追加到特征体 ──
    if thick_channels:
        for ch in thick_channels:
            geo_features = np.concatenate(
                [geo_features, ch[np.newaxis, ...]], axis=0)

    # ═══════════════════════════════════════════════════════════════════════════
    # v0.8.0: 分岩性厚度通道 — mudstone/siltstone/sandstone 各一个
    #   每个体素的岩性厚度 = 该体素内属于该岩性的采样点的 seg 厚度 max-pool
    #   这些通道作为 ASPNN 输入, 让模型感知各岩性在空间上的厚度分布
    # ═══════════════════════════════════════════════════════════════════════════
    lith_thick_channels = []
    lith_thick_channel_names = []
    lith_evidence_mask = np.zeros((nz, ny, nx), dtype=bool)
    if 'grain_size' in df.columns or 'lith_group' in df.columns:
        from .thickness_conservation import classify_lithology_grain

        # 确定岩性列；分类统一由互斥分类器完成，避免粉砂岩再命中“砂岩”。
        lith_col = 'lith_group' if 'lith_group' in df.columns else 'grain_size'

        lith_order = ['mudstone', 'siltstone', 'sandstone']
        lith_to_index = {key: i for i, key in enumerate(lith_order)}
        classified_lith = df[lith_col].apply(classify_lithology_grain)
        sample_lith = classified_lith.map(lith_to_index).fillna(-1).astype(np.int8).values

        # 向量化索引映射
        ix_all = np.floor((df[x_col].values - origin[0]) / dx).astype(np.int32)
        iy_all = np.floor((df[y_col].values - origin[1]) / dy).astype(np.int32)
        iz_all = np.floor((df[z_col].values - origin[2]) / dz).astype(np.int32)
        valid_ijk = (ix_all >= 0) & (ix_all < nx) & (iy_all >= 0) & (iy_all < ny) & (iz_all >= 0) & (iz_all < nz)
        seg_thick_all = np.abs(df[_to].values - df[_from].values)
        evidence_rows = (sample_lith >= 0) & valid_ijk
        if evidence_rows.any():
            lith_evidence_mask[
                iz_all[evidence_rows], iy_all[evidence_rows],
                ix_all[evidence_rows]] = True

        for li, lk in enumerate(['mudstone', 'siltstone', 'sandstone']):
            thick_lith = np.zeros((nz, ny, nx), dtype=np.float64)
            mask = (sample_lith == li) & valid_ijk
            if mask.any():
                np.maximum.at(thick_lith,
                    (iz_all[mask], iy_all[mask], ix_all[mask]),
                    seg_thick_all[mask])
            thick_lith = gaussian_filter(
                thick_lith, sigma=(sig_z, sig_y, sig_x))
            # v0.9.2 D2: log1p 压缩 — 与主厚度通道(thick_log1p)一致, 避免厚层
            # 泥岩/粉砂岩的大厚度值在编码器输入中压倒薄层砂岩 (10× 动态范围→~2.8×)。
            thick_lith = np.log1p(np.maximum(thick_lith, 0.0)).astype(np.float32)
            lith_thick_channels.append(thick_lith)
            lith_thick_channel_names.append(f'thick_{lk}')

        if lith_thick_channels:
            for ch in lith_thick_channels:
                geo_features = np.concatenate(
                    [geo_features, ch[np.newaxis, ...]], axis=0)
            print(f"  分岩性厚度通道: {lith_thick_channel_names} "
                  f"range=[{min(c.min() for c in lith_thick_channels):.1f}, "
                  f"{max(c.max() for c in lith_thick_channels):.1f}] m")

    # ── v0.6.1: 钻孔缓冲有效掩膜 (padding 前计算) ──
    # 仅标记钻孔周边有地质约束的体素, 不依赖矿化标签
    valid_mask = np.zeros((nz, ny, nx), dtype=bool)
    buffer_xy = 100.0
    buffer_z = 25.0
    buf_ix = max(1, int(np.ceil(buffer_xy / dx)))
    buf_iy = max(1, int(np.ceil(buffer_xy / dy)))
    buf_iz = max(1, int(np.ceil(buffer_z / dz)))
    # 用钻孔采样点 (每 10m 取一个代表点, 避免 0.05m 密度失控)
    group_cols = (['mining_area', 'hole_id']
                  if 'mining_area' in df.columns else ['hole_id'])
    groupby_key = group_cols if len(group_cols) > 1 else group_cols[0]
    for _, hole_df in df.groupby(groupby_key, sort=False):
        z_min, z_max = hole_df[z_col].min(), hole_df[z_col].max()
        # 沿深度每 20m 取一个锚点
        z_anchors = np.arange(z_min, z_max + 20.0, 20.0)
        x_rep = hole_df[x_col].median()
        y_rep = hole_df[y_col].median()
        for za in z_anchors:
            ix_c = int(np.floor((x_rep - origin[0]) / dx))
            iy_c = int(np.floor((y_rep - origin[1]) / dy))
            iz_c = int(np.floor((za - origin[2]) / dz))
            i0 = max(0, iz_c - buf_iz)
            i1 = min(nz, iz_c + buf_iz + 1)
            j0 = max(0, iy_c - buf_iy)
            j1 = min(ny, iy_c + buf_iy + 1)
            k0 = max(0, ix_c - buf_ix)
            k1 = min(nx, ix_c + buf_ix + 1)
            if i0 < i1 and j0 < j1 and k0 < k1:
                valid_mask[i0:i1, j0:j1, k0:k1] = True
    n_valid = int(valid_mask.sum())
    n_raw_total = int(np.prod(valid_mask.shape))
    target_grid, target_dilation_size = _physical_label_dilation(
        target_raw, (dx, dy, dz), target_dilation_radius_m,
        valid_mask=valid_mask)

    # ═══════════════════════════════════════════════════════════════════
    # v0.8.1: 钻孔距离通道 — 告诉 encoder 离最近钻孔多远
    #   空白体素通过 3D 卷积从邻近钻孔体素自然外推特征
    # ═══════════════════════════════════════════════════════════════════
    # ═══════════════════════════════════════════════════════════════════
    # 钻孔距离通道 (derived)
    # ═══════════════════════════════════════════════════════════════════
    dist_hole_added = False
    distance_to_nearest_hole_m, distance_available = _build_physical_hole_distance(
        meta['x_coords'], meta['y_coords'], meta['z_coords'],
        hole_reference_df if hole_reference_df is not None else df,
        x_col, y_col, z_col)
    hole_df_ref = hole_reference_df if hole_reference_df is not None else df
    if 'hole_id' in hole_df_ref.columns and len(hole_df_ref) > 0:
        ref_group_cols = (['mining_area', 'hole_id']
                          if 'mining_area' in hole_df_ref.columns
                          else ['hole_id'])
        ref_group_key = (ref_group_cols if len(ref_group_cols) > 1
                         else ref_group_cols[0])
        ref_groups = list(hole_df_ref.groupby(ref_group_key, sort=False))
        hole_x_arr = np.array([g[x_col].median() for _, g in ref_groups])
        hole_y_arr = np.array([g[y_col].median() for _, g in ref_groups])
        hole_zmin = np.array([g[z_col].min() for _, g in ref_groups])
        hole_zmax = np.array([g[z_col].max() for _, g in ref_groups])
        zc = meta['z_coords']
        yc = meta['y_coords']
        xc = meta['x_coords']
        zz, yy, xx = np.meshgrid(zc, yc, xc, indexing='ij')
        dist_hole = np.full((nz, ny, nx), np.inf, dtype=np.float32)
        for hi in range(len(hole_x_arr)):
            dxy = np.sqrt(((xx-hole_x_arr[hi])/dx)**2 + ((yy-hole_y_arr[hi])/dy)**2)
            dz_h = np.maximum(np.maximum(hole_zmin[hi]-zz, zz-hole_zmax[hi]), 0) / dz
            d3d = np.sqrt(dxy**2 + dz_h**2)
            dist_hole = np.minimum(dist_hole, d3d)
        if not np.isfinite(dist_hole).all():
            raise ValueError('dist_to_hole contains non-finite values')
        dist_hole = np.log1p(dist_hole).astype(np.float32)
        geo_features = np.concatenate([geo_features, dist_hole[np.newaxis, ...]], axis=0)
        dist_hole_added = True

    # v0.9.5: 统一实际通道顺序为 core -> derived -> thickness -> lith_thick，
    # 与 all_channel_names/channel_slices 保持一致，避免 derived/thickness/lith_thick 错位。
    n_thick_pre = len(thick_channels)
    n_lith_pre = len(lith_thick_channels)
    n_derived_pre = 1 if dist_hole_added else 0
    core_block = geo_features[:n_features]
    cursor = n_features
    thick_block = geo_features[cursor:cursor + n_thick_pre]
    cursor += n_thick_pre
    lith_block = geo_features[cursor:cursor + n_lith_pre]
    cursor += n_lith_pre
    derived_block = geo_features[cursor:cursor + n_derived_pre]
    blocks = [core_block]
    if n_derived_pre:
        blocks.append(derived_block)
    if n_thick_pre:
        blocks.append(thick_block)
    if n_lith_pre:
        blocks.append(lith_block)
    geo_features = np.concatenate(blocks, axis=0)
    print(f"  通道顺序: core={n_features}, derived={n_derived_pre}, "
          f"thickness={n_thick_pre}, lith_thick={n_lith_pre}")

    # 填充到 encoder 兼容尺寸；所有空间数组必须使用同一 padding。
    geo_features, pad = _pad_to_multiple(geo_features, multiple=pad_to, pad_val=0.0)
    target_grid, _ = _pad_to_multiple(
        target_grid[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_grid = target_grid[0]
    target_raw, _ = _pad_to_multiple(
        target_raw[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_raw = target_raw[0]
    target_raw_fractional, _ = _pad_to_multiple(
        target_raw_fractional[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_raw_fractional = target_raw_fractional[0]
    target_raw_conflict, _ = _pad_to_multiple(
        target_raw_conflict[np.newaxis, ...], multiple=pad_to, pad_val=False)
    target_raw_conflict = target_raw_conflict[0]
    classification_observation_mask, _ = _pad_to_multiple(
        classification_observation_mask[np.newaxis, ...], multiple=pad_to,
        pad_val=False)
    classification_observation_mask = classification_observation_mask[0]
    reliable_negative_mask, _ = _pad_to_multiple(
        reliable_negative_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    reliable_negative_mask = reliable_negative_mask[0]
    valid_mask, _ = _pad_to_multiple(
        valid_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    valid_mask = valid_mask[0]
    distance_to_nearest_hole_m, _ = _pad_to_multiple(
        distance_to_nearest_hole_m[np.newaxis, ...], multiple=pad_to,
        pad_val=np.inf)
    distance_to_nearest_hole_m = distance_to_nearest_hole_m[0].astype(np.float32)
    raw_d, raw_h, raw_w = map(int, grid_shape)
    padding_mask = np.zeros(geo_features.shape[1:], dtype=bool)
    padding_mask[raw_d:, :, :] = True
    padding_mask[:, raw_h:, :] = True
    padding_mask[:, :, raw_w:] = True
    inference_domain_mask = ~padding_mask
    inference_support_mask = valid_mask.copy()
    label_mask = classification_observation_mask.copy()
    classification_eval_mask = (inference_support_mask & label_mask &
                                inference_domain_mask & ~padding_mask)
    extrapolation_flag = inference_domain_mask & ~inference_support_mask
    target_unknown_mask = (inference_support_mask & inference_domain_mask &
                           ~padding_mask & ~label_mask)
    lith_evidence_mask, _ = _pad_to_multiple(
        lith_evidence_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    lith_evidence_mask = lith_evidence_mask[0]
    if thickness_eval is not None:
        for key in (
                'mineralized_thickness_grid', 'mineralized_overlap_m',
                'mineralized_occupancy_fraction', 'mineralized_log1p_grid',
                'interval_observation_mask', 'thin_layer_observed_mask'):
            if key not in thickness_eval or thickness_eval[key] is None:
                continue
            pad_value = (False if key.endswith('_mask') else 0.0)
            padded, _ = _pad_to_multiple(
                np.asarray(thickness_eval[key])[np.newaxis, ...],
                multiple=pad_to, pad_val=pad_value)
            thickness_eval[key] = padded[0]
        padded_bins, _ = _pad_to_multiple(
            thickness_eval['thickness_binned'][np.newaxis, ...],
            multiple=pad_to, pad_val=-1)
        thickness_eval['thickness_binned'] = padded_bins[0]
        thick_binned = thickness_eval['thickness_binned']
    # 对无效体素 (含填充零区域) 注入微小噪声, 打破结构张量退化解
    # v0.8.0: σ 从 1e-4 提升到 0.01, 防止大批量零值导致 BatchNorm 方差→0→NaN
    # 扩展坐标以匹配填充后的网格尺寸 (padding 仅在末端)
    pd_d, pd_h, pd_w = pad
    dx_s, dy_s, dz_s = meta['spacing']
    xc_raw, yc_raw, zc_raw = meta['x_coords'], meta['y_coords'], meta['z_coords']
    x_coords_ext = np.concatenate([
        xc_raw,
        xc_raw[-1] + np.arange(1, pd_w + 1) * dx_s,
    ]) if pd_w > 0 else xc_raw.copy()
    y_coords_ext = np.concatenate([
        yc_raw,
        yc_raw[-1] + np.arange(1, pd_h + 1) * dy_s,
    ]) if pd_h > 0 else yc_raw.copy()
    z_coords_ext = np.concatenate([
        zc_raw,
        zc_raw[-1] + np.arange(1, pd_d + 1) * dz_s,
    ]) if pd_d > 0 else zc_raw.copy()

    # thick_binned 已与 thickness_eval 一起完成 padding。

    # ═══════════════════════════════════════════════════════════════════
    # v0.6.2: 通道分组管理 — core / derived / thickness / lith_thick
    # ═══════════════════════════════════════════════════════════════════
    n_core_channels = n_features
    n_derived_channels = 1 if dist_hole_added else 0
    n_thick_channels = len(thick_channels)  # 0 或 4 (log1p + 3 soft)
    n_lith_thick_channels = len(lith_thick_channels)  # v0.8.0: 分岩性厚度
    n_total_channels = (n_core_channels + n_derived_channels +
                        n_thick_channels + n_lith_thick_channels)

    core_channel_names = list(feature_columns)
    thickness_channel_names = (
        ['thick_log1p', 'thick_thin_soft', 'thick_mid_soft', 'thick_thick_soft']
        if n_thick_channels == 4 else
        ([f'thick_ch{i}' for i in range(n_thick_channels)] if n_thick_channels > 0 else [])
    )
    derived_channel_names = ['dist_to_hole'] if dist_hole_added else []

    all_channel_names = (
        core_channel_names + derived_channel_names +
        thickness_channel_names + lith_thick_channel_names
    )

    # 通道切片
    core_slice = slice(0, n_core_channels)
    derived_slice = slice(n_core_channels, n_core_channels + n_derived_channels)
    thickness_slice = slice(n_core_channels + n_derived_channels,
                            n_core_channels + n_derived_channels + n_thick_channels)
    lith_thick_slice = slice(n_core_channels + n_derived_channels + n_thick_channels,
                              n_total_channels)

    # name ↔ idx 双向映射
    name_to_idx = {}
    for i, name in enumerate(all_channel_names):
        name_to_idx[name] = i
    idx_to_name = {i: name for name, i in name_to_idx.items()}

    voxel_meta = {
        # 网格
        'x_coords': x_coords_ext,
        'y_coords': y_coords_ext,
        'z_coords': z_coords_ext,
        'depth_coords': _get_depth_coords_from_meta({
            'z_coords': z_coords_ext,
            'reference_elevation': reference_elevation,
            'z_axis_mode': z_axis_mode,
        }, len(z_coords_ext)),
        'z_axis_mode': z_axis_mode,
        'reference_elevation': reference_elevation,
        'reference_elevation_scope': 'per_mining_area' if reference_elevation is not None else 'unknown',
        'origin': meta['origin'],
        'spacing': meta['spacing'],
        'shape': geo_features.shape[1:],
        'raw_shape': grid_shape,
        'pad': pad,
        'valid_mask': valid_mask,
        'inference_support_mask': inference_support_mask,
        'inference_support_buffer_m': (float(buffer_xy), float(buffer_xy),
                                       float(buffer_z)),
        'padding_mask': padding_mask,
        'inference_domain_mask': inference_domain_mask,
        'extrapolation_flag': extrapolation_flag,
        'distance_to_nearest_hole_m': distance_to_nearest_hole_m,
        'distance_to_nearest_hole_available': bool(distance_available),
        'distance_to_nearest_hole_semantics': (
            '3d_euclidean_to_nearest_hole_vertical_interval_m'),
        'classification_observation_mask': classification_observation_mask,
        'label_mask': label_mask,
        'classification_eval_mask': classification_eval_mask,
        'reliable_negative_mask': reliable_negative_mask,
        'target_unknown_mask': target_unknown_mask,
        'classification_mask_semantics_version': 'classification_observation_v1',
        'classification_mask_counts': {
            'observed_positive': int((classification_observation_mask & (target_raw > 0)).sum()),
            'reliable_negative': int(reliable_negative_mask.sum()),
            'unknown_in_support': int(target_unknown_mask.sum()),
            'inference_support': int(inference_support_mask.sum()),
            'label_count': int(label_mask.sum()),
            'classification_eval_count': int(classification_eval_mask.sum()),
        },
        'lith_evidence_mask': lith_evidence_mask,
        'lith_evidence_source': ('raw_classified_sample_voxels'
                                 if lith_evidence_mask.any() else 'unavailable'),
        'thickness_binned': thick_binned,
        'thickness_eval': thickness_eval,
        'target_raw': target_raw,
        'target_raw_any_overlap': target_raw,
        'target_raw_fractional': target_raw_fractional,
        'target_raw_conflict': target_raw_conflict,
        'target_semantics_version': 'any_overlap_half_open_v1',
        'target_train': target_grid,
        'target_grid_semantics': 'train_physical_dilation',
        'target_dilation_radius_m': (tuple(2.0 * np.asarray((dx, dy, dz)))
                                     if target_dilation_radius_m is None
                                     else target_dilation_radius_m),
        'target_dilation_size_zyx': target_dilation_size,
        'target_dilation_kernel': 'box_zyx',
        'target_dilation_source': ('legacy_spacing_relative'
                                   if target_dilation_radius_m is None
                                   else 'explicit_physical_m'),
        'bandwidth_m': (xy_bandwidth, z_bandwidth),
        'bandwidth_sigma_zyx': (sig_z, sig_y, sig_x),
        'bandwidth_source': bandwidth_source,
        'thickness_source': 'all_segments_prediction_safe',
        'requested_feature_columns': requested_feature_columns,
        'effective_feature_columns': list(feature_columns),

        # ═══ v0.6.2: 通道分组元信息 ═══
        'core_channel_names': core_channel_names,
        'derived_channel_names': derived_channel_names,
        'thickness_channel_names': thickness_channel_names,
        'lith_thick_channel_names': lith_thick_channel_names,
        'all_channel_names': all_channel_names,

        'channel_slices': {
            'core': core_slice,
            'derived': derived_slice,
            'thickness': thickness_slice,
            'lith_thick': lith_thick_slice,
        },

        'name_to_idx': name_to_idx,
        'idx_to_name': idx_to_name,

        # 厚度块位置 (便捷访问)
        'thickness_channel_idx': thickness_slice.start,
        'thickness_channel_slice': thickness_slice,
        'n_thickness_channels': n_thick_channels,
        'lith_thick_channel_idx': lith_thick_slice.start,
        'lith_thick_channel_slice': lith_thick_slice,
        'n_lith_thick_channels': n_lith_thick_channels,
        'channel_order_version': CHANNEL_ORDER_VERSION,
    }
    if geo_features.shape[0] != len(all_channel_names):
        raise RuntimeError(
            f"体素通道数与元数据不一致: {geo_features.shape[0]} vs {len(all_channel_names)}")
    if not (geo_features.shape[1:] == target_grid.shape == valid_mask.shape):
        raise RuntimeError(
            f"体素空间形状不一致: geo={geo_features.shape[1:]} "
            f"target={target_grid.shape} valid_mask={valid_mask.shape}")
    print(f"  通道切片: core={core_slice}, derived={derived_slice}, "
          f"thickness={thickness_slice}, lith_thick={lith_thick_slice}")

    # ═══════════════════════════════════════════════════════════════════
    # v0.8.0: 三层厚度守恒元信息 — 供 ThreeLayerConservation 使用
    #  使用 padded 坐标 (x_coords_ext, y_coords_ext), 与 proportion_head
    #  输出的 (H_pad, W_pad) 保持一致
    # ═══════════════════════════════════════════════════════════════════
    interval_columns_available = (
        'hole_id' in df.columns
        and (
            {'depth_from', 'depth_to'}.issubset(df.columns)
            or {'seg_from', 'seg_to'}.issubset(df.columns)
        )
    )
    if interval_columns_available:
        conservation_meta = _build_conservation_meta(
            df, x_coords_ext, y_coords_ext,
            geo_features.shape[1:], voxel_meta,
            lithology_keys=['mudstone', 'siltstone', 'sandstone'])
        voxel_meta['conservation_meta'] = conservation_meta
    else:
        # Point-sampled tabular data has no physical interval thickness ledger.
        # Do not publish an empty conservation object: the training pipeline
        # would otherwise enter the conservation branch with no hole totals.
        voxel_meta['conservation_meta_status'] = (
            'unavailable_no_interval_columns')

    n_pos = int(np.count_nonzero(target_grid > 0))
    n_tot = int(np.prod(target_grid.shape))
    voxel_meta['classification_mask_counts'].update({
        'dilated_sampling_candidates': n_pos,
        'padded_grid_voxels': n_tot,
    })
    observed_positive = voxel_meta['classification_mask_counts']['observed_positive']
    observed_count = voxel_meta['classification_mask_counts']['label_count']
    print(f"  体素网格: C={geo_features.shape[0]} "
          f"D={geo_features.shape[1]} H={geo_features.shape[2]} W={geo_features.shape[3]}")
    print(f"  空间: X[{x_min:.0f},{x_max:.0f}] Y[{y_min:.0f},{y_max:.0f}] Z[{z_min:.1f},{z_max:.1f}]")
    print(f"  体素 {voxel_size}m  带宽 XY={xy_bandwidth:.0f} Z={z_bandwidth:.0f}  "
          f"膨胀候选体素(仅采样/预检)={n_pos}/{n_tot} ({100*n_pos/max(n_tot,1):.2f}%)")
    print(f"  实测正样本/实测分类体素={observed_positive}/{observed_count} "
          f"({100*observed_positive/max(observed_count,1):.2f}%; 未观测体素不计负样本)")
    print(f"  钻孔有效掩膜: {n_valid}/{n_raw_total} ({100*n_valid/max(n_raw_total,1):.1f}%) "
          f"(填充后: {int(valid_mask.sum())}/{n_tot})")

    return geo_features, target_grid, voxel_meta


# ==============================================================================
# v0.8.3: 直接从岩性段构建体素 — 绕过采样, 段跨度填满全部体素
# ==============================================================================


def _build_interval_voxel_overlap_table(
        frame, *, x_index, y_index, z_low, z_high, grid_origin_z,
        dz, nz, target_values, lithology_values=None, nx=None, ny=None,
        area_col='mining_area', hole_col='hole_id',
        source_id_col='source_interval_id', epsilon=None):
    """Map source intervals to actual vertical voxel overlaps once.

    Every retained record represents one half-open interval/voxel intersection.
    Its ``overlap_m`` is physical length, never the whole source-interval
    thickness.  This is the single source of truth for all interval thickness
    features and mineralized-thickness supervision.
    """
    epsilon = max(float(dz) * 1e-9, 1e-9) if epsilon is None else float(epsilon)
    work = frame.reset_index(drop=False).rename(columns={'index': '_source_index'}).copy()
    n_rows = len(work)
    if n_rows == 0:
        empty = pd.DataFrame(columns=[
            'source_row', 'source_interval_id', 'hole_key', 'iz', 'iy', 'ix',
            'overlap_m', 'mineralized', 'target_observed', 'lithology', 'qc_status'])
        return empty, {'source_rows': 0, 'retained_intervals': 0,
                       'duplicate_intervals': 0, 'overlap_conflict_intervals': 0,
                       'overlap_records': 0,
                       'valid_overlap_records': 0,
                       'aggregation_rule': 'half_open_interval_voxel_overlap_v1',
                       'intervals_conservation_checked': 0,
                       'interval_overlap_sum_m': 0.0,
                       'source_clipped_thickness_sum_m': 0.0,
                       'interval_conservation_max_error_m': 0.0}

    has_source_ids = source_id_col in work.columns
    source_ids = (work[source_id_col].to_numpy()
                  if has_source_ids else np.arange(n_rows, dtype=object))
    areas = (work[area_col].to_numpy() if area_col in work.columns
             else np.full(n_rows, None, dtype=object))
    holes = work[hole_col].to_numpy() if hole_col in work.columns else np.arange(n_rows)
    hole_keys = [
        (int(area), str(hole).strip().casefold()) if pd.notna(area)
        else (None, str(hole).strip().casefold())
        for area, hole in zip(areas, holes)
    ]
    lithology_values = (np.asarray(lithology_values, dtype=object)
                        if lithology_values is not None
                        else np.full(n_rows, None, dtype=object))
    target_values = pd.to_numeric(
        pd.Series(target_values), errors='coerce').to_numpy(float)
    if len(target_values) != n_rows:
        raise ValueError('target_values length must match interval rows')
    x_index = np.asarray(x_index, dtype=np.int64)
    y_index = np.asarray(y_index, dtype=np.int64)
    z_low = np.asarray(z_low, dtype=float)
    z_high = np.asarray(z_high, dtype=float)

    # Identical interval rows are duplicated source observations, not extra
    # physical thickness. Keep their first occurrence deterministically.
    duplicate_mask = np.zeros(n_rows, dtype=bool)
    seen = set()
    for index in range(n_rows):
        source_id = source_ids[index]
        if has_source_ids and pd.notna(source_id) and str(source_id).strip():
            # IDs identify a source interval only within its physical bounds;
            # malformed exports sometimes reuse an ID for distinct intervals.
            # Keep those rows separate so one cannot erase the other.
            key = (hole_keys[index], 'source_id', str(source_id).strip(),
                   round(float(z_low[index]), 9), round(float(z_high[index]), 9))
        else:
            key = (hole_keys[index], 'bounds', round(float(z_low[index]), 9),
                   round(float(z_high[index]), 9))
        if key in seen:
            duplicate_mask[index] = True
        else:
            seen.add(key)

    # Distinct overlapping intervals in the same hole make physical thickness
    # ambiguous. Quarantine them from thickness targets instead of double count.
    conflict_mask = np.zeros(n_rows, dtype=bool)
    by_hole = {}
    for index, key in enumerate(hole_keys):
        if duplicate_mask[index] or not (np.isfinite(z_low[index]) and np.isfinite(z_high[index])):
            continue
        by_hole.setdefault(key, []).append(index)
    for indices in by_hole.values():
        ordered = sorted(indices, key=lambda idx: (z_low[idx], z_high[idx], idx))
        active = []
        for index in ordered:
            active = [other for other in active if z_high[other] > z_low[index] + epsilon]
            for other in active:
                if min(z_high[index], z_high[other]) - max(z_low[index], z_low[other]) > epsilon:
                    conflict_mask[index] = True
                    conflict_mask[other] = True
            active.append(index)

    records = []
    grid_low = float(grid_origin_z)
    grid_high = grid_low + int(nz) * float(dz)
    for index in range(n_rows):
        if (x_index[index] < 0 or y_index[index] < 0 or
                (nx is not None and x_index[index] >= int(nx)) or
                (ny is not None and y_index[index] >= int(ny))):
            continue
        low = max(float(z_low[index]), grid_low)
        high = min(float(z_high[index]), grid_high)
        if not (np.isfinite(low) and np.isfinite(high)) or high - low <= epsilon:
            continue
        if duplicate_mask[index]:
            qc_status = 'duplicate_interval'
        elif conflict_mask[index]:
            qc_status = 'interval_overlap_conflict'
        else:
            qc_status = 'valid'
        iz_start = max(0, int(np.floor((low - grid_low) / dz)))
        iz_stop = min(int(nz) - 1, int(np.ceil((high - grid_low) / dz) - 1))
        for iz in range(iz_start, iz_stop + 1):
            voxel_low = grid_low + iz * float(dz)
            voxel_high = voxel_low + float(dz)
            overlap = min(high, voxel_high) - max(low, voxel_low)
            if overlap <= epsilon:
                continue
            records.append({
                'source_row': int(index),
                'source_interval_id': source_ids[index],
                'hole_key': hole_keys[index],
                'iz': int(iz), 'iy': int(y_index[index]), 'ix': int(x_index[index]),
                'overlap_m': float(overlap),
                'mineralized': bool(np.isfinite(target_values[index]) and
                                   target_values[index] > 0),
                'target_observed': bool(np.isfinite(target_values[index])),
                'truth_conflict': bool(frame.iloc[index].get('truth_conflict', False))
                    if pd.notna(frame.iloc[index].get('truth_conflict', False)) else False,
                'truth_source_mask': int(frame.iloc[index].get('truth_source_mask', 0))
                    if pd.notna(frame.iloc[index].get('truth_source_mask', 0)) else 0,
                'truth_positive_source_mask': int(frame.iloc[index].get('truth_positive_source_mask', 0))
                    if pd.notna(frame.iloc[index].get('truth_positive_source_mask', 0)) else 0,
                'truth_negative_source_mask': int(frame.iloc[index].get('truth_negative_source_mask', 0))
                    if pd.notna(frame.iloc[index].get('truth_negative_source_mask', 0)) else 0,
                'lithology': lithology_values[index],
                'qc_status': qc_status,
            })
    table = pd.DataFrame.from_records(records)
    retained = (~duplicate_mask & ~conflict_mask &
                np.isfinite(z_low) & np.isfinite(z_high))
    expected = np.zeros(n_rows, dtype=np.float64)
    expected[retained] = np.maximum(
        0.0, np.minimum(z_high[retained], grid_high) -
        np.maximum(z_low[retained], grid_low))
    actual = np.zeros(n_rows, dtype=np.float64)
    if not table.empty:
        valid_table = table[table['qc_status'].astype(str).eq('valid')]
        actual_series = valid_table.groupby('source_row')['overlap_m'].sum()
        for source_row, value in actual_series.items():
            actual[int(source_row)] = float(value)
    errors = np.abs(actual[retained] - expected[retained])
    return table, {
        'source_rows': int(n_rows),
        'retained_intervals': int(n_rows - duplicate_mask.sum() - conflict_mask.sum()),
        'duplicate_intervals': int(duplicate_mask.sum()),
        'overlap_conflict_intervals': int(conflict_mask.sum()),
        'overlap_records': int(len(table)),
        'valid_overlap_records': int(
            table['qc_status'].astype(str).eq('valid').sum())
            if not table.empty else 0,
        'aggregation_rule': 'half_open_interval_voxel_overlap_v1',
        'intervals_conservation_checked': int(retained.sum()),
        'interval_overlap_sum_m': float(actual[retained].sum()),
        'source_clipped_thickness_sum_m': float(expected[retained].sum()),
        'interval_conservation_max_error_m': float(errors.max()) if errors.size else 0.0,
    }
def _aggregate_interval_voxel_overlaps(overlaps, frame, feature_columns,
                                        lithology_keys, shape, dz):
    """Aggregate the overlap ledger without summing thickness across holes."""
    nz, ny, nx = map(int, shape)
    def empty_float():
        return np.zeros((nz, ny, nx), dtype=np.float32)
    if overlaps is None or overlaps.empty:
        return {
            'feature_grids': {column: empty_float() for column in feature_columns},
            'all_overlap_m': empty_float(),
            'mineralized_overlap_m': empty_float(),
            'mineralized_fraction': empty_float(),
            'observation_mask': np.zeros((nz, ny, nx), dtype=bool),
            'classification_observation_mask': np.zeros((nz, ny, nx), dtype=bool),
            'reliable_negative_mask': np.zeros((nz, ny, nx), dtype=bool),
            'thickness_observation_mask': np.zeros((nz, ny, nx), dtype=bool),
            'multi_hole_conflict_mask': np.zeros((nz, ny, nx), dtype=bool),
            'interval_conflict_mask': np.zeros((nz, ny, nx), dtype=bool),
            'truth_conflict_mask': np.zeros((nz, ny, nx), dtype=bool),
            'truth_source_mask': np.zeros((nz, ny, nx), dtype=np.uint8),
            'truth_positive_source_mask': np.zeros((nz, ny, nx), dtype=np.uint8),
            'truth_negative_source_mask': np.zeros((nz, ny, nx), dtype=np.uint8),
            'lithology_overlap_m': {key: empty_float() for key in lithology_keys},
            'source_observation_count': np.zeros((nz, ny, nx), dtype=np.int16),
            'observation_hole_index': np.full((nz, ny, nx), -1, dtype=np.int32),
            'observation_hole_keys': [],
        }

    ledger = overlaps.copy()
    for column in ('truth_source_mask', 'truth_positive_source_mask',
                   'truth_negative_source_mask'):
        if column not in ledger.columns:
            ledger[column] = 0
    interval_conflict_mask = np.zeros((nz, ny, nx), dtype=bool)
    if 'qc_status' in ledger.columns:
        qc_status = ledger['qc_status'].astype(str)
        # Duplicate source rows do not add physical evidence, but they also do
        # not make an otherwise valid observation ambiguous.  Only distinct
        # same-hole overlap conflicts (and future invalid QC states) quarantine
        # the cell from classification supervision.
        invalid_records = ledger[~qc_status.isin(
            ['valid', 'duplicate_interval'])]
        for row in invalid_records.itertuples(index=False):
            if (0 <= int(row.iz) < nz and 0 <= int(row.iy) < ny and
                    0 <= int(row.ix) < nx):
                interval_conflict_mask[int(row.iz), int(row.iy), int(row.ix)] = True
        ledger = ledger[qc_status.eq('valid')].copy()
    if 'target_observed' not in ledger.columns:
        ledger['target_observed'] = True
    # Aggregate physically compatible source intervals within each hole/cell.
    per_hole = ledger.groupby(['hole_key', 'iz', 'iy', 'ix'], sort=False).agg(
        all_overlap_m=('overlap_m', 'sum'),
        mineralized_overlap_m=('overlap_m', lambda value: float(value[
            ledger.loc[value.index, 'mineralized'].to_numpy(bool)].sum())),
        source_observation_count=('source_interval_id', 'nunique'),
        target_observed=('target_observed', 'all'),
        truth_conflict=('truth_conflict', 'any'),
        truth_source_mask=('truth_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
        truth_positive_source_mask=('truth_positive_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
        truth_negative_source_mask=('truth_negative_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
    ).reset_index()
    per_hole['all_overlap_m'] = per_hole['all_overlap_m'].clip(0.0, float(dz))
    per_hole['mineralized_overlap_m'] = per_hole[
        'mineralized_overlap_m'].clip(0.0, float(dz))

    hole_keys = list(per_hole['hole_key'].drop_duplicates())
    hole_key_index = {key: index for index, key in enumerate(hole_keys)}
    observation_hole_index = np.full((nz, ny, nx), -1, dtype=np.int32)
    single_hole_cells = per_hole.groupby(['iz', 'iy', 'ix'], sort=False).agg(
        n_holes=('hole_key', 'nunique'),
        hole_key=('hole_key', 'first')).reset_index()
    for row in single_hole_cells.itertuples(index=False):
        if int(row.n_holes) == 1:
            observation_hole_index[row.iz, row.iy, row.ix] = hole_key_index[
                row.hole_key]

    cell = per_hole.groupby(['iz', 'iy', 'ix'], sort=False).agg(
        all_overlap_m=('all_overlap_m', 'mean'),
        mineralized_overlap_m=('mineralized_overlap_m', 'mean'),
        source_observation_count=('source_observation_count', 'sum'),
        n_hole_observations=('hole_key', 'nunique'),
        target_observed=('target_observed', 'all'),
        truth_conflict=('truth_conflict', 'any'),
        truth_source_mask=('truth_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
        truth_positive_source_mask=('truth_positive_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
        truth_negative_source_mask=('truth_negative_source_mask', lambda values: int(np.bitwise_or.reduce(values.astype(np.uint8)))),
    ).reset_index()
    multi_hole = cell['n_hole_observations'].to_numpy() > 1

    all_overlap = empty_float()
    mineralized_overlap = empty_float()
    observation_mask = np.zeros((nz, ny, nx), dtype=bool)
    regression_mask = np.zeros((nz, ny, nx), dtype=bool)
    conflict_mask = np.zeros((nz, ny, nx), dtype=bool)
    truth_conflict_mask = np.zeros((nz, ny, nx), dtype=bool)
    target_observed_mask = np.zeros((nz, ny, nx), dtype=bool)
    obs_count = np.zeros((nz, ny, nx), dtype=np.int16)
    truth_source_mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    truth_positive_source_mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    truth_negative_source_mask = np.zeros((nz, ny, nx), dtype=np.uint8)
    for row, is_multi in zip(cell.itertuples(index=False), multi_hole):
        all_overlap[row.iz, row.iy, row.ix] = float(row.all_overlap_m)
        mineralized_overlap[row.iz, row.iy, row.ix] = float(row.mineralized_overlap_m)
        observation_mask[row.iz, row.iy, row.ix] = True
        regression_mask[row.iz, row.iy, row.ix] = (
            bool(row.target_observed) and
            not bool(is_multi) and
            not interval_conflict_mask[row.iz, row.iy, row.ix])
        conflict_mask[row.iz, row.iy, row.ix] = bool(is_multi)
        if bool(getattr(row, 'truth_conflict', False)):
            truth_conflict_mask[row.iz, row.iy, row.ix] = True
        truth_source_mask[row.iz, row.iy, row.ix] = int(row.truth_source_mask)
        truth_positive_source_mask[row.iz, row.iy, row.ix] = int(row.truth_positive_source_mask)
        truth_negative_source_mask[row.iz, row.iy, row.ix] = int(row.truth_negative_source_mask)
        target_observed_mask[row.iz, row.iy, row.ix] = bool(row.target_observed)
        obs_count[row.iz, row.iy, row.ix] = min(int(row.source_observation_count), np.iinfo(np.int16).max)

    feature_grids = {column: empty_float() for column in feature_columns}
    source_values = frame.reset_index(drop=True)
    for column in feature_columns:
        if column not in source_values.columns:
            continue
        values = pd.to_numeric(source_values[column], errors='coerce').to_numpy(float)
        weighted = ledger[['iz', 'iy', 'ix', 'source_row', 'overlap_m']].copy()
        weighted['value'] = values[weighted['source_row'].to_numpy(int)]
        weighted = weighted[np.isfinite(weighted['value'])]
        if weighted.empty:
            continue
        grouped = weighted.groupby(['iz', 'iy', 'ix'], sort=False).apply(
            lambda group: np.average(group['value'], weights=group['overlap_m']),
            include_groups=False)
        for (iz, iy, ix), value in grouped.items():
            feature_grids[column][int(iz), int(iy), int(ix)] = float(value)

    lithology_overlap = {key: empty_float() for key in lithology_keys}
    for key in lithology_keys:
        subset = ledger[ledger['lithology'].astype(str).eq(str(key))]
        if subset.empty:
            continue
        per_hole_lith = subset.groupby(['hole_key', 'iz', 'iy', 'ix'], sort=False)[
            'overlap_m'].sum().clip(0.0, float(dz)).reset_index()
        average = per_hole_lith.groupby(['iz', 'iy', 'ix'], sort=False)[
            'overlap_m'].mean()
        for (iz, iy, ix), value in average.items():
            lithology_overlap[key][int(iz), int(iy), int(ix)] = float(value)

    # Conflicting real sources remain classification evidence.  The conflict
    # masks are audit/provenance fields, not a reason to silently drop a true
    # positive.  Thickness regression keeps its stricter ambiguity quarantine.
    classification_observation = observation_mask & target_observed_mask
    reliable_negative = classification_observation & (mineralized_overlap == 0)

    classification_records = overlaps.copy()
    if 'qc_status' in classification_records:
        classification_records = classification_records[
            ~classification_records.qc_status.eq('duplicate_interval')]
    if 'target_observed' in classification_records:
        classification_records = classification_records[classification_records.target_observed.astype(bool)]
    for record in classification_records.itertuples(index=False):
        location = (int(record.iz), int(record.iy), int(record.ix))
        classification_observation[location] = True
        if bool(record.mineralized):
            mineralized_overlap[location] = max(
                mineralized_overlap[location], min(float(record.overlap_m), float(dz)))
    reliable_negative = classification_observation & (mineralized_overlap == 0)

    return {
        'feature_grids': feature_grids,
        'all_overlap_m': all_overlap,
        'mineralized_overlap_m': mineralized_overlap,
        'mineralized_fraction': np.clip(mineralized_overlap / float(dz), 0.0, 1.0),
        'observation_mask': observation_mask,
        'classification_observation_mask': classification_observation,
        'reliable_negative_mask': reliable_negative,
        'thickness_observation_mask': regression_mask,
        'multi_hole_conflict_mask': conflict_mask,
        'interval_conflict_mask': interval_conflict_mask,
        'truth_conflict_mask': truth_conflict_mask,
        'truth_source_mask': truth_source_mask,
        'truth_positive_source_mask': truth_positive_source_mask,
        'truth_negative_source_mask': truth_negative_source_mask,
        'lithology_overlap_m': lithology_overlap,
        'source_observation_count': obs_count,
        'observation_hole_index': observation_hole_index,
        'observation_hole_keys': [str(key) for key in hole_keys],
    }


def build_voxel_from_intervals(interval_df, feature_columns,
                               target_column='mineralized',
                               spatial_columns=('x', 'y'),
                               depth_from_col='depth_from',
                               depth_to_col='depth_to',
                               voxel_size=(50, 50, 35),
                               xy_bandwidth=None, z_bandwidth=None,
                               pad_to=4,
                               x_range=None, y_range=None, z_range=None,
                               thickness_quantiles=None,
                               hole_reference_df=None,
                               target_dilation_radius_m=None):
    """
    直接从岩性段数据构建 3D 体素特征网格 — 无需采样步骤 (v0.9.0 增强版)。

    每个岩性段只按其与 Z 体素的实际重叠长度聚合；跨越多个体素时
    不重复写入整段厚度。厚度监督同时保留 any-overlap、fraction 和米制 overlap。

    与 build_voxel_from_tabular (需要采样点) 的区别:
      - 输入: 原始段数据 (~2000-5000 行) vs 采样点 (~100,000+ 行)
      - 映射: 段跨度填满 vs 单点映射
      - 效率: 行数少 20-50×, 但每段操作多个体素

    v0.9.0: 现在输出完整的 voxel_meta (channel_slices, name_to_idx,
      conservation_meta, lith_thick channels 等), 与 build_voxel_from_tabular
      完全兼容, 可直接传入 VoxelPredictionPipeline._train_on_grid()。

    参数:
      interval_df: DataFrame — 原始岩性段 (每行一段)
        必须含: x, y, depth_from, depth_to, hole_id
        可选: elevation, rock_type, color, grain_size, mining_area, gone
      feature_columns: 特征列名列表 (数值列, 含 one-hot 编码的岩性/颜色等)
      target_column: 矿化标签列 (默认 'mineralized')
      spatial_columns: XY 坐标列 (默认 'x', 'y')
      depth_from_col, depth_to_col: 深度列名
      voxel_size: (dx, dy, dz) 米
      xy_bandwidth, z_bandwidth: 高斯平滑带宽 (None=auto)
      pad_to: encoder 下采样兼容的填充倍数
      x_range, y_range: 可选成图范围

    返回:
      geo_features: (C, D, H, W) float32
      target_grid: (D, H, W) float32
      voxel_meta: dict (完整, 与 build_voxel_from_tabular 兼容)
    """
    bandwidth_source = 'explicit_physical_m'
    if xy_bandwidth is None:
        xy_bandwidth = voxel_size[0] * 3.0
        bandwidth_source = 'legacy_auto_spacing_relative'
        print('  [WARN] xy_bandwidth=None 使用 legacy 3×dx；正式管道应传显式米制带宽')
    if z_bandwidth is None:
        z_bandwidth = voxel_size[2] * 2.0
        bandwidth_source = 'legacy_auto_spacing_relative'
        print('  [WARN] z_bandwidth=None 使用 legacy 2×dz；正式管道应传显式米制带宽')
    xy_bandwidth = float(xy_bandwidth)
    z_bandwidth = float(z_bandwidth)
    if (not np.isfinite(xy_bandwidth) or not np.isfinite(z_bandwidth)
            or xy_bandwidth <= 0 or z_bandwidth <= 0):
        raise ValueError(f'平滑带宽必须为正有限米制值: {(xy_bandwidth, z_bandwidth)}')

    df = interval_df.copy()
    requested_feature_columns = list(feature_columns)
    feature_columns = _prediction_safe_feature_columns(
        requested_feature_columns, target_column)

    # ── 岩性解析: 若尚无 color/grain_size, 从 rock_type 解析 ──
    if 'rock_type' in df.columns and ('color' not in df.columns or 'grain_size' not in df.columns):
        from .data_utils import parse_rock_types
        df = parse_rock_types(df)

    # ── 坐标列适配: 优先使用显式绝对高程段中心 ──
    x_col, y_col = spatial_columns[:2]
    if 'z_center_absolute' in df.columns:
        z_col = 'z_center_absolute'
    elif 'z_absolute' in df.columns:
        z_col = 'z_absolute'
    elif 'z' in df.columns:
        z_col = 'z'
    else:
        if 'elevation' in df.columns:
            elev = pd.to_numeric(df['elevation'], errors='coerce')
            df['_z'] = elev - (pd.to_numeric(df[depth_from_col], errors='coerce') +
                               pd.to_numeric(df[depth_to_col], errors='coerce')) / 2.0
        else:
            df['_z'] = -((pd.to_numeric(df[depth_from_col], errors='coerce') +
                          pd.to_numeric(df[depth_to_col], errors='coerce')) / 2.0)
        z_col = '_z'

    # ── 范围 ──
    x_min = x_range[0] if x_range else df[x_col].min()
    x_max = x_range[1] if x_range else df[x_col].max()
    y_min = y_range[0] if y_range else df[y_col].min()
    y_max = y_range[1] if y_range else df[y_col].max()
    z_min = z_range[0] if z_range is not None else df[z_col].min()
    z_max = z_range[1] if z_range is not None else df[z_col].max()
    if z_range is None and 'z_top_absolute' in df.columns and 'z_bottom_absolute' in df.columns:
        z_min = min(z_min, df[['z_top_absolute', 'z_bottom_absolute']].min().min())
        z_max = max(z_max, df[['z_top_absolute', 'z_bottom_absolute']].max().max())
    elif z_range is None and 'elevation' in df.columns:
        z_top_tmp = pd.to_numeric(df['elevation'], errors='coerce') - pd.to_numeric(df[depth_from_col], errors='coerce')
        z_bottom_tmp = pd.to_numeric(df['elevation'], errors='coerce') - pd.to_numeric(df[depth_to_col], errors='coerce')
        z_min = min(z_min, np.nanmin([z_top_tmp.min(), z_bottom_tmp.min()]))
        z_max = max(z_max, np.nanmax([z_top_tmp.max(), z_bottom_tmp.max()]))

    dx, dy, dz = voxel_size
    x_range_vox = (x_min - dx, x_max + dx)
    y_range_vox = (y_min - dy, y_max + dy)
    z_range_vox = (z_min - dz, z_max + dz)
    reference_elevation = _infer_reference_elevation_from_df(df)
    generated_mode = None
    if z_col == '_z':
        generated_mode = ('absolute_elevation' if 'elevation' in df.columns
                          else 'negative_depth')
    z_axis_mode = _infer_vertical_axis_mode(df, z_col, generated_mode)

    from .voxel_interp import build_voxel_grid
    _, grid_shape, meta = build_voxel_grid(
        x_range_vox, y_range_vox, z_range_vox, voxel_size)
    nz, ny, nx = grid_shape
    origin = meta['origin']

    from scipy.ndimage import gaussian_filter
    sig_x = xy_bandwidth / dx
    sig_y = xy_bandwidth / dy
    sig_z = z_bandwidth / dz

    if thickness_quantiles is None:
        print(f"  体素网格 (段直接 v0.9.0): {nx}×{ny}×{nz}, "
              f"dx={dx:g} dy={dy:g} dz={dz:g}, "
              f"输入段数={len(df)}")
    else:
        vprint(f"  split 网格: segments={len(df)} grid={nx}×{ny}×{nz}")

    # ── 预处理: 数值特征列 ──
    feat_arrays = {}
    for col in feature_columns:
        if col in df.columns:
            feat_arrays[col] = df[col].values.astype(np.float64)
        else:
            # 列不存在 → 填零
            feat_arrays[col] = np.zeros(len(df), dtype=np.float64)
    n_features = len(feature_columns)

    # ── 预计算体素索引: XY 用段位置, Z 直接使用段顶/段底绝对高程范围 ──
    ix_all = np.floor((df[x_col].values - origin[0]) / dx).astype(np.int32)
    iy_all = np.floor((df[y_col].values - origin[1]) / dy).astype(np.int32)
    z_center_vals = pd.to_numeric(df[z_col], errors='coerce').values.astype(np.float64)
    if 'z_top_absolute' in df.columns and 'z_bottom_absolute' in df.columns:
        z_top_vals = pd.to_numeric(df['z_top_absolute'], errors='coerce').values.astype(np.float64)
        z_bottom_vals = pd.to_numeric(df['z_bottom_absolute'], errors='coerce').values.astype(np.float64)
    elif 'elevation' in df.columns:
        elev_vals = pd.to_numeric(df['elevation'], errors='coerce').values.astype(np.float64)
        z_top_vals = elev_vals - pd.to_numeric(df[depth_from_col], errors='coerce').values.astype(np.float64)
        z_bottom_vals = elev_vals - pd.to_numeric(df[depth_to_col], errors='coerce').values.astype(np.float64)
    else:
        seg_thickness = (pd.to_numeric(df[depth_to_col], errors='coerce') -
                         pd.to_numeric(df[depth_from_col], errors='coerce')).abs().values.astype(np.float64)
        z_top_vals = z_center_vals + seg_thickness / 2.0
        z_bottom_vals = z_center_vals - seg_thickness / 2.0
    z_low_vals = np.minimum(z_top_vals, z_bottom_vals)
    z_high_vals = np.maximum(z_top_vals, z_bottom_vals)
    iz_from_unclipped = np.floor(
        (z_low_vals - origin[2]) / dz).astype(np.int32)
    iz_to_exclusive_unclipped = np.ceil(
        (z_high_vals - origin[2]) / dz).astype(np.int32)
    iz_from_all = iz_from_unclipped.copy()
    iz_to_all = iz_to_exclusive_unclipped - 1
    iz_mid_all = np.floor((z_center_vals - origin[2]) / dz).astype(np.int32)
    thin_or_empty = iz_from_all > iz_to_all
    if np.any(thin_or_empty):
        iz_from_all[thin_or_empty] = iz_mid_all[thin_or_empty]
        iz_to_all[thin_or_empty] = iz_mid_all[thin_or_empty]
    iz_from_all = np.clip(iz_from_all, 0, nz - 1)
    iz_to_all = np.clip(iz_to_all, 0, nz - 1)

    xy_valid = (ix_all >= 0) & (ix_all < nx) & (iy_all >= 0) & (iy_all < ny)

    # Single physical ledger shared by feature thickness and supervision.
    from .thickness_conservation import classify_lithology_grain
    lithology_values = (df['grain_size'].apply(classify_lithology_grain).to_numpy(object)
                        if 'grain_size' in df.columns
                        else np.full(len(df), None, dtype=object))
    target_col_data = (df[target_column].to_numpy(float)
                       if target_column in df.columns else np.zeros(len(df)))
    overlap_table, overlap_diagnostics = _build_interval_voxel_overlap_table(
        df, x_index=ix_all, y_index=iy_all, z_low=z_low_vals,
        z_high=z_high_vals, grid_origin_z=origin[2], dz=dz, nz=nz,
        nx=nx, ny=ny, target_values=target_col_data, lithology_values=lithology_values,
        source_id_col='source_interval_id' if 'source_interval_id' in df.columns
        else '_missing_source_interval_id')
    overlap_agg = _aggregate_interval_voxel_overlaps(
        overlap_table, df, feature_columns, ['mudstone', 'siltstone', 'sandstone'],
        (nz, ny, nx), dz)
    if thickness_quantiles is None:
        print(f"  区间-体素 overlap: records={overlap_diagnostics['overlap_records']} "
              f"duplicates={overlap_diagnostics['duplicate_intervals']} "
              f"conflicts={overlap_diagnostics['overlap_conflict_intervals']}")

    # ── 核心特征通道：按实际 overlap 长度加权，不重复整段厚度 ──
    geo_features = np.zeros((n_features, nz, ny, nx), dtype=np.float32)
    for ci, col in enumerate(feature_columns):
        grid = overlap_agg['feature_grids'][col]
        geo_features[ci] = gaussian_filter(
            grid, sigma=(sig_z, sig_y, sig_x)).astype(np.float32)

    # ── 原始矿化标签：保留 any-overlap 和 fractional occupancy ──
    target_raw_fractional = overlap_agg['mineralized_fraction'].astype(np.float32)
    target_raw = (target_raw_fractional > 0).astype(np.float32)
    target_raw_conflict = (
        overlap_agg['multi_hole_conflict_mask'] |
        overlap_agg['interval_conflict_mask'] |
        overlap_agg.get('truth_conflict_mask', False))
    classification_observation_mask = overlap_agg[
        'classification_observation_mask']
    reliable_negative_mask = overlap_agg['reliable_negative_mask']

    # ── 独立 redox 二分类监督：原始区间落格，不平滑、不扩张 ──
    redox_target_grid = np.zeros((nz, ny, nx), dtype=np.int8)
    redox_observed_mask = np.zeros((nz, ny, nx), dtype=bool)
    redox_conflict_mask = np.zeros((nz, ny, nx), dtype=bool)
    redox_source_grid = np.zeros((nz, ny, nx), dtype=np.uint8)
    redox_hole_code_grid = np.full((nz, ny, nx), -1, dtype=np.int32)
    redox_hole_codebook = {}
    if {'redox_class_target', 'redox_target_mask'}.issubset(df.columns):
        group_cols = (['mining_area', 'hole_id']
                      if 'mining_area' in df.columns else ['hole_id'])
        group_key = group_cols if len(group_cols) > 1 else group_cols[0]
        hole_code_by_index = {}
        for code, (key, group) in enumerate(df.groupby(group_key, sort=False)):
            redox_hole_codebook[int(code)] = str(key)
            for row_index in group.index:
                hole_code_by_index[row_index] = code
        target_values = df['redox_class_target'].to_numpy(dtype=np.int8)
        observed_values = df['redox_target_mask'].to_numpy(dtype=bool)
        conflict_values = df.get(
            'redox_conflict', pd.Series(False, index=df.index)).to_numpy(dtype=bool)
        source_values = df.get(
            'redox_source_code', pd.Series(0, index=df.index)).to_numpy(dtype=np.uint8)
        original_indices = list(df.index)
        for pos in range(len(df)):
            iz_start = max(int(iz_from_unclipped[pos]), 0)
            iz_stop = min(int(iz_to_exclusive_unclipped[pos]), nz)
            if not xy_valid[pos] or iz_start >= iz_stop:
                continue
            z_slice = slice(iz_start, iz_stop)
            iy_i, ix_i = iy_all[pos], ix_all[pos]
            existing = redox_observed_mask[z_slice, iy_i, ix_i]
            if observed_values[pos]:
                conflict_here = existing & (
                    redox_target_grid[z_slice, iy_i, ix_i] != target_values[pos])
                redox_conflict_mask[z_slice, iy_i, ix_i] |= conflict_here
                writable = ~existing & ~redox_conflict_mask[z_slice, iy_i, ix_i]
                redox_target_grid[z_slice, iy_i, ix_i][writable] = target_values[pos]
                redox_observed_mask[z_slice, iy_i, ix_i][writable] = True
                redox_source_grid[z_slice, iy_i, ix_i][writable] = source_values[pos]
                redox_hole_code_grid[z_slice, iy_i, ix_i][writable] = hole_code_by_index[
                    original_indices[pos]]
                redox_observed_mask[z_slice, iy_i, ix_i][conflict_here] = False
            if conflict_values[pos]:
                redox_conflict_mask[z_slice, iy_i, ix_i] = True
                redox_observed_mask[z_slice, iy_i, ix_i] = False

    # ═══════════════════════════════════════════════════════════════════
    # 预测安全厚度输入使用全部岩性段；矿化厚度只进入评价 metadata。
    # ═══════════════════════════════════════════════════════════════════
    thick_channels = []
    thickness_channel_names = []
    thick_binned = None
    thickness_eval = None
    if depth_from_col in df.columns and depth_to_col in df.columns:
        all_overlap_m = overlap_agg['all_overlap_m']
        mineralized_thick_acc = overlap_agg['mineralized_overlap_m']
        thick_acc = all_overlap_m.copy()
        thick_log1p = np.log1p(thick_acc).astype(np.float32)
        thick_log1p = gaussian_filter(thick_log1p, sigma=(sig_z, sig_y, sig_x))
        thick_channels.append(thick_log1p)
        thickness_channel_names.append('thick_log1p')

        nonzero_mask = thick_acc > 0
        if thickness_quantiles is not None:
            q33 = float(thickness_quantiles['q33'])
            q66 = float(thickness_quantiles['q66'])
            quantile_source = 'train_reference'
        elif nonzero_mask.any():
            nz_vals = thick_acc[nonzero_mask]
            q33, q66 = np.percentile(nz_vals, 33), np.percentile(nz_vals, 66)
            quantile_source = 'fitted'
        else:
            q33, q66 = 3.0, 10.0
            quantile_source = 'fallback'
        q33, q66, thick_center = _bounded_thickness_centers(q33, q66, dz)
        c_thin, c_mid = np.log1p(q33), np.log1p(q66)
        c_thick = np.log1p(thick_center)
        sigma_t = 0.5
        for c_val, label in [(c_thin, 'thick_thin_soft'),
                             (c_mid, 'thick_mid_soft'),
                             (c_thick, 'thick_thick_soft')]:
            soft_ch = np.exp(-((thick_log1p - c_val) ** 2) /
                             (sigma_t ** 2)).astype(np.float32)
            soft_ch[thick_acc == 0] = 0.0
            thick_channels.append(soft_ch)
            thickness_channel_names.append(label)

        mineralized_log1p = np.log1p(mineralized_thick_acc).astype(np.float32)
        mineralized_log1p = gaussian_filter(
            mineralized_log1p, sigma=(sig_z, sig_y, sig_x))
        thick_binned = np.zeros((nz, ny, nx), dtype=np.int32)
        thick_binned[(mineralized_thick_acc > 0) &
                     (mineralized_thick_acc <= q33)] = 1
        thick_binned[(mineralized_thick_acc > q33) &
                     (mineralized_thick_acc <= q66)] = 2
        thick_binned[mineralized_thick_acc > q66] = 3
        reporting_bin = np.full((nz, ny, nx), -1, dtype=np.int8)
        observed_thickness = overlap_agg['thickness_observation_mask']
        reporting_bin[observed_thickness] = 0
        reporting_bin[observed_thickness & (mineralized_thick_acc > 0) &
                      (mineralized_thick_acc < 2.0)] = 1
        reporting_bin[observed_thickness & (mineralized_thick_acc >= 2.0) &
                      (mineralized_thick_acc < float(dz))] = 2
        reporting_bin[observed_thickness &
                      (mineralized_thick_acc >= float(dz))] = 3
        thin_layer_observed_mask = (observed_thickness &
                                    (mineralized_thick_acc > 0) &
                                    (mineralized_thick_acc < float(dz)))
        thickness_eval = {
            'schema_version': 4,
            'mineralized_thickness_grid': mineralized_thick_acc.astype(np.float32),
            'mineralized_overlap_m': mineralized_thick_acc.astype(np.float32),
            'mineralized_occupancy_fraction': np.clip(
                mineralized_thick_acc / float(dz), 0.0, 1.0).astype(np.float32),
            'mineralized_log1p_grid': mineralized_log1p,
            'thickness_binned': thick_binned,
            'interval_observation_mask': overlap_agg['thickness_observation_mask'],
            'thin_layer_observed_mask': thin_layer_observed_mask,
            'mineralized_thickness_reporting_bin': reporting_bin,
            'mineralized_thickness_reporting_labels': {
                -1: 'unobserved_or_conflict', 0: 'observed_zero',
                1: 'lt_2m', 2: '2m_to_lt_dz', 3: 'gte_dz'},
            'multi_hole_conflict_mask': overlap_agg['multi_hole_conflict_mask'],
            'interval_conflict_mask': overlap_agg['interval_conflict_mask'],
            'source_observation_count': overlap_agg['source_observation_count'],
            'all_segment_overlap_m': all_overlap_m.astype(np.float32),
            'lithology_overlap_m': overlap_agg['lithology_overlap_m'],
            'quantiles': {'q33': float(q33), 'q66': float(q66)},
            'quantile_source': quantile_source,
            'label_conditioned': True,
            'aggregation_rule': 'half_open_interval_voxel_overlap_v1',
            'voxel_dz_m': float(dz),
            'target_semantics': 'fractional_occupancy_and_mineralized_overlap_m',
            'overlap_diagnostics': overlap_diagnostics,
        }
        if thickness_quantiles is None:
            print(f"  全段厚度输入: overlap加权 log1p+3软编码 "
                  f"thin(c={c_thin:.2f}|q33={q33:.1f}m) "
                  f"mid(c={c_mid:.2f}|q66={q66:.1f}m) "
                  f"thick(c={c_thick:.2f}); source={quantile_source}, "
                  f"矿化厚度仅用于回归/评价")
            if np.isclose(q33, q66):
                print("  [WARN] 厚度分位数退化: q33≈q66，thin/mid 输入通道中心重合")

    for ch in thick_channels:
        geo_features = np.concatenate([geo_features, ch[np.newaxis, ...]], axis=0)

    # ═══════════════════════════════════════════════════════════════════
    # v0.9.0: 分岩性厚度通道 — 与 build_voxel_from_tabular 一致
    # ═══════════════════════════════════════════════════════════════════
    lith_thick_channels = []
    lith_thick_channel_names = []
    lith_evidence_mask = np.zeros((nz, ny, nx), dtype=bool)
    if 'grain_size' in df.columns:
        # Evidence is the existence of a valid overlap, not a full dz span.
        lith_evidence_mask = np.zeros((nz, ny, nx), dtype=bool)
        for values in overlap_agg['lithology_overlap_m'].values():
            lith_evidence_mask |= values > 0

        for li, lk in enumerate(['mudstone', 'siltstone', 'sandstone']):
            thick_lith = overlap_agg['lithology_overlap_m'][lk].copy()
            thick_lith = gaussian_filter(
                thick_lith, sigma=(sig_z, sig_y, sig_x))
            # log1p keeps physical overlap lengths while limiting dynamic range.
            thick_lith = np.log1p(np.maximum(thick_lith, 0.0)).astype(np.float32)
            lith_thick_channels.append(thick_lith)
            lith_thick_channel_names.append(f'thick_{lk}')

        if lith_thick_channels:
            for ch in lith_thick_channels:
                geo_features = np.concatenate([geo_features, ch[np.newaxis, ...]], axis=0)
            if thickness_quantiles is None:
                print(f"  分岩性厚度通道: {lith_thick_channel_names}")

    # ═══════════════════════════════════════════════════════════════════
    # 钻孔距离通道 (derived)
    # ═══════════════════════════════════════════════════════════════════
    dist_hole_added = False
    distance_to_nearest_hole_m, distance_available = _build_physical_hole_distance(
        meta['x_coords'], meta['y_coords'], meta['z_coords'],
        hole_reference_df if hole_reference_df is not None else df,
        x_col, y_col, z_col)
    hole_df_ref = hole_reference_df if hole_reference_df is not None else df
    if 'hole_id' in hole_df_ref.columns and len(hole_df_ref) > 0:
        ref_group_cols = (['mining_area', 'hole_id']
                          if 'mining_area' in hole_df_ref.columns
                          else ['hole_id'])
        ref_group_key = (ref_group_cols if len(ref_group_cols) > 1
                         else ref_group_cols[0])
        ref_groups = list(hole_df_ref.groupby(ref_group_key, sort=False))
        hole_x = np.array([g[x_col].median() for _, g in ref_groups])
        hole_y = np.array([g[y_col].median() for _, g in ref_groups])
        hole_zmin = np.array([g[z_col].min() for _, g in ref_groups])
        hole_zmax = np.array([g[z_col].max() for _, g in ref_groups])
        xc, yc, zc = meta['x_coords'], meta['y_coords'], meta['z_coords']
        zz, yy, xx = np.meshgrid(zc, yc, xc, indexing='ij')
        dist_hole = np.full((nz, ny, nx), np.inf, dtype=np.float32)
        for hi in range(len(hole_x)):
            dxy = np.sqrt(((xx - hole_x[hi]) / dx) ** 2 + ((yy - hole_y[hi]) / dy) ** 2)
            dz_h = np.maximum(np.maximum(hole_zmin[hi] - zz, zz - hole_zmax[hi]), 0) / dz
            dist_hole = np.minimum(dist_hole, np.sqrt(dxy ** 2 + dz_h ** 2))
        if not np.isfinite(dist_hole).all():
            raise ValueError('dist_to_hole contains non-finite values')
        dist_hole = np.log1p(dist_hole).astype(np.float32)
        geo_features = np.concatenate([geo_features, dist_hole[np.newaxis, ...]], axis=0)
        dist_hole_added = True
        if thickness_quantiles is None:
            print(f"  钻孔距离通道: dist_to_hole range=[{dist_hole.min():.2f},{dist_hole.max():.2f}]")

    # v0.9.5: 统一实际通道顺序为 core -> derived -> thickness -> lith_thick。
    n_thick_pre = len(thick_channels)
    n_lith_pre = len(lith_thick_channels)
    n_derived_pre = 1 if dist_hole_added else 0
    core_block = geo_features[:n_features]
    cursor = n_features
    thick_block = geo_features[cursor:cursor + n_thick_pre]
    cursor += n_thick_pre
    lith_block = geo_features[cursor:cursor + n_lith_pre]
    cursor += n_lith_pre
    derived_block = geo_features[cursor:cursor + n_derived_pre]
    blocks = [core_block]
    if n_derived_pre:
        blocks.append(derived_block)
    if n_thick_pre:
        blocks.append(thick_block)
    if n_lith_pre:
        blocks.append(lith_block)
    geo_features = np.concatenate(blocks, axis=0)
    if thickness_quantiles is None:
        print(f"  通道顺序: core={n_features}, derived={n_derived_pre}, "
              f"thickness={n_thick_pre}, lith_thick={n_lith_pre}")

    geo_features, pad = _pad_to_multiple(geo_features, multiple=pad_to, pad_val=0.0)
    if thickness_eval is not None:
        _thickness_array_pad_values = {
            'mineralized_thickness_grid': 0.0,
            'mineralized_overlap_m': 0.0,
            'mineralized_occupancy_fraction': 0.0,
            'mineralized_log1p_grid': 0.0,
            'all_segment_overlap_m': 0.0,
            'interval_observation_mask': False,
            'thin_layer_observed_mask': False,
            'mineralized_thickness_reporting_bin': -1,
            'multi_hole_conflict_mask': False,
            'interval_conflict_mask': False,
            'source_observation_count': 0,
            'observation_hole_index': -1,
        }
        for key, pad_value in _thickness_array_pad_values.items():
            if key not in thickness_eval or thickness_eval[key] is None:
                continue
            padded, _ = _pad_to_multiple(
                np.asarray(thickness_eval[key])[np.newaxis, ...],
                multiple=pad_to, pad_val=pad_value)
            thickness_eval[key] = padded[0]
        for key, value in list((thickness_eval.get(
                'lithology_overlap_m') or {}).items()):
            padded, _ = _pad_to_multiple(
                np.asarray(value)[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
            thickness_eval['lithology_overlap_m'][key] = padded[0]
        padded_bins, _ = _pad_to_multiple(
            thickness_eval['thickness_binned'][np.newaxis, ...],
            multiple=pad_to, pad_val=-1)
        thickness_eval['thickness_binned'] = padded_bins[0]
        thick_binned = thickness_eval['thickness_binned']
    elif thick_binned is not None:
        thick_binned, _ = _pad_to_multiple(
            thick_binned[np.newaxis, ...], multiple=pad_to, pad_val=-1)
        thick_binned = thick_binned[0]

    valid_mask = np.zeros((nz, ny, nx), dtype=bool)
    buf_xy, buf_z = 100.0, 25.0
    # Round outward so the discrete support domain is never narrower than
    # the requested physical 100 m / 25 m buffer on a coarse grid.
    bufi = max(1, int(np.ceil(buf_z / dz)))
    bufj = max(1, int(np.ceil(buf_xy / dy)))
    bufk = max(1, int(np.ceil(buf_xy / dx)))
    for i in range(len(df)):
        if not xy_valid[i]:
            continue
        i0 = max(0, int(iz_from_all[i]) - bufi)
        i1 = min(nz, int(iz_to_all[i]) + bufi + 1)
        j0, j1 = max(0, iy_all[i] - bufj), min(ny, iy_all[i] + bufj + 1)
        k0, k1 = max(0, ix_all[i] - bufk), min(nx, ix_all[i] + bufk + 1)
        valid_mask[i0:i1, j0:j1, k0:k1] = True
    target_grid, target_dilation_size = _physical_label_dilation(
        target_raw, (dx, dy, dz), target_dilation_radius_m,
        valid_mask=valid_mask)
    target_grid, _ = _pad_to_multiple(
        target_grid[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_grid = target_grid[0]
    target_raw, _ = _pad_to_multiple(
        target_raw[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_raw = target_raw[0]
    target_raw_fractional, _ = _pad_to_multiple(
        target_raw_fractional[np.newaxis, ...], multiple=pad_to, pad_val=0.0)
    target_raw_fractional = target_raw_fractional[0]
    target_raw_conflict, _ = _pad_to_multiple(
        target_raw_conflict[np.newaxis, ...], multiple=pad_to, pad_val=False)
    target_raw_conflict = target_raw_conflict[0]
    classification_observation_mask, _ = _pad_to_multiple(
        classification_observation_mask[np.newaxis, ...], multiple=pad_to,
        pad_val=False)
    classification_observation_mask = classification_observation_mask[0]
    reliable_negative_mask, _ = _pad_to_multiple(
        reliable_negative_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    reliable_negative_mask = reliable_negative_mask[0]
    truth_conflict_mask, _ = _pad_to_multiple(
        overlap_agg.get('truth_conflict_mask', np.zeros(grid_shape, dtype=bool))[np.newaxis, ...],
        multiple=pad_to, pad_val=False)
    truth_conflict_mask = truth_conflict_mask[0]
    truth_source_mask, _ = _pad_to_multiple(
        overlap_agg.get('truth_source_mask', np.zeros(grid_shape, dtype=np.uint8))[np.newaxis, ...],
        multiple=pad_to, pad_val=0)
    truth_source_mask = truth_source_mask[0].astype(np.uint8)
    truth_positive_source_mask, _ = _pad_to_multiple(
        overlap_agg.get('truth_positive_source_mask', np.zeros(grid_shape, dtype=np.uint8))[np.newaxis, ...],
        multiple=pad_to, pad_val=0)
    truth_positive_source_mask = truth_positive_source_mask[0].astype(np.uint8)
    truth_negative_source_mask, _ = _pad_to_multiple(
        overlap_agg.get('truth_negative_source_mask', np.zeros(grid_shape, dtype=np.uint8))[np.newaxis, ...],
        multiple=pad_to, pad_val=0)
    truth_negative_source_mask = truth_negative_source_mask[0].astype(np.uint8)
    observation_hole_index, _ = _pad_to_multiple(
        overlap_agg['observation_hole_index'][np.newaxis, ...],
        multiple=pad_to, pad_val=-1)
    observation_hole_index = observation_hole_index[0].astype(np.int32)
    valid_mask, _ = _pad_to_multiple(valid_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    valid_mask = valid_mask[0]
    distance_to_nearest_hole_m, _ = _pad_to_multiple(
        distance_to_nearest_hole_m[np.newaxis, ...], multiple=pad_to,
        pad_val=np.inf)
    distance_to_nearest_hole_m = distance_to_nearest_hole_m[0].astype(np.float32)
    raw_d, raw_h, raw_w = map(int, grid_shape)
    padding_mask = np.zeros(geo_features.shape[1:], dtype=bool)
    padding_mask[raw_d:, :, :] = True
    padding_mask[:, raw_h:, :] = True
    padding_mask[:, :, raw_w:] = True
    inference_domain_mask = ~padding_mask
    inference_support_mask = valid_mask.copy()
    label_mask = classification_observation_mask.copy()
    classification_eval_mask = (inference_support_mask & label_mask &
                                inference_domain_mask & ~padding_mask)
    extrapolation_flag = inference_domain_mask & ~inference_support_mask
    target_unknown_mask = (inference_support_mask & inference_domain_mask &
                           ~padding_mask & ~label_mask)
    lith_evidence_mask, _ = _pad_to_multiple(
        lith_evidence_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    lith_evidence_mask = lith_evidence_mask[0]
    redox_target_grid, _ = _pad_to_multiple(
        redox_target_grid[np.newaxis, ...], multiple=pad_to, pad_val=0)
    redox_target_grid = redox_target_grid[0].astype(np.int8)
    redox_observed_mask, _ = _pad_to_multiple(
        redox_observed_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    redox_observed_mask = redox_observed_mask[0]
    redox_conflict_mask, _ = _pad_to_multiple(
        redox_conflict_mask[np.newaxis, ...], multiple=pad_to, pad_val=False)
    redox_conflict_mask = redox_conflict_mask[0]
    redox_source_grid, _ = _pad_to_multiple(
        redox_source_grid[np.newaxis, ...], multiple=pad_to, pad_val=0)
    redox_source_grid = redox_source_grid[0].astype(np.uint8)
    redox_hole_code_grid, _ = _pad_to_multiple(
        redox_hole_code_grid[np.newaxis, ...], multiple=pad_to, pad_val=-1)
    redox_hole_code_grid = redox_hole_code_grid[0].astype(np.int32)

    # 扩展坐标
    pd_d, pd_h, pd_w = pad
    dx_s, dy_s, dz_s = meta['spacing']
    x_coords_ext = np.concatenate([
        meta['x_coords'],
        meta['x_coords'][-1] + np.arange(1, pd_w + 1) * dx_s
    ]) if pd_w > 0 else meta['x_coords'].copy()
    y_coords_ext = np.concatenate([
        meta['y_coords'],
        meta['y_coords'][-1] + np.arange(1, pd_h + 1) * dy_s
    ]) if pd_h > 0 else meta['y_coords'].copy()
    z_coords_ext = np.concatenate([
        meta['z_coords'],
        meta['z_coords'][-1] + np.arange(1, pd_d + 1) * dz_s
    ]) if pd_d > 0 else meta['z_coords'].copy()

    # ═══════════════════════════════════════════════════════════════════
    # 通道分组管理 (与 build_voxel_from_tabular 完全一致)
    # ═══════════════════════════════════════════════════════════════════
    n_core_channels = n_features
    n_derived_channels = 1 if dist_hole_added else 0
    n_thick_channels = len(thick_channels)
    n_lith_thick_channels = len(lith_thick_channels)
    n_total_channels = (n_core_channels + n_derived_channels +
                        n_thick_channels + n_lith_thick_channels)

    core_channel_names = list(feature_columns)
    derived_channel_names = ['dist_to_hole'] if dist_hole_added else []
    all_channel_names = (
        core_channel_names + derived_channel_names +
        thickness_channel_names + lith_thick_channel_names
    )

    core_slice = slice(0, n_core_channels)
    derived_slice = slice(n_core_channels, n_core_channels + n_derived_channels)
    thickness_slice = slice(n_core_channels + n_derived_channels,
                            n_core_channels + n_derived_channels + n_thick_channels)
    lith_thick_slice = slice(n_core_channels + n_derived_channels + n_thick_channels,
                              n_total_channels)

    name_to_idx = {}
    for i, name in enumerate(all_channel_names):
        name_to_idx[name] = i
    idx_to_name = {i: name for name, i in name_to_idx.items()}

    voxel_meta = {
        'x_coords': x_coords_ext, 'y_coords': y_coords_ext, 'z_coords': z_coords_ext,
        'depth_coords': _get_depth_coords_from_meta({
            'z_coords': z_coords_ext,
            'reference_elevation': reference_elevation,
            'z_axis_mode': z_axis_mode,
        }, len(z_coords_ext)),
        'z_axis_mode': z_axis_mode,
        'reference_elevation': reference_elevation,
        'reference_elevation_scope': 'per_mining_area' if reference_elevation is not None else 'unknown',
        'origin': meta['origin'], 'spacing': meta['spacing'],
        'shape': geo_features.shape[1:], 'raw_shape': grid_shape, 'pad': pad,
        'valid_mask': valid_mask,
        'inference_support_mask': inference_support_mask,
        'inference_support_buffer_m': (float(buf_xy), float(buf_xy),
                                       float(buf_z)),
        'padding_mask': padding_mask,
        'inference_domain_mask': inference_domain_mask,
        'extrapolation_flag': extrapolation_flag,
        'distance_to_nearest_hole_m': distance_to_nearest_hole_m,
        'distance_to_nearest_hole_available': bool(distance_available),
        'distance_to_nearest_hole_semantics': (
            '3d_euclidean_to_nearest_hole_vertical_interval_m'),
        'classification_observation_mask': classification_observation_mask,
        'label_mask': label_mask,
        'classification_eval_mask': classification_eval_mask,
        'reliable_negative_mask': reliable_negative_mask,
        'observation_hole_index': observation_hole_index,
        'observation_hole_keys': overlap_agg.get('observation_hole_keys', []),
        'target_unknown_mask': target_unknown_mask,
        'classification_mask_semantics_version': 'classification_observation_v1',
        'classification_mask_counts': {
            'observed_positive': int((classification_observation_mask & (target_raw > 0)).sum()),
            'reliable_negative': int(reliable_negative_mask.sum()),
            'unknown_in_support': int(target_unknown_mask.sum()),
            'inference_support': int(inference_support_mask.sum()),
            'label_count': int(label_mask.sum()),
            'classification_eval_count': int(classification_eval_mask.sum()),
        },
        'lith_evidence_mask': lith_evidence_mask,
        'lith_evidence_source': ('raw_classified_interval_voxels'
                                 if lith_evidence_mask.any() else 'unavailable'),
        'redox': {
            'target_grid': redox_target_grid,
            'observed_mask': redox_observed_mask,
            'conflict_mask': redox_conflict_mask,
            'source_grid': redox_source_grid,
            'hole_code_grid': redox_hole_code_grid,
            'hole_codebook': redox_hole_codebook,
            'label_mode': 'color_proxy_binary_v1',
            'class_names': ['reduced', 'oxidized'],
            'input_mask_patterns': ['redox_', 'lith_color_'],
            'target_smoothed': False,
            'target_dilated': False,
        },
        'thickness_binned': thick_binned,
        'thickness_eval': thickness_eval,
        'target_raw': target_raw,
        'target_raw_any_overlap': target_raw,
        'target_raw_fractional': target_raw_fractional,
        'target_raw_conflict': target_raw_conflict,
        'truth_conflict_mask': truth_conflict_mask,
        'truth_source_mask': truth_source_mask,
        'truth_positive_source_mask': truth_positive_source_mask,
        'truth_negative_source_mask': truth_negative_source_mask,
        'target_semantics_version': 'any_overlap_half_open_v1',
        'target_train': target_grid,
        'target_grid_semantics': 'train_physical_dilation',
        'target_dilation_radius_m': (tuple(2.0 * np.asarray((dx, dy, dz)))
                                     if target_dilation_radius_m is None
                                     else target_dilation_radius_m),
        'target_dilation_size_zyx': target_dilation_size,
        'target_dilation_kernel': 'box_zyx',
        'target_dilation_source': ('legacy_spacing_relative'
                                   if target_dilation_radius_m is None
                                   else 'explicit_physical_m'),
        'bandwidth_m': (xy_bandwidth, z_bandwidth),
        'bandwidth_sigma_zyx': (sig_z, sig_y, sig_x),
        'bandwidth_source': bandwidth_source,
        'thickness_source': 'all_segments_prediction_safe',
        'requested_feature_columns': requested_feature_columns,
        'effective_feature_columns': list(feature_columns),

        'core_channel_names': core_channel_names,
        'derived_channel_names': derived_channel_names,
        'thickness_channel_names': thickness_channel_names,
        'lith_thick_channel_names': lith_thick_channel_names,
        'all_channel_names': all_channel_names,

        'channel_slices': {
            'core': core_slice,
            'derived': derived_slice,
            'thickness': thickness_slice,
            'lith_thick': lith_thick_slice,
        },

        'name_to_idx': name_to_idx,
        'idx_to_name': idx_to_name,

        'thickness_channel_idx': thickness_slice.start,
        'thickness_channel_slice': thickness_slice,
        'n_thickness_channels': n_thick_channels,
        'lith_thick_channel_idx': lith_thick_slice.start,
        'lith_thick_channel_slice': lith_thick_slice,
        'n_lith_thick_channels': n_lith_thick_channels,
        'channel_order_version': CHANNEL_ORDER_VERSION,
    }
    if geo_features.shape[0] != len(all_channel_names):
        raise RuntimeError(
            f"体素通道数与元数据不一致: {geo_features.shape[0]} vs {len(all_channel_names)}")
    if not (geo_features.shape[1:] == target_grid.shape == valid_mask.shape):
        raise RuntimeError(
            f"体素空间形状不一致: geo={geo_features.shape[1:]} "
            f"target={target_grid.shape} valid_mask={valid_mask.shape}")
    if thickness_quantiles is None:
        print(f"  通道切片: core={core_slice}, derived={derived_slice}, "
              f"thickness={thickness_slice}, lith_thick={lith_thick_slice}")

    # ═══════════════════════════════════════════════════════════════════
    # v0.9.0: 三层厚度守恒元信息 — 与 build_voxel_from_tabular 一致
    # v0.9.3: 移除 try/except — 静默吞掉异常导致 anc/sum/fr/smooth/kl 恒为0
    # ═══════════════════════════════════════════════════════════════════
    conservation_meta = _build_conservation_meta(
        df, x_coords_ext, y_coords_ext,
        geo_features.shape[1:], voxel_meta,
        lithology_keys=['mudstone', 'siltstone', 'sandstone'],
        interval_overlap_table=overlap_table,
        log_details=thickness_quantiles is None)
    voxel_meta['conservation_meta'] = conservation_meta
    if thickness_quantiles is None:
        print(f"  [voxel] conservation_meta 构建成功 "
              f"({len(conservation_meta.get('hole_xy', {}))} 钻孔)")

    n_pos = int(np.count_nonzero(target_grid > 0))
    n_tot = int(np.prod(target_grid.shape))
    n_valid = int(valid_mask.sum())
    voxel_meta['classification_mask_counts'].update({
        'dilated_sampling_candidates': n_pos,
        'padded_grid_voxels': n_tot,
    })
    observed_positive = voxel_meta['classification_mask_counts']['observed_positive']
    observed_count = voxel_meta['classification_mask_counts']['label_count']
    if thickness_quantiles is None:
        print(f"  体素段直接: C={geo_features.shape[0]} "
              f"D={geo_features.shape[1]} H={geo_features.shape[2]} W={geo_features.shape[3]}")
        print(f"  空间: X[{x_min:.0f},{x_max:.0f}] Y[{y_min:.0f},{y_max:.0f}] Z[{z_min:.1f},{z_max:.1f}]")
        print(f"  膨胀候选体素(仅采样/预检)={n_pos}/{n_tot} ({100*n_pos/max(n_tot,1):.2f}%)")
        print(f"  实测正样本/实测分类体素={observed_positive}/{observed_count} "
              f"({100*observed_positive/max(observed_count,1):.2f}%; 未观测体素不计负样本)")
        print(f"  钻孔训练支持域: {n_valid}/{n_tot} ({100*n_valid/max(n_tot,1):.1f}%); "
              f"全域推理: {int(inference_domain_mask.sum())}/{n_tot} "
              f"({100*inference_domain_mask.mean():.1f}%, 仅排除padding)")
    else:
        print(f"  split 网格摘要: segments={len(df)} overlap={overlap_diagnostics['overlap_records']} "
              f"observed={int(classification_observation_mask.sum())} "
              f"support={n_valid}/{n_tot} grid={geo_features.shape[1:]} "
              f"holes={len(conservation_meta.get('hole_xy', {}))} "
              f"channels={geo_features.shape[0]}")

    return geo_features, target_grid, voxel_meta


# Include private helpers because sibling implementation modules import them
# through this module's compatibility namespace.
__all__ = [name for name in globals() if not name.startswith('__')]
