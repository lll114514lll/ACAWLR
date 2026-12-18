#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Internal implementation module extracted from :mod:`voxel_prediction`."""

import numpy as np
import pandas as pd
import torch
import warnings
import json
import os

from .voxel_prediction_config import *

RAW_PROBABILITY_ARTIFACT_SCHEMA_VERSION = 1


def validate_probability_streams(probability_raw, probability_binary, valid_mask):
    """Validate aligned full-domain probability and formal decision streams."""
    raw = np.asarray(probability_raw, dtype=np.float32)
    binary_input = np.asarray(probability_binary)
    valid = np.asarray(valid_mask, dtype=bool)
    if raw.ndim != 3 or binary_input.ndim != 3 or valid.ndim != 3:
        raise ValueError('probability streams and valid_mask must be 3-D')
    if raw.shape != binary_input.shape or raw.shape != valid.shape:
        raise ValueError('probability streams and valid_mask must share shape')
    if not np.isin(binary_input, (0, 1)).all():
        raise ValueError('probability_binary must contain only 0/1')
    binary = binary_input.astype(np.uint8, copy=False)
    if valid.any():
        valid_raw = raw[valid]
        if not np.isfinite(valid_raw).all() or np.any((valid_raw < 0) | (valid_raw > 1)):
            raise ValueError('finite probability_raw values on valid voxels must be in [0,1]')
    if not np.isin(binary, (0, 1)).all():
        raise ValueError('probability_binary must contain only 0/1')
    return raw, binary, valid


def save_probability_stream_npz(path, *, probability_raw, probability_binary,
                                valid_mask, x_coords, y_coords, z_coords,
                                depth_coords=None, origin=None, spacing=None,
                                distance_to_nearest_hole_m=None,
                                extrapolation_flag=None,
                                inference_domain_mask=None,
                                metadata=None):
    """Save target-free full-domain raw/formal probability streams."""
    raw, binary, valid = validate_probability_streams(
        probability_raw, probability_binary, valid_mask)
    if np.any(binary[~valid] != 0):
        raise ValueError('probability_binary must be zero outside valid_mask')
    if inference_domain_mask is not None:
        inference_domain = np.asarray(inference_domain_mask, dtype=bool)
        if inference_domain.shape != raw.shape:
            raise ValueError('inference_domain_mask must match probability shape')
    else:
        inference_domain = None
    if extrapolation_flag is not None:
        extrapolation = np.asarray(extrapolation_flag, dtype=bool)
        if extrapolation.shape != raw.shape:
            raise ValueError('extrapolation_flag must match probability shape')
        if inference_domain is not None and np.any(
                extrapolation & (~inference_domain | valid)):
            raise ValueError(
                'extrapolation_flag must be inside inference_domain_mask and outside valid_mask')
    payload_metadata = {
        'schema_version': RAW_PROBABILITY_ARTIFACT_SCHEMA_VERSION,
        'probability_source': 'probability_inference_raw',
        'decision_source': 'prospect_volume',
        'uses_targets': False,
        'uses_observed_support': False,
        'shape_zyx': list(raw.shape),
    }
    payload_metadata.update(dict(metadata or {}))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        'probability_raw': raw, 'probability_binary': binary, 'valid_mask': valid,
        'x_coords': np.asarray(x_coords), 'y_coords': np.asarray(y_coords),
        'z_coords': np.asarray(z_coords),
        'depth_coords': np.asarray([] if depth_coords is None else depth_coords),
        'origin': np.asarray([] if origin is None else origin),
        'spacing': np.asarray([] if spacing is None else spacing),
        'metadata_json': np.asarray(json.dumps(payload_metadata, ensure_ascii=False,
                                                sort_keys=True, default=str)),
    }
    optional = {
        'distance_to_nearest_hole_m': distance_to_nearest_hole_m,
        'extrapolation_flag': extrapolation_flag,
        'inference_domain_mask': inference_domain_mask,
    }
    for key, value in optional.items():
        if value is not None:
            value = np.asarray(value)
            if value.shape != raw.shape:
                raise ValueError(f'{key} must match probability shape')
            payload[key] = value
    np.savez_compressed(path, **payload)
    return path


def load_probability_stream_npz(path):
    """Load a target-free full-domain probability artifact fail-closed."""
    with np.load(path, allow_pickle=False) as data:
        required = {'probability_raw', 'probability_binary', 'valid_mask'}
        missing = sorted(required - set(data.files))
        if missing:
            raise ValueError(f'probability artifact missing keys: {missing}')
        raw, binary, valid = validate_probability_streams(
            data['probability_raw'], data['probability_binary'], data['valid_mask'])
        output = {'probability_raw': raw, 'probability_binary': binary,
                  'valid_mask': valid}
        for key in ('x_coords', 'y_coords', 'z_coords', 'depth_coords',
                    'origin', 'spacing', 'distance_to_nearest_hole_m',
                    'extrapolation_flag', 'inference_domain_mask'):
            if key in data.files:
                output[key] = np.asarray(data[key])
        if 'metadata_json' in data.files:
            value = data['metadata_json'].item()
            output['metadata'] = json.loads(str(value))
        return output

from .utils import ProspectMetrics

def build_probability_envelopes(probability_volume, voxel_meta,
                                support_mask=None, valid_mask=None,
                                thresholds=ENVELOPE_THRESHOLDS,
                                min_component_voxels=MIN_ENVELOPE_COMPONENT_VOXELS):
    """Build nested, supported 26-neighbour components from raw probabilities."""
    from scipy.ndimage import label as nd_label
    probability = np.asarray(probability_volume, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError(f'probability_volume必须为3D，收到 {probability.shape}')
    support = (np.asarray(support_mask, dtype=bool).copy()
               if support_mask is not None else np.zeros_like(probability, dtype=bool))
    if support_mask is None:
        # Legacy callers did not supply observed support; retain the historical
        # component-size filter without silently treating every voxel as observed.
        support = np.zeros_like(probability, dtype=bool)
    valid = (np.asarray(valid_mask, dtype=bool)
             if valid_mask is not None
             else np.asarray(voxel_meta.get(
                 'valid_mask', np.ones_like(probability)), dtype=bool))
    if support.shape != probability.shape or valid.shape != probability.shape:
        raise ValueError('support_mask and valid_mask must match probability shape')
    support = support & valid
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    spacing = tuple(map(float, voxel_meta.get('spacing', (1, 1, 1))))
    voxel_volume = float(np.prod(spacing))
    effective_min_component_voxels = int(min_component_voxels)
    if support_mask is None:
        effective_min_component_voxels = max(effective_min_component_voxels, 8)
    output = {
        'thresholds': tuple(map(float, thresholds)), 'components': {},
        'provenance': {
            'entity_namespace': 'model_derived_observation_supported_envelope',
            'probability_source': 'prospect_volume_raw',
            'connectivity': 26, 'uses_targets': False,
            'uses_observed_support': support_mask is not None,
            'support_source': ('grade_observed_mask'
                               if support_mask is not None else 'disabled'),
        },
    }
    parent_labels = None
    for threshold in sorted(map(float, thresholds)):
        raw_mask = valid & (probability >= threshold)
        labels, n_labels = nd_label(raw_mask, structure=structure)
        kept_mask = np.zeros_like(raw_mask)
        rows = []
        next_id = 0
        for component in range(1, n_labels + 1):
            component_mask = labels == component
            n_voxels = int(component_mask.sum())
            supported = bool((component_mask & support).any())
            if n_voxels < effective_min_component_voxels and not supported:
                continue
            next_id += 1
            kept_mask |= component_mask
            parent_id = None
            if parent_labels is not None:
                overlaps = parent_labels[component_mask]
                overlaps = overlaps[overlaps > 0]
                if len(overlaps):
                    parent_id = int(np.bincount(overlaps).argmax())
            rows.append({
                'component_id': next_id, 'threshold': threshold,
                'parent_component_id_060': parent_id,
                'n_voxels': n_voxels,
                'volume_m3': n_voxels * voxel_volume,
                'supported': supported,
                'mean_probability': float(probability[component_mask].mean()),
                'max_probability': float(probability[component_mask].max()),
            })
            labels[component_mask] = next_id
        labels[~kept_mask] = 0
        if parent_labels is None:
            parent_labels = labels.copy()
            for row in rows:
                row['parent_component_id_060'] = row['component_id']
        output['components'][threshold] = {
            'mask': kept_mask, 'labels': labels.astype(np.int32), 'summary': rows}
    return output


# ==============================================================================
# 工具函数
# ==============================================================================

def _pad_to_multiple(arr, multiple=4, pad_val=0.0):
    """将 (C, D, H, W) 数组各空间维度填充到 multiple 的整数倍。"""
    C, D, H, W = arr.shape
    pd_d = (multiple - D % multiple) % multiple
    pd_h = (multiple - H % multiple) % multiple
    pd_w = (multiple - W % multiple) % multiple
    if pd_d == 0 and pd_h == 0 and pd_w == 0:
        return arr, (0, 0, 0)
    padded = np.pad(arr, ((0, 0), (0, pd_d), (0, pd_h), (0, pd_w)),
                    mode='constant', constant_values=pad_val)
    return padded, (pd_d, pd_h, pd_w)


_VOXEL_LABEL_COLUMNS = frozenset({
    'target', 'mineralized', 'has_ore', 'total_mineralized',
    'max_mineralized', 'mineralized_ratio', 'ore_thickness', 'ore_ratio',
})
_VOXEL_LABEL_PREFIXES = (
    'target_', 'mineralized_', 'mineralization_', 'ore_', 'known_ore',
    'ore_interval',
)


def _is_voxel_label_feature(name, target_column='target'):
    """判断体素 core 字段是否直接或间接来自当前矿化标签。"""
    normalized = str(name).strip().lower()
    target_name = str(target_column).strip().lower()
    return (
        normalized == target_name
        or normalized in _VOXEL_LABEL_COLUMNS
        or normalized.startswith(_VOXEL_LABEL_PREFIXES)
    )


def _prediction_safe_feature_columns(feature_columns, target_column='target'):
    """过滤标签派生 core 字段，并保留原顺序。"""
    from .oof_spatial_support import shortcut_feature
    safe = [c for c in feature_columns
            if not _is_voxel_label_feature(c, target_column) and not shortcut_feature(c)]
    removed = [c for c in feature_columns if c not in safe]
    if removed:
        print(f"  ⚠ 体素输入已排除标签派生字段: {removed}")
    return safe


DEFAULT_DEPTH_WEIGHT_CONFIG = {
    'favorable_intervals': [(160.0, 320.0, 1.0)],
    'default_weight': 0.3,
    'min_weight': 0.3,
    'max_weight': 1.0,
    'tune_from_target': False,
    'prior_blend': 0.7,
    'min_positive_voxels': 10,
    'connected_threshold': 0.5,
    'connected_connectivity': 8,
    'connected_min_component_pixels': 1,
    'connected_sigma_m': None,
    'connected_area_power': 1.0,
    'connected_floor': 0.02,
    'connected_fallback': 'uniform_valid_mean',
}


def _pad_1d_coords(coords, target_len):
    """Pad/crop a 1D coordinate array to match a voxel axis length."""
    coords = np.asarray(coords, dtype=np.float32).flatten()
    if len(coords) >= target_len:
        return coords[:target_len]
    if len(coords) == 0:
        return np.arange(target_len, dtype=np.float32)
    step = np.median(np.diff(coords)) if len(coords) > 1 else 1.0
    if not np.isfinite(step) or abs(float(step)) < 1e-8:
        step = 1.0
    extra = coords[-1] + step * np.arange(1, target_len - len(coords) + 1, dtype=np.float32)
    return np.concatenate([coords, extra.astype(np.float32)])


def _infer_reference_elevation_from_df(df):
    """Infer the reference collar elevation for one mining-area dataframe."""
    if df is None:
        return None
    if 'reference_elevation' in df.columns:
        vals = pd.to_numeric(df['reference_elevation'], errors='coerce').dropna()
        if len(vals) > 0:
            return float(vals.max())
    if 'elevation' in df.columns:
        vals = pd.to_numeric(df['elevation'], errors='coerce').dropna()
        if len(vals) > 0:
            return float(vals.max())
    return None


_VERTICAL_AXIS_ALIASES = {
    'depth': 'depth_positive_down',
    'depth_m': 'depth_positive_down',
    'depth_from_reference': 'depth_positive_down',
    'depth_positive_down': 'depth_positive_down',
    'z_absolute': 'absolute_elevation',
    'z_center_absolute': 'absolute_elevation',
    'elevation': 'absolute_elevation',
    'absolute_elevation': 'absolute_elevation',
    'negative_depth': 'negative_depth',
    'legacy_z_coords_as_depth': 'legacy_z_coords_as_depth',
    'ambiguous_z': 'ambiguous_z',
}


def _normalize_vertical_axis_mode(value):
    """Normalize historical vertical-axis labels to one canonical mode."""
    return _VERTICAL_AXIS_ALIASES.get(str(value).lower(), 'ambiguous_z')


def _infer_vertical_axis_mode(df, z_col, generated_mode=None):
    """Infer vertical-coordinate semantics without treating every ``z`` as depth."""
    if generated_mode is not None:
        return _normalize_vertical_axis_mode(generated_mode)
    name = str(z_col).lower()
    explicit = _normalize_vertical_axis_mode(name)
    if explicit != 'ambiguous_z' or name == 'ambiguous_z':
        return explicit
    if name == 'z':
        has_reference = any(col in df.columns for col in (
            'reference_elevation', 'elevation', 'z_top_absolute',
            'z_bottom_absolute', 'z_center_absolute'))
        if has_reference:
            return 'absolute_elevation'
        values = pd.to_numeric(df[z_col], errors='coerce').dropna()
        if len(values) and bool((values <= 0).all()):
            return 'negative_depth'
        return 'ambiguous_z'
    return 'ambiguous_z'


def _get_depth_coords_from_meta(voxel_meta, depth_len):
    """获取与体素 D 维一致的基准深度坐标; 绝对高程模式下由 reference_elevation - z 派生。"""
    if voxel_meta is None:
        return np.arange(depth_len, dtype=np.float32)

    coords = voxel_meta.get('depth_coords')
    if coords is not None:
        coords = np.asarray(coords, dtype=np.float32).flatten()
        if len(coords) > 0:
            return _pad_1d_coords(coords, depth_len)

    z_coords = voxel_meta.get('z_coords')
    if z_coords is not None:
        z_coords = np.asarray(z_coords, dtype=np.float32).flatten()
        mode = _normalize_vertical_axis_mode(
            voxel_meta.get('z_axis_mode', ''))
        ref = voxel_meta.get('reference_elevation', voxel_meta.get('elevation_reference'))
        if ref is not None:
            try:
                ref = float(ref)
            except Exception:
                ref = None
        if (ref is not None and np.isfinite(ref) and
                mode == 'absolute_elevation'):
            return _pad_1d_coords(ref - z_coords, depth_len)
        if mode == 'depth_positive_down':
            return _pad_1d_coords(z_coords, depth_len)
        if mode == 'negative_depth':
            return _pad_1d_coords(np.abs(z_coords), depth_len)
        if mode == 'legacy_z_coords_as_depth':
            return _pad_1d_coords(z_coords, depth_len)
        # Ambiguous coordinates are retained for display but must not be used
        # as a favorable-depth prior; projection code handles this fail-closed.
        return _pad_1d_coords(z_coords, depth_len)

    return np.arange(depth_len, dtype=np.float32)


def _depth_prior_config(voxel_meta, config=None):
    """Return a depth-prior config only when the vertical axis is auditable.

    Absolute elevation is supported only when a reference elevation is present;
    ambiguous legacy coordinates and negative-depth coordinates fail closed to a
    uniform-depth projection instead of applying the 160--320 m prior blindly.
    """
    cfg = dict(config or {})
    mode = _normalize_vertical_axis_mode(
        (voxel_meta or {}).get('z_axis_mode', ''))
    ref = (voxel_meta or {}).get(
        'reference_elevation', (voxel_meta or {}).get('elevation_reference'))
    try:
        ref = float(ref) if ref is not None else None
    except (TypeError, ValueError):
        ref = None
    supported = mode == 'depth_positive_down' or (
        mode == 'absolute_elevation' and
        ref is not None and np.isfinite(ref))
    if not supported:
        cfg['favorable_intervals'] = []
        cfg['depth_prior_disabled_reason'] = (
            'unsupported_or_ambiguous_z_axis')
    else:
        cfg['depth_prior_disabled_reason'] = None
    return cfg, supported


def _build_depth_weights(depth_coords, target_grid=None, valid_mask=None, config=None):
    """构造地质约束深度权重: 默认 160-320m 为 1.0, 其他层段为 0.3。"""
    cfg = DEFAULT_DEPTH_WEIGHT_CONFIG.copy()
    if config:
        cfg.update(config)
    if target_grid is not None and not (
            cfg.get('calibration_only') is True and
            cfg.get('tune_from_target') is True):
        raise ValueError(
            'target_grid 只能用于显式 calibration_only 目标调权；'
            '正式投影不得传入标签网格')
    depth = np.asarray(depth_coords, dtype=np.float32).flatten()
    weights = np.full(depth.shape, float(cfg.get('default_weight', 0.3)), dtype=np.float32)
    for item in cfg.get('favorable_intervals', [(160.0, 320.0, 1.0)]):
        z0, z1, w = item
        lo, hi = min(float(z0), float(z1)), max(float(z0), float(z1))
        weights[(depth >= lo) & (depth <= hi)] = float(w)

    min_w = float(cfg.get('min_weight', 0.3))
    max_w = float(cfg.get('max_weight', 1.0))
    weights = np.clip(weights, min_w, max_w)

    if cfg.get('tune_from_target', True) and target_grid is not None:
        tgt = np.asarray(target_grid, dtype=np.float32).squeeze()
        if tgt.ndim == 3 and tgt.shape[0] == len(weights):
            vm = np.asarray(valid_mask).astype(bool) if valid_mask is not None and np.asarray(valid_mask).shape == tgt.shape else np.ones_like(tgt, dtype=bool)
            support = vm.sum(axis=(1, 2)).astype(np.float32)
            positives = (tgt * vm).sum(axis=(1, 2)).astype(np.float32)
            if positives.sum() >= float(cfg.get('min_positive_voxels', 10)) and support.max() > 0:
                rate = positives / np.maximum(support, 1.0)
                if len(rate) >= 3:
                    rate = np.convolve(rate, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode='same')
                r_min, r_max = float(rate.min()), float(rate.max())
                if r_max > r_min:
                    norm = (rate - r_min) / (r_max - r_min)
                    data_w = min_w + norm * (max_w - min_w)
                    blend = float(cfg.get('prior_blend', 0.7))
                    weights = blend * weights + (1.0 - blend) * data_w
                    weights = np.clip(weights, min_w, max_w).astype(np.float32)
    return weights.astype(np.float32)


def _project_weighted_depth(volume, depth_weights, valid_mask=None):
    """按深度权重将 (D,H,W) 概率体积分为 (H,W) 平面概率。"""
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        vol = np.squeeze(vol)
    if vol.ndim != 3:
        return vol
    weights = np.asarray(depth_weights, dtype=np.float32).flatten()[:vol.shape[0]]
    if len(weights) < vol.shape[0]:
        weights = np.pad(weights, (0, vol.shape[0] - len(weights)), constant_values=max(float(weights[-1]) if len(weights) else 0.3, 1e-6))
    w3 = weights[:, None, None]
    finite = np.isfinite(vol)
    if valid_mask is not None:
        if np.asarray(valid_mask).shape != vol.shape:
            raise ValueError(
                f'valid_mask shape {np.asarray(valid_mask).shape} != volume {vol.shape}')
        finite &= np.asarray(valid_mask, dtype=bool)
        w3 = w3 * np.asarray(valid_mask, dtype=np.float32)
    safe_vol = np.where(finite, vol, 0.0)
    if np.ndim(w3) == 3:
        denom_raw = w3.sum(axis=0)
        denom = np.maximum(denom_raw, 1e-8)
    else:
        denom_raw = float(weights.sum())
        denom = max(denom_raw, 1e-8)
    out = (safe_vol * w3).sum(axis=0) / denom
    if np.ndim(denom_raw) == 2:
        out[denom_raw <= 1e-8] = np.nan
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _largest_connected_component_area_2d(mask, connectivity=8):
    """计算 2D 布尔掩膜的最大连通域面积；优先 scipy，失败时使用 BFS。"""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        return 0
    if int(connectivity) == 4:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        structure = np.ones((3, 3), dtype=bool)
        neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                     (0, 1), (1, -1), (1, 0), (1, 1))

    try:
        from scipy.ndimage import label as ndi_label
        labels, n_labels = ndi_label(mask, structure=structure)
        if n_labels <= 0:
            return 0
        counts = np.bincount(labels.ravel())
        return int(counts[1:].max()) if counts.size > 1 else 0
    except Exception:
        visited = np.zeros(mask.shape, dtype=bool)
        rows, cols = np.where(mask)
        max_area = 0
        h, w = mask.shape
        for r0, c0 in zip(rows, cols):
            if visited[r0, c0]:
                continue
            area = 0
            stack = [(int(r0), int(c0))]
            visited[r0, c0] = True
            while stack:
                r, c = stack.pop()
                area += 1
                for dr, dc in neighbors:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and mask[rr, cc] and not visited[rr, cc]:
                        visited[rr, cc] = True
                        stack.append((rr, cc))
            if area > max_area:
                max_area = area
        return int(max_area)


def _connected_area_stats_by_depth(volume, valid_mask=None, threshold=0.5,
                                   connectivity=8, min_component_pixels=1):
    """逐深度统计 (D,H,W) 预测体的高值总面积与最大 2D 连通预测面面积。"""
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        vol = np.squeeze(vol)
    if vol.ndim != 3:
        raise ValueError(f"volume 必须为 3D 数组 (D,H,W), 当前 ndim={vol.ndim}")
    vm = None
    if valid_mask is not None and np.asarray(valid_mask).shape == vol.shape:
        vm = np.asarray(valid_mask, dtype=bool)

    d_len = vol.shape[0]
    largest = np.zeros(d_len, dtype=np.float32)
    predicted = np.zeros(d_len, dtype=np.float32)
    valid_area = np.zeros(d_len, dtype=np.float32)
    threshold = float(threshold)
    min_component_pixels = max(int(min_component_pixels), 1)

    for di in range(d_len):
        layer = vol[di]
        valid = np.isfinite(layer)
        if vm is not None:
            valid = valid & vm[di]
        valid_area[di] = float(valid.sum())
        high = valid & (layer >= threshold)
        predicted[di] = float(high.sum())
        if predicted[di] <= 0:
            continue
        area = _largest_connected_component_area_2d(high, connectivity=connectivity)
        largest[di] = float(area if area >= min_component_pixels else 0)

    return {
        'largest_component_area': largest,
        'predicted_area': predicted,
        'valid_area': valid_area,
    }


def _build_connected_area_depth_weights(depth_coords, volume, valid_mask=None, config=None):
    """根据预测连通面积和区域自适应尺度构造 Z 投影权重。"""
    cfg = DEFAULT_DEPTH_WEIGHT_CONFIG.copy()
    if config:
        cfg.update(config)
    cfg['connected_threshold'] = float(cfg.get('connected_threshold', 0.5))
    cfg['connected_connectivity'] = int(cfg.get('connected_connectivity', 8))
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        vol = np.squeeze(vol)
    if vol.ndim != 3:
        return np.ones(1, dtype=np.float32), {'method': 'connected_area_weighted', 'fallback_reason': 'invalid_volume'}

    depth = _pad_1d_coords(depth_coords, vol.shape[0]).astype(np.float32)
    threshold = float(cfg.get('connected_threshold', 0.5))
    connectivity = int(cfg.get('connected_connectivity', 8))
    min_pixels = int(cfg.get('connected_min_component_pixels', 1))
    stats = _connected_area_stats_by_depth(
        vol, valid_mask=valid_mask, threshold=threshold,
        connectivity=connectivity, min_component_pixels=min_pixels)
    largest = stats['largest_component_area'].astype(np.float32)
    predicted = stats['predicted_area'].astype(np.float32)
    diagnostics = {
        'method': 'connected_area_weighted',
        'threshold': threshold,
        'largest_component_area': largest,
        'predicted_area': predicted,
    }

    max_area = float(np.nanmax(largest)) if largest.size else 0.0
    if not np.isfinite(max_area) or max_area <= 0:
        weights = np.full(len(depth), 1.0 / max(len(depth), 1), dtype=np.float32)
        diagnostics.update({
            'fallback_reason': 'no_connected_component_above_threshold',
            'connected_area_fallback': 'uniform_valid_mean',
            'anchor_index': None,
            'anchor_depth': np.nan,
            'anchor_largest_component_area': 0.0,
        })
        return weights, diagnostics

    anchor_index = int(np.lexsort((np.arange(len(largest)), -predicted, -largest))[0])
    anchor_depth = float(depth[anchor_index])
    area_power = cfg.get('connected_area_power', None)
    if area_power is None:
        # Adapt the contrast by the number of supported layers. Sparse vertical
        # support keeps the area contrast mild; dense support sharpens it.
        occupied_layers = max(int(np.count_nonzero(largest > 0)), 1)
        area_power = float(np.clip(1.0 + np.log1p(occupied_layers) / 8.0,
                                  1.0, 2.0))
    else:
        area_power = float(area_power)
    if not np.isfinite(area_power) or area_power <= 0:
        area_power = 1.0
    area_score = np.power(np.clip(largest / max_area, 0.0, 1.0), area_power)

    sigma_value = cfg.get('connected_sigma_m')
    sigma_m = float(sigma_value) if sigma_value is not None else np.nan
    if not np.isfinite(sigma_m) or sigma_m <= 0:
        diffs = np.diff(np.sort(np.unique(depth)))
        diffs = diffs[np.isfinite(diffs) & (np.abs(diffs) > 1e-8)]
        median_dz = float(np.median(np.abs(diffs))) if len(diffs) else 1.0
        occupied = np.flatnonzero(largest > 0)
        layer_span = (float(np.ptp(depth[occupied])) if len(occupied) > 1 else median_dz)
        # Region-specific scale: use occupied depth span, with a minimum of two
        # layers, rather than the fixed geological 160--320 m prior.
        sigma_m = max(2.0 * median_dz, layer_span / 2.0, 1.0)
    diagnostics['connected_sigma_m'] = float(sigma_m)
    diagnostics['connected_area_power'] = float(area_power)
    depth_proximity = np.exp(-0.5 * np.square((depth - anchor_depth) / sigma_m)).astype(np.float32)

    floor_value = cfg.get('connected_floor')
    if floor_value is None:
        occupied_fraction = float(np.count_nonzero(largest > 0) / max(len(largest), 1))
        floor = float(np.clip(0.01 + 0.04 * (1.0 - occupied_fraction), 0.01, 0.05))
    else:
        floor = float(floor_value)
    if not np.isfinite(floor) or floor < 0:
        floor = 0.02
    diagnostics['connected_floor'] = float(floor)
    raw = floor + area_score * depth_proximity
    raw = np.asarray(raw, dtype=np.float32)
    if (not np.isfinite(raw).all()) or float(raw.sum()) <= 0:
        weights = np.full(len(depth), 1.0 / max(len(depth), 1), dtype=np.float32)
        diagnostics.update({
            'fallback_reason': 'invalid_connected_area_weights',
            'connected_area_fallback': 'uniform_valid_mean',
            'anchor_index': anchor_index,
            'anchor_depth': anchor_depth,
            'anchor_largest_component_area': float(largest[anchor_index]),
        })
        return weights, diagnostics

    weights = raw / max(float(raw.sum()), 1e-8)
    diagnostics.update({
        'anchor_index': anchor_index,
        'anchor_depth': anchor_depth,
        'anchor_largest_component_area': float(largest[anchor_index]),
        'area_score': area_score.astype(np.float32),
        'depth_proximity': depth_proximity,
        'raw_weights': raw,
        'weights': weights.astype(np.float32),
    })
    return weights.astype(np.float32), diagnostics


def compute_prospect_2d_range_stats(prospect_2d, voxel_meta=None, area_label=None,
                                    threshold=PRIMARY_ENVELOPE_THRESHOLD, map_source='prospect_2d_voxel'):
    """统计 2D 前景图中概率大于阈值的平面范围。"""
    p2d = np.asarray(prospect_2d, dtype=np.float32).squeeze()
    if p2d.ndim != 2:
        return pd.DataFrame([{
            'area': area_label, 'threshold_2d': threshold,
            'n_high_cells': 0, 'n_valid_cells': 0,
            'high_area_m2': 0.0, 'high_area_ratio': 0.0,
            'map_source': map_source, 'note': f'invalid p2d ndim={p2d.ndim}',
        }])
    H, W = p2d.shape
    x_coords = np.asarray((voxel_meta or {}).get('x_coords', np.arange(W)), dtype=np.float64)
    y_coords = np.asarray((voxel_meta or {}).get('y_coords', np.arange(H)), dtype=np.float64)
    if len(x_coords) < W:
        x_coords = _pad_1d_coords(x_coords, W).astype(np.float64)
    if len(y_coords) < H:
        y_coords = _pad_1d_coords(y_coords, H).astype(np.float64)
    x_coords = x_coords[:W]
    y_coords = y_coords[:H]

    valid2d = np.isfinite(p2d)
    if voxel_meta is not None and voxel_meta.get('valid_mask') is not None:
        vm = np.asarray(voxel_meta.get('valid_mask')).squeeze().astype(bool)
        if vm.ndim == 3 and vm.shape[1:] == p2d.shape:
            valid2d = valid2d & vm.any(axis=0)
        elif vm.ndim == 2 and vm.shape == p2d.shape:
            valid2d = valid2d & vm
    high = valid2d & (p2d > float(threshold))

    def _spacing(vals):
        vals = np.asarray(vals, dtype=np.float64)
        if len(vals) > 1:
            diffs = np.diff(np.sort(np.unique(vals)))
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            if len(diffs):
                return float(np.median(diffs))
        return 1.0

    dx = float((voxel_meta or {}).get('spacing', [None, None, None])[0] or _spacing(x_coords))
    dy = float((voxel_meta or {}).get('spacing', [None, None, None])[1] or _spacing(y_coords))
    cell_area = abs(dx * dy)
    row = {
        'area': area_label,
        'threshold_2d': float(threshold),
        'n_high_cells': int(high.sum()),
        'n_valid_cells': int(valid2d.sum()),
        'high_area_m2': float(high.sum() * cell_area),
        'high_area_ratio': float(high.sum() / max(int(valid2d.sum()), 1)),
        'x_min_m': np.nan, 'x_max_m': np.nan,
        'y_min_m': np.nan, 'y_max_m': np.nan,
        'x_center_m': np.nan, 'y_center_m': np.nan,
        'prob_mean_gt_threshold': np.nan,
        'prob_max': float(np.nanmax(p2d)) if np.isfinite(p2d).any() else np.nan,
        'map_source': map_source,
        'note': '',
    }
    if high.any():
        yy, xx = np.where(high)
        xs = x_coords[np.clip(xx, 0, len(x_coords) - 1)]
        ys = y_coords[np.clip(yy, 0, len(y_coords) - 1)]
        row.update({
            'x_min_m': float(xs.min() - dx / 2.0),
            'x_max_m': float(xs.max() + dx / 2.0),
            'y_min_m': float(ys.min() - dy / 2.0),
            'y_max_m': float(ys.max() + dy / 2.0),
            'x_center_m': float(xs.mean()),
            'y_center_m': float(ys.mean()),
            'prob_mean_gt_threshold': float(np.nanmean(p2d[high])),
        })
    else:
        row['note'] = 'no cells above threshold'
    return pd.DataFrame([row])


def compute_raw_probability_diagnostics(raw_volume, voxel_meta=None, area_label=None,
                                        thresholds=ENVELOPE_THRESHOLDS,
                                        geometry_mask=None):
    """汇总未锚定连续概率在有效支撑区内的尾部与连通性诊断。"""
    from scipy.ndimage import label

    volume = np.asarray(raw_volume, dtype=np.float32).squeeze()
    if volume.ndim == 2:
        volume = volume[np.newaxis, :, :]
    if volume.ndim != 3:
        raise ValueError(f'raw probability volume must be 3D, got {volume.shape}')
    valid = np.isfinite(volume)
    if geometry_mask is not None:
        gm = np.asarray(geometry_mask, dtype=bool).squeeze()
        if gm.shape != volume.shape:
            raise ValueError(f'geometry_mask shape {gm.shape} != volume {volume.shape}')
        valid &= gm
    if voxel_meta is not None and voxel_meta.get('valid_mask') is not None:
        support = np.asarray(voxel_meta['valid_mask']).squeeze().astype(bool)
        if support.shape != volume.shape:
            raise ValueError(f'valid_mask shape {support.shape} != volume {volume.shape}')
        valid &= support
    values = volume[valid]
    row = {
        'area': area_label,
        'map_source': 'raw_unanchored',
        'n_valid_voxels': int(valid.sum()),
        'prob_max': float(values.max()) if values.size else np.nan,
        'prob_p95': float(np.percentile(values, 95)) if values.size else np.nan,
        'prob_p99': float(np.percentile(values, 99)) if values.size else np.nan,
        'prob_p999': float(np.percentile(values, 99.9)) if values.size else np.nan,
    }
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    for threshold in thresholds:
        high = valid & (volume >= float(threshold))
        components, n_components = label(high, structure=structure)
        counts = np.bincount(components.ravel())[1:] if n_components else np.array([])
        suffix = str(int(round(float(threshold) * 100))).zfill(2)
        row[f'n_ge_{suffix}'] = int(high.sum())
        row[f'ratio_ge_{suffix}'] = float(high.sum() / max(int(valid.sum()), 1))
        row[f'n_components_ge_{suffix}'] = int(n_components)
        row[f'largest_component_ge_{suffix}'] = int(counts.max()) if counts.size else 0
    row['has_supported_high_probability'] = bool(
        row.get('n_ge_60', 0) > 0 and row.get('largest_component_ge_60', 0) >=
        MIN_ENVELOPE_COMPONENT_VOXELS)
    return pd.DataFrame([row])


def compute_orebody_occupancy_stats(raw_volume, voxel_meta=None, area_label=None,
                                    thresholds=ENVELOPE_THRESHOLDS,
                                    geometry_mask=None):
    """统计概率矿体在有效研究区三维空间中的占据比例。"""
    vol = np.asarray(raw_volume, dtype=np.float32).squeeze()
    if vol.ndim == 2:
        vol = vol[np.newaxis, :, :]
    if vol.ndim != 3:
        return pd.DataFrame()
    study_mask = np.isfinite(vol)
    if geometry_mask is not None:
        gm = np.asarray(geometry_mask, dtype=bool).squeeze()
        if gm.shape != vol.shape:
            raise ValueError(f'geometry_mask shape {gm.shape} != volume {vol.shape}')
        study_mask &= gm
    if voxel_meta is not None and voxel_meta.get('valid_mask') is not None:
        vm = np.asarray(voxel_meta.get('valid_mask')).squeeze().astype(bool)
        if vm.shape == vol.shape:
            study_mask = study_mask & vm
    spacing = (voxel_meta or {}).get('spacing', (1.0, 1.0, 1.0))
    dx, dy, dz = [float(v) for v in spacing[:3]] if len(spacing) >= 3 else (1.0, 1.0, 1.0)
    voxel_volume = abs(dx * dy * dz)
    study_valid = int(study_mask.sum())
    rows = []
    for th in thresholds:
        ore_mask = (vol >= float(th)) & study_mask
        n_ore = int(ore_mask.sum())
        rows.append({
            'area': area_label,
            'threshold': float(th),
            'domain': (voxel_meta or {}).get('output_domain', 'caller_supplied_valid_domain'),
            'study_valid_voxels': study_valid,
            'orebody_voxels': n_ore,
            'study_volume_m3': float(study_valid * voxel_volume),
            'orebody_volume_m3': float(n_ore * voxel_volume),
            'occupancy_ratio': float(n_ore / max(study_valid, 1)),
            'occupancy_percent': float(100.0 * n_ore / max(study_valid, 1)),
            'z_axis_mode': (voxel_meta or {}).get('z_axis_mode', ''),
            'reference_elevation': (voxel_meta or {}).get('reference_elevation', np.nan),
        })
    return pd.DataFrame(rows)


def compute_grade_volume_quantity(occupancy_fraction, grade_pct,
                                  voxel_meta=None, support_mask=None,
                                  expected_grade_pct=None, area_label=None,
                                  occupancy_source=(
                                      'predicted_mineralized_occupancy_fraction'),
                                  grade_source='conditional_grade_pct',
                                  grade_unit='percent'):
    """Compute continuous voxel grade-volume quantity on an aligned 3-D grid.

    ``occupancy_fraction`` is the fraction of each physical voxel occupied by
    mineralization.  It is deliberately separate from probability and binary
    classification fields: neither ``prospect_volume_raw`` nor
    ``prospect_volume`` is accepted implicitly as a physical fill fraction.
    """
    occupancy = np.asarray(occupancy_fraction, dtype=np.float64)
    grade = np.asarray(grade_pct, dtype=np.float64)
    if occupancy.ndim != 3 or grade.ndim != 3:
        raise ValueError(
            f'occupancy_fraction and grade_pct must be 3-D, got '
            f'{occupancy.shape} and {grade.shape}')
    if occupancy.shape != grade.shape:
        raise ValueError(
            f'occupancy_fraction shape {occupancy.shape} != '
            f'grade_pct shape {grade.shape}')

    meta = voxel_meta or {}
    spacing = tuple(meta.get('spacing', (1.0, 1.0, 1.0)))
    if len(spacing) < 3:
        raise ValueError(f'voxel spacing must contain dx, dy, dz: {spacing!r}')
    dx, dy, dz = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    voxel_volume_m3 = abs(dx * dy * dz)
    if not np.isfinite(voxel_volume_m3) or voxel_volume_m3 <= 0:
        raise ValueError(f'voxel spacing must define a positive volume: {spacing!r}')

    if np.any(np.isfinite(occupancy) & ((occupancy < 0.0) | (occupancy > 1.0))):
        raise ValueError('occupancy_fraction finite values must be in [0, 1]')

    spatial_mask = np.ones(occupancy.shape, dtype=bool)
    for name, invert in (
            ('valid_mask', False), ('inference_domain_mask', False),
            ('padding_mask', True)):
        value = meta.get(name)
        if value is None:
            continue
        value = np.asarray(value, dtype=bool)
        if value.shape != occupancy.shape:
            raise ValueError(
                f'{name} shape {value.shape} != grid shape {occupancy.shape}')
        spatial_mask &= ~value if invert else value

    if support_mask is None:
        support = np.ones(occupancy.shape, dtype=bool)
        support_source = 'implicit_spatial_validity'
    else:
        support = np.asarray(support_mask, dtype=bool)
        if support.shape != occupancy.shape:
            raise ValueError(
                f'grade support mask shape {support.shape} != '
                f'grid shape {occupancy.shape}')
        support_source = 'grade_support_mask'

    finite_occupancy = np.isfinite(occupancy)
    finite_grade = np.isfinite(grade)
    occupied = spatial_mask & finite_occupancy & (occupancy > 0.0)
    valid = occupied & finite_grade & support
    effective_volume = occupancy * voxel_volume_m3
    effective_orebody_volume = float(effective_volume[valid].sum())
    grade_volume = float((grade[valid] * effective_volume[valid]).sum())
    weighted_grade = (grade_volume / effective_orebody_volume
                      if effective_orebody_volume > 0 else np.nan)

    result = {
        'area': area_label,
        'supported': bool(effective_orebody_volume > 0),
        'status': ('supported' if effective_orebody_volume > 0
                   else 'no_valid_grade_volume'),
        'reason': (None if effective_orebody_volume > 0
                   else 'no finite occupied grade-supported voxels'),
        'effective_orebody_volume_m3': effective_orebody_volume,
        'conditional_grade_volume_pct_m3': grade_volume,
        'weighted_conditional_grade_pct': weighted_grade,
        'voxel_volume_m3': float(voxel_volume_m3),
        'occupied_voxel_count': int(occupied.sum()),
        'grade_supported_voxel_count': int(valid.sum()),
        'valid_voxel_count': int(spatial_mask.sum()),
        'excluded_invalid_or_domain_voxels': int((~spatial_mask).sum()),
        'excluded_nonfinite_occupancy_voxels': int(
            (spatial_mask & ~finite_occupancy).sum()),
        'excluded_nonfinite_grade_voxels': int(
            (occupied & ~finite_grade).sum()),
        'excluded_unsupported_grade_voxels': int(
            (occupied & finite_grade & ~support).sum()),
        'spacing': [dx, dy, dz],
        'occupancy_source': str(occupancy_source),
        'grade_source': str(grade_source),
        'grade_unit': str(grade_unit),
        'quantity_unit': '%·m³' if str(grade_unit) == 'percent' else
                         f'{grade_unit}·m³',
        'grade_semantics': 'conditional_grade_on_supported_occupied_voxels',
        'support_mask_source': support_source,
        'mask_semantics': 'valid_and_inference_domain_without_padding',
    }
    if expected_grade_pct is not None:
        expected = np.asarray(expected_grade_pct, dtype=np.float64).squeeze()
        if expected.shape != occupancy.shape:
            raise ValueError(
                f'expected_grade_pct shape {expected.shape} != '
                f'grid shape {occupancy.shape}')
        expected_valid = valid & np.isfinite(expected)
        expected_volume = float(
            (expected[expected_valid] * effective_volume[expected_valid]).sum())
        result['expected_grade_volume_pct_m3'] = expected_volume
        result['weighted_expected_grade_pct'] = (
            expected_volume / effective_orebody_volume
            if effective_orebody_volume > 0 else np.nan)
        result['expected_grade_source'] = 'expected_grade_pct'
    return result


def build_voxel_semantic_artifact(result):
    """Build compact masks and publishable lithology semantics for one area."""
    meta = result.get('voxel_meta') or {}
    valid = np.asarray(meta.get('valid_mask'), dtype=bool)
    evidence = np.asarray(
        meta.get('lith_evidence_mask', np.zeros_like(valid)), dtype=bool)
    if valid.shape != evidence.shape:
        raise ValueError(f'valid/evidence shape mismatch: {valid.shape} vs {evidence.shape}')
    state = np.zeros(valid.shape, dtype=np.uint8)
    state[valid & ~evidence] = 1
    state[valid & evidence] = 2

    semantics = result.get('voxel_semantics') or {}
    lith_prob = semantics.get('lithology_probabilities')
    lith_keys = list(semantics.get(
        'lithology_keys', ['mudstone', 'siltstone', 'sandstone']))
    dominant = np.zeros(valid.shape, dtype=np.int8)
    confidence = np.full(valid.shape, np.nan, dtype=np.float32)
    margin = np.full(valid.shape, np.nan, dtype=np.float32)
    if lith_prob is not None:
        lith_prob = np.asarray(lith_prob, dtype=np.float32)
        if lith_prob.shape[1:] != valid.shape:
            raise ValueError(
                f'lithology probability shape {lith_prob.shape} != {valid.shape}')
        order = np.argsort(lith_prob, axis=0)
        top = np.take_along_axis(lith_prob, order[-1:], axis=0)[0]
        second = np.take_along_axis(lith_prob, order[-2:-1], axis=0)[0]
        publish = state == 2
        dominant[publish] = (order[-1][publish] + 1).astype(np.int8)
        confidence[publish] = top[publish]
        margin[publish] = top[publish] - second[publish]
    else:
        lith_prob = np.full((len(lith_keys), *valid.shape), np.nan, dtype=np.float32)

    raw = np.asarray(
        result.get('prospect_volume_raw', np.zeros(valid.shape)),
        dtype=np.float32).squeeze()
    binary = np.asarray(
        result.get('prospect_volume', np.zeros(valid.shape)),
        dtype=np.float32).squeeze().astype(np.uint8)
    return {
        'valid_mask': valid,
        'lith_evidence_mask': evidence,
        'voxel_semantic_code': state,
        'target_observed_raw': np.asarray(
            meta.get('target_raw_any_overlap', meta.get('target_raw', np.zeros(valid.shape))),
            dtype=np.uint8),
        'target_observed_fractional': np.asarray(
            meta.get('target_raw_fractional', meta.get('target_raw', np.zeros(valid.shape))),
            dtype=np.float32),
        'target_observed_conflict': np.asarray(
            meta.get('target_raw_conflict', np.zeros(valid.shape)), dtype=np.uint8),
        'target_train_dilated': np.asarray(
            meta.get('target_train', np.zeros(valid.shape)), dtype=np.uint8),
        'probability_raw': raw,
        'probability_binary': binary,
        'lithology_probabilities': lith_prob,
        'predicted_dominant_lithology': dominant,
        'lithology_confidence': confidence,
        'lithology_margin': margin,
        'lithology_keys': lith_keys,
    }


# ==============================================================================
# v0.6.2: 阈值扫描 — 在验证集上选最佳阈值
# ==============================================================================

def scan_threshold_validation(y_true, y_pred, valid_mask=None,
                               thresholds=None, metric='mcc', support_kwargs=None):
    """
    在验证集上扫描阈值, 按指定指标选最优。

    参数:
      y_true: (N,) 真值
      y_pred: (N,) 预测概率
      valid_mask: (N,) bool — 只在有效区域内评估 (None=全部)
       thresholds: 扫描范围, None=0.05~0.99 step 0.01
       metric: 'mcc' | 'f1' | 'youden' | 'accuracy' | 'balanced_accuracy'
       support_kwargs: caller's split support gates (e.g. area validation
         min_samples); defaults to check_val_support defaults.

    返回:
      best_threshold: float
      best_score: float
      scan_results: dict {threshold: score}
    """
    from sklearn.metrics import matthews_corrcoef, f1_score

    y_true = np.asarray(y_true).flatten().astype(int)
    y_pred = np.asarray(y_pred).flatten()

    support = check_val_support(y_true, valid_mask=valid_mask, **(support_kwargs or {}))
    if not support['ok']:
        print(f"  threshold scan skipped: {support['reason']}")
        return 0.5, float('nan'), {}

    if valid_mask is not None:
        mask = np.asarray(valid_mask).flatten().astype(bool)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        print(f"  阈值扫描: valid_mask内 {len(y_true)}/{len(mask)} 样本 "
              f"({100*len(y_true)/max(len(mask),1):.1f}%)")

    if metric not in ('mcc', 'f1', 'youden', 'accuracy', 'balanced_accuracy'):
        raise ValueError(f'Unsupported threshold scan metric: {metric}')
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.0, 0.01), 2)

    best_threshold = 0.5
    best_score = -np.inf
    scan_results = {}

    for t in thresholds:
        y_bin = (y_pred >= t).astype(int)
        if metric == 'mcc':
            score = matthews_corrcoef(y_true, y_bin)
        elif metric == 'youden':
            tp = ((y_true == 1) & (y_bin == 1)).sum()
            tn = ((y_true == 0) & (y_bin == 0)).sum()
            fp = ((y_true == 0) & (y_bin == 1)).sum()
            fn = ((y_true == 1) & (y_bin == 0)).sum()
            tpr = tp / max(tp + fn, 1)
            tnr = tn / max(tn + fp, 1)
            score = tpr + tnr - 1.0  # Youden's J
        elif metric == 'accuracy':
            score = float((y_bin == y_true).mean())
        elif metric == 'balanced_accuracy':
            tpr = ((y_true == 1) & (y_bin == 1)).sum() / max((y_true == 1).sum(), 1)
            tnr = ((y_true == 0) & (y_bin == 0)).sum() / max((y_true == 0).sum(), 1)
            score = 0.5 * (tpr + tnr)
        elif metric == 'f1':
            score = f1_score(y_true, y_bin, zero_division=0)
        elif metric == 'ap':
            # 用 PR-F1 近似
            score = f1_score(y_true, y_bin, zero_division=0)
        else:
            score = f1_score(y_true, y_bin, zero_division=0)

        scan_results[float(t)] = float(score)
        if score > best_score:
            best_score = score
            best_threshold = float(t)

    print(f"  最佳阈值: {best_threshold:.3f} ({metric}={best_score:.4f})")
    print(f"    正样本率@best: {(y_pred >= best_threshold).mean():.3%}")
    return best_threshold, best_score, scan_results


def _mask_count_entry(name, mask):
    mask = np.asarray(mask, dtype=bool)
    return {'name': str(name), 'count': int(mask.sum())}


def check_val_support(y_true, valid_mask=None, voxel_meta=None, n_holes=None,
                      min_samples=200, min_positive=30, min_negative=30,
                      min_holes=2, split_name='validation'):
    """Return one auditable support decision for formal split labels."""
    y_grid = np.asarray(y_true)
    if y_grid.ndim == 0:
        y_grid = y_grid.reshape(1)
    if voxel_meta is not None and valid_mask is None:
        # Some callers keep the target flattened while metadata retains the
        # original grid masks. Restore the grid shape before mask construction.
        for mask_name in (
                'classification_eval_mask',
                'classification_observation_mask',
                'inference_support_mask',
                'valid_mask'):
            candidate = voxel_meta.get(mask_name)
            if candidate is None:
                continue
            candidate_shape = np.asarray(candidate).shape
            if candidate_shape != y_grid.shape:
                if np.asarray(candidate).size != y_grid.size:
                    raise ValueError(
                        f'{split_name} target shape {y_grid.shape} is incompatible '
                        f'with {mask_name} shape {candidate_shape}')
                y_grid = y_grid.reshape(candidate_shape)
            break
    if voxel_meta is not None and valid_mask is None:
        valid_mask, _, _ = build_classification_evaluation_mask(
            y_grid, voxel_meta=voxel_meta, split_name=split_name,
            return_diagnostics=True)
    y = y_grid.reshape(-1)
    if valid_mask is None:
        mask = np.ones(y.shape, dtype=bool)
    else:
        mask_value = np.asarray(valid_mask, dtype=bool)
        if mask_value.shape != y_grid.shape:
            if mask_value.size != y.size:
                raise ValueError(
                    f'{split_name} support mask shape {mask_value.shape} '
                    f'is incompatible with target shape {y_grid.shape}')
            mask_value = mask_value.reshape(y_grid.shape)
        mask = mask_value.reshape(-1)
    selected = y[mask & np.isfinite(y)]
    positive_count = int((selected > 0.5).sum())
    negative_count = int((selected <= 0.5).sum())
    n_valid = int(selected.size)
    if n_holes is None and voxel_meta is not None:
        for key in ('validation_hole_count', 'n_validation_holes', 'n_holes'):
            if voxel_meta.get(key) is not None:
                n_holes = int(voxel_meta[key])
                break
        if n_holes is None:
            for key in ('observation_hole_keys', 'validation_hole_keys', 'hole_ids'):
                values = voxel_meta.get(key)
                if values is not None:
                    n_holes = len(values)
                    break
    status = 'usable'
    reason = None
    if n_valid == 0:
        status, reason = (
            f'insufficient_no_{split_name}',
            f'no_formal_{split_name}_labels')
    elif n_holes is not None and n_holes < min_holes:
        status, reason = (
            'insufficient_one_hole',
            f'{split_name}_holes={n_holes} < {min_holes}')
    elif n_valid < min_samples:
        status, reason = (
            'insufficient_voxels',
            f'{split_name}_n_valid={n_valid} < {min_samples}')
    elif positive_count < min_positive or negative_count < min_negative:
        status, reason = 'insufficient_classes', (
            f'positive={positive_count}/{min_positive}, negative={negative_count}/{min_negative}')
    return {
        'ok': status == 'usable',
        'status': status,
        'reason': reason,
        'n_valid': n_valid,
        'positive_count': positive_count,
        'negative_count': negative_count,
        'positive_ratio': positive_count / max(n_valid, 1),
        'n_holes': n_holes,
        'min_samples': int(min_samples),
        'min_positive': int(min_positive),
        'min_negative': int(min_negative),
        'min_holes': int(min_holes),
    }
def build_classification_evaluation_mask(y_true, voxel_meta=None,
                                         split_name='unknown',
                                         return_diagnostics=False):
    """Build the same classification evaluation mask used by split reports."""
    yt = np.asarray(y_true)
    if yt.ndim == 0:
        yt = yt.reshape(1)
    vm_value = None
    support_name = None
    mask_source = 'implicit_all_true'
    raw_counts = {}
    cumulative_counts = []
    if voxel_meta is not None:
        vm_value = voxel_meta.get('inference_support_mask')
        if vm_value is not None:
            support_name = 'inference_support_mask'
        if vm_value is None:
            vm_value = voxel_meta.get('valid_mask')
            if vm_value is not None:
                support_name = 'valid_mask'
        if vm_value is None:
            # Read legacy artifacts, but never emit or prefer this alias for new data.
            vm_value = voxel_meta.get('support_mask')
            if vm_value is not None:
                support_name = 'support_mask'
    if vm_value is not None:
        vm = np.asarray(vm_value, dtype=bool).copy()
        if vm.shape != yt.shape:
            raise RuntimeError(
                f"[{split_name}] valid_mask形状不匹配: "
                f"{vm.shape} vs {yt.shape}")
        mask_source = support_name or 'valid_mask'
    else:
        vm = np.ones(yt.shape, dtype=bool)
    raw_counts[support_name or 'valid_mask'] = int(vm.sum())
    cumulative_counts.append(_mask_count_entry(support_name or 'valid_mask', vm))
    if voxel_meta is not None:
        for mask_name, invert in (
                ('inference_domain_mask', False), ('padding_mask', True)):
            mask_value = voxel_meta.get(mask_name)
            if mask_value is None:
                continue
            mask = np.asarray(mask_value, dtype=bool)
            if mask.shape != yt.shape:
                raise RuntimeError(
                    f"[{split_name}] {mask_name}形状不匹配: "
                    f"{mask.shape} vs {yt.shape}")
            raw_counts[mask_name] = int(mask.sum())
            vm = vm & (~mask if invert else mask)
            cumulative_counts.append(_mask_count_entry(
                ('not_' if invert else '') + mask_name, vm))
        if mask_source == 'support_mask':
            mask_source = 'legacy_support_mask'
    classification_value = ((voxel_meta or {}).get(
        'classification_eval_mask') if voxel_meta is not None else None)
    classification_name = 'classification_eval_mask'
    if classification_value is None:
        classification_value = ((voxel_meta or {}).get(
            'classification_observation_mask') if voxel_meta is not None else None)
        classification_name = 'classification_observation_mask'
    if classification_value is not None:
        classification_mask = np.asarray(classification_value, dtype=bool)
        if classification_mask.shape != yt.shape:
            raise RuntimeError(
                f"[{split_name}] classification_observation_mask形状不匹配: "
                f"{classification_mask.shape} vs {yt.shape}")
        raw_counts[classification_name] = int(
            classification_mask.sum())
        vm = vm & classification_mask
        cumulative_counts.append(_mask_count_entry(
            classification_name, vm))
        if classification_name == 'classification_eval_mask':
            mask_source = 'inference_support_and_classification_eval'
        else:
            mask_source = ('legacy_support_and_classification_observation'
                           if mask_source == 'legacy_support_mask' else
                           'valid_and_classification_observation')
    diagnostics = {
        'split': split_name,
        'shape': list(yt.shape),
        'n_total': int(vm.size),
        'raw_counts': raw_counts,
        'cumulative_counts': cumulative_counts,
        'final_count': int(vm.sum()),
        'mask_source': mask_source,
    }
    if return_diagnostics:
        return vm, mask_source, diagnostics
    return vm, mask_source


def _fixed_threshold_split_evaluation(y_true, y_pred, voxel_meta,
                                      threshold, split_name):
    """在指定 split 上使用冻结阈值评价，不执行任何阈值搜索。

    The evaluation domain is the intersection of spatial support and reliable
    classification evidence.  Legacy metadata without the evidence mask keeps
    the historical valid-mask behavior, but reports that semantic downgrade.
    """
    yt = np.asarray(y_true).squeeze()
    yp = np.asarray(y_pred).squeeze()
    if yt.shape != yp.shape:
        raise RuntimeError(
            f"[{split_name}] target/prediction shape不匹配: "
            f"{yt.shape} vs {yp.shape}")
    if yt.ndim == 0:
        yt = yt.reshape(1)
        yp = yp.reshape(1)
    vm, mask_source, mask_diagnostics = build_classification_evaluation_mask(
        yt, voxel_meta=voxel_meta, split_name=split_name,
        return_diagnostics=True)
    vm &= np.isfinite(yt) & np.isfinite(yp)
    mask_diagnostics['finite_count'] = int(vm.sum())
    mask_source = f'{mask_source}_and_finite'
    yt_valid = yt[vm]
    yp_valid = yp[vm]
    if len(yt_valid) == 0:
        return None, {'split': split_name, 'n_valid': 0,
                      'n_total': int(vm.size),
                      'evaluation_mask_semantics': mask_source,
                      'warning': 'no_valid_voxels',
                      'mask_diagnostics': mask_diagnostics}
    metrics = ProspectMetrics(
        yt_valid, yp_valid, threshold=float(threshold), mode='binary')
    details = {
        'split': split_name,
        'threshold': float(threshold),
        'n_valid': int(vm.sum()),
        'n_total': int(vm.size),
        'positive_count': int((yt_valid > 0.5).sum()),
        'negative_count': int((yt_valid <= 0.5).sum()),
        'positive_ratio': float(yt_valid.mean()),
        'has_both_classes': bool(np.unique(yt_valid).size >= 2),
        'evaluation_mask_semantics': mask_source,
        'mask_diagnostics': mask_diagnostics,
    }
    return metrics, details


# ==============================================================================
# v0.6.2: 有效掩膜内评估
# ==============================================================================

def evaluate_on_valid_mask(y_true, y_pred, valid_mask,
                            thresholds=None, prefix='valid'):
    """
    只在 valid_mask 内评估模型性能 (排除填充区/无钻孔支撑区)。

    参数:
      y_true: (D,H,W) 或 (N,) — 真值网格
      y_pred: (D,H,W) 或 (N,) — 预测网格
      valid_mask: (D,H,W) 或 (N,) bool
      thresholds: 阈值扫描范围
      prefix: 日志前缀

    返回:
      metrics: dict {
        'valid_auc', 'valid_ap', 'valid_f1', 'valid_mcc',
        'best_threshold', 'high_prob_ratio', 'n_valid', 'n_total'
      }
    """
    from sklearn.metrics import roc_auc_score, average_precision_score, \
        matthews_corrcoef, f1_score

    yt = np.asarray(y_true).flatten()
    yp = np.asarray(y_pred).flatten()
    vm = np.asarray(valid_mask).flatten().astype(bool)

    n_total = len(yt)
    n_valid = int(vm.sum())
    yt_v = yt[vm]
    yp_v = yp[vm]

    if n_valid < 10:
        return {'n_valid': n_valid, 'n_total': n_total,
                'warning': 'valid_mask too small'}

    # ── 基础指标 (valid_mask内) ──
    try:
        auc = roc_auc_score(yt_v, yp_v)
    except Exception:
        auc = 0.5
    try:
        ap = average_precision_score(yt_v, yp_v)
    except Exception:
        ap = 0.0

    # ── 扫描最佳阈值 (MCC) ──
    best_t, best_mcc, _ = scan_threshold_validation(
        yt_v, yp_v, valid_mask=None, thresholds=thresholds, metric='mcc')
    y_bin = (yp_v >= best_t).astype(int)
    f1 = f1_score(yt_v, y_bin, zero_division=0)

    # ── 高值候选区 ──
    high_mask = yp_v >= best_t
    n_high = int(high_mask.sum())
    if n_high > 0:
        high_precision = yt_v[high_mask].mean()
    else:
        high_precision = 0.0

    metrics = {
        'valid_auc': float(auc),
        'valid_ap': float(ap),
        'valid_f1': float(f1),
        'valid_mcc': float(best_mcc),
        'best_threshold': float(best_t),
        'high_prob_ratio': n_high / max(n_valid, 1),
        'high_prob_precision': float(high_precision),
        'n_valid': n_valid,
        'n_total': n_total,
        'valid_positive_ratio': float(yt_v.mean()),
    }

    print(f"\n  [{prefix}] 有效掩膜内评估 (n={n_valid}/{n_total}):")
    print(f"    AUC={auc:.4f}  AP={ap:.4f}  F1={f1:.4f}  MCC={best_mcc:.4f}")
    print(f"    最佳阈值={best_t:.3f}  高值候选区={n_high}/{n_valid} "
          f"({100*n_high/max(n_valid,1):.1f}%)  精度={high_precision:.3f}")
    print(f"    正样本率: {yt_v.mean():.3%}")

    return metrics


# ==============================================================================
# v0.6.2: 体素通道压缩 — 只压缩 core, 不碰 derived/thickness
# ==============================================================================

_VOXEL_PHYSICAL_CHANNEL_PREFIXES = (
    'redox_',           # redox_index (合并后)
    'dist_to_',         # 距离特征
    'radon_',           # 氡气
    'in_sandstone',     # 砂岩掩膜
    'sandstone_score',  # 渗透率
    'host_quality',     # 主岩质量
    'proximity_',       # 界面邻近度
    'lateral_',         # 侧向连通性
    'min_continuity',   # 矿化连续性
)

_VOXEL_EXCLUDE_PREFIXES = (
    # v0.6.3: 放弃通道压缩, 所有通道全部计入体素模型
)


def compress_voxel_channels(core_features, core_channel_names):
    """
    v0.6.2: 只压缩 core 通道，不碰 derived/thickness。

    参数:
      core_features: (n_core, D, H, W) ndarray or None — core 通道数据
      core_channel_names: list[str] — core 通道名称

    返回:
      core_comp: (n_kept, D, H, W) ndarray or None — 压缩后的 core
      keep_names: list[str] — 保留的 core 通道名
      keep_map: dict {old_idx: new_idx} — 原 core 索引到新 core 索引的映射
    """
    kept_indices = []
    kept_names = []

    for i, col in enumerate(core_channel_names):
        col_lower = col.lower()
        # 排除 one-hot 前缀
        if any(col_lower.startswith(p) for p in _VOXEL_EXCLUDE_PREFIXES):
            continue
        # 保留物理前缀
        keep = any(col_lower.startswith(p) for p in _VOXEL_PHYSICAL_CHANNEL_PREFIXES)
        # 额外保留: target, depth, 厚度相关的特征(非厚度块本身)
        if not keep:
            if any(kw in col_lower for kw in ['depth_', 'elevation_']):
                keep = True
        # 未知列: 保守保留
        if not keep:
            keep = True

        if keep:
            kept_indices.append(i)
            kept_names.append(col)

    n_orig = len(core_channel_names)
    n_kept = len(kept_indices)
    n_removed = n_orig - n_kept
    if n_removed > 0:
        removed = [core_channel_names[i] for i in range(n_orig) if i not in kept_indices]
        print(f"  体素通道压缩: {n_orig}→{n_kept} (移除{len(removed)}个one-hot: "
              f"{removed[:6]}{'...' if len(removed)>6 else ''})")

    core_comp = None
    if core_features is not None:
        core_comp = core_features[kept_indices]  # (n_kept, D, H, W)

    # 原索引 → 新索引映射
    keep_map = {old: new for new, old in enumerate(kept_indices)}

    return core_comp, kept_names, keep_map


# ==============================================================================
# 高值体素工具函数 (用于 GNNWR 精化预测 + Shapley 分析)
# ==============================================================================

def _select_refinement_volume(area_result):
    """Select the continuous probability field for high-value refinement.

    Binary ``prospect_volume`` is retained only as an explicit compatibility
    fallback for legacy artifacts that predate ``prospect_volume_raw``.
    """
    raw = area_result.get('prospect_volume_raw')
    if raw is not None:
        return np.asarray(raw), 'prospect_volume_raw'
    binary = area_result.get('prospect_volume')
    if binary is None:
        return None, 'missing_probability_volume'
    warnings.warn(
        'prospect_volume_raw 缺失；高值精化回退二值 prospect_volume，语义降级',
        RuntimeWarning, stacklevel=2)
    return np.asarray(binary), 'prospect_volume_binary_fallback'


def select_high_value_voxels(prospect_volume, threshold=0.5, valid_mask=None):
    """
    从 ASPNN 前景体中选取高值体素 (概率 > threshold), 用于后续 GNNWR 精化预测。

    参数:
      prospect_volume: (D, H, W) 前景概率体
      threshold: 高值筛选阈值

    返回:
      high_mask: (D, H, W) bool 数组
      high_indices: (N, 3) 体素 (z, y, x) 索引
      high_probs: (N,) ASPNN 预测概率
      n_high: int
    """
    vol = np.asarray(prospect_volume).squeeze()
    if vol.ndim == 2:
        vol = vol[np.newaxis, :, :]
    if vol.ndim != 3:
        raise ValueError(f'prospect_volume must be 2-D or 3-D, got {vol.shape}')
    if valid_mask is None:
        domain = np.ones_like(vol, dtype=bool)
    else:
        domain = np.asarray(valid_mask, dtype=bool)
        if domain.shape != vol.shape:
            raise ValueError(
                f'valid_mask shape {domain.shape} != volume shape {vol.shape}')
    high_mask = domain & np.isfinite(vol) & (vol > threshold)
    high_indices = np.column_stack(np.where(high_mask))
    high_probs = vol[high_mask]
    n_high = len(high_probs)
    print(f"  高值体素: threshold={threshold} → {n_high}/{vol.size} "
          f"({100*n_high/vol.size:.2f}%)")
    return high_mask, high_indices, high_probs, n_high


def _targets_at_voxel_indices(target_grid, high_indices, expected_shape,
                              expected_count=None):
    """Extract optional binary targets at ordered ``(z, y, x)`` indices."""
    if target_grid is None:
        return None

    def fail(message):
        warnings.warn(f'[ore_body][WARN] {message}; 按无标签高值群体处理',
                      RuntimeWarning, stacklevel=2)
        return None

    target = np.asarray(target_grid).squeeze()
    if target.ndim == 2:
        target = target[np.newaxis, :, :]
    expected_shape = tuple(int(v) for v in expected_shape)
    if target.ndim != 3 or target.shape != expected_shape:
        return fail(f'target grid shape {target.shape} != prospect shape {expected_shape}')

    raw_indices = np.asarray(high_indices)
    if raw_indices.ndim != 2 or raw_indices.shape[1] != 3:
        return fail(f'high_indices shape {raw_indices.shape} 不是 (N, 3)')
    if not np.issubdtype(raw_indices.dtype, np.integer):
        try:
            numeric = raw_indices.astype(np.float64)
        except (TypeError, ValueError):
            return fail('high_indices 含非数值坐标')
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            return fail('high_indices 必须是有限整数坐标')
        indices = numeric.astype(np.int64)
    else:
        indices = raw_indices.astype(np.int64, copy=False)

    count = len(indices)
    if expected_count is not None and count != int(expected_count):
        return fail(f'high_indices 数量 {count} != n_high {int(expected_count)}')
    limits = np.asarray(target.shape, dtype=np.int64)
    if count and ((indices < 0).any() or (indices >= limits).any()):
        return fail('high_indices 含越界 (z, y, x) 坐标')

    values = np.asarray(target[tuple(indices.T)]).reshape(-1)
    if len(values) != count:
        return fail(f'提取标签数 {len(values)} != 高值体素数 {count}')
    try:
        numeric_values = values.astype(np.float64)
    except (TypeError, ValueError):
        return fail('高值体素 target 含非数值标签')
    if not np.isfinite(numeric_values).all():
        return fail('高值体素 target 含 NaN/Inf')
    if not np.isin(numeric_values, [0.0, 1.0]).all():
        return fail('高值体素 target 不是二元 0/1 标签')
    return numeric_values.astype(np.int8)


def extract_high_voxel_features(geo_features, high_indices, voxel_meta,
                                 include_thickness=True):
    """
    从地质特征体中提取高值体素的特征向量与空间坐标。

    参数:
      geo_features: (C, D, H, W) 地质特征体
      high_indices: (N, 3) 体素 (z, y, x) 索引
      voxel_meta: dict {x_coords, y_coords, z_coords, spacing, origin, thickness_channel_idx}
      include_thickness: 是否提取厚度特征 (v0.5.1)

    返回:
      X_high: (N, C) 特征值 (含厚度列)
      spatial_high: (N, 3) 空间坐标 (x, y, z)
      thick_vals: (N,) 厚度值 (连续log1p), 若include_thickness=False则为None
    """
    gf = np.asarray(geo_features)
    if gf.ndim == 3:
        gf = gf[np.newaxis, :, :, :]
    C = gf.shape[0]
    N = len(high_indices)

    X_high = np.zeros((N, C), dtype=np.float32)
    for i, (z, y, x) in enumerate(high_indices):
        # v0.6.2: 边界保护 — 防止 index out of bounds
        z_safe = min(max(z, 0), gf.shape[1] - 1)
        y_safe = min(max(y, 0), gf.shape[2] - 1)
        x_safe = min(max(x, 0), gf.shape[3] - 1)
        X_high[i] = gf[:, z_safe, y_safe, x_safe]

    xc = voxel_meta.get('x_coords', np.arange(gf.shape[3]))
    yc = voxel_meta.get('y_coords', np.arange(gf.shape[2]))
    zc = voxel_meta.get('z_coords', np.arange(gf.shape[1]))

    spatial_high = np.zeros((N, 3), dtype=np.float32)
    for i, (z, y, x) in enumerate(high_indices):
        z_safe = min(max(z, 0), len(zc) - 1)
        y_safe = min(max(y, 0), len(yc) - 1)
        x_safe = min(max(x, 0), len(xc) - 1)
        spatial_high[i, 0] = xc[x_safe]
        spatial_high[i, 1] = yc[y_safe]
        spatial_high[i, 2] = zc[z_safe]

    # ── v0.5.1: 提取厚度值 ──
    thick_vals = None
    if include_thickness and 'thickness_channel_idx' in voxel_meta:
        tci = voxel_meta['thickness_channel_idx']
        thick_vals = X_high[:, tci].copy()

    return X_high, spatial_high, thick_vals


def extract_asppn_orebody_range_and_depth_gaps(
        prospect_volume, voxel_meta, area_label=None, raw_volume=None,
        threshold=None, min_ore_voxels_per_slice=1, min_gap_slices=1):
    """
    提取 ASPNN 预测矿体的整体 XY/Z/深度范围, 并识别垂向中间间断深度。

    该函数服务于 ASPNN 图件输出模块: 不按连通域拆分多个 XYZ 范围,
    只输出预测矿体整体范围；若矿体在首个含矿层与最后一个含矿层之间
    存在空层, 则在 gap_df 中记录这些间断发生的深度范围。

    参数:
      prospect_volume: (D,H,W) 二值 ASPNN 预测矿体体, 优先使用。
      voxel_meta: dict, 至少包含 x_coords/y_coords/z_coords/spacing。
      area_label: 矿区标签, 如 'area1'。
      raw_volume: (D,H,W) 连续概率体, 用于概率统计或阈值回退。
      threshold: 当 prospect_volume 为空时, raw_volume 的范围诊断阈值；
        未指定时使用统一的 PRIMARY_ENVELOPE_THRESHOLD。
      min_ore_voxels_per_slice: 单个 Z 层至少多少含矿体素才认为该层含矿。
      min_gap_slices: 连续空层至少多少层才记录为中间间断。

    返回:
      range_df: 每个 area 一行的整体范围表。
      gap_df: 每个垂向中间间断一行的深度表。
    """
    range_columns = [
        'area', 'has_orebody', 'n_ore_voxels', 'volume_m3',
        'x_min_m', 'x_max_m', 'y_min_m', 'y_max_m', 'z_min_m', 'z_max_m',
        'depth_min_m', 'depth_max_m',
        'x_center_m', 'y_center_m', 'z_center_m',
        'bbox_x_m', 'bbox_y_m', 'bbox_z_m',
        'prob_mean', 'prob_max',
        'study_valid_voxels', 'orebody_voxels', 'study_volume_m3',
        'orebody_volume_m3', 'occupancy_ratio', 'occupancy_percent',
        'has_depth_gap', 'n_depth_gaps', 'gap_depths_m',
        'threshold', 'min_ore_voxels_per_slice', 'min_gap_slices',
        'mask_source', 'depth_note',
    ]
    gap_columns = [
        'area', 'gap_id',
        'gap_depth_from_m', 'gap_depth_to_m', 'gap_mid_depth_m',
        'gap_thickness_m',
        'gap_z_from_m', 'gap_z_to_m', 'gap_mid_z_m', 'gap_n_slices',
        'ore_depth_from_m', 'ore_depth_to_m', 'depth_note',
    ]

    def _empty_range(has_orebody=False, note='no valid voxel metadata'):
        row = {c: np.nan for c in range_columns}
        row.update({
            'area': area_label,
            'has_orebody': bool(has_orebody),
            'n_ore_voxels': 0,
            'volume_m3': 0.0,
            'has_depth_gap': False,
            'n_depth_gaps': 0,
            'gap_depths_m': '',
            'threshold': threshold,
            'min_ore_voxels_per_slice': min_ore_voxels_per_slice,
            'min_gap_slices': min_gap_slices,
            'mask_source': '',
            'depth_note': note,
        })
        return pd.DataFrame([row], columns=range_columns), pd.DataFrame(columns=gap_columns)

    if voxel_meta is None:
        return _empty_range(False, 'voxel_meta is None')

    # ── 构建 ASPNN 预测矿体 mask ──
    if prospect_volume is not None and raw_volume is None:
        vol = np.asarray(prospect_volume).squeeze()
        if vol.ndim == 2:
            vol = vol[np.newaxis, :, :]
        mask = vol > 0
        mask_source = 'binary_prospect_volume'
    elif raw_volume is not None:
        vol = np.asarray(raw_volume).squeeze()
        if vol.ndim == 2:
            vol = vol[np.newaxis, :, :]
        if threshold is None:
            threshold = PRIMARY_ENVELOPE_THRESHOLD
        mask = vol > threshold
        mask_source = 'raw_volume_gt_threshold'
    else:
        return _empty_range(False, 'prospect_volume/raw_volume are None')

    if mask.ndim != 3:
        return _empty_range(False, f'invalid volume ndim={mask.ndim}')

    valid_mask = voxel_meta.get('valid_mask')
    study_mask = np.ones_like(mask, dtype=bool)
    if valid_mask is not None:
        vm = np.asarray(valid_mask).squeeze().astype(bool)
        if vm.shape == mask.shape:
            study_mask = vm
            mask = mask & vm

    D, H, W = mask.shape
    x_coords = np.asarray(voxel_meta.get('x_coords', np.arange(W)), dtype=np.float64)
    y_coords = np.asarray(voxel_meta.get('y_coords', np.arange(H)), dtype=np.float64)
    z_coords = np.asarray(voxel_meta.get('z_coords', np.arange(D)), dtype=np.float64)
    if len(x_coords) == 0 or len(y_coords) == 0 or len(z_coords) == 0:
        return _empty_range(False, 'empty coordinate arrays')

    def _spacing(axis_coords, default_val=1.0):
        if len(axis_coords) > 1:
            diffs = np.diff(np.sort(np.unique(axis_coords.astype(float))))
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            if len(diffs) > 0:
                return float(np.median(diffs))
        return float(default_val)

    spacing = voxel_meta.get('spacing', None)
    if spacing is not None and len(spacing) >= 3:
        dx, dy, dz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    else:
        dx, dy, dz = _spacing(x_coords), _spacing(y_coords), _spacing(z_coords)

    # 坐标数组长度与体素维度不一致时, 按边界裁剪索引, 避免导出中断。
    zi, yi, xi = np.where(mask)
    if len(zi) == 0:
        return _empty_range(False, 'no predicted ASPNN orebody voxels')
    xi_safe = np.clip(xi, 0, len(x_coords) - 1)
    yi_safe = np.clip(yi, 0, len(y_coords) - 1)
    zi_safe = np.clip(zi, 0, len(z_coords) - 1)

    xs = x_coords[xi_safe]
    ys = y_coords[yi_safe]
    zs = z_coords[zi_safe]

    x_min_c, x_max_c = float(xs.min()), float(xs.max())
    y_min_c, y_max_c = float(ys.min()), float(ys.max())
    z_min_c, z_max_c = float(zs.min()), float(zs.max())
    x_min, x_max = x_min_c - dx / 2.0, x_max_c + dx / 2.0
    y_min, y_max = y_min_c - dy / 2.0, y_max_c + dy / 2.0
    z_min, z_max = z_min_c - dz / 2.0, z_max_c + dz / 2.0

    def _depth_values(z_values):
        z_values = np.asarray(z_values, dtype=np.float64)
        ref = voxel_meta.get('reference_elevation', None)
        if ref is None:
            ref = voxel_meta.get('elevation_reference', None)
        if ref is not None and np.isfinite(float(ref)):
            return float(ref) - z_values, f'depth={float(ref):.2f}-z (reference_elevation)'
        finite_z = z_coords[np.isfinite(z_coords)]
        if len(finite_z) > 0 and np.nanmedian(finite_z) < 0:
            return -z_values, 'depth=-z (negative z depth coordinate)'
        # ASPNN 常以正高程/正Z建模, 无统一孔口高程时只能输出相对模型顶板深度。
        return z_max - z_values, 'depth=z_max-z (relative to ASPNN voxel top; z fields are exact)'

    depth_edges, depth_note = _depth_values(np.array([z_min, z_max]))
    depth_min = float(np.nanmin(depth_edges))
    depth_max = float(np.nanmax(depth_edges))

    # ── 概率统计: 优先连续 raw, 回退二值体 ──
    prob_src = raw_volume if raw_volume is not None else vol
    prob_mean = prob_max = np.nan
    try:
        prob_arr = np.asarray(prob_src).squeeze()
        if prob_arr.ndim == 2:
            prob_arr = prob_arr[np.newaxis, :, :]
        if prob_arr.shape == mask.shape:
            prob_vals = prob_arr[zi, yi, xi]
            prob_mean = float(np.nanmean(prob_vals))
            prob_max = float(np.nanmax(prob_vals))
    except Exception:
        pass

    # ── 沿 Z 方向识别中间深度间断 ──
    min_ore_voxels_per_slice = max(1, int(min_ore_voxels_per_slice))
    min_gap_slices = max(1, int(min_gap_slices))
    ore_count_by_z = mask.sum(axis=(1, 2))
    occupied_z = ore_count_by_z >= min_ore_voxels_per_slice
    occupied_idx = np.where(occupied_z)[0]
    gap_rows = []
    if len(occupied_idx) > 0:
        first_z, last_z = int(occupied_idx[0]), int(occupied_idx[-1])
        i = first_z
        gap_id = 1
        while i <= last_z:
            if occupied_z[i]:
                i += 1
                continue
            start = i
            while i <= last_z and not occupied_z[i]:
                i += 1
            end = i - 1
            n_slices = end - start + 1
            if n_slices >= min_gap_slices:
                z0 = z_coords[min(max(start, 0), len(z_coords) - 1)] - dz / 2.0
                z1 = z_coords[min(max(end, 0), len(z_coords) - 1)] + dz / 2.0
                z_from, z_to = float(min(z0, z1)), float(max(z0, z1))
                gap_depth_edges, _ = _depth_values(np.array([z_from, z_to]))
                d_from = float(np.nanmin(gap_depth_edges))
                d_to = float(np.nanmax(gap_depth_edges))
                gap_rows.append({
                    'area': area_label,
                    'gap_id': gap_id,
                    'gap_depth_from_m': d_from,
                    'gap_depth_to_m': d_to,
                    'gap_mid_depth_m': (d_from + d_to) / 2.0,
                    'gap_thickness_m': abs(d_to - d_from),
                    'gap_z_from_m': z_from,
                    'gap_z_to_m': z_to,
                    'gap_mid_z_m': (z_from + z_to) / 2.0,
                    'gap_n_slices': n_slices,
                    'ore_depth_from_m': depth_min,
                    'ore_depth_to_m': depth_max,
                    'depth_note': depth_note,
                })
                gap_id += 1

    gap_df = pd.DataFrame(gap_rows, columns=gap_columns)
    has_gap = len(gap_df) > 0
    if has_gap:
        gap_depths = '; '.join(
            f"{r['gap_depth_from_m']:.2f}-{r['gap_depth_to_m']:.2f}m"
            for _, r in gap_df.iterrows())
    else:
        gap_depths = ''

    n_ore = int(mask.sum())
    study_valid = int(study_mask.sum())
    study_volume = float(study_valid * dx * dy * dz)
    ore_volume = float(n_ore * dx * dy * dz)
    occupancy_ratio = float(n_ore / max(study_valid, 1))
    row = {
        'area': area_label,
        'has_orebody': True,
        'n_ore_voxels': n_ore,
        'volume_m3': ore_volume,
        'x_min_m': x_min, 'x_max_m': x_max,
        'y_min_m': y_min, 'y_max_m': y_max,
        'z_min_m': z_min, 'z_max_m': z_max,
        'depth_min_m': depth_min, 'depth_max_m': depth_max,
        'x_center_m': float(xs.mean()),
        'y_center_m': float(ys.mean()),
        'z_center_m': float(zs.mean()),
        'bbox_x_m': float(x_max - x_min),
        'bbox_y_m': float(y_max - y_min),
        'bbox_z_m': float(z_max - z_min),
        'prob_mean': prob_mean,
        'prob_max': prob_max,
        'study_valid_voxels': study_valid,
        'orebody_voxels': n_ore,
        'study_volume_m3': study_volume,
        'orebody_volume_m3': ore_volume,
        'occupancy_ratio': occupancy_ratio,
        'occupancy_percent': occupancy_ratio * 100.0,
        'has_depth_gap': has_gap,
        'n_depth_gaps': int(len(gap_df)),
        'gap_depths_m': gap_depths,
        'threshold': threshold,
        'min_ore_voxels_per_slice': min_ore_voxels_per_slice,
        'min_gap_slices': min_gap_slices,
        'mask_source': mask_source,
        'depth_note': depth_note,
    }
    range_df = pd.DataFrame([row], columns=range_columns)
    return range_df, gap_df


def run_gnnwr_on_high_voxels(tabular_model, X_high, spatial_high, device=None,
                              aniso_high=None, aspnn_prospect_high=None):
    """
    使用 GNNWR (ACAWLR_Tabular.spatial_weight_net) 对高值体素进行精化预测。

    GNNWR 为每个空间位置学习独立回归权重:
      logit = Σ_k w_k(x,y,z) · x_k + b(x,y,z)

    参数:
      tabular_model: ACAWLR_Tabular (含 spatial_weight_net)
      X_high: (N, C) 高值体素特征
      spatial_high: (N, 3) 空间坐标
      device: torch device

    返回:
      predictions: (N,) GNNWR 预测概率
      feature_weights: (N, C) 空间权重 w_k
      biases: (N,) 截距
    """
    import torch

    if device is None:
        device = next(tabular_model.parameters()).device

    tabular_model.eval()

    # ── v0.9.2 修复: 应用训练集缩放参数 ──
    # 旧版直接喂入原始 UTM 坐标 (x~7e5, y~4.6e6) 与未归一化体素特征, 而模型训练时
    # 用 minmax→[0,1], 导致 logit 爆炸、sigmoid 饱和, GNNWR 精化前景图全为垃圾值。
    # 现从 tabular_model 上挂载的 x_scale_info/spatial_scale_info 复用训练缩放。
    X_high = np.asarray(X_high, dtype=np.float32)
    spatial_high = np.asarray(spatial_high, dtype=np.float32)
    x_info = getattr(tabular_model, 'x_scale_info', None)
    s_info = getattr(tabular_model, 'spatial_scale_info', None)
    scale_fn = getattr(tabular_model, 'scale_fn', 'minmax_scale')
    if x_info is not None and s_info is not None:
        if scale_fn == 'standard_scale':
            x_denom = np.where(np.asarray(x_info['std']) < 1e-8,
                               1.0, np.asarray(x_info['std']))
            s_denom = np.where(np.asarray(s_info['std']) < 1e-8,
                               1.0, np.asarray(s_info['std']))
            X_high = (X_high - np.asarray(x_info['mean'])) / x_denom
            spatial_high = (spatial_high - np.asarray(s_info['mean'])) / s_denom
        else:  # minmax_scale
            x_denom = np.where(np.asarray(x_info['max']) - np.asarray(x_info['min']) < 1e-8,
                               1.0, np.asarray(x_info['max']) - np.asarray(x_info['min']))
            s_denom = np.where(np.asarray(s_info['max']) - np.asarray(s_info['min']) < 1e-8,
                               1.0, np.asarray(s_info['max']) - np.asarray(s_info['min']))
            X_high = (X_high - np.asarray(x_info['min'])) / x_denom
            spatial_high = (spatial_high - np.asarray(s_info['min'])) / s_denom

    X_t = torch.tensor(X_high, dtype=torch.float32).to(device)
    S_t = torch.tensor(spatial_high, dtype=torch.float32).to(device)

    # New GeologicalGNNWR exposes an explicit prior-logit residual contract.
    is_geological = hasattr(tabular_model, 'fusion_contract_version')

    with torch.no_grad():
        if is_geological:
            # Compatibility path for legacy high-voxel refinement.  The new
            # GNNWR consumes conditions and an optional probability prior in
            # separate channels; it never adds a probability directly to bias.
            aniso_dim = int(getattr(tabular_model, 'aniso_feat_dim', 0))
            if aniso_high is None:
                aniso_arr = np.zeros((X_t.size(0), aniso_dim), dtype=np.float32)
            else:
                aniso_arr = np.asarray(aniso_high, dtype=np.float32)
                if aniso_arr.ndim == 1:
                    aniso_arr = aniso_arr.reshape(-1, 1)
                if aniso_arr.shape[1] < aniso_dim:
                    aniso_arr = np.concatenate([
                        aniso_arr,
                        np.zeros((aniso_arr.shape[0], aniso_dim - aniso_arr.shape[1]), dtype=np.float32),
                    ], axis=1)
                elif aniso_arr.shape[1] > aniso_dim:
                    aniso_arr = aniso_arr[:, :aniso_dim]
            if aspnn_prospect_high is None:
                prospect_arr = np.full((X_t.size(0), 1), 0.5, dtype=np.float32)
                prior_available = np.zeros((X_t.size(0), 1), dtype=bool)
            else:
                prospect_arr = np.asarray(aspnn_prospect_high, dtype=np.float32).reshape(-1, 1)
                prior_available = np.isfinite(prospect_arr)
                prospect_arr = np.nan_to_num(prospect_arr, nan=0.5, posinf=0.5, neginf=0.5)

            aniso_t = torch.tensor(aniso_arr, dtype=torch.float32).to(device)
            prospect_t = torch.tensor(prospect_arr, dtype=torch.float32).to(device)
            prior_available_t = torch.tensor(prior_available, dtype=torch.bool).to(device)
            conditions_t = torch.cat([S_t, aniso_t], dim=1)
            preds_t, parts = tabular_model(
                X_t, S_t, weight_conditions=conditions_t,
                prior_probability=prospect_t, prior_available=prior_available_t,
                return_components=True)
            preds = preds_t.cpu().numpy().flatten()
            fw = parts['coefficients'].cpu().numpy()
            biases = (parts['prior_logit'] + parts['residual_logit'] -
                      (X_t * parts['coefficients']).sum(dim=1, keepdim=True)).cpu().numpy().flatten()
        else:
            # ACAWLR_Tabular: 标准调用
            weights_all = tabular_model.spatial_weight_net(S_t).cpu().numpy()
            n_feat = X_high.shape[1]
            fw = weights_all[:, :n_feat]
            biases = weights_all[:, n_feat]
            preds = tabular_model(X_t, S_t).cpu().numpy().flatten()

    return preds, fw, biases


PROBABILITY_CALIBRATION_METHODS = ('platt', 'temperature', 'none')


def _probability_logit(probability, eps=1e-6):
    p = np.clip(np.asarray(probability, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


def fit_probability_calibration(probability, target, mask, method='platt',
                                max_iter=200, min_scale=0.05):
    """Fit a monotone post-hoc calibration on validation voxels only.

    ``temperature`` fits p' = sigmoid(logit(p) / T).  ``platt`` additionally
    fits a bias, p' = sigmoid(a * logit(p) + b) with a > 0, which is needed
    when pos_weight BCE shifts every logit upward (temperature alone can only
    pull probabilities symmetrically toward 0.5).  Both maps are strictly
    increasing, so AUC/AP ranking is unchanged; only probability levels and
    fixed-threshold decisions move.
    """
    method = str(method).lower()
    if method not in PROBABILITY_CALIBRATION_METHODS:
        raise ValueError(f'probability calibration method must be one of '
                         f'{PROBABILITY_CALIBRATION_METHODS}: {method!r}')
    identity = {'method': 'none', 'scale': 1.0, 'bias': 0.0, 'fitted': False}
    if method == 'none':
        return dict(identity, reason='disabled')
    selected = np.asarray(mask, dtype=bool) & np.isfinite(target) & np.isfinite(probability)
    y = (np.asarray(target, dtype=np.float64)[selected] > 0.5).astype(np.float64)
    if y.size == 0 or y.min() == y.max():
        return dict(identity, reason='single_class_or_empty_validation')
    z = torch.tensor(_probability_logit(np.asarray(probability)[selected]),
                     dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    # log-scale keeps the map strictly increasing (a = exp(log_a) > 0).
    log_a = torch.zeros((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=(method == 'platt'))
    params = [log_a, b] if method == 'platt' else [log_a]
    optimizer = torch.optim.LBFGS(params, lr=0.5, max_iter=int(max_iter),
                                  line_search_fn='strong_wolfe')
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(torch.exp(log_a) * z + b, yt)
        loss.backward()
        return loss

    with torch.no_grad():
        nll_before = float(loss_fn(z, yt))
    optimizer.step(closure)
    with torch.no_grad():
        scale, bias = float(torch.exp(log_a)), float(b)
        nll_after = float(loss_fn(scale * z + bias, yt))
    if not (np.isfinite(scale) and np.isfinite(bias)) or nll_after > nll_before:
        return dict(identity, reason='fit_did_not_improve_validation_nll',
                    nll_before=nll_before, nll_after=nll_after)
    if not min_scale <= scale <= 1. / min_scale:
        # A near-zero scale flattens every voxel toward one probability (what
        # temperature-only fitting does on pos_weight-shifted logits) and
        # destroys float32 ranking resolution; refuse instead of collapsing.
        return dict(identity, reason='degenerate_scale', rejected_scale=scale,
                    nll_before=nll_before, nll_after=nll_after)
    return {
        'method': method, 'scale': scale, 'bias': bias, 'fitted': True,
        'temperature': 1.0 / scale,
        'n_valid': int(y.size), 'n_positive': int(y.sum()),
        'nll_before': nll_before, 'nll_after': nll_after,
        'source': 'validation_classification_eval_mask',
    }


def apply_probability_calibration(probability, calibration):
    """Apply a fitted calibration; identity when calibration is absent."""
    probability = np.asarray(probability, dtype=np.float32)
    if not calibration or not calibration.get('fitted'):
        return probability
    z = _probability_logit(probability)
    calibrated = 1.0 / (1.0 + np.exp(-(calibration['scale'] * z + calibration['bias'])))
    return calibrated.astype(np.float32)


# Include private helpers because sibling implementation modules import them
# through this module's compatibility namespace.
__all__ = [name for name in globals() if not name.startswith('__')]
