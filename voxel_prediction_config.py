#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Internal implementation module extracted from :mod:`voxel_prediction`."""

import hashlib
import json
import os
import numpy as np


# ==============================================================================
# 体素配置契约
# ==============================================================================

CHANNEL_ORDER_VERSION = 'core-derived-safe-thickness-lith-thick-v2'
VOXEL_CONFIG_SCHEMA_VERSION = 1
GRID_POLICY_VERSION = 1
DATA_VERSION = 'audited_coordinates_v1'
EXCLUSION_LIST_HASH = 'none'


class ConfigError(ValueError):
    '''Raised when a resolved ACAWLR configuration violates its contract.'''


MINERALIZATION_DECISION_THRESHOLD = 0.20
# Per-area thresholds are fixed from the latest area-specific validation
# calibration.  The generic constant remains the fail-closed fallback for
# combined/legacy paths; it must not silently replace an area policy.
AREA_MINERALIZATION_DECISION_THRESHOLDS = {
    1: 0.39,
    # Area 2 validation has very few observed voxels; use the previously
    # recorded low production baseline rather than the former 0.81 threshold.
    2: 0.53,
    3: MINERALIZATION_DECISION_THRESHOLD,
    '__ALL__': MINERALIZATION_DECISION_THRESHOLD,
}
PRIMARY_ENVELOPE_THRESHOLD = 0.50
ENVELOPE_THRESHOLDS = (0.50, 0.70, 0.90)
MIN_ENVELOPE_COMPONENT_VOXELS = 1
PRODUCTION_THRESHOLD = 0.60
ORE_DENSITY_T_M3 = 2.1
# Official ore bulk density confirmed by the user: 2.1e3 kg/m3 / 1000.
REPORT_FROZEN_THRESHOLD = PRODUCTION_THRESHOLD
EXPLORATORY_ENVELOPE_THRESHOLDS = (0.50, 0.70, 0.90)
PROJECTION_MASK_VERSION = 'projection_mask_v2'
THICKNESS_FUSION_VERSION = 'physical_thickness_v2'
GEO_MASK_ENABLED = True
GEO_MASK_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figure', 'gempy')
GEO_MASK_ROOT = os.environ.get('ACAWLR_GEO_MASK_ROOT', GEO_MASK_ROOT)
ENVELOPE_GOVERNANCE = {
    'support_radius_m': 250.0, 'taper_m': 100.0, 'sigma_xy_m': 50.0,
    'sigma_z_m': 5.0, 'seed_level': 0.70, 'min_component_voxels': 20,
    'min_xy_extent_m': 100.0,
}

AREA_VOXEL_CONFIG = {
    1: {
        'display_source_support': {'orebody': 4, 'xy_margin_m': 100., 'z_margin_m': 5.},
        # Area 1 uses 5 m vertical resolution to halve full-grid depth and
        # reduce conservation/attention memory while retaining thin-interval detail.
        'voxel_size_m': (50.0, 50.0, 5.0),
        'grid_mode': 'strict',
        'bandwidth_m': (200.0, 30.0),
        'interpretation_xy_extension_cells': 2.0,
        'observed_lateral_geometry': {
            # Post-inference only: western compatible-layer controls are
            # approximately 1.6 km from the main cluster after source correction.
            'max_distance_m': 1800.0,
            'width_cells': 2.0,
            'vertical_tolerance_m': 60.0,
            'max_slope': 0.2,
        },
        # Fixed binary decision threshold calibrated on area-1 validation.
        'decision_threshold': 0.39,
        # Validation is grouped by whole holes.  The observed support can be
        # below 200 despite having several independent holes and both classes;
        # allow selection/calibration only from >=150 observed voxels while
        # preserving the default class-count and two-hole gates.
        'validation_support': {
            'min_holes': 2,
            'min_samples': 150,
            'min_positive': 30,
            'min_negative': 30,
        },
        # Keep the physical dilation small after reducing dz; otherwise
        # 30 m would become a 25-voxel vertical training envelope.
        'label_dilation_radius_m': (50.0, 50.0, 5.0),
        # Area-1 reporting policy (user decision 2026-10-23):
        # - one confusion matrix: validation split at the validation-selected
        #   accuracy threshold (threshold chosen on the same split -> optimistic).
        'confusion_matrix_figure': {'split': 'validation', 'threshold': 'validation_accuracy'},
        'production_display_threshold': 0.60,
        'resource_policy': {
            'domain': 'production_geometry',
            'threshold': 0.820,
        },
        # Soft GemPy orebody-layer prior from training-hole picks only:
        # out-of-fold model input channel, unobserved-voxel loss, and
        # p * (floor + (1-floor) * affinity) mapping instead of a hard clip.
        # Scales chosen on train out-of-fold AUC (v=10 m, l=150 m).
        'implicit_layer_prior': {
            'enabled': True,
            'apply_mapping_weight': False,
            'observed_shape_enabled': True,
            'observed_shape_extension_m': 200.,
            'inside_shape_weight': 0.05,
            'vertical_scale_m': 10.0,
            'lateral_scale_m': 150.0,
            'oof_folds': 5,
            'mapping_floor': 0.6,
            'loss_weight': 0.2,
        },
        'mineralized_thickness_constraints': {
            'enabled': True,
            'xy_probability_weight': 0.8,
            'z_column_variance_weight': 0.5,
            'thin_example_weight': 2.0,
            'presence_consistency_weight': 0.10,
            'continuity_weight': 0.05,
            'continuity_target_tolerance_fraction': 0.15,
            'thin_candidate_min_fraction': 0.05,
            'thin_candidate_max_fraction': 0.999,
        },
        # z has about 119 raw layers at dz=5 m for the cropped area-1 extent.
        'max_axis_voxels': (256, 256, 256),
        'max_padded_voxels': 2_000_000,
    },
    2: {
        # Area 2 uses the same 5 m vertical sampling as area 1.  The
        # 50 m XY spacing remains a grid spacing, not independent 50 m
        # geological evidence; the median hole spacing is about 175 m.
        'voxel_size_m': (50.0, 50.0, 5.0),
        'grid_mode': 'strict',
        'bandwidth_m': (175.0, 30.0),
        'observed_lateral_geometry': {
            'max_distance_m': 600.0,
            'width_cells': 2.0,
            'vertical_tolerance_m': 60.0,
            'max_slope': 0.2,
        },
        'post_inference_geometry': {
            'boundary_cells': 2.0,
            'boundary_max_m': 75.0,
            'lateral_gap_cells': 3.0,
            'lateral_gap_max_m': 75.0,
            'xy_support_radius_m': 100.0,
            'z_buffer_cells': 1.0,
            'min_vertical_gap_cells': 1.0,
        },
        # Fixed binary decision threshold calibrated on area-2 validation.
        'decision_threshold': 0.53,
        'production_display_threshold': 0.60,
        'resource_policy': {
            'domain': 'production_geometry',
            'threshold': 0.820,
        },
        # Keep the existing 100 m XY support and a 5 m physical Z dilation.
        'label_dilation_radius_m': (100.0, 100.0, 5.0),
        'mineralized_thickness_constraints': {
            'enabled': True,
            'thin_example_weight': 2.0,
            'presence_consistency_weight': 0.10,
            'continuity_weight': 0.05,
            'continuity_target_tolerance_fraction': 0.15,
            'thin_candidate_min_fraction': 0.05,
            'thin_candidate_max_fraction': 0.999,
        },
        'max_axis_voxels': (256, 256, 256),
        'max_padded_voxels': 2_000_000,
    },
    3: {
        'voxel_size_m': (100.0, 100.0, 20.0),
        'grid_mode': 'adaptive',
        'bandwidth_m': (300.0, 40.0),
        'decision_threshold': MINERALIZATION_DECISION_THRESHOLD,
        'label_dilation_radius_m': (100.0, 100.0, 30.0),
        'max_padded_voxels': 500_000,
        # Area 3 has exactly two holes: train on one and validate on the
        # other.  This is an auditable LOHO diagnostic, never a formal test.
        'small_area_training_policy': 'loho_diagnostic',
        'validation_support': {
            'min_holes': 1,
            'min_samples': 50,
            'min_positive': 5,
            'min_negative': 5,
        },
        'min_positive_voxels': 50,
        'min_observed_labels': 10,
    },
    '__ALL__': {
        'voxel_size_m': (100.0, 100.0, 20.0),
        'grid_mode': 'adaptive',
        'bandwidth_m': (300.0, 40.0),
        'decision_threshold': MINERALIZATION_DECISION_THRESHOLD,
        'label_dilation_radius_m': (100.0, 100.0, 30.0),
        'max_padded_voxels': 500_000,
    },
}


def area_uses_loho_diagnostic(area_key, n_holes=None):
    """Return whether a small area may use one-hole-out diagnostics."""
    key = str(area_key).strip()
    config = AREA_VOXEL_CONFIG.get(area_key) or AREA_VOXEL_CONFIG.get(
        int(key) if key.isdigit() else key, {})
    enabled = config.get('small_area_training_policy') == 'loho_diagnostic'
    return bool(enabled and (n_holes is None or int(n_holes) >= 2))


def area_validation_support_kwargs(area_key, split_name='validation'):
    """Return area-specific support gates without weakening ordinary areas."""
    if split_name != 'validation':
        return {}
    config = AREA_VOXEL_CONFIG.get(area_key) or AREA_VOXEL_CONFIG.get(
        int(str(area_key)) if str(area_key).isdigit() else str(area_key), {})
    return dict(config.get('validation_support') or {})


def _voxel_json_safe(value):
    if isinstance(value, dict):
        return {str(k): _voxel_json_safe(v)
                for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_voxel_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _voxel_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _voxel_json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def _voxel_fingerprint(payload):
    encoded = json.dumps(
        _voxel_json_safe(payload), ensure_ascii=False, sort_keys=True,
        separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _padded_length(length, multiple):
    return int(length + (multiple - length % multiple) % multiple)


def _estimate_voxel_geometry(x_range, y_range, z_range, voxel_size,
                             pad_to=2, halo_voxels=1, n_channels=40):
    """Estimate raw/padded ZYX geometry using the same halo convention as builders."""
    dx, dy, dz = map(float, voxel_size)
    if min(dx, dy, dz) <= 0:
        raise ValueError(f'voxel_size 必须为正数: {voxel_size}')
    spans = (
        float(x_range[1]) - float(x_range[0]) + 2 * halo_voxels * dx,
        float(y_range[1]) - float(y_range[0]) + 2 * halo_voxels * dy,
        float(z_range[1]) - float(z_range[0]) + 2 * halo_voxels * dz,
    )
    nx = max(1, int(np.ceil(spans[0] / dx)))
    ny = max(1, int(np.ceil(spans[1] / dy)))
    nz = max(1, int(np.ceil(spans[2] / dz)))
    raw_shape = (nz, ny, nx)
    padded_shape = tuple(_padded_length(v, int(pad_to)) for v in raw_shape)
    raw_voxels = int(np.prod(raw_shape))
    padded_voxels = int(np.prod(padded_shape))
    # Builder 同时保留多套 float grids；用分组件估算而不是只算最终 tensor。
    final_feature_bytes = padded_voxels * max(int(n_channels), 1) * 4
    working_bytes = raw_voxels * (max(int(n_channels), 1) * 8 + 48)
    estimated_peak_bytes = int((final_feature_bytes + working_bytes) * 1.35)
    return {
        'raw_shape_zyx': raw_shape,
        'padded_shape_zyx': padded_shape,
        'raw_voxels': raw_voxels,
        'padded_voxels': padded_voxels,
        'padding_overhead_ratio': padded_voxels / max(raw_voxels, 1) - 1.0,
        'estimated_peak_bytes': estimated_peak_bytes,
        'halo_voxels': int(halo_voxels),
        'pad_to': int(pad_to),
    }


def _numeric_quantiles(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    qs = np.percentile(values, [0, 10, 25, 50, 75, 90, 100])
    return dict(zip(('min', 'p10', 'p25', 'p50', 'p75', 'p90', 'max'),
                    map(float, qs)))



# Training configuration is intentionally namespaced so that the main ASPNN
# and auxiliary heads cannot silently inherit unrelated defaults.
TRAINING_CONFIG_SCHEMA_VERSION = 1
DEFAULT_TRAINING_CONFIG = {
    'aspnn_main': {
        'optimizer': 'Adam',
        'scheduler': 'Reduce',
        'scheduler_params': {},
        'patch_sizes': [(12, 16, 8)],
        'train_patches_per_epoch': 1600,
        'val_patches_per_epoch': 2000,
        'batch_size': 8,
        'pos_center_prob': 0.15,
        'neg_ring_prob': 0.35,
        'val_pos_center_prob': 0.0,
        'val_neg_ring_prob': 0.0,
        'validation_mode': 'full_grid',
        'classification_loss': 'pos_weight_bce_rank',
        'ranking_weight': 0.10,
        'ranking_max_samples': 128,
        'amp_enabled': True,
        'amp_init_scale': 1024.,
        'amp_max_scale': 1024.,
        # Post-hoc validation-only probability calibration: none|temperature|platt.
        'probability_calibration': 'none',
        'hard_negative_radius_m': (150., 150., 15.),
        'spatial_cv_folds': 5,
        'focal_alpha': 0.65,
        'focal_gamma': 1.5,
        'focal_alpha_min': 0.65,
        'focal_alpha_max': 0.75,
        'thickness_loss_weight': 0.1,
        'classification_loss_weight': 0.65,
        'conservation_loss_kwargs': {
            'lambda_cls': 1.0,
            'lambda_anchor': 0.5,
            'lambda_sum': 2.0,
            'lambda_smooth': 0.5,
            'lambda_frac': 2.0,
        },
    },
    'area_overrides': {
        1: {
            'aspnn_main': {
                'optimizer': 'AdamW',
                'lr': 7.5e-5,
                # 20 train holes / 202 observed positives: the run peaked at
                # epoch ~6 and then overfit, so regularize harder and stop early.
                'weight_decay': 1e-3,
                # Small model on 12x16x8 patches: FP32 avoids repeated AMP
                # overflow rejections in geo_encoder.stem at negligible cost.
                'amp_enabled': False,
                'train_patches_per_epoch': 3200,
                # pos_weight BCE already rebalances classes; extra positive
                # centering double-counts and inflates probabilities (Brier).
                'pos_center_prob': 0.15,
                'neg_ring_prob': 0.30,
                # 'platt' fixes the pos_weight probability shift (Brier/ECE) but,
                # at the fixed 0.60 production threshold, calibrated
                # probabilities rarely exceed 0.60 and F1 collapses.  Enable
                # only together with a validation-scanned decision threshold.
                'probability_calibration': 'none',
                'classification_loss': 'pos_weight_bce',
                'ranking_weight': 0.0,
                'classification_loss_weight': 0.90,
                'epochs': 80,
                'early_stop_patience': 15,
                'scheduler_params': {
                    'reduce_patience': 6,
                    'reduce_factor': 0.5,
                    'reduce_min_lr': 1e-6,
                    'reduce_monitor': 'val_ap',
                },
            },
        },
    },
    'redox_head': {
        'epochs': 40,
        'lr': 2e-3,
        'patience': 10,
        'weight_decay': 1e-4,
    },
    'grade_head': {
        'epochs': 80,
        'lr': 2e-3,
        'patience': 15,
        'weight_decay': 1e-4,
    },
    'exploratory': {
        'confidence_threshold': 0.20,
        'high_confidence_threshold': 0.60,
        'component_connectivity': 26,
        'min_component_voxels': 8,
        'extrapolation_distance_m': 500.0,
    },
}


def resolve_training_config(config=None):
    """Merge and validate namespaced training configuration."""
    import copy
    merged = copy.deepcopy(DEFAULT_TRAINING_CONFIG)
    from .sedimentary_interface import experiment_config
    merged['sedimentary_interface'] = experiment_config()
    for namespace, values in (config or {}).items():
        if namespace not in merged:
            raise ValueError(f'未知训练配置命名空间: {namespace}')
        if not isinstance(values, dict):
            raise ValueError(f'训练配置 {namespace} 必须是 dict')
        for key, value in values.items():
            if key == 'conservation_loss_kwargs':
                if not isinstance(value, dict):
                    raise ValueError('conservation_loss_kwargs 必须是 dict')
                merged[namespace][key].update(value)
            else:
                merged[namespace][key] = value

    merged['sedimentary_interface'] = experiment_config(merged['sedimentary_interface'])
    main = merged['aspnn_main']
    if not isinstance(main['amp_enabled'], bool):
        raise ValueError('aspnn_main.amp_enabled must be bool')
    amp_init, amp_max = float(main['amp_init_scale']), float(main['amp_max_scale'])
    if not np.isfinite([amp_init, amp_max]).all() or not 1. <= amp_init <= amp_max:
        raise ValueError('AMP scales must be finite and satisfy 1 <= init <= max')
    if str(main['probability_calibration']).lower() not in ('none', 'temperature', 'platt'):
        raise ValueError('aspnn_main.probability_calibration must be none, temperature or platt')
    if main['classification_loss'] not in ('pos_weight_bce', 'pos_weight_bce_rank', 'adaptive_focal'):
        raise ValueError('classification_loss must be pos_weight_bce, pos_weight_bce_rank or adaptive_focal')
    if not np.isfinite(float(main['ranking_weight'])) or float(main['ranking_weight']) < 0:
        raise ValueError('ranking_weight must be finite and non-negative')
    samples = main['ranking_max_samples']
    if isinstance(samples, bool) or int(samples) != samples or int(samples) < 1:
        raise ValueError('ranking_max_samples must be a positive integer')
    if int(main['spatial_cv_folds']) < 2:
        raise ValueError('spatial_cv_folds must be at least 2')
    radii = np.asarray(main['hard_negative_radius_m'], dtype=float)
    if radii.shape != (3,) or not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError('hard_negative_radius_m must contain three positive XYZ metres')
    if main['optimizer'] not in ('Adam', 'SGD', 'AdamW', 'RMSprop', 'Adagrad', 'Adadelta'):
        raise ValueError(f"不支持的 ASPNN optimizer: {main['optimizer']}")
    if main['scheduler'] not in ('Reduce', 'MultiStep', 'Cosine',
                                 'CosineWarmRestarts', 'Step', 'Lambda', 'Constant', None):
        raise ValueError(f"不支持的 ASPNN scheduler: {main['scheduler']}")
    for key in ('train_patches_per_epoch', 'val_patches_per_epoch'):
        if int(main[key]) <= 0:
            raise ValueError(f'aspnn_main.{key} 必须为正整数')
    patch_sizes = main.get('patch_sizes')
    if patch_sizes is not None:
        if len(patch_sizes) == 3 and all(np.isscalar(value) for value in patch_sizes):
            patch_sizes = [patch_sizes]
        if (not patch_sizes or any(len(patch) != 3 or
                                   any(int(value) <= 0 for value in patch)
                                   for patch in patch_sizes)):
            raise ValueError('aspnn_main.patch_sizes 必须是正整数三元组列表')
    for prefix in ('', 'val_'):
        for suffix in ('pos_center_prob', 'neg_ring_prob'):
            key = f'{prefix}{suffix}'
            value = float(main[key])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f'aspnn_main.{key} 必须位于[0,1]')
        if float(main[f'{prefix}pos_center_prob']) + float(
                main[f'{prefix}neg_ring_prob']) > 1.0:
            raise ValueError(f'aspnn_main.{prefix}采样概率之和不能超过1')
    if main.get('validation_mode') not in ('full_grid', 'patch'):
        raise ValueError('aspnn_main.validation_mode 必须为 full_grid 或 patch')
    for key in ('focal_alpha', 'focal_gamma', 'focal_alpha_min', 'focal_alpha_max'):
        value = float(main[key])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'aspnn_main.{key} 必须为非负有限数')
    if float(main['focal_alpha_min']) > float(main['focal_alpha_max']):
        raise ValueError('aspnn_main.focal_alpha_min 不能大于 focal_alpha_max')
    scheduler_params = main.get('scheduler_params') or {}
    reduce_monitor = str(
        scheduler_params.get('reduce_monitor', 'val_loss')).lower()
    allowed_reduce_monitors = {
        'val_loss', 'val_cls', 'val_ap', 'val_auc', 'val_mcc'}
    if reduce_monitor not in allowed_reduce_monitors:
        raise ConfigError(f'Invalid reduce_monitor: {reduce_monitor!r}')
    for key in ('reduce_patience',):
        if int(scheduler_params.get(key, 4)) < 0:
            raise ValueError(f'aspnn_main.scheduler_params.{key} 不能为负数')
    for key in ('reduce_factor', 'reduce_min_lr'):
        value = float(scheduler_params.get(key, 0.5 if key == 'reduce_factor' else 1e-6))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'aspnn_main.scheduler_params.{key} 必须为非负有限数')
    if not 0.0 < float(scheduler_params.get('reduce_factor', 0.5)) < 1.0:
        raise ValueError('aspnn_main.scheduler_params.reduce_factor 必须位于(0,1)')
    for namespace in ('redox_head', 'grade_head'):
        head = merged[namespace]
        for key in ('epochs', 'patience'):
            if int(head[key]) <= 0:
                raise ValueError(f'{namespace}.{key} 必须为正整数')
        for key in ('lr', 'weight_decay'):
            if not np.isfinite(float(head[key])) or float(head[key]) < 0:
                raise ValueError(f'{namespace}.{key} 必须为非负有限数')
    exploratory = merged['exploratory']
    for key in ('confidence_threshold', 'high_confidence_threshold'):
        value = float(exploratory[key])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f'exploratory.{key} 必须位于[0,1]')
    if int(exploratory['component_connectivity']) not in (6, 18, 26):
        raise ValueError('exploratory.component_connectivity 必须为 6/18/26')
    return merged
