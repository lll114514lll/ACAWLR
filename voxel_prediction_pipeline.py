#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Internal implementation module extracted from :mod:`voxel_prediction`."""

import copy
import hashlib
import json
import os
import re
import sys
import traceback
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .cli_logging import vprint
from .voxel_interp import build_voxel_grid
from .networks import ASPNN
from .utils import (
    ACAWLR_VoxelTrainer, ProspectMetrics, AdaptiveFocalLoss)
from .voxel_losses import PairwiseRankingBCEWithLogitsLoss
from .conservation_layer import ConservationLoss, build_conservation_from_holes
from .datasets import (
    make_hole_key_series,
    split_frames_by_hole_key,
)
from .spatial_training import spatial_validation_holdout
from .data_utils import PROVENANCE_CONFIG
from .voxel_prediction_config import *
from .voxel_prediction_config import _estimate_voxel_geometry, _numeric_quantiles, _voxel_fingerprint
from .voxel_prediction_support import *
from .voxel_prediction_support import (
    _build_connected_area_depth_weights,
    _fixed_threshold_split_evaluation,
    _get_depth_coords_from_meta,
    _project_weighted_depth,
)
from .voxel_prediction_data import *
from .voxel_prediction_bridge import *
from .voxel_prediction_visualization import VoxelVisualizationMixin


def _build_fold_classification_criterion(config, pos_weight, device):
    if config['classification_loss'] == 'adaptive_focal':
        return AdaptiveFocalLoss(
            alpha=float(config['focal_alpha']), gamma=float(config['focal_gamma']),
            alpha_min=float(config['focal_alpha_min']),
            alpha_max=float(config['focal_alpha_max'])).to(device)
    if config['classification_loss'] == 'pos_weight_bce_rank':
        return PairwiseRankingBCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device),
            ranking_weight=config['ranking_weight'],
            ranking_max_samples=config['ranking_max_samples'])
    if config['classification_loss'] != 'pos_weight_bce':
        raise ValueError('Unsupported voxel classification loss')
    return torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))


def _normalize_area_key(value):
    """Normalize numeric and common labelled mining-area identifiers."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == '__ALL__':
            return text
        match = re.fullmatch(
            r'(?:area|矿区)\s*([+-]?\d+(?:\.0+)?)', text,
            flags=re.IGNORECASE)
        candidate = match.group(1) if match else text
        try:
            number = float(candidate)
        except ValueError:
            return text
        return int(number) if number.is_integer() else text
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if np.isfinite(number) and number.is_integer() else value


def _format_threshold_calibration_skip(validation_support):
    """Format a support diagnosis without inferring the failure cause."""
    support = validation_support or {}
    return (
        '  threshold calibration skipped: '
        f"status={support.get('status', 'unknown')} "
        f"reason={support.get('reason') or 'unspecified'} "
        f"n_valid={int(support.get('n_valid', 0))} "
        f"positive={int(support.get('positive_count', 0))} "
        f"negative={int(support.get('negative_count', 0))} "
        f"holes={support.get('n_holes', 'unknown')}"
    )


def _restore_training_checkpoint(trainer, history, voxel_meta, label):
    """Restore this run's checkpoint without selecting on diagnostic validation."""
    support = history.get('validation_support')
    if history.get('training_validation_status') != 'independent':
        raise RuntimeError(f'[{label}] checkpoint restore requires independent validation')
    fingerprint = (voxel_meta or {}).get('voxel_fingerprint')
    low_support = support is not None and not bool(support.get('ok', False))
    if low_support:
        if (history.get('best_checkpoint_written', False) or
                history.get('checkpoint_selection_metric') != 'unvalidated_last_epoch'):
            raise RuntimeError(f'[{label}] inconsistent low-support checkpoint policy')
        completed_epochs = len(history.get('train_losses', []))
        if completed_epochs == 0 or not history.get('last_checkpoint_written', False):
            raise RuntimeError(f'[{label}] no completed epoch for diagnostic inference')
        checkpoint_epoch = trainer.load_last_model(
            expected_voxel_fingerprint=fingerprint)
        if checkpoint_epoch != completed_epochs - 1:
            raise RuntimeError(f'[{label}] last checkpoint epoch does not match this run')
        print(f'  [WARN] [{label}] validation support={support.get("status", "low_support")}; '
              f'checkpoint=last_epoch_diagnostic epoch={checkpoint_epoch + 1}; '
              'no validated model selection, test metrics remain diagnostic')
        return {
            'checkpoint_status': 'last_epoch_diagnostic',
            'checkpoint_epoch': checkpoint_epoch + 1,
            'model_selection_validated': False,
        }
    if not history.get('best_checkpoint_written', False):
        raise RuntimeError(
            f'[{label}] independent validation produced no finite model-selection '
            'metric; last-epoch checkpoint remains available, but no best model '
            'can be selected')
    trainer.load_best_model(expected_voxel_fingerprint=fingerprint, allow_legacy=False)
    return {
        'checkpoint_status': 'best_validation',
        'checkpoint_epoch': int(history['best_epoch']) + 1,
        'model_selection_validated': True,
    }


class VoxelPredictionPipeline(VoxelVisualizationMixin):
    """
    体素预测管道: 分矿区 → 总地区。

    使用 ASPNN 作为预测模型, 融合 AICNet 各向异性卷积 + WPCA 结构张量量化。

    参数:
      feature_columns: 特征列名
      spatial_columns: 空间坐标列
      target_column: 目标列
      voxel_xy: XY 体素尺寸 (米), 自动调整如果网格过小
      voxel_z: Z 体素尺寸 (米)
      base_channels: ASPNN 基础通道数
      n_levels: 编解码器层数
      n_coefficients: 空间权重系数数
      lr: 学习率
      weight_decay: 权重衰减
      n_epochs: 训练轮数
      early_stop: 早停耐心值
      device: torch device
    """

    def __init__(self,
                 feature_columns,
                 spatial_columns=None,
                 target_column='target',
                 voxel_xy=None,
                 voxel_z=None,
                 base_channels=8,
                 n_levels=1,
                 n_coefficients=8,
                 lr=1e-4,
                 weight_decay=1e-4,
                 n_epochs=50,
                 early_stop=40,
                 device=None,
                 area_bounds=None,
                 use_interval_voxel=False,
                 area_voxel_config=None,
                 training_config=None,
                 ore_density_t_m3=ORE_DENSITY_T_M3):
        if ore_density_t_m3 is not None and (not np.isfinite(ore_density_t_m3) or ore_density_t_m3 <= 0):
            raise ValueError('ore_density_t_m3 must be positive finite t/m3')
        self.ore_density_t_m3 = ore_density_t_m3
        self.feature_columns = list(feature_columns)
        self.spatial_columns = list(spatial_columns) if spatial_columns else ['x', 'y', 'z']
        self.target_column = target_column
        self.voxel_xy = voxel_xy
        self.voxel_z = voxel_z
        self.area_voxel_config = copy.deepcopy(
            area_voxel_config if area_voxel_config is not None
            else AREA_VOXEL_CONFIG)
        self.training_config = resolve_training_config(training_config)
        self._sedimentary_models = {}
        self._implicit_layer_cache = {}
        self.base_channels = base_channels
        self.n_levels = n_levels
        self.n_coefficients = n_coefficients
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.early_stop = early_stop
        self.device = torch.device(device) if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.area_bounds = area_bounds or {}  # {area_key: {x_range, y_range}}
        self.use_interval_voxel = use_interval_voxel  # v0.9.0: 使用段直接体素构建

        self.area_results = {}
        self.total_result = None
        # Optional external references (for example Sheet7 acceptance masks)
        # are retained for the visualization stage when supplied by callers.
        self.split_info = None

        self._last_training_details = None

    def _compute_grade_volume_quantity(self, grade_result, voxel_meta, details):
        """Compute train-grid grade-volume quantity from continuous occupancy."""
        thickness_by_split = (details or {}).get(
            'thickness_predictions_by_split', {})
        thickness = thickness_by_split.get('train') or {}
        occupancy = thickness.get('predicted_mineralized_occupancy_fraction')
        grade = (grade_result or {}).get('conditional_grade_pct')
        if occupancy is None or grade is None:
            return {
                'supported': False,
                'status': 'unsupported',
                'reason': 'missing predicted occupancy fraction or conditional grade',
                'occupancy_source': 'predicted_mineralized_occupancy_fraction',
                'grade_source': 'conditional_grade_pct',
                'quantity_unit': '%·m³',
            }
        grade_support = (grade_result or {}).get('grade_valid_mask')
        if grade_support is None:
            grade_support = ((voxel_meta or {}).get('grade') or {}).get(
                'grade_observed_mask')
        return compute_grade_volume_quantity(
            occupancy, grade, voxel_meta=voxel_meta,
            support_mask=grade_support,
            expected_grade_pct=(grade_result or {}).get('expected_grade_pct'),
            occupancy_source='predicted_mineralized_occupancy_fraction',
            grade_source='conditional_grade_pct', grade_unit='percent')

    def _extract_z_range(self, reference_df):
        if self.use_interval_voxel:
            if {'z_top_absolute', 'z_bottom_absolute'} <= set(reference_df.columns):
                values = pd.concat([
                    pd.to_numeric(reference_df['z_top_absolute'], errors='coerce'),
                    pd.to_numeric(reference_df['z_bottom_absolute'], errors='coerce')])
            elif 'elevation' in reference_df.columns:
                elevation = pd.to_numeric(reference_df['elevation'], errors='coerce')
                values = pd.concat([
                    elevation - pd.to_numeric(reference_df['depth_from'], errors='coerce'),
                    elevation - pd.to_numeric(reference_df['depth_to'], errors='coerce')])
            else:
                z_col = next((c for c in ('z_center_absolute', 'z_absolute', 'z')
                              if c in reference_df.columns), None)
                if z_col is None:
                    raise KeyError('interval grid_spec 缺少可用的 Z 坐标')
                values = pd.to_numeric(reference_df[z_col], errors='coerce')
        else:
            z_col = self.spatial_columns[2]
            values = pd.to_numeric(reference_df[z_col], errors='coerce')
        values = values.dropna()
        if len(values) == 0:
            raise ValueError('grid_spec 的 Z 范围为空')
        return float(values.min()), float(values.max())

    def _resolution_diagnostics(self, df, voxel_size, bandwidth_m):
        dx, dy, dz = map(float, voxel_size)
        diagnostics = {'n_rows': int(len(df)), 'warnings': []}
        group_cols = (['mining_area', 'hole_id']
                      if 'mining_area' in df.columns else ['hole_id'])
        if all(c in df.columns for c in [*group_cols, 'x', 'y']):
            grouped = df.groupby(group_cols, sort=False)[['x', 'y']].median()
            diagnostics['n_holes'] = int(len(grouped))
            if len(grouped) >= 2:
                from scipy.spatial import cKDTree
                distances, _ = cKDTree(grouped[['x', 'y']].to_numpy()).query(
                    grouped[['x', 'y']].to_numpy(), k=2)
                nearest = distances[:, 1]
                diagnostics['nearest_hole_distance_m'] = _numeric_quantiles(nearest)
                median_nn = diagnostics['nearest_hole_distance_m']['p50']
                diagnostics['voxel_xy_to_nn_median'] = dx / max(median_nn, 1e-8)
                diagnostics['bandwidth_xy_to_nn_median'] = (
                    float(bandwidth_m[0]) / max(median_nn, 1e-8))
            else:
                diagnostics['nearest_hole_distance_m'] = None
                diagnostics['warnings'].append('insufficient_samples_for_hole_spacing')

        from_col = 'depth_from' if 'depth_from' in df.columns else 'seg_from'
        to_col = 'depth_to' if 'depth_to' in df.columns else 'seg_to'
        if from_col in df.columns and to_col in df.columns:
            thickness = np.abs(
                pd.to_numeric(df[to_col], errors='coerce').to_numpy() -
                pd.to_numeric(df[from_col], errors='coerce').to_numpy())
            positive = thickness[np.isfinite(thickness) & (thickness > 0)]
            diagnostics['segment_thickness_m'] = _numeric_quantiles(positive)
            if len(positive):
                diagnostics['segment_lt_dz_ratio'] = float(np.mean(positive < dz))
                diagnostics['segment_le_dz_ratio'] = float(np.mean(positive <= dz))
                diagnostics['segment_le_2dz_ratio'] = float(np.mean(positive <= 2 * dz))
            if self.target_column in df.columns:
                target = pd.to_numeric(df[self.target_column], errors='coerce').fillna(0).to_numpy()
                mineralized = thickness[(target > 0) & np.isfinite(thickness) & (thickness > 0)]
                diagnostics['mineralized_thickness_m'] = _numeric_quantiles(mineralized)
                if len(mineralized):
                    diagnostics['mineralized_lt_dz_ratio'] = float(np.mean(mineralized < dz))
                    if diagnostics['mineralized_lt_dz_ratio'] > 0.25:
                        diagnostics['warnings'].append('many_mineralized_segments_thinner_than_dz')
        diagnostics['bandwidth_sigma_zyx'] = (
            float(bandwidth_m[1]) / dz,
            float(bandwidth_m[0]) / dy,
            float(bandwidth_m[0]) / dx)
        return diagnostics

    def _resolve_voxel_decision(self, reference_df, area_key,
                                x_range=None, y_range=None, pad_to=None,
                                vertical_reference_df=None):
        area_key = _normalize_area_key(area_key)
        if area_key not in self.area_voxel_config:
            raise KeyError(f'缺少矿区 {area_key!r} 的体素配置')
        cfg = copy.deepcopy(self.area_voxel_config[area_key])
        requested = tuple(map(float, cfg['voxel_size_m']))
        # 旧参数仅作为显式兼容覆盖；不再被硬编码分支忽略。
        if self.voxel_xy is not None:
            requested = (float(self.voxel_xy), float(self.voxel_xy), requested[2])
        if self.voxel_z is not None:
            requested = (requested[0], requested[1], float(self.voxel_z))
        mode = str(cfg.get('grid_mode', 'strict')).lower()
        if mode not in ('strict', 'adaptive'):
            raise ValueError(f'不支持的 grid_mode: {mode}')
        pad_to = int(pad_to or 2 ** self.n_levels)
        x_values = pd.to_numeric(reference_df['x'], errors='coerce').dropna()
        y_values = pd.to_numeric(reference_df['y'], errors='coerce').dropna()
        xr = tuple(map(float, x_range)) if x_range else (float(x_values.min()), float(x_values.max()))
        yr = tuple(map(float, y_range)) if y_range else (float(y_values.min()), float(y_values.max()))
        vertical_source = (vertical_reference_df
                           if vertical_reference_df is not None else reference_df)
        zr = self._extract_z_range(vertical_source)
        max_voxels = int(cfg.get('max_padded_voxels', 500_000))
        max_axis = tuple(cfg.get('max_axis_voxels', (128, 256, 256)))
        n_channels = len(self.feature_columns) + 12
        if self.training_config.get('sedimentary_interface', {}).get('enabled', False):
            n_channels += 8

        candidates = [(1.0, 1.0)] if mode == 'strict' else [
            (xy, z) for xy in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
            for z in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)]
        candidates.sort(key=lambda item: (item[0] ** 2 * item[1], item[1], item[0]))
        requested_estimate = _estimate_voxel_geometry(
            xr, yr, zr, requested, pad_to=pad_to, n_channels=n_channels)
        accepted = None
        for xy_factor, z_factor in candidates:
            effective = (requested[0] * xy_factor, requested[1] * xy_factor,
                         requested[2] * z_factor)
            estimate = _estimate_voxel_geometry(
                xr, yr, zr, effective, pad_to=pad_to, n_channels=n_channels)
            axes_ok = all(estimate['padded_shape_zyx'][i] <= int(max_axis[i])
                          for i in range(3))
            if estimate['padded_voxels'] <= max_voxels and axes_ok:
                accepted = (effective, estimate, xy_factor, z_factor)
                break

        if accepted is None:
            effective = requested
            effective_estimate = requested_estimate
            status = 'rejected'
            reason = (f'padded_voxels={requested_estimate["padded_voxels"]} '
                      f'limit={max_voxels}, shape={requested_estimate["padded_shape_zyx"]}')
        else:
            effective, effective_estimate, xy_factor, z_factor = accepted
            adjusted = (xy_factor != 1.0 or z_factor != 1.0)
            status = 'accepted_adapted' if adjusted else 'accepted_exact'
            reason = ('resource_limits_satisfied' if not adjusted else
                      f'adaptive_factors_xy={xy_factor:g},z={z_factor:g}')

        threshold_default = AREA_MINERALIZATION_DECISION_THRESHOLDS.get(
            area_key, MINERALIZATION_DECISION_THRESHOLD)
        threshold_value = cfg.get('decision_threshold', threshold_default)
        try:
            decision_threshold = float(threshold_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f'矿区 {area_key!r} decision_threshold 必须是[0,1]数值: '
                f'{threshold_value!r}') from exc
        if not np.isfinite(decision_threshold) or not 0.0 <= decision_threshold <= 1.0:
            raise ValueError(
                f'矿区 {area_key!r} decision_threshold 必须位于[0,1]: '
                f'{decision_threshold!r}')
        threshold_source = ('area_config_fixed'
                            if 'decision_threshold' in cfg
                            else 'area_default_fixed')
        # Publishable orebody geometry uses one fixed production policy across
        # all areas.  ``decision_threshold`` above remains area-specific and is
        # retained solely for model diagnostics/classification.
        production_threshold = float(PRODUCTION_THRESHOLD)
        production_threshold_source = 'uniform_production_threshold'
        decision = {
            'schema_version': VOXEL_CONFIG_SCHEMA_VERSION,
            'grid_policy_version': GRID_POLICY_VERSION,
            'area_key': area_key,
            'decision_threshold': decision_threshold,
            'decision_threshold_source': threshold_source,
            'production_threshold': production_threshold,
            'production_threshold_source': production_threshold_source,
            'policy': mode,
            'status': status,
            'reason': reason,
            'requested_voxel_size_m': requested,
            'effective_voxel_size_m': tuple(map(float, effective)),
            'adjusted': tuple(map(float, effective)) != tuple(requested),
            'x_range': xr, 'y_range': yr, 'z_range': zr,
            'requested_estimate': requested_estimate,
            'effective_estimate': effective_estimate,
            'limits': {'max_padded_voxels': max_voxels,
                       'max_axis_voxels_zyx': max_axis},
            'min_positive_voxels': int(cfg.get('min_positive_voxels', 500)),
            'min_observed_labels': int(cfg.get('min_observed_labels', 20)),
            'bandwidth_m': tuple(map(float, cfg['bandwidth_m'])),
            'label_dilation_radius_m': tuple(map(float, cfg['label_dilation_radius_m'])),
            'mineralized_thickness_constraints': copy.deepcopy(
                cfg.get('mineralized_thickness_constraints', {'enabled': False})),
            'channel_order_version': CHANNEL_ORDER_VERSION,
        }
        decision['quality_diagnostics'] = self._resolution_diagnostics(
            reference_df, decision['effective_voxel_size_m'], decision['bandwidth_m'])
        if self.training_config.get('sedimentary_interface', {}).get('enabled', False):
            decision['sedimentary_interface'] = copy.deepcopy(self.training_config['sedimentary_interface'])
        fingerprint_payload = dict(decision)
        fingerprint_payload.pop('status', None)
        decision['voxel_fingerprint'] = _voxel_fingerprint(fingerprint_payload)
        return decision

    def _make_grid_spec(self, reference_df, voxel_size, pad_to,
                        x_range=None, y_range=None, voxel_decision=None,
                        vertical_reference_df=None):
        """从完整建模范围建立 train/val/test 共用的空间规格。"""
        if reference_df is None or len(reference_df) == 0:
            raise ValueError('无法从空数据建立体素 grid_spec')
        vertical_source = (vertical_reference_df
                           if vertical_reference_df is not None else reference_df)
        if vertical_source is None or len(vertical_source) == 0:
            raise ValueError('无法从空数据建立体素 Z 范围')
        if self.use_interval_voxel:
            if 'z_top_absolute' in vertical_source.columns and 'z_bottom_absolute' in vertical_source.columns:
                z_values = pd.concat([
                    pd.to_numeric(vertical_source['z_top_absolute'], errors='coerce'),
                    pd.to_numeric(vertical_source['z_bottom_absolute'], errors='coerce'),
                ])
            elif 'elevation' in vertical_source.columns:
                elev = pd.to_numeric(vertical_source['elevation'], errors='coerce')
                z_values = pd.concat([
                    elev - pd.to_numeric(vertical_source['depth_from'], errors='coerce'),
                    elev - pd.to_numeric(vertical_source['depth_to'], errors='coerce'),
                ])
            else:
                z_col = next((c for c in ('z_center_absolute', 'z_absolute', 'z')
                              if c in vertical_source.columns), None)
                if z_col is None:
                    raise KeyError('interval grid_spec 缺少可用的 Z 坐标')
                z_values = pd.to_numeric(vertical_source[z_col], errors='coerce')
        else:
            z_col = self.spatial_columns[2]
            z_values = pd.to_numeric(vertical_source[z_col], errors='coerce')
        z_values = z_values.dropna()
        if len(z_values) == 0:
            raise ValueError('grid_spec 的 Z 范围为空')
        return {
            'x_range': x_range,
            'y_range': y_range,
            'z_range': (float(z_values.min()), float(z_values.max())),
            'voxel_size': tuple(voxel_size),
            'pad_to': int(pad_to),
            'voxel_decision': voxel_decision,
            'xy_bandwidth': (voxel_decision or {}).get('bandwidth_m', (None, None))[0],
            'z_bandwidth': (voxel_decision or {}).get('bandwidth_m', (None, None))[1],
            'target_dilation_radius_m': (voxel_decision or {}).get(
                'label_dilation_radius_m'),
            'voxel_fingerprint': (voxel_decision or {}).get('voxel_fingerprint'),
        }

    @staticmethod
    def _select_grade_intersections(intersections, area_id=None,
                                    allowed_holes=None):
        """Return a normalized, area-qualified grade subset for one split."""
        if intersections is None:
            return pd.DataFrame()
        result = intersections.copy()
        required = {'area_id', 'hole_id_norm'}
        if not required.issubset(result.columns):
            return result.iloc[0:0].copy()
        result['_grade_area_key'] = result['area_id'].map(_normalize_area_key)
        result['_grade_hole_key'] = result['hole_id_norm'].map(
            lambda value: str(value).strip().casefold())
        if area_id is not None:
            result = result[result['_grade_area_key'].eq(
                _normalize_area_key(area_id))]
        if allowed_holes is not None:
            allowed = {(_normalize_area_key(area), str(hole).strip().casefold())
                       for area, hole in allowed_holes}
            result = result[[
                (_normalize_area_key(area), str(hole)) in allowed
                for area, hole in zip(result['_grade_area_key'],
                                      result['_grade_hole_key'])
            ]]
        return result.drop(columns=['_grade_area_key', '_grade_hole_key'], errors='ignore')

    @staticmethod
    def _evaluate_grade_prediction(prediction, grade_meta, split_name):
        """Score conditional grade only on this split's observed assay voxels."""
        if not grade_meta:
            return {'supported': False, 'reason': 'grade_metadata_missing',
                    'metrics': {}}
        target = np.asarray(grade_meta.get('grade_target_grid'), dtype=float)
        observed = np.asarray(grade_meta.get('grade_observed_mask'), dtype=bool)
        estimate = np.asarray(
            (prediction or {}).get('conditional_grade_pct'), dtype=float)
        if target.shape != observed.shape or estimate.shape != target.shape:
            return {'supported': False, 'reason': 'grade_prediction_shape_mismatch',
                    'metrics': {'split': split_name}}
        valid = observed & np.isfinite(target) & np.isfinite(estimate)
        if not valid.any():
            return {'supported': False, 'reason': 'no_supported_assay_voxels',
                    'metrics': {'split': split_name,
                                'n_observed_voxels': int(observed.sum())}}
        error = estimate[valid] - target[valid]
        target_holes = grade_meta.get('target_grade_holes', [])
        prior_holes = grade_meta.get('prior_grade_holes', [])
        target_holes = {tuple(item) for item in target_holes}
        prior_holes = {tuple(item) for item in prior_holes}
        overlap = target_holes & prior_holes
        if split_name != 'train' and overlap:
            return {
                'supported': False,
                'reason': 'prior_uses_target_holes',
                'metrics': {
                    'split': split_name,
                    'n_target_holes': int(len(target_holes)),
                    'n_prior_holes': int(len(prior_holes)),
                    'prior_target_hole_overlap': int(len(overlap)),
                },
            }
        return {
            'supported': True,
            'reason': None,
            'metrics': {
                'split': split_name,
                'n_observed_voxels': int(observed.sum()),
                'n_scored_voxels': int(valid.sum()),
                'n_target_holes': int(len(target_holes)),
                'n_prior_holes': int(len(prior_holes)),
                'prior_target_hole_overlap': int(len(overlap)),
                'mae_pct': float(np.abs(error).mean()),
                'rmse_pct': float(np.sqrt(np.mean(error ** 2))),
                'bias_pct': float(error.mean()),
            },
        }

    @staticmethod
    def _freeze_lithology_prior_head(model):
        """Freeze the learned lithology-proportion head as a fixed prior."""
        head = getattr(model, 'proportion_head', None)
        if head is None:
            raise RuntimeError('ASPNN model is missing proportion_head')
        frozen = []
        for name, parameter in head.named_parameters():
            parameter.requires_grad_(False)
            frozen.append(f'proportion_head.{name}')
        if not frozen:
            raise RuntimeError('proportion_head exposes no trainable parameters')
        return frozen

    @staticmethod
    def _area_hole_split_audit(area_df, train_df, val_df, test_df, *,
                               area_name, hole_col='hole_id',
                               mining_area_col='mining_area'):
        """Validate and describe an area-qualified, hole-exclusive split."""
        from .datasets import make_hole_key_series

        def _keys(frame):
            if frame is None or frame.empty:
                return set()
            raw_keys = make_hole_key_series(
                frame, hole_col=hole_col, mining_area_col=mining_area_col)
            return {
                (_normalize_area_key(area) if pd.notna(area) else None,
                 str(hole).strip().casefold())
                for area, hole in raw_keys
            }

        all_holes = _keys(area_df)
        split_sets = {'train': _keys(train_df), 'validation': _keys(val_df),
                      'test': _keys(test_df)}
        pairs = (('train', 'validation'), ('train', 'test'),
                 ('validation', 'test'))
        overlaps = {
            f'{left}_{right}': sorted(split_sets[left] & split_sets[right], key=str)
            for left, right in pairs
        }
        bad_overlaps = {name: values for name, values in overlaps.items() if values}
        assigned = set().union(*split_sets.values())
        missing = sorted(all_holes - assigned, key=str)
        extra = sorted(assigned - all_holes, key=str)
        if bad_overlaps or missing or extra:
            raise RuntimeError(
                f'矿区{area_name}钻孔划分无效: overlaps={bad_overlaps}, '
                f'missing={missing}, extra={extra}')
        return {
            'area_id': _normalize_area_key(area_name),
            'n_area_holes': int(len(all_holes)),
            'n_train_holes': int(len(split_sets['train'])),
            'n_validation_holes': int(len(split_sets['validation'])),
            'n_test_holes': int(len(split_sets['test'])),
            'n_split_holes': int(len(assigned)),
            'support_warning': ('low_support_area' if len(all_holes) < 10 else None),
            'area_holes': sorted(all_holes, key=str),
            'train_holes': sorted(split_sets['train'], key=str),
            'validation_holes': sorted(split_sets['validation'], key=str),
            'test_holes': sorted(split_sets['test'], key=str),
            'split_complete': True,
        }

    def _build_split_grid(self, split_df, grid_spec,
                          thickness_quantiles=None,
                          hole_reference_df=None,
                          grade_data=None,
                          grade_exclude_holes=None,
                          grade_prior_intersections=None,
                          include_block_targets=True):
        """使用固定 grid_spec 构建一套 split 网格。

        ``grade_prior_intersections`` is separate from split targets so
        validation/test grade inputs can be built from train assays only.
        """
        common = dict(
            voxel_size=grid_spec['voxel_size'],
            pad_to=grid_spec['pad_to'],
            x_range=grid_spec.get('x_range'),
            y_range=grid_spec.get('y_range'),
            z_range=grid_spec.get('z_range'),
            xy_bandwidth=grid_spec.get('xy_bandwidth'),
            z_bandwidth=grid_spec.get('z_bandwidth'),
            target_dilation_radius_m=grid_spec.get('target_dilation_radius_m'),
            thickness_quantiles=thickness_quantiles,
            hole_reference_df=hole_reference_df,
        )
        if self.use_interval_voxel:
            result = build_voxel_from_intervals(
                split_df, self.feature_columns, self.target_column,
                spatial_columns=('x', 'y'),
                depth_from_col='depth_from', depth_to_col='depth_to',
                **common)
        else:
            result = build_voxel_from_tabular(
                split_df, self.feature_columns, self.target_column,
                self.spatial_columns, **common)
        # Propagate the train-fitted interface contract to every split artifact.
        if hasattr(self, 'interface_metadata'):
            meta = result[2]
            meta['interface'] = copy.deepcopy(self.interface_metadata)
        if grade_data is not None:
            geo, target, meta = result
            from .grade_data import (
                build_oof_grade_prior, rasterize_block_masks,
                rasterize_grade_intersections)
            area_values = pd.Series(split_df.get('mining_area', [])).dropna().unique()
            area_id = (_normalize_area_key(area_values[0])
                       if len(area_values) == 1 else None)
            all_intersections = grade_data['intersections']
            if {'mining_area', 'hole_id'}.issubset(split_df.columns):
                split_holes = {
                    (_normalize_area_key(area), str(hole).strip().casefold())
                    for area, hole in zip(
                        split_df['mining_area'].map(_normalize_area_key),
                        split_df['hole_id'])
                    if pd.notna(area) and pd.notna(hole)
                }
            elif area_id is not None:
                split_holes = {
                    (_normalize_area_key(area_id), str(hole).strip().casefold())
                    for hole in pd.Series(split_df.get('hole_id', [])).dropna().unique()
                }
            else:
                split_holes = None
            # Targets always come only from this split's assays.  For held-out
            # validation/test grids, priors are supplied separately from train
            # assays so a held-out grade cannot enter model inputs.
            intersections = self._select_grade_intersections(
                all_intersections, area_id, split_holes)
            prior_intersections = self._select_grade_intersections(
                (grade_prior_intersections if grade_prior_intersections is not None
                 else intersections), area_id)
            # Block grades are labels too.  A block intersected by any excluded
            # hole is withheld from the training grade loss; otherwise a
            # held-out assay can supervise the grade head through block_targets.
            all_valid = all_intersections
            if 'qc_status' in all_valid.columns:
                all_valid = all_valid[all_valid['qc_status'].astype(str).eq('valid')]
            all_grade_keys = set(zip(
                all_valid['area_id'].map(_normalize_area_key),
                all_valid['hole_id_norm'].map(
                    lambda value: str(value).strip().casefold())))
            if grade_exclude_holes is None:
                excluded_holes = ((all_grade_keys - set(split_holes or ()))
                                  if split_holes is not None else set())
            else:
                excluded_holes = {
                    (_normalize_area_key(area), str(hole).strip().casefold())
                    for area, hole in grade_exclude_holes
                }
            excluded_orebody_keys = set(zip(
                all_valid.loc[
                    [(_normalize_area_key(area), str(hole).strip().casefold()) in excluded_holes
                     for area, hole in zip(all_valid['area_id'],
                                           all_valid['hole_id_norm'])],
                    'area_id'].map(_normalize_area_key),
                all_valid.loc[
                    [(_normalize_area_key(area), str(hole).strip().casefold()) in excluded_holes
                     for area, hole in zip(all_valid['area_id'],
                                           all_valid['hole_id_norm'])],
                    'orebody_id'].astype(int))) if len(all_valid) else set()
            block_polygons = (
                 [polygon for polygon in grade_data['polygons']
                  if (_normalize_area_key(polygon['area_id']),
                      int(polygon['orebody_id']))
                  not in excluded_orebody_keys]
                if include_block_targets else [])
            grade_meta = rasterize_grade_intersections(intersections, meta)
            grade_meta.update(build_oof_grade_prior(prior_intersections, meta))
            grade_meta['block_targets'] = (rasterize_block_masks(
                block_polygons, meta, area_id)
                if area_id is not None and include_block_targets else [])
            grade_meta['grade_excluded_holes'] = sorted(excluded_holes, key=str)
            grade_meta['excluded_orebody_keys'] = sorted(excluded_orebody_keys, key=str)
            grade_meta['target_grade_holes'] = sorted({
                (_normalize_area_key(area), str(hole).strip().casefold())
                for area, hole in zip(intersections.get('area_id', []),
                                      intersections.get('hole_id_norm', []))}, key=str)
            grade_meta['prior_grade_holes'] = sorted({
                (_normalize_area_key(area), str(hole).strip().casefold())
                for area, hole in zip(prior_intersections.get('area_id', []),
                                      prior_intersections.get('hole_id_norm', []))}, key=str)
            grade_meta['prior_target_hole_overlap'] = int(
                len(set(grade_meta['target_grade_holes']) &
                    set(grade_meta['prior_grade_holes'])))
            grade_meta['block_targets_enabled'] = bool(include_block_targets)
            grade_meta['grade_scope'] = 'area_mixed_observed_orebodies'
            n_grade_holes = int(intersections['hole_id_norm'].nunique()) if len(intersections) else 0
            grade_supported = bool(area_id in (1, 2) and n_grade_holes >= 2)
            grade_meta['grade_supported'] = grade_supported
            grade_meta['grade_support_reason'] = (
                None if grade_supported else
                'fewer_than_two_grade_holes_in_training_split')
            grade_meta['grade_evaluation_supported'] = bool(
                np.asarray(grade_meta['grade_observed_mask'], dtype=bool).any())
            grade_meta['grade_fingerprint'] = grade_data.get('grade_fingerprint')
            meta['grade'] = grade_meta
            result = geo, target, meta
        sedimentary = self.training_config.get('sedimentary_interface', {})
        if sedimentary.get('enabled', False):
            from .sedimentary_interface import SedimentaryInterface, append_voxel_fields
            areas = split_df['mining_area'].dropna().unique()
            if len(areas) != 1:
                raise ValueError('sedimentary experiment requires per-area split grids')
            area_key = _normalize_area_key(areas[0])
            expected_fit_holes = sorted(set((hole_reference_df if hole_reference_df is not None else split_df)[
                'hole_id'].astype(str).str.strip().str.casefold()))
            cached = self._sedimentary_models.get(area_key)
            if cached is not None and cached.state['fit_holes'] != expected_fit_holes:
                self._sedimentary_models.pop(area_key)
            if area_key not in self._sedimentary_models:
                reference = hole_reference_df if hole_reference_df is not None else split_df
                raw_source = (self.split_info or {}).get('sedimentary_source_intervals')
                if raw_source is not None:
                    keys = set(reference['hole_id'].astype(str).str.strip().str.casefold())
                    reference = raw_source[
                        raw_source['mining_area'].map(_normalize_area_key).eq(area_key) &
                        raw_source['hole_id'].astype(str).str.strip().str.casefold().isin(keys)]
                meta = result[2]
                bounds = [[float(meta[f'{axis}_coords'][0]) - meta['spacing'][index],
                           float(meta[f'{axis}_coords'][-1]) + meta['spacing'][index]]
                          for index, axis in enumerate(('x', 'y', 'z'))]
                try:
                    self._sedimentary_models[area_key] = SedimentaryInterface.fit(
                        reference, sedimentary, bounds=bounds)
                except (ValueError, ImportError, RuntimeError) as exc:
                    print(f'  [WARN] area{area_key}: sedimentary geometry unavailable; zero-confidence channels: {exc}')
                    self._sedimentary_models[area_key] = None
            result = append_voxel_fields(result, self._sedimentary_models[area_key])
        result = self._append_implicit_layer_prior(
            result, split_df, hole_reference_df, grade_data)
        return result

    def _append_implicit_layer_prior(self, result, split_df, hole_reference_df, grade_data):
        """Add the train-only GemPy layer affinity channel when the area enables it.

        The training grid (split holes == reference holes) receives the
        out-of-fold field; every other grid receives the full train fit.
        """
        from .implicit_layer_prior import (
            affinity_fingerprint, fit_layer_affinity, implicit_layer_config,
            insert_affinity_channel)
        if grade_data is None:
            grade_data = (self.split_info or {}).get('grade_data')
        areas = pd.Series(split_df.get('mining_area', [])).dropna().unique()
        if grade_data is None or len(areas) != 1:
            return result
        area_key = _normalize_area_key(areas[0])
        policy = (self.area_voxel_config.get(area_key) or {}).get('implicit_layer_prior') or {}
        if not policy.get('enabled', False):
            return result
        settings = implicit_layer_config(policy)
        reference = hole_reference_df if hole_reference_df is not None else split_df
        key = lambda frame: {str(h).strip().casefold() for h in frame['hole_id'].dropna()}
        fit_holes = key(reference)
        meta = result[2]
        cache_key = (affinity_fingerprint(area_key, fit_holes, meta), repr(sorted(settings.items())))
        cached = self._implicit_layer_cache.get(cache_key)
        if cached is None:
            full, audit = fit_layer_affinity(grade_data, area_key, reference, meta, settings)
            cached = self._implicit_layer_cache[cache_key] = {'full': full, 'audit': audit}
        is_training_grid = key(split_df) == fit_holes
        if is_training_grid and cached['audit']['available']:
            if 'oof' not in cached:
                cached['oof'], cached['oof_audit'] = fit_layer_affinity(
                    grade_data, area_key, reference, meta, settings, oof=True)
            channel, audit = cached['oof'], cached['oof_audit']
        else:
            channel, audit = cached['full'], cached['audit']
        audit = dict(audit, grid_role='training_out_of_fold' if is_training_grid
                     else 'heldout_full_train_fit')
        print(f"  [implicit layer] area{area_key} {audit['grid_role']}: "
              f"available={audit['available']} mean={float(channel.mean()):.4f}")
        return insert_affinity_channel(result, channel, audit, full_affinity=cached['full'])

    @staticmethod
    def _validate_split_grid(train_geo, train_meta, split_geo, split_meta,
                             split_name):
        """验证 split 的空间规格与训练网格一致。"""
        if split_geo.shape[1:] != train_geo.shape[1:]:
            raise RuntimeError(
                f"[{split_name}] 网格shape与train不一致: "
                f"{split_geo.shape[1:]} vs {train_geo.shape[1:]}")
        if tuple(split_meta['spacing']) != tuple(train_meta['spacing']):
            raise RuntimeError(f"[{split_name}] spacing与train不一致")
        if not np.allclose(split_meta['origin'], train_meta['origin']):
            raise RuntimeError(f"[{split_name}] origin与train不一致")

    @staticmethod
    def _align_grid_to_schema(geo, meta, expected_names):
        """按训练通道名重排 split；缺失通道补零。"""
        current_names = list(meta.get('all_channel_names', []))
        if current_names == list(expected_names) and geo.shape[0] == len(expected_names):
            return geo, meta
        current = meta.get('name_to_idx', {})
        aligned = np.zeros((len(expected_names), *geo.shape[1:]), dtype=geo.dtype)
        for new_idx, name in enumerate(expected_names):
            old_idx = current.get(name)
            if old_idx is not None:
                aligned[new_idx] = geo[old_idx]
        missing = [name for name in expected_names if name not in current]
        extras = [name for name in meta.get('all_channel_names', [])
                  if name not in expected_names]
        if missing:
            print(f"  ⚠ split缺失通道已补零: {missing}")
        if extras:
            print(f"  ⚠ split多余通道已忽略: {extras}")
        meta = dict(meta)
        meta['all_channel_names'] = list(expected_names)
        meta['name_to_idx'] = {name: i for i, name in enumerate(expected_names)}
        meta['idx_to_name'] = {i: name for i, name in enumerate(expected_names)}
        return aligned, meta

    def _get_voxel_size(self, df, x_range=None, y_range=None, area_key=None):
        """兼容入口：返回结构化策略解析后的 effective spacing。"""
        if area_key is None:
            if 'mining_area' not in df.columns:
                area_key = '__ALL__'
            else:
                areas = list(pd.Series(df['mining_area']).dropna().unique())
                if len(areas) != 1:
                    raise ValueError('多矿区数据必须显式指定 area_key="__ALL__"')
                area_key = _normalize_area_key(areas[0])
        decision = self._resolve_voxel_decision(
            df, area_key, x_range=x_range, y_range=y_range,
            pad_to=2 ** self.n_levels)
        requested = decision['requested_voxel_size_m']
        effective = decision['effective_voxel_size_m']
        estimate = decision['effective_estimate']
        print(f"  体素策略[{area_key}]: policy={decision['policy']} "
              f"requested={requested} effective={effective} status={decision['status']}")
        print(f"  网格预估: raw={estimate['raw_shape_zyx']} "
              f"padded={estimate['padded_shape_zyx']} "
              f"voxels={estimate['padded_voxels']:,} "
              f"peak≈{estimate['estimated_peak_bytes']/1024**2:.1f} MiB")
        if decision['status'] == 'rejected':
            raise RuntimeError(f"strict voxel size rejected: {decision['reason']}")
        return tuple(effective)

    def _make_model(self, n_channels, use_attention_fusion=True,
                    use_checkpoint=True, n_lithologies=3,
                    voxel_spacing=(1.0, 1.0, 1.0)):
        return ASPNN(
            geo_channels=n_channels,
            base_channels=self.base_channels,
            n_levels=self.n_levels,
            n_coefficients=self.n_coefficients,
            spatial_dim=len(self.spatial_columns),
            aniso_kernel=5,
            aspp_dilations=(1, 6, 12, 18),
            use_attention_fusion=use_attention_fusion,
            use_checkpoint=use_checkpoint,
            n_lithologies=n_lithologies,
            voxel_spacing=voxel_spacing,
        )

    def _train_on_grid(self, geo_features, target_grid, label,
                       ckpt_dir, log_dir, voxel_meta=None,
                       val_geo=None, val_target=None, val_meta=None,
                       test_geo=None, test_target=None, test_meta=None):
        """
        对体素网格训练 ASPNN。

        仅使用支持充足的独立验证网格选模；低支持采用最后轮诊断检查点，
        缺失独立验证则停止训练。
        """
        # Ensure checkpoint/log parents exist even when a caller supplies a
        # relative or previously removed output directory.
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        _, D, H, W = geo_features.shape
        min_dim = 6  # 最小空间维度 (aniso_kernel=5, 下采样后需 >= 3)
        if D < min_dim or H < min_dim or W < min_dim:
            print(f"  ⚠ [{label}] 体素网格过小 ({D}×{H}×{W} < {min_dim}), "
                  f"跳过训练 (样本不足或矿区范围过小)")
            return None, None, np.zeros((D, H, W)), ProspectMetrics(
                np.zeros(1), np.zeros(1), mode='binary'), None

        # ═══════════════════════════════════════════════════════════════
        # v0.6.2: 通道分组压缩 — core→compress→+derived→+thickness
        #        所有通道访问只认 voxel_meta, 不再用 self.feature_columns
        # ═══════════════════════════════════════════════════════════════
        cs = voxel_meta['channel_slices']
        core_slice = cs['core']
        thickness_slice = cs['thickness']
        lith_thick_slice = cs.get('lith_thick', slice(0, 0))

        # 1) 分离 core / derived / thickness / lith_thick
        derived_slice = cs.get('derived', slice(0, 0))
        core_chs = geo_features[core_slice]
        derived_chs = (geo_features[derived_slice]
                       if derived_slice.start < derived_slice.stop
                       else np.zeros((0, *geo_features.shape[1:])))
        thick_chs = geo_features[thickness_slice]
        lith_chs = (geo_features[lith_thick_slice]
                    if lith_thick_slice.start < lith_thick_slice.stop
                    else np.zeros((0, *geo_features.shape[1:])))

        # 2) 只压缩 core, 保留 derived/thickness/lith_thick
        core_comp, core_keep_names, core_keep_map = compress_voxel_channels(
            core_chs, voxel_meta['core_channel_names'])
        n_core_new = len(core_keep_names)

        # 验证/测试先按 builder schema 校验，随后按训练模型 schema 对齐。
        if val_geo is not None and val_target is not None:
            if val_meta is None:
                raise RuntimeError('提供 val_geo 时必须同时提供 val_meta')
            self._validate_split_grid(
                geo_features, voxel_meta, val_geo, val_meta, 'validation')
        if test_geo is not None and test_target is not None:
            if test_meta is None:
                raise RuntimeError('提供 test_geo 时必须同时提供 test_meta')
            self._validate_split_grid(
                geo_features, voxel_meta, test_geo, test_meta, 'test')

        # 3) 按顺序拼接: core → derived → thickness → lith_thick
        geo_features = core_comp
        n_derived = derived_chs.shape[0]
        if n_derived > 0:
            geo_features = np.concatenate([geo_features, derived_chs], axis=0)
        n_after_derived = geo_features.shape[0]
        if thick_chs.shape[0] > 0:
            geo_features = np.concatenate([geo_features, thick_chs], axis=0)
        n_after_thick = geo_features.shape[0]
        if lith_chs.shape[0] > 0:
            geo_features = np.concatenate([geo_features, lith_chs], axis=0)

        # 4) 更新 voxel_meta 索引
        new_core_slice = slice(0, n_core_new)
        new_derived_slice = slice(n_core_new, n_after_derived)
        new_thickness_slice = slice(n_after_derived, n_after_thick)
        new_lith_thick_slice = slice(n_after_thick, geo_features.shape[0])
        voxel_meta['core_channel_names'] = core_keep_names
        all_new_names = (core_keep_names +
                         voxel_meta.get('derived_channel_names', []) +
                         voxel_meta['thickness_channel_names'] +
                         voxel_meta['lith_thick_channel_names'])
        voxel_meta['all_channel_names'] = all_new_names
        voxel_meta['channel_slices'] = {
            'core': new_core_slice,
            'derived': new_derived_slice,
            'thickness': new_thickness_slice,
            'lith_thick': new_lith_thick_slice,
        }
        voxel_meta['thickness_channel_idx'] = new_thickness_slice.start
        voxel_meta['thickness_channel_slice'] = new_thickness_slice
        voxel_meta['lith_thick_channel_idx'] = new_lith_thick_slice.start
        voxel_meta['lith_thick_channel_slice'] = new_lith_thick_slice
        # 重建 name_to_idx
        ni = {}
        for i, name in enumerate(voxel_meta['all_channel_names']):
            ni[name] = i
        voxel_meta['name_to_idx'] = ni
        voxel_meta['idx_to_name'] = {i: name for name, i in ni.items()}

        if val_geo is not None and val_target is not None:
            val_geo, val_meta = self._align_grid_to_schema(
                val_geo, val_meta, all_new_names)
        if test_geo is not None and test_target is not None:
            test_geo, test_meta = self._align_grid_to_schema(
                test_geo, test_meta, all_new_names)

        n_lith = new_lith_thick_slice.stop - new_lith_thick_slice.start
        print(f"  通道压缩: {core_slice.stop - core_slice.start}→{n_core_new} core + "
              f"{thick_chs.shape[0]} thick + {n_lith} lith_thick = "
              f"{geo_features.shape[0]} total")

        # ── 5) 方向约束 + 模型创建 (v0.8.0: n_lithologies=3) ──
        n_channels = geo_features.shape[0]
        base_seed = int(self.training_config['aspnn_main'].get('seed', 42))
        area_seed = (base_seed + int.from_bytes(
            hashlib.sha256(str(label).encode('utf-8')).digest()[:4], 'little')) % (2 ** 32)
        torch.manual_seed(area_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(area_seed)
        model = self._make_model(
            n_channels, n_lithologies=3,
            voxel_spacing=tuple(voxel_meta.get('spacing', (1.0, 1.0, 1.0))))
        model.to(self.device)
        frozen_lithology_params = self._freeze_lithology_prior_head(model)
        print(f"  [岩性比例先验] 固定 p_target；冻结 proportion_head "
              f"({len(frozen_lithology_params)} 参数张量)")

        direction_cols = {'redox_index', 'redox_oxidized', 'redox_reduced',
                          'dist_to_fault', 'nearest_fault_dip'}
        indicator_cols = {'dist_to_iron', 'dist_to_radon', 'radon_value'}
        n2i = voxel_meta['name_to_idx']
        dir_indices = [n2i[c] for c in direction_cols if c in n2i]
        ind_indices = [n2i[c] for c in indicator_cols if c in n2i]
        if dir_indices or ind_indices:
            dir_names = [voxel_meta['idx_to_name'][i] for i in dir_indices]
            ind_names = [voxel_meta['idx_to_name'][i] for i in ind_indices]
            print(f"  方向性特征 ({len(dir_indices)}): {dir_names}")
            print(f"  指示性特征 ({len(ind_indices)}): {ind_names}")

        # ── v0.6.2: 物源方向约束向量 (via voxel_meta) ──
        # 矿区1正北→南, 矿区2正北→南, 矿区3正东→西
        # 调制因子: 氧化色增强 / 还原色延申
        try:
            from .data_utils import PROVENANCE_CONFIG
            area_num = None
            if label.startswith('矿区'):
                try:
                    area_num = int(label.replace('矿区', ''))
                except ValueError:
                    pass
            base_dx, base_dy = PROVENANCE_CONFIG.get(
                area_num, {'direction': (0.0, -1.0)})['direction']

            # ── v0.6.2: redox via voxel_meta.name_to_idx ──
            redox_boost = 1.0
            for rname in ['redox_index', 'redox_oxidized', 'redox_reduced']:
                if rname in voxel_meta['name_to_idx']:
                    ri = voxel_meta['name_to_idx'][rname]
                    redox_ch = geo_features[ri]
                    redox_mean = float(redox_ch.mean())
                    redox_boost = 1.0 + max(0.0, redox_mean)
                    break

            mod = redox_boost
            dx, dy = base_dx * mod, base_dy * mod
            direction_prior = torch.tensor([[dx, dy, 0.0]], dtype=torch.float32,
                                           device=self.device)
            model._direction_prior = direction_prior
            cfg_label = PROVENANCE_CONFIG.get(area_num, {}).get(
                'label', '默认北→南')
            print(f"  方向约束 [{label}]: 物源=({base_dx:.3f},{base_dy:.3f}) "
                  f"氧化增强={redox_boost:.2f} "
                  f"→ 最终=({dx:.3f},{dy:.3f}) [{cfg_label}]")
        except Exception as e:
            print(f"  方向约束设置失败 (使用默认): {e}")
            model._direction_prior = torch.tensor(
                [[0.0, -1.0, 0.0]], dtype=torch.float32, device=self.device)

        # 保存方向约束变量 (OOM 恢复时需要)
        _saved_direction_prior = model._direction_prior

        # 清理 GPU 缓存, 减少碎片
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        # ── v0.6.2: 单尺度 Patch 训练 ──
        # 配置通过 aspnn_main 命名空间注入；None 保持旧的动态默认值。
        area_key = _normalize_area_key(label)
        if isinstance(area_key, str):
            match = re.search(r'(?:area|矿区)\s*([0-9]+)', area_key, flags=re.IGNORECASE)
            area_key = int(match.group(1)) if match else area_key
        main_training = copy.deepcopy(self.training_config['aspnn_main'])
        area_override = (self.training_config.get('area_overrides', {}) or {}).get(area_key, {})
        area_main_override = (area_override or {}).get('aspnn_main', {})
        if area_main_override:
            for key, value in area_main_override.items():
                if key == 'scheduler_params':
                    main_training.setdefault('scheduler_params', {}).update(value or {})
                else:
                    main_training[key] = value
            print(f'  [{label}] 使用 area-specific ASPNN 训练策略')
        run_n_epochs = int(main_training.get('epochs', self.n_epochs))
        run_early_stop = int(main_training.get('early_stop_patience', self.early_stop))
        run_lr = float(main_training.get('lr', self.lr))
        run_weight_decay = float(main_training.get('weight_decay', self.weight_decay))
        _, D, H, W = geo_features.shape
        single_patch = (min(12, D), min(16, H), min(8, W))
        configured_patches = main_training.get('patch_sizes')
        if configured_patches is None:
            train_patch_sizes = [single_patch]
        else:
            if len(configured_patches) == 3 and all(
                    np.isscalar(value) for value in configured_patches):
                configured_patches = [configured_patches]
            train_patch_sizes = [tuple(map(int, patch))
                                 for patch in configured_patches]
            if not train_patch_sizes or any(len(patch) != 3 or min(patch) <= 0
                                            for patch in train_patch_sizes):
                raise ValueError('aspnn_main.patch_sizes 必须是正整数三元组列表')
        train_patches_per_epoch = int(main_training.get(
            'train_patches_per_epoch', 1600))
        val_patches_per_epoch = int(main_training.get(
            'val_patches_per_epoch', 2000))
        if train_patches_per_epoch <= 0 or val_patches_per_epoch <= 0:
            raise ValueError('aspnn_main 的 patch 数量必须为正整数')
        batch_size = main_training.get('batch_size')
        if batch_size is None:
            batch_size = 2 if self.device.type == 'cuda' else 4
        else:
            batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError('aspnn_main.batch_size 必须为正整数')
        _pos_center_prob = float(main_training.get('pos_center_prob', 0.15))
        _neg_ring_prob = float(main_training.get('neg_ring_prob', 0.35))
        _val_pos_center_prob = float(main_training.get('val_pos_center_prob', 0.0))
        _val_neg_ring_prob = float(main_training.get('val_neg_ring_prob', 0.0))
        validation_mode = str(main_training.get('validation_mode', 'full_grid'))
        print(f'  采样策略: train pos={_pos_center_prob:.0%} '
              f'ring={_neg_ring_prob:.0%} '
              f'random={1 - _pos_center_prob - _neg_ring_prob:.0%}; '
              f'validation pos={_val_pos_center_prob:.0%} '
              f'ring={_val_neg_ring_prob:.0%} '
              f'random={1 - _val_pos_center_prob - _val_neg_ring_prob:.0%} '
              f'mode={validation_mode}')
        scheduler_params = dict(main_training.get('scheduler_params') or {})
        scheduler_params.setdefault('reduce_patience', 4)
        scheduler_params.setdefault('reduce_factor', 0.5)
        scheduler_params.setdefault('reduce_min_lr', 1e-6)
        scheduler_params.setdefault('reduce_min_delta', 0.0)
        # Imbalanced mineralization is selected by validation AP; monitoring
        # BCE/focal loss alone can improve calibration while degrading ranking.
        scheduler_params.setdefault('reduce_monitor', 'val_ap')
        focal_alpha = float(main_training.get('focal_alpha', 0.65))
        focal_gamma = float(main_training.get('focal_gamma', 1.5))
        focal_alpha_min = float(main_training.get('focal_alpha_min', 0.65))
        focal_alpha_max = float(main_training.get('focal_alpha_max', 0.75))

        # Classification is supervised by the undilated raw any-overlap label.
        # Physical dilation remains a sampler/diagnostic artifact only.
        classification_target = np.asarray(
            voxel_meta.get('target_raw_any_overlap', target_grid), dtype=np.float32)
        if classification_target.shape != target_grid.shape:
            raise RuntimeError('raw any-overlap target 与训练网格 shape 不一致')
        val_classification_target = None
        classification_observation_mask = (voxel_meta or {}).get(
            'classification_observation_mask')
        val_classification_observation_mask = None
        if val_target is not None:
            val_classification_observation_mask = (val_meta or {}).get(
                'classification_observation_mask')
            val_classification_target = np.asarray(
                (val_meta or {}).get('target_raw_any_overlap', val_target),
                dtype=np.float32)
            if val_classification_target.shape != val_target.shape:
                raise RuntimeError('validation raw any-overlap target shape 不一致')

        from .spatial_training import training_pos_weight
        if classification_observation_mask is None:
            raise RuntimeError('训练折缺少显式分类观测掩膜，不能计算折内 pos_weight')
        pos_weight, class_weight_audit = training_pos_weight(
            classification_target, classification_observation_mask,
            voxel_meta.get('valid_mask'))
        voxel_meta['class_weight_audit'] = class_weight_audit
        classification_criterion = _build_fold_classification_criterion(
            main_training, pos_weight, self.device)

        layer_constraints = None
        constraint_policy = voxel_meta.get('voxel_decision', {}).get(
            'mineralized_thickness_constraints', {})
        if constraint_policy.get('xy_probability_weight', 0.0) > 0:
            from .stratiform_training import build_training_layer_constraints
            if classification_observation_mask is None or voxel_meta.get('observation_hole_index') is None:
                print(f'  [WARN] [{label}] XY layer constraints disabled: missing training observation mask')
            else:
                layer_constraints = build_training_layer_constraints(
                    classification_target, classification_observation_mask, voxel_meta,
                    max_distance_m=constraint_policy.get('xy_support_radius_m', 100.0),
                    corridor_width_m=constraint_policy.get('xy_corridor_width_m'))
                voxel_meta['training_layer_constraint_audit'] = layer_constraints['audit']
                print(f'  [INFO] [{label}] train-only XY constraints: '
                      f"edges={layer_constraints['audit']['xy_edges']}, "
                      f"protected Z gaps={layer_constraints['audit']['protected_gap_voxels']}")
                if layer_constraints['audit']['xy_edges'] == 0:
                    print(f'  [WARN] [{label}] no same-depth two-hole XY edges within configured radius; no lateral connection guarantee')

        train_dataset = VoxelPatchDataset(
            geo_features, classification_target,
            patch_sizes=train_patch_sizes,
            n_samples=train_patches_per_epoch,
            voxel_meta=voxel_meta,
            classification_observation_mask=classification_observation_mask,
            layer_constraints=layer_constraints,
            sedimentary_fields=voxel_meta.get('sedimentary_constraint_fields'),
            constraint_sampling_probability=constraint_policy.get('constraint_sampling_probability', 0.0),
            pos_center_prob=_pos_center_prob, neg_ring_prob=_neg_ring_prob,
            hard_negative_radius_m=main_training.get(
                'hard_negative_radius_m', (150., 150., 15.)),
            seed=area_seed)
        voxel_meta['hard_negative_audit'] = train_dataset.hard_negative_audit
        n_pos_anchors = len(train_dataset._pos_locations)
        if n_pos_anchors:
            train_dataset.pos_center_prob = min(
                _pos_center_prob, n_pos_anchors / train_patches_per_epoch)
        effective_pos_prob = float(train_dataset.pos_center_prob)

        independent_validation = val_geo is not None and val_target is not None
        if independent_validation:
            validation_support = (val_meta or {}).get('validation_support')
            if validation_support is None:
                validation_support = check_val_support(
                    val_classification_target, voxel_meta=val_meta,
                    **((val_meta or {}).get('validation_support_kwargs') or {}),
                    split_name='validation')
            training_validation_status = 'independent'
            if not validation_support['ok']:
                print(f'  [WARN] [{label}] independent validation support='
                      f'{validation_support["status"]}; diagnostic only, '
                      'no selection/early stopping')
        else:
            raise RuntimeError(
                f'[{label}] missing independent validation grid; '
                'training labels cannot be reused as validation data')


        # ── 验证集: 固定单尺度, 无噪声 ──
        if training_validation_status == 'independent':
            _vD, _vH, _vW = val_geo.shape[1:]
            val_single = (min(single_patch[0], _vD), min(single_patch[1], _vH),
                          min(single_patch[2], _vW))
            val_dataset = VoxelPatchDataset(
                val_geo, val_classification_target,
                patch_sizes=[val_single],
                n_samples=val_patches_per_epoch,
                voxel_meta=val_meta,
                classification_observation_mask=val_classification_observation_mask,
                pos_center_prob=_val_pos_center_prob,
                neg_ring_prob=_val_neg_ring_prob,
                enable_noise=False, seed=(area_seed + 1) % (2 ** 32))
        else:
            val_dataset = None

        loader_kwargs = dict(
            num_workers=2, pin_memory=(self.device.type == 'cuda'),
            persistent_workers=True, prefetch_factor=2,
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, **loader_kwargs)
        val_loader = (DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False, **loader_kwargs)
            if val_dataset is not None else None)

        configured_tile_size = main_training.get('inference_tile_size')
        configured_tile_overlap = main_training.get('inference_tile_overlap')
        inference_tile_size = tuple(int(value) for value in (
            configured_tile_size or single_patch))
        inference_tile_overlap = tuple(int(value) for value in (
            configured_tile_overlap or tuple(size // 2 for size in inference_tile_size)))
        if (len(inference_tile_size) != 3 or len(inference_tile_overlap) != 3
                or any(size <= 0 for size in inference_tile_size)
                or any(overlap < 0 or overlap >= size for overlap, size in zip(
                    inference_tile_overlap, inference_tile_size))):
            raise ValueError('inference tile size/overlap must be valid 3-D tuples')

        trainer = ACAWLR_VoxelTrainer(
            model, device=self.device,
            amp_enabled=main_training['amp_enabled'],
            amp_init_scale=main_training['amp_init_scale'],
            amp_max_scale=main_training['amp_max_scale'],
            optimizer=main_training.get('optimizer', 'Adam'), lr=run_lr,
            weight_decay=run_weight_decay,
            scheduler=main_training.get('scheduler', 'Reduce'),
            scheduler_params=scheduler_params,
            model_save_dir=ckpt_dir,
            log_dir=log_dir,
            conservation_module=None,  # 在下方构建后设置
            conservation_loss_kwargs=dict(
                main_training.get('conservation_loss_kwargs') or {}),
            enable_conservation=True,
            thickness_loss_weight=float(main_training.get(
                'thickness_loss_weight', 1.0)),
            thickness_fraction_beta=float(main_training.get(
                'thickness_fraction_beta', 0.1)),
            classification_loss_weight=float(main_training.get(
                'classification_loss_weight', 0.65)),
            thickness_dz=float((voxel_meta or {}).get('spacing', (1.0, 1.0, 1.0))[2]),
            thickness_spacing=(voxel_meta or {}).get('spacing'),
            mineralized_thickness_constraints=(voxel_meta or {}).get(
                'voxel_decision', {}).get('mineralized_thickness_constraints'),
            artifact_metadata={
                'inference_tile_size': inference_tile_size,
                'inference_tile_overlap': inference_tile_overlap,
                'spatial_context_policy': 'tile_center_normalized_overlap_average',
                'extrapolation_noise_policy': 'none',
                'distance_feature_transform': 'log1p_physical_3d_distance_no_clip',
                'thickness_supervision': {
                    'quantity': 'mineralized_occupancy_fraction',
                    'loss': 'smooth_l1',
                    'beta_fraction': float(main_training.get('thickness_fraction_beta', 0.1)),
                    'weight': float(main_training.get('thickness_loss_weight', 1.0)),
                    'classification_weight': float(main_training.get('classification_loss_weight', 0.65)),
                    'meters_conversion': 'occupancy_fraction_times_dz',
                },
                'training_seed': area_seed,
                'effective_area_training': {
                    'area_key': area_key,
                    'epochs': run_n_epochs,
                    'early_stop_patience': run_early_stop,
                    'lr': run_lr,
                    'weight_decay': run_weight_decay,
                    'optimizer': main_training.get('optimizer', 'Adam'),
                    'classification_loss': main_training.get('classification_loss'),
                    'ranking_weight': float(main_training.get('ranking_weight', 0.0)),
                    'pos_center_prob': _pos_center_prob,
                    'neg_ring_prob': _neg_ring_prob,
                },
                'class_weight_audit': class_weight_audit,
                'hard_negative_audit': train_dataset.hard_negative_audit,
                'classification_loss': {
                    'pos_weight_bce': 'bce_with_logits_fold_pos_weight',
                    'pos_weight_bce_rank': 'bce_with_logits_fold_pos_weight_plus_pairwise_rank',
                    'adaptive_focal': 'adaptive_focal',
                }[main_training['classification_loss']],
                'ranking_loss_policy': {
                    'enabled': main_training['classification_loss'] == 'pos_weight_bce_rank',
                    'weight': float(main_training['ranking_weight']),
                    'max_samples_per_class': int(main_training['ranking_max_samples']),
                    'source': 'observed_training_fold_labels_only',
                    'uses_validation_or_test': False,
                    'uses_unknown_as_negative': False,
                    'validation_loss': 'unweighted_observed_binary_cross_entropy',
                },
                'seed_source': 'aspnn_main.seed_plus_sha256_area_label',
                'data_version': DATA_VERSION,
                'exclusion_list_hash': EXCLUSION_LIST_HASH,
                'voxel_fingerprint': (voxel_meta or {}).get('voxel_fingerprint'),
                'voxel_decision': (voxel_meta or {}).get('voxel_decision'),
                'channel_order_version': (voxel_meta or {}).get('channel_order_version'),
                'spacing': (voxel_meta or {}).get('spacing'),
                'mineralized_thickness_constraints': (voxel_meta or {}).get(
                    'voxel_decision', {}).get('mineralized_thickness_constraints'),
                'training_layer_constraint_audit': (voxel_meta or {}).get('training_layer_constraint_audit'),
                'all_channel_names': (voxel_meta or {}).get('all_channel_names'),
                'classification_mask_semantics_version': (voxel_meta or {}).get(
                    'classification_mask_semantics_version', 'legacy_valid_mask'),
                'classification_mask_counts': (voxel_meta or {}).get(
                    'classification_mask_counts'),
                'validation_mode': validation_mode,
                'training_validation_status': training_validation_status,
                'train_sampling': {
                    'pos_center_prob_configured': _pos_center_prob,
                    'pos_center_prob': effective_pos_prob,
                    'neg_ring_prob': _neg_ring_prob,
                    'positive_anchor_count': n_pos_anchors,
                    'expected_positive_anchor_reuse': (
                        train_patches_per_epoch * effective_pos_prob /
                        max(n_pos_anchors, 1)),
                },
                'validation_sampling': {
                    'pos_center_prob': _val_pos_center_prob,
                    'neg_ring_prob': _val_neg_ring_prob,
                    'patches_per_epoch': (val_patches_per_epoch
                                          if validation_mode == 'patch' else None),
                    'note': ('full_grid_validation_ignores_patch_sampling'
                             if validation_mode == 'full_grid' else 'patch_validation'),
                },
                'scheduler_params': dict(scheduler_params),
                'scheduler_effective_monitor': (
                    'train_only' if training_validation_status != 'independent'
                    else scheduler_params.get('reduce_monitor', 'val_loss')),
                'focal_params': {
                    'alpha': focal_alpha,
                    'gamma': focal_gamma,
                    'alpha_min': focal_alpha_min,
                    'alpha_max': focal_alpha_max,
                },
            },
        )
        trainer.sedimentary_config = copy.deepcopy(self.training_config.get('sedimentary_interface', {}))
        trainer.artifact_metadata['sedimentary_interface'] = {
            'config': trainer.sedimentary_config,
            'model': voxel_meta.get('sedimentary_interface'),
            'geometry_creates_positive_labels': False,
        }
        trainer.inference_tile_size = inference_tile_size
        trainer.inference_tile_overlap = inference_tile_overlap
        trainer.validation_mode = validation_mode
        trainer.training_seed = area_seed
        trainer.training_validation_status = training_validation_status
        trainer.validation_geo = (val_geo if training_validation_status == 'independent'
                                  else None)
        trainer.validation_target = (val_classification_target
                                     if training_validation_status == 'independent' else None)
        trainer.validation_meta = (val_meta if training_validation_status == 'independent'
                                   else None)
        trainer.validation_support = validation_support

        decision_config = (voxel_meta or {}).get('voxel_decision') or {}
        trainer.decision_threshold = float(decision_config.get(
            'production_threshold', PRODUCTION_THRESHOLD))
        trainer.decision_threshold_source = decision_config.get(
            'production_threshold_source', 'uniform_production_threshold')
        trainer.fixed_lithology_prior = True
        layer_audit = (voxel_meta or {}).get('implicit_layer_prior') or {}
        trainer.implicit_layer_prior = (
            {'channel_index': voxel_meta['name_to_idx']['implicit_layer_affinity'],
             'floor': float(layer_audit['settings']['mapping_floor']),
             'inside_weight': float(layer_audit['settings'].get('inside_shape_weight', 0.)),
             'weight': float(layer_audit['settings']['loss_weight'])}
            if layer_audit.get('available') and
            'implicit_layer_affinity' in voxel_meta.get('name_to_idx', {}) else None)
        trainer.fixed_lithology_prior_source = 'conservation_meta.p_target_grids'
        trainer.frozen_lithology_parameter_names = frozen_lithology_params
        trainer.classification_mask_semantics = (voxel_meta or {}).get(
            'classification_mask_semantics_version', 'legacy_valid_mask')

        # ── 空间坐标: 使用真实网格中心, 归一化到 [-1, 1] ──
        if voxel_meta is not None and 'origin' in voxel_meta and 'spacing' in voxel_meta:
            D_pad, H_pad, W_pad = geo_features.shape[1:]
            dx, dy, dz = voxel_meta['spacing']
            ox, oy, oz = voxel_meta['origin']
            ex = ox + (W_pad - 1) * dx
            ey = oy + (H_pad - 1) * dy
            ez = oz + (D_pad - 1) * dz
            cx = (ox + ex) / 2.0
            cy = (oy + ey) / 2.0
            cz = (oz + ez) / 2.0
            norm_x = max(abs(ex - ox) / 2.0, 1.0)
            norm_y = max(abs(ey - oy) / 2.0, 1.0)
            norm_z = max(abs(ez - oz) / 2.0, 1.0)
            # 存储归一化参数 (用于 patch 训练时归一化各 patch 中心)
            trainer._spatial_origin = (ox, oy, oz)
            trainer._spatial_extent = (ex, ey, ez)
            trainer._spatial_norm = (norm_x, norm_y, norm_z)
            # 全网格训练: 使用归一化后的网格中心 (0, 0, 0)
            trainer.spatial_coords = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
            print(f"  空间坐标归一化: center=({cx:.0f},{cy:.0f},{cz:.0f}) "
                  f"norm=({norm_x:.0f},{norm_y:.0f},{norm_z:.0f})")

        # ── v0.6.1: 钻孔有效掩膜 → trainer (仅有效体素参与损失) ──
        if voxel_meta is not None and 'valid_mask' in voxel_meta:
            trainer.valid_mask = torch.as_tensor(
                voxel_meta['valid_mask'], dtype=torch.bool, device=trainer.device)
            n_valid = int(trainer.valid_mask.sum())
            n_total = int(trainer.valid_mask.numel())
            trainer._valid_frac = n_valid / max(n_total, 1)
            print(f"  有效训练掩膜: {n_valid}/{n_total} ({trainer._valid_frac:.1%})")
        else:
            trainer.valid_mask = None
            trainer._valid_frac = 1.0

        # ── v0.8.0: 构建三层厚度守恒模块 ──
        trainer.criterion = classification_criterion
        n_pos = classification_target[classification_observation_mask].sum()
        n_neg = classification_observation_mask.sum() - n_pos
        pos_ratio = n_pos / max(target_grid.size, 1)

        if voxel_meta is not None and 'conservation_meta' in voxel_meta:
            from ACAWLR.conservation_layer import (
                build_conservation_from_holes, ConservationLoss)
            from ACAWLR.utils import AdaptiveFocalLoss

            cm = voxel_meta['conservation_meta']
            cons_module, hole_data = build_conservation_from_holes(
                cm, cm['grid_x'], cm['grid_y'])
            cons_module.to(self.device)

            # 设置网格坐标 (训练器在 train_epoch 中需要)
            trainer.conservation_module = cons_module
            trainer.conservation_grid_x = cm['grid_x']
            trainer.conservation_grid_y = cm['grid_y']
            trainer.enable_conservation = True
            trainer.use_conservation_loss = True

            # v0.8.0: redox 通道索引 — 用于氧化还原预测监督
            n2i = voxel_meta.get('name_to_idx', {})
            trainer.redox_channel_idx = n2i.get('redox_index',
                n2i.get('redox_oxidized', n2i.get('redox_reduced', None)))

            # 使用带守恒约束的损失 — 必须移到 GPU
            conservation_kwargs = dict(
                main_training.get('conservation_loss_kwargs') or {})
            trainer.criterion = ConservationLoss(
                cls_loss=classification_criterion,
                **conservation_kwargs)
            trainer.criterion.to(self.device)

            print(f"  [守恒] ThreeLayerConservation: "
                  f"grid={cons_module.grid_shape}, "
                  f"holes={len(hole_data['hole_ids'])}")
            print("  Conservation output: classification/thickness supervision is active; "
                  "2-D lithology thickness fields are materialized after training")
        else:
            # 回退: 无守恒模块时使用纯分类损失
            print(f"  [回退] 无 conservation_meta, 使用纯 BCEWithLogitsLoss "
                  f"(正样本率={pos_ratio:.3%})")

        # ── 训练前 NaN 检查 ──
        if not np.isfinite(geo_features).all():
            nan_ch = np.where(~np.isfinite(geo_features).reshape(n_channels, -1).all(axis=1))[0]
            raise RuntimeError(
                f"[{label}] geo_features 含 NaN/Inf: 通道 {nan_ch.tolist()}, "
                f"请检查栅格数据或特征工程")
        if not np.isfinite(target_grid).all():
            raise RuntimeError(f"[{label}] target_grid 含 NaN/Inf")

        try:
            history = trainer.train(
                train_loader, val_loader,
                n_epochs=run_n_epochs,
                early_stop_patience=run_early_stop,
                detect_anomaly=os.environ.get('ACAWLR_DEBUG_ANOMALY', '0') == '1',
                print_freq=5)
            checkpoint_info = _restore_training_checkpoint(
                trainer, history, voxel_meta, label)
            if trainer.use_conservation_loss:
                try:
                    trainer.compute_conservation_full_grid(geo_features)
                except torch.cuda.OutOfMemoryError:
                    if trainer.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    print(f"  [OOM] stage=final_conservation action=defer "
                          f"architecture_changed=False")
            redox_cfg = self.training_config['redox_head']
            redox_result = trainer.train_redox_class_head(
                geo_features, voxel_meta, val_geo, val_meta,
                n_epochs=int(redox_cfg['epochs']), lr=float(redox_cfg['lr']),
                patience=int(redox_cfg['patience']),
                weight_decay=float(redox_cfg['weight_decay']))
            redox_result['training_config'] = copy.deepcopy(redox_cfg)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if 'out of memory' in str(e).lower() or isinstance(
                    e, torch.cuda.OutOfMemoryError):
                trainer.optimizer.zero_grad(set_to_none=True)
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                print(f"  [OOM] stage=patch_train area={label} "
                      f"action=preserve_checkpoint_and_fail "
                      f"architecture_changed=False")
                raise RuntimeError(
                    f'{label} 显存不足；已保留同架构最佳/最近checkpoint，'
                    f'禁止关闭注意力后从头重训。可降低batch或启用恢复模式。') from e
            raise

        train_volume_inference_raw = np.asarray(
            trainer.predict_grid(
                geo_features, voxel_meta=voxel_meta), dtype=np.float32).copy()
        train_thickness_prediction = trainer.predict_mineralized_thickness_grid(
            geo_features, voxel_meta=voxel_meta)

        def _effective_formal_mask(meta_value, shape, split_name):
            meta_value = meta_value or {}
            valid_value = meta_value.get('valid_mask')
            mask = (np.ones(shape, dtype=bool) if valid_value is None else
                    np.asarray(valid_value, dtype=bool).copy())
            if mask.shape != shape:
                raise RuntimeError(
                    f'[{split_name}] valid_mask shape不一致: '
                    f'{mask.shape} vs {shape}')
            inference_value = meta_value.get('inference_domain_mask')
            if inference_value is not None:
                inference = np.asarray(inference_value, dtype=bool)
                if inference.shape != shape:
                    raise RuntimeError(
                        f'[{split_name}] inference_domain_mask shape不一致: '
                        f'{inference.shape} vs {shape}')
                mask &= inference
            padding_value = meta_value.get('padding_mask')
            if padding_value is not None:
                padding = np.asarray(padding_value, dtype=bool)
                if padding.shape != shape:
                    raise RuntimeError(
                        f'[{split_name}] padding_mask shape不一致: '
                        f'{padding.shape} vs {shape}')
                mask &= ~padding
            return mask

        def _mask_thickness_prediction(payload, meta_value, split_name):
            if payload is None:
                return None
            result = dict(payload)
            for key in ('predicted_mineralized_occupancy_fraction',
                        'predicted_mineralized_thickness_m'):
                value = result.get(key)
                if value is None:
                    continue
                value = np.asarray(value).copy()
                valid = _effective_formal_mask(
                    meta_value, value.shape, split_name)
                value[~valid] = 0.0
                result[key] = value
            if result.get('predicted_mineralized_occupancy_fraction') is not None:
                result['valid_mask'] = _effective_formal_mask(
                    meta_value,
                    np.asarray(result['predicted_mineralized_occupancy_fraction']).shape,
                    split_name)
            elif result.get('predicted_mineralized_thickness_m') is not None:
                result['valid_mask'] = _effective_formal_mask(
                    meta_value,
                    np.asarray(result['predicted_mineralized_thickness_m']).shape,
                    split_name)
            return result

        train_thickness_prediction = _mask_thickness_prediction(
            train_thickness_prediction, voxel_meta, 'train')

        def _mask_prediction(volume_value, meta_value, split_name):
            masked = np.asarray(volume_value).copy()
            vm = _effective_formal_mask(meta_value, masked.shape, split_name)
            masked[~vm] = 0.0
            return masked

        train_volume = _mask_prediction(
            train_volume_inference_raw, voxel_meta, 'train')
        val_volume_inference_raw = None
        val_volume = None
        val_thickness_prediction = None
        if val_geo is not None and val_target is not None:
            val_volume_inference_raw = np.asarray(
                trainer.predict_grid(
                    val_geo, voxel_meta=val_meta), dtype=np.float32).copy()
            val_volume = _mask_prediction(
                val_volume_inference_raw, val_meta, 'validation')
            val_thickness_prediction = _mask_thickness_prediction(
                trainer.predict_mineralized_thickness_grid(
                    val_geo, voxel_meta=val_meta), val_meta, 'validation')
        test_volume_inference_raw = None
        test_volume = None
        test_thickness_prediction = None
        if test_geo is not None and test_target is not None:
            test_volume_inference_raw = np.asarray(
                trainer.predict_grid(
                    test_geo, voxel_meta=test_meta), dtype=np.float32).copy()
            test_volume = _mask_prediction(
                test_volume_inference_raw, test_meta, 'test')
            test_thickness_prediction = _mask_thickness_prediction(
                trainer.predict_mineralized_thickness_grid(
                    test_geo, voxel_meta=test_meta), test_meta, 'test')

        # Post-hoc probability calibration, fitted on validation voxels only
        # and applied identically to every split.  Monotone, so AUC/AP are
        # unchanged; checkpoint selection above already used raw outputs.
        calibration_method = str(main_training.get(
            'probability_calibration', 'none')).lower()
        probability_calibration = {'method': 'none', 'fitted': False,
                                   'reason': 'disabled'}
        if calibration_method != 'none':
            if val_volume is not None and val_classification_target is not None:
                calibration_mask = (val_meta or {}).get('classification_eval_mask')
                if calibration_mask is None:
                    calibration_mask, _, _ = build_classification_evaluation_mask(
                        val_classification_target, voxel_meta=val_meta,
                        split_name='validation', return_diagnostics=True)
                calibration_support = check_val_support(
                    val_classification_target, valid_mask=calibration_mask,
                    voxel_meta=val_meta,
                    **((val_meta or {}).get('validation_support_kwargs') or {}),
                    n_holes=((val_meta or {}).get('validation_support') or {}).get('n_holes'),
                    split_name='validation')
                if calibration_support['ok']:
                    probability_calibration = fit_probability_calibration(
                        val_volume, val_classification_target, calibration_mask,
                        method=calibration_method)
                else:
                    probability_calibration['reason'] = (
                        f"validation_support_{calibration_support['status']}")
            else:
                probability_calibration['reason'] = 'no_validation_grid'
        if probability_calibration.get('fitted'):
            train_volume_inference_raw = apply_probability_calibration(
                train_volume_inference_raw, probability_calibration)
            train_volume = _mask_prediction(
                train_volume_inference_raw, voxel_meta, 'train')
            if val_volume is not None:
                val_volume_inference_raw = apply_probability_calibration(
                    val_volume_inference_raw, probability_calibration)
                val_volume = _mask_prediction(
                    val_volume_inference_raw, val_meta, 'validation')
            if test_volume is not None:
                test_volume_inference_raw = apply_probability_calibration(
                    test_volume_inference_raw, probability_calibration)
                test_volume = _mask_prediction(
                    test_volume_inference_raw, test_meta, 'test')
            print(f"  概率校准 ({probability_calibration['method']}, validation): "
                  f"scale={probability_calibration['scale']:.4f} "
                  f"bias={probability_calibration['bias']:+.4f} "
                  f"NLL {probability_calibration['nll_before']:.4f}->"
                  f"{probability_calibration['nll_after']:.4f} "
                  f"n={probability_calibration['n_valid']}")
        elif calibration_method != 'none':
            print(f"  概率校准跳过: {probability_calibration.get('reason')}")
        trainer.probability_calibration = probability_calibration

        # Calibrate the binary threshold on validation only.  The area policy
        # remains the fallback for missing/degenerate validation evidence.
        decision_config = (voxel_meta or {}).get('voxel_decision') or {}
        baseline_thresh = float(decision_config.get(
            'production_threshold', decision_config.get(
                'decision_threshold', MINERALIZATION_DECISION_THRESHOLD)))
        validation_thresh = baseline_thresh
        calibration_metric = str(decision_config.get('calibration_metric', 'f1')).lower()
        if calibration_metric not in ('f1', 'mcc', 'accuracy', 'balanced_accuracy'):
            raise ValueError('calibration_metric must be f1, mcc, accuracy or balanced_accuracy')
        accuracy_thresh = accuracy_score_value = None
        threshold_scan = {}
        threshold_source = decision_config.get(
            'decision_threshold_source', 'area_config_fixed')
        selection_score = None
        validation_support = {
            'ok': False,
            'status': 'insufficient_no_validation',
            'reason': 'validation_volume_or_labels_missing',
            'n_valid': 0,
            'positive_count': 0,
            'negative_count': 0,
            'positive_ratio': 0.0,
            'n_holes': None,
        }
        if val_volume is not None and val_classification_target is not None:
            try:
                if (val_meta or {}).get('classification_eval_mask') is not None:
                    val_mask = np.asarray(
                        val_meta['classification_eval_mask'], dtype=bool).copy()
                    if val_mask.shape != val_classification_target.shape:
                        raise RuntimeError(
                            '[validation] classification_eval_mask shape mismatch: '
                            f'{val_mask.shape} vs {val_classification_target.shape}')
                    mask_steps = ()
                else:
                    val_mask = np.ones(val_classification_target.shape, dtype=bool)
                    mask_steps = (
                        ('valid_mask', False), ('inference_domain_mask', False),
                        ('padding_mask', True),
                        ('classification_observation_mask', False))
                for mask_name, invert in mask_steps:
                    mask_value = (val_meta or {}).get(mask_name)
                    if mask_value is None:
                        continue
                    mask_value = np.asarray(mask_value, dtype=bool)
                    if mask_value.shape != val_mask.shape:
                        raise RuntimeError(
                            f'[validation] {mask_name} shape不一致: '
                            f'{mask_value.shape} vs {val_mask.shape}')
                    val_mask &= ~mask_value if invert else mask_value
                validation_support = check_val_support(
                    val_classification_target, valid_mask=val_mask,
                    voxel_meta=val_meta,
                    **((val_meta or {}).get('validation_support_kwargs') or {}),
                    n_holes=((val_meta or {}).get('validation_support') or {}).get('n_holes'),
                    split_name='validation')
                if validation_support['ok']:
                    # Reuse the area's validation gates; the scan's own defaults
                    # (min_samples=200) silently skipped area-1 validation (n=172).
                    support_kwargs = (val_meta or {}).get('validation_support_kwargs') or {}
                    scanned_thresh, scanned_score, threshold_scan = scan_threshold_validation(
                        val_classification_target, val_volume,
                        valid_mask=val_mask, metric=calibration_metric,
                        support_kwargs=support_kwargs)
                    if np.isfinite(scanned_score):
                        validation_thresh, selection_score = scanned_thresh, scanned_score
                        threshold_source = f'validation_{calibration_metric}'
                        print(f'  阈值校准: baseline={baseline_thresh:.2f} '
                              f'validation={validation_thresh:.2f} '
                              f'{calibration_metric.upper()}={selection_score:.4f}')
                    else:
                        print('  阈值校准跳过: validation scan returned no finite score')
                    # Accuracy-optimal threshold, chosen on validation only and
                    # reported on test as a diagnostic beside the frozen threshold.
                    accuracy_thresh, accuracy_score_value, _ = scan_threshold_validation(
                        val_classification_target, val_volume,
                        valid_mask=val_mask, metric='accuracy',
                        support_kwargs=support_kwargs)
                    if not np.isfinite(accuracy_score_value):
                        accuracy_thresh = accuracy_score_value = None
                else:
                    print(_format_threshold_calibration_skip(validation_support))
            except (RuntimeError, ValueError) as exc:
                validation_support = {
                    'ok': False,
                    'status': 'invalid_validation_domain',
                    'reason': str(exc),
                    'n_valid': 0,
                    'positive_count': 0,
                    'negative_count': 0,
                    'positive_ratio': 0.0,
                    'n_holes': None,
                }
                print(f'  阈值校准跳过: {exc}')
        if not np.isfinite(validation_thresh) or not 0.0 <= validation_thresh <= 1.0:
            raise RuntimeError(
                f'无效的 validation 决策阈值: {validation_thresh!r}，必须位于[0,1]')

        frozen_thresh = baseline_thresh
        frozen_source = decision_config.get(
            'production_threshold_source', 'area_config_fixed')
        train_metrics, train_eval = _fixed_threshold_split_evaluation(
            classification_target, train_volume, voxel_meta, frozen_thresh, 'train')
        val_metrics = val_eval = None
        if val_volume is not None:
            val_metrics, val_eval = _fixed_threshold_split_evaluation(
                val_classification_target, val_volume, val_meta, validation_thresh, 'validation')
        test_metrics = test_eval = None
        test_calibrated_metrics = test_calibrated_eval = None
        test_accuracy_metrics = test_accuracy_eval = None
        test_support = None
        if test_volume is not None:
            test_classification_target = np.asarray(
                (test_meta or {}).get('target_raw_any_overlap', test_target),
                dtype=np.float32)
            test_support = ((test_meta or {}).get('test_support') or
                            check_val_support(test_classification_target,
                                              voxel_meta=test_meta, split_name='test'))
            test_metrics, test_eval = _fixed_threshold_split_evaluation(
                test_classification_target, test_volume, test_meta,
                frozen_thresh, 'test')
            if selection_score is not None:
                test_calibrated_metrics, test_calibrated_eval = (
                    _fixed_threshold_split_evaluation(
                        test_classification_target, test_volume, test_meta,
                        validation_thresh, 'test'))
            if accuracy_thresh is not None:
                test_accuracy_metrics, test_accuracy_eval = _fixed_threshold_split_evaluation(
                    test_classification_target, test_volume, test_meta,
                    accuracy_thresh, 'test')

        volume_raw = train_volume.copy()
        volume_opt = (train_volume >= frozen_thresh).astype(np.float32)
        val_volume_opt = ((val_volume >= validation_thresh).astype(np.float32)
                          if val_volume is not None else None)
        test_volume_opt = ((test_volume >= frozen_thresh).astype(np.float32)
                           if test_volume is not None else None)
        formal_test = bool(test_metrics is not None and test_support['ok']
                           and checkpoint_info['model_selection_validated'])
        if formal_test:
            metrics = test_metrics
            metrics_split = 'test'
        elif val_metrics is not None and validation_support['ok']:
            metrics = val_metrics
            metrics_split = 'validation'
        else:
            metrics = train_metrics
            metrics_split = 'train'

        threshold_info = {
            'value': float(frozen_thresh),
            'source': frozen_source,
            'production_value': float(frozen_thresh),
            'production_source': frozen_source,
            'configured_baseline_value': float(baseline_thresh),
            'validation_value': float(validation_thresh),
            'validation_source': (threshold_source
                                  if selection_score is not None
                                  else ('production_fallback_low_support'
                                        if not validation_support['ok']
                                        else 'production_fallback')),
            'calibration_allowed': bool(validation_support['ok']),
            'calibration_support_status': validation_support.get('status'),
            'calibration_support_reason': validation_support.get('reason'),
            'calibration_n_valid': int(validation_support.get('n_valid', 0)),
            'calibration_n_positive': int(
                validation_support.get('positive_count', 0)),
            'calibration_n_negative': int(
                validation_support.get('negative_count', 0)),
            'calibration_n_holes': validation_support.get('n_holes'),
            'selection_metric': calibration_metric,
            'selection_score': (float(selection_score)
                                if selection_score is not None else None),
            'scan_curve': threshold_scan,
            'test_calibrated_diagnostic_value': (
                float(validation_thresh) if selection_score is not None else None),
            'test_calibrated_diagnostic_source': (
                threshold_source if selection_score is not None else None),
            'test_value': float(frozen_thresh),
            'test_source': frozen_source,
            'test_support': test_support,
            'production_calibrated': False,
            'validation_accuracy_threshold': accuracy_thresh,
            'validation_accuracy_score': accuracy_score_value,
            'probability_calibration': probability_calibration,
            'production_fallback_reason': None,
        }
        self._last_training_details = {
            **checkpoint_info,
            'training_validation_status': training_validation_status,
            'checkpoint_selection_metric': history.get('checkpoint_selection_metric'),
            'checkpoint_selection_fallback_reason': history.get(
                'checkpoint_selection_fallback_reason'),
            'best_checkpoint_written': history.get('best_checkpoint_written'),
            'metrics_by_split': {
                'train': train_metrics,
                'validation': val_metrics,
                'test': test_metrics,
            },
            'evaluation_by_split': {
                'train': train_eval,
                'validation': val_eval,
                'test': test_eval,
            },
            'threshold_info': threshold_info,
            'test_support': test_support,
            'validation_full_grid': copy.deepcopy(getattr(
                trainer, 'last_full_grid_validation', {})),
            'metrics_split': metrics_split,
            'metrics_role': ('formal_independent_test' if formal_test
                             else 'diagnostic_only'),
            'training_seed': area_seed,
            'validation_support': validation_support,
            'redox_result': redox_result,
            'probability_inference_raw_by_split': {
                'train': train_volume_inference_raw,
                'validation': val_volume_inference_raw,
                'test': test_volume_inference_raw,
            },
            'thickness_predictions_by_split': {
                'train': train_thickness_prediction,
                'validation': val_thickness_prediction,
                'test': test_thickness_prediction,
            },
            'thickness_loss_components': getattr(
                trainer, 'last_train_loss_components', {}),
            'val_prospect_volume': val_volume_opt,
            'val_prospect_volume_raw': val_volume,
            'val_meta': val_meta,
            '_val_target_grid': val_target,
            'test_prospect_volume': test_volume_opt,
            'test_prospect_volume_raw': test_volume,
            'test_metrics': test_metrics,
            'test_calibrated_diagnostic_metrics': test_calibrated_metrics,
            'test_accuracy_threshold_diagnostic_metrics': test_accuracy_metrics,
            'test_accuracy_threshold_diagnostic_evaluation': test_accuracy_eval,
            'test_calibrated_diagnostic_evaluation': test_calibrated_eval,
            'test_available': formal_test,
            'test_grid_available': bool(test_geo is not None and test_target is not None),
            'test_metric_role': ('formal' if formal_test else
                                 'diagnostic_unvalidated_checkpoint'
                                 if test_support and test_support['ok'] else
                                 'diagnostic_low_support'),
            'test_reason': (None if formal_test else
                            'unvalidated_checkpoint' if test_metrics is not None
                            and test_support['ok'] else
                            'low_support_test' if test_metrics is not None else
                            'no_independent_test_grid'),
            'test_meta': test_meta,
            '_test_target_grid': test_target,
        }

        print(f"  [INFO] [{label}] train AUC={train_metrics.auc:.4f} F1={train_metrics.f1:.4f} "
              f"Prec={train_metrics.precision:.4f} Rec={train_metrics.recall:.4f} "
               f"thresh={frozen_thresh:.2f} production="
               f"{frozen_thresh:.2f} validation={validation_thresh:.2f} "
              f"source={threshold_info['production_source']}")
        if test_metrics is not None:
            vprint(f"  [{label}] test AUC={test_metrics.auc:.4f} "
                  f"F1={test_metrics.f1:.4f} "
                   f"(生产阈值={frozen_thresh:.2f}, "
                  f"validation诊断阈值={validation_thresh:.2f})")

        # 厚度评价只从标签条件 evaluation metadata 读取，绝不读取模型输入块。
        thickness_eval = voxel_meta.get('thickness_eval') if voxel_meta else None
        if thickness_eval is not None:
            thick_field = thickness_eval.get('mineralized_overlap_m')
            if thick_field is not None:
                tmetrics = compute_thickness_metrics(
                    thick_field, classification_target, voxel_meta)
                self._last_training_details['thickness_metrics_by_split'] = {
                    'train': tmetrics,
                }
                print(f"  [{label}] 厚度场: 连续性={tmetrics['continuity']:.4f} "
                      f"集中度={tmetrics['concentration']:.4f} "
                      f"边界梯度={tmetrics['boundary_gradient']:.4f}")

        # Evaluate target-only thin bins against the matching raw/thickness predictions.
        thin_reports = {}
        thin_candidates = {}
        try:
            from .thickness_conservation import evaluate_thin_layer_voxels
            from .voxel_diagnostics import thin_candidate_components
            split_payloads = (
                ('train', train_volume, train_thickness_prediction, voxel_meta),
                ('validation', val_volume, val_thickness_prediction, val_meta),
                ('test', test_volume, test_thickness_prediction, test_meta))
            thin_policy = (decision_config.get('mineralized_thickness_constraints') or {})
            for split_name, probability, thickness, split_meta in split_payloads:
                if probability is None or thickness is None or split_meta is None:
                    continue
                policy_enabled = bool(thin_policy.get('enabled', False))
                if not policy_enabled:
                    continue
                fraction = thickness.get('predicted_mineralized_occupancy_fraction')
                candidate = thin_candidate_components(
                    probability, fraction, split_meta.get('valid_mask'),
                    split_meta.get('spacing', (1.0, 1.0, 1.0)),
                    threshold=baseline_thresh,
                    min_fraction=float(thin_policy.get('thin_candidate_min_fraction', 0.05)),
                    max_fraction=float(thin_policy.get('thin_candidate_max_fraction', 0.999)),
                    area_id=decision_config.get('area_key'), split_name=split_name)
                thin_candidates[split_name] = candidate
                thin_reports[split_name] = evaluate_thin_layer_voxels(
                    probability, thickness, split_meta,
                    threshold=baseline_thresh, split_name=split_name,
                    thin_candidates=candidate)
        except (KeyError, ValueError, RuntimeError) as exc:
            print(f'  [{label}] 薄层评价失败: {exc}')
        self._last_training_details['thin_layer_reports_by_split'] = thin_reports
        self._last_training_details['thin_candidate_components_by_split'] = thin_candidates

        return trainer, history, volume_opt, metrics, volume_raw

    # ------------------------------------------------------------------
    # 分矿区预测
    # ------------------------------------------------------------------

    def train_per_area(self, df, area_list, mining_area_col='mining_area',
                       output_base='./checkpoints/acawlr_voxel',
                       split_info=None):
        """
        v0.6.2: 分矿区训练 — 带预检 + 失败 fallback。

        预检规则:
          - train_holes < 3 → 跳过
          - 正样本体素 < 500 → 跳过
          - 观测标签缺少正负类别或总数不足 → 跳过
          - 有效 patch anchor 不足 → 跳过
          - valid_mask_ratio 仅作 warning 诊断，不决定是否训练
          - 通道一致性检查失败 → 跳过

        失败 fallback:
          - 记录原因
          - 释放临时张量
          - 不阻断其他矿区
        """
        print(f"  体素模式: 分矿区预测 ({len(area_list)} 个矿区)")

        for area_name in area_list:
            area_df = df[df[mining_area_col] == area_name].copy()
            n_holes = area_df['hole_id'].nunique() if 'hole_id' in area_df.columns else len(area_df)
            loho_diagnostic = area_uses_loho_diagnostic(area_name, n_holes)
            if loho_diagnostic:
                print(f'  [WARN] area{area_name}: LOHO diagnostic training; no independent test and no formal generalization claim')
            if n_holes < 3 and not loho_diagnostic:
                print(f"\n  矿区{area_name}: 钻孔不足 ({n_holes}<3), 跳过独立训练")
                continue

            # ── v0.5.1: 按钻孔划分训练/验证集 ──
            hole_col = 'hole_id'
            if split_info is not None and hole_col in area_df.columns:
                train_df, val_df, test_df, normalized_split = split_frames_by_hole_key(
                    area_df, split_info, hole_col=hole_col,
                    mining_area_col=mining_area_col)
                validation_origin = 'configured'
                if val_df is None or len(val_df) == 0:
                    train_df, val_df, heldout_keys = spatial_validation_holdout(
                        train_df, ratio=0.2, hole_col=hole_col,
                        area_col=mining_area_col)
                    if len(train_df) == 0 or len(val_df) == 0:
                        print(f'  area={area_name}: no independent validation holes; skip')
                        continue
                    validation_origin = 'train_hole_holdout'
                    print(f'  [WARN] area={area_name}: validation was empty; '
                          f'held out {len(heldout_keys)} holes from train by hole key')
                area_split_audit = self._area_hole_split_audit(
                    area_df, train_df, val_df, test_df,
                    area_name=area_name, hole_col=hole_col,
                    mining_area_col=mining_area_col)
                print(f"\n--- 矿区 {area_name}: "
                      f"{area_split_audit['n_area_holes']} 个独立钻孔 ---")
                print(f"  split: train={area_split_audit['n_train_holes']} "
                      f"validation={area_split_audit['n_validation_holes']} "
                      f"test={area_split_audit['n_test_holes']} "
                      f"(sum={area_split_audit['n_split_holes']})")
                if area_split_audit.get('support_warning'):
                    print(f"  [WARN] 矿区{area_name}孔数支持不足；"
                          "优先使用 LOHO/repeated grouped CV，不宣称稳定泛化")
            else:
                train_df = area_df
                val_df = None
                test_df = None
                validation_origin = 'train_hole_holdout'
                train_df, val_df, heldout_keys = spatial_validation_holdout(
                    train_df, ratio=0.2, hole_col=hole_col,
                    area_col=mining_area_col)
                if len(train_df) == 0 or len(val_df) == 0:
                    print(f'  area={area_name}: no independent validation holes; skip')
                    continue
                area_split_audit = self._area_hole_split_audit(
                    area_df, train_df, val_df, test_df,
                    area_name=area_name, hole_col=hole_col,
                    mining_area_col=mining_area_col)
                print(f"\n--- 矿区 {area_name}: "
                      f"{area_split_audit['n_area_holes']} 个独立钻孔 (train-only) ---")

            area_split_audit['training_policy'] = (
                'loho_diagnostic' if loho_diagnostic else 'standard_spatial_holdout')
            if len(train_df) < 10:
                print(f"  训练样本不足 ({len(train_df)}), 跳过")
                continue

            # v0.5.1: 使用预定义成图范围 (先查bounds再算体素, 确保尺寸匹配)
            area_key = _normalize_area_key(area_name)
            area_bounds = self.area_bounds.get(
                area_name, self.area_bounds.get(area_key, {}))
            vx_range = area_bounds.get('x_range')
            vy_range = area_bounds.get('y_range')
            if area_key == 1:
                from .geo_modeling.production_evidence import collar_extent
                extent = collar_extent(area_df, self.area_voxel_config[area_key]['voxel_size_m'],
                                       configured=area_bounds)
                vx_range, vy_range = extent['x_range'], extent['y_range']
            grid_extent_source = 'configured' if (vx_range and vy_range) else 'train_holes'
            if loho_diagnostic and (vx_range is None or vy_range is None):
                # Geometry-only extent from all holes is allowed for LOHO: it
                # exposes no labels and prevents a one-hole fold from
                # collapsing the horizontal grid to a single column/row.
                geometry_df = area_df
                if {'x', 'y'}.issubset(geometry_df.columns):
                    x_values = pd.to_numeric(geometry_df['x'], errors='coerce').dropna()
                    y_values = pd.to_numeric(geometry_df['y'], errors='coerce').dropna()
                    if len(x_values) and len(y_values):
                        vx_range = (float(x_values.min()), float(x_values.max()))
                        vy_range = (float(y_values.min()), float(y_values.max()))
                        grid_extent_source = 'all_area_geometry_no_labels'
                        area_split_audit['grid_extent_source'] = grid_extent_source
                        print(f'  [WARN] area{area_name}: LOHO grid extent uses all-area geometry only; labels remain train-fold-only')
            if vx_range:
                print(f"  体素成图范围: X{vx_range} Y{vy_range}")

            pad_to = 2 ** self.n_levels
            decision = self._resolve_voxel_decision(
                train_df, area_key, x_range=vx_range, y_range=vy_range,
                pad_to=pad_to, vertical_reference_df=area_df)
            requested = decision['requested_voxel_size_m']
            effective = decision['effective_voxel_size_m']
            estimate = decision['effective_estimate']
            print(f"  体素策略: policy={decision['policy']} requested={requested} "
                  f"effective={effective} status={decision['status']}")
            print(f"  自适应检测: raw={estimate['raw_shape_zyx']} "
                  f"padded={estimate['padded_shape_zyx']} "
                  f"voxels={estimate['padded_voxels']:,} "
                  f"peak≈{estimate['estimated_peak_bytes']/1024**2:.1f} MiB")
            if decision['quality_diagnostics'].get('warnings'):
                print(f"  质量告警: {decision['quality_diagnostics']['warnings']}")
            if decision['status'] == 'rejected':
                print(f"  跳过矿区 {area_name}: {decision['reason']}")
                self.area_results[area_name] = {
                    'skipped': True, 'skip_reason': decision['reason'],
                    'voxel_decision': decision,
                    'voxel_fingerprint': decision['voxel_fingerprint'],
                }
                continue

            grid_spec = self._make_grid_spec(
                train_df, voxel_size=effective, pad_to=pad_to,
                x_range=vx_range, y_range=vy_range,
                voxel_decision=decision, vertical_reference_df=area_df)

            # ── 训练网格：标签/先验均只来自训练孔 ──
            grade_data = split_info.get('grade_data') if split_info else None
            train_grade_intersections = pd.DataFrame() if grade_data is not None else None
            if grade_data is not None:
                train_grade_holes = {
                    (area_key, str(hole).strip().casefold())
                    for hole in train_df['hole_id'].dropna().unique()
                }
                train_grade_intersections = self._select_grade_intersections(
                    grade_data['intersections'], area_key, train_grade_holes)
            geo_features, target_grid, meta = self._build_split_grid(
                train_df, grid_spec, hole_reference_df=train_df,
                grade_data=grade_data)

            meta['voxel_decision'] = decision
            meta['voxel_fingerprint'] = decision['voxel_fingerprint']
            meta['bandwidth_m'] = decision['bandwidth_m']
            meta['bandwidth_sigma_zyx'] = (
                decision['bandwidth_m'][1] / effective[2],
                decision['bandwidth_m'][0] / effective[1],
                decision['bandwidth_m'][0] / effective[0])
            meta['channel_order_version'] = CHANNEL_ORDER_VERSION
            actual_raw = tuple(meta.get('raw_shape', ()))
            actual_padded = tuple(meta.get('shape', ()))
            expected_raw = tuple(estimate['raw_shape_zyx'])
            expected_padded = tuple(estimate['padded_shape_zyx'])
            if actual_raw != expected_raw or actual_padded != expected_padded:
                raise RuntimeError(
                    f'网格估算与实际不一致: estimated raw/padded='
                    f'{expected_raw}/{expected_padded}, actual={actual_raw}/{actual_padded}')

            # ═══════════════════════════════════════════════════════
            # 预检：资源决策之后再检查标签、有效区和通道契约
            # ═══════════════════════════════════════════════════════
            skip_reason = None
            n_pos_voxels = int(target_grid.sum())
            valid_mask = meta.get('valid_mask')
            vm_ratio = (float(valid_mask.sum()) / max(valid_mask.size, 1)
                        if valid_mask is not None else 1.0)
            if vm_ratio < 0.1:
                print(f'  [WARN] [{area_name}] valid_mask_ratio={vm_ratio:.1%} '
                      'below 10%; drillhole training support only, not inference/geology clipping; '
                      'diagnostic only, training continues')
            raw_target = np.asarray(
                meta.get('target_raw_any_overlap', target_grid), dtype=np.float32)
            if raw_target.shape != target_grid.shape:
                raise RuntimeError(
                    f'raw target shape {raw_target.shape} != target shape '
                    f'{target_grid.shape}')
            observed_mask = np.asarray(
                meta.get('classification_observation_mask',
                         np.ones_like(target_grid, dtype=bool)), dtype=bool)
            if observed_mask.shape != target_grid.shape:
                raise RuntimeError(
                    f'classification observation mask shape '
                    f'{observed_mask.shape} != target shape {target_grid.shape}')
            observed_positive = int(
                (observed_mask & (raw_target > 0.5)).sum())
            observed_negative = int(
                (observed_mask & (raw_target <= 0.5)).sum())
            n_observed_labels = observed_positive + observed_negative
            min_observed_labels = int(decision.get('min_observed_labels', 20))
            n_patch_anchors = int(valid_mask.sum()) if valid_mask is not None else int(
                target_grid.size)
            meta['training_support'] = {
                'positive_training_voxels': int(n_pos_voxels),
                'observed_positive_labels': observed_positive,
                'observed_negative_labels': observed_negative,
                'observed_label_count': n_observed_labels,
                'valid_mask_ratio': float(vm_ratio),
                'valid_patch_anchor_count': n_patch_anchors,
                'train_hole_count': int(area_split_audit['n_train_holes']),
                'validation_hole_count': int(area_split_audit['n_validation_holes']),
                'test_hole_count': int(area_split_audit['n_test_holes']),
                'min_observed_labels': min_observed_labels,
                'min_patch_anchors': 10,
            }

            # 检查 1: 正样本
            min_positive_voxels = int(decision.get('min_positive_voxels', 500))
            if n_pos_voxels < min_positive_voxels:
                skip_reason = f'正样本体素不足 ({n_pos_voxels}<500)'
            # 检查 2: 有效掩膜
            elif observed_positive <= 0 or observed_negative <= 0:
                skip_reason = (
                    f'classification labels lack both classes '
                    f'({observed_positive} positive, {observed_negative} negative)')
            elif observed_positive + observed_negative < min_observed_labels:
                skip_reason = (
                    f'classification labels too few '
                    f'({observed_positive + observed_negative}<{min_observed_labels})')
            elif n_patch_anchors < 10:
                skip_reason = f'valid patch anchors too few ({n_patch_anchors}<10)'
            # 检查 3: 通道一致性
            elif geo_features.shape[0] != len(meta['all_channel_names']):
                skip_reason = (f'通道数不一致 ({geo_features.shape[0]} vs '
                              f'{len(meta["all_channel_names"])} names)')

            if skip_reason:
                print(f"  [{area_name}] 预检失败: {skip_reason}, 跳过独立训练")
                self.area_results[area_name] = {
                    'skipped': True, 'skip_reason': skip_reason,
                    'voxel_meta': meta, 'geo_features': geo_features,
                    'voxel_decision': decision,
                    'voxel_fingerprint': decision['voxel_fingerprint'],
                }
                continue
            print(f"  预检通过: pos={n_pos_voxels} "
                  f"observed={observed_positive}+{observed_negative} "
                  f"anchors={n_patch_anchors} vm_ratio={vm_ratio:.1%} "
                  f"train_holes={area_split_audit['n_train_holes']} "
                  f"channels={geo_features.shape[0]}/{len(meta['all_channel_names'])}")

            # ── 验证/测试网格：复用训练分位数和同一空间规格 ──
            val_geo = val_target = val_meta = None
            test_geo = test_target = test_meta = None
            train_quantiles = ((meta.get('thickness_eval') or {})
                               .get('quantiles'))
            if val_df is not None and len(val_df) > 0:
                val_geo, val_target, val_meta = self._build_split_grid(
                    val_df, grid_spec,
                    thickness_quantiles=train_quantiles,
                    hole_reference_df=train_df,
                    grade_data=grade_data,
                    grade_prior_intersections=train_grade_intersections,
                    include_block_targets=False)
            if test_df is not None and len(test_df) > 0:
                test_geo, test_target, test_meta = self._build_split_grid(
                    test_df, grid_spec,
                    thickness_quantiles=train_quantiles,
                    hole_reference_df=train_df,
                    grade_data=grade_data,
                    grade_prior_intersections=train_grade_intersections,
                    include_block_targets=False)

            # Keep split support diagnostics beside the corresponding metadata.
            # These gates affect threshold calibration and metric interpretation,
            # not whether the training loop is allowed to start.
            for split_name, split_target, split_meta, split_holes in (
                    ('validation', val_target, val_meta,
                     area_split_audit['n_validation_holes']),
                    ('test', test_target, test_meta,
                     area_split_audit['n_test_holes'])):
                if split_target is None or split_meta is None:
                    continue
                split_classification_target = np.asarray(
                    split_meta.get('target_raw_any_overlap', split_target),
                    dtype=np.float32)
                support_kwargs = area_validation_support_kwargs(area_key, split_name)
                if support_kwargs:
                    split_meta[f'{split_name}_support_kwargs'] = dict(support_kwargs)
                split_support = check_val_support(
                    split_classification_target,
                    voxel_meta=split_meta,
                    n_holes=split_holes,
                    **support_kwargs,
                    split_name=split_name)
                split_meta[f'{split_name}_support'] = split_support
                print(f"  {split_name} support: "
                      f"status={split_support['status']} "
                      f"n={split_support['n_valid']} "
                      f"pos={split_support['positive_count']} "
                      f"neg={split_support['negative_count']} "
                      f"holes={split_support['n_holes']}")

            conservation_counts = {}
            conservation_excluded = {}
            for split_name, split_meta in (
                    ('train', meta), ('validation', val_meta), ('test', test_meta)):
                split_keys = set(area_split_audit[f'{split_name}_holes'])
                eligible = set(((split_meta or {}).get('conservation_meta') or {}).get(
                    'hole_totals', {}).keys())
                conservation_counts[split_name] = int(len(eligible))
                conservation_excluded[split_name] = sorted(split_keys - eligible, key=str)
            area_split_audit['conservation_eligible_holes'] = conservation_counts
            area_split_audit['conservation_excluded_holes'] = conservation_excluded
            print("  conservation eligible: " + ', '.join(
                f"{name}={conservation_counts[name]}"
                for name in ('train', 'validation', 'test')))
            for split_name, excluded in conservation_excluded.items():
                if excluded:
                    print(f"  conservation excluded[{split_name}]: {excluded}")
            meta['area_split_audit'] = area_split_audit
            for split_name, split_meta in (
                    ('validation', val_meta), ('test', test_meta)):
                if split_meta is not None:
                    split_meta['area_split_audit'] = dict(area_split_audit)
                    split_meta[f'{split_name}_hole_count'] = int(
                        area_split_audit[f'n_{split_name}_holes'])
                    split_meta[f'{split_name}_hole_keys'] = list(
                        area_split_audit[f'{split_name}_holes'])

            # ═══════════════════════════════════════════════════════
            # v0.6.2: 训练 + fallback
            # ═══════════════════════════════════════════════════════
            try:
                trainer, history, volume, metrics, volume_raw = self._train_on_grid(
                    geo_features, target_grid, f'矿区{area_name}',
                    f'{output_base}_area{area_name}',
                    f'{output_base}_area{area_name}/logs',
                    voxel_meta=meta,
                    val_geo=val_geo, val_target=val_target, val_meta=val_meta,
                    test_geo=test_geo, test_target=test_target,
                    test_meta=test_meta)
            except Exception as e:
                import traceback
                print(f"  ⚠ 分矿区{area_name}训练失败: {e}")
                traceback.print_exc()
                self.area_results[area_name] = {
                    'failed': True, 'error': str(e),
                    'voxel_meta': meta, 'geo_features': geo_features,
                    'voxel_decision': decision,
                    'voxel_fingerprint': decision['voxel_fingerprint'],
                }
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                continue  # v0.6.2: 不阻断其他矿区

            if trainer is not None:
                details = self._last_training_details or {}
                # Integrate the independent thickness head along Z at every
                # area-qualified hole; classification probability is not used
                # as a proxy for physical thickness.
                try:
                    from .thickness_conservation import (
                        evaluate_mineralized_thickness_by_hole)
                    thickness_predictions = details.get(
                        'thickness_predictions_by_split', {})
                    thickness_hole_evaluation = {}
                    for split_name, split_df, split_meta in (
                            ('train', train_df, meta),
                            ('validation', val_df, val_meta),
                            ('test', test_df, test_meta)):
                        prediction = thickness_predictions.get(split_name)
                        if prediction is None or split_df is None or len(split_df) == 0:
                            continue
                        thickness_hole_evaluation[split_name] = \
                            evaluate_mineralized_thickness_by_hole(
                                prediction, split_meta, split_df)
                    details['thickness_hole_evaluation'] = thickness_hole_evaluation
                except (KeyError, ValueError, RuntimeError) as exc:
                    print(f"  [area{area_name}] 按孔厚度积分失败: {exc}")
                    details['thickness_hole_evaluation'] = {
                        'supported': False, 'reason': str(exc)}

                redox_result = details.get('redox_result') or {
                    'supported': False, 'trained': False,
                    'reason': 'redox_training_not_run'}
                if redox_result.get('trained'):
                    redox_predictions = dict(redox_result.get('predictions_by_split') or {})
                    try:
                        redox_predictions['train'] = trainer.predict_redox_grid(
                            geo_features, meta, require_evidence=False)
                        if val_geo is not None:
                            redox_predictions['validation'] = trainer.predict_redox_grid(
                                val_geo, val_meta, require_evidence=False)
                        if test_geo is not None:
                            redox_predictions['test'] = trainer.predict_redox_grid(
                                test_geo, test_meta, require_evidence=False)
                    except torch.cuda.OutOfMemoryError:
                        if trainer.device.type == 'cuda':
                            torch.cuda.empty_cache()
                        print(f"  [OOM] stage=redox_prediction action=defer "
                              f"architecture_changed=False")
                    redox_result['predictions_by_split'] = redox_predictions
                    if (redox_predictions.get('test') or {}).get('metrics') is not None:
                        redox_result['formal_metrics'] = redox_predictions['test']['metrics']
                        redox_result['metrics_split'] = 'test'
                    elif (redox_predictions.get('validation') or {}).get('metrics') is not None:
                        redox_result['formal_metrics'] = redox_predictions['validation']['metrics']
                        redox_result['metrics_split'] = 'validation'
                    else:
                        redox_result['formal_metrics'] = redox_predictions.get(
                            'train', {}).get('metrics')
                        redox_result['metrics_split'] = 'train'
                    redox_result['formal'] = redox_result.get('metrics_split') == 'test'
                try:
                    semantics = trainer.predict_voxel_semantics(geo_features)
                except torch.cuda.OutOfMemoryError:
                    if trainer.device.type == 'cuda':
                        torch.cuda.empty_cache()
                    semantics = None
                    print(f"  [OOM] stage=voxel_semantics action=defer "
                          f"architecture_changed=False")
                except Exception as semantics_exc:
                    semantics = {
                        'supported': False,
                        'reason': str(semantics_exc),
                        'error_type': type(semantics_exc).__name__,
                    }
                    print(f"  [WARN] voxel semantics skipped; primary prediction continues: "
                          f"{semantics_exc}")
                grade_cfg = self.training_config['grade_head']
                grade_meta = dict(meta.get('grade') or {})
                for mask_name in ('valid_mask', 'inference_domain_mask',
                                  'padding_mask'):
                    if mask_name in meta:
                        grade_meta[mask_name] = meta[mask_name]
                grade_result = trainer.train_grade_head(
                    geo_features, grade_meta,
                    n_epochs=int(grade_cfg['epochs']), lr=float(grade_cfg['lr']),
                    patience=int(grade_cfg['patience']),
                    weight_decay=float(grade_cfg['weight_decay']))
                grade_result['training_config'] = copy.deepcopy(grade_cfg)
                grade_result.setdefault(
                    'grade_scope', (meta.get('grade') or {}).get(
                        'grade_scope', 'area_mixed_observed_orebodies'))
                grade_result.setdefault('authoritative_for_single_orebody', False)
                grade_evaluation = {}
                if grade_result.get('supported'):
                    for split_name, split_geo, split_meta in (
                            ('validation', val_geo, val_meta),
                            ('test', test_geo, test_meta)):
                        split_grade = (split_meta or {}).get('grade') if split_meta else None
                        if split_geo is None or not split_grade:
                            continue
                        split_grade = dict(split_grade)
                        for mask_name in ('valid_mask', 'inference_domain_mask',
                                          'padding_mask'):
                            if split_meta and mask_name in split_meta:
                                split_grade[mask_name] = split_meta[mask_name]
                        try:
                            split_prediction = trainer.predict_grade_grid(
                                split_geo, split_grade)
                            grade_evaluation[split_name] = self._evaluate_grade_prediction(
                                split_prediction, split_grade, split_name)
                        except Exception as grade_eval_exc:
                            grade_evaluation[split_name] = {
                                'supported': False,
                                'reason': str(grade_eval_exc), 'metrics': {
                                    'split': split_name}}
                    grade_result['independent_evaluation'] = grade_evaluation
                    grade_result['grade_scope'] = (meta.get('grade') or {}).get(
                        'grade_scope', 'area_mixed_observed_orebodies')
                    grade_result['authoritative_for_single_orebody'] = False
                    grade_result['evaluation_semantics'] = (
                        'split observed assay voxels; priors from train holes only')
                from .grade_data import sample_grade_for_intervals
                grade_interval_predictions = sample_grade_for_intervals(
                    area_df, grade_result, meta,
                    observed_intersections=(grade_data['intersections']
                                            if grade_data is not None else None),
                    target_column=self.target_column)
                layer_connectivity = None
                observed_component_relation = None
                try:
                    from .voxel_diagnostics import layer_component_graph
                    layer_connectivity = layer_component_graph(
                        volume_raw, meta['valid_mask'], meta['spacing'],
                        area_id=_normalize_area_key(area_name),
                        threshold=PRIMARY_ENVELOPE_THRESHOLD,
                        connectivity=6,
                        min_component_voxels=MIN_ENVELOPE_COMPONENT_VOXELS,
                        fingerprint=decision['voxel_fingerprint'])
                    if grade_data is not None:
                        from .orebody_continuity import (
                            associate_observed_orebodies_to_components,
                            rasterize_observed_orebody_intersections,
                        )
                        area_intersections = grade_data['intersections']
                        area_intersections = area_intersections[
                            area_intersections['area_id'].map(_normalize_area_key)
                            == _normalize_area_key(area_name)]
                        observed_raster = rasterize_observed_orebody_intersections(
                            area_intersections, meta)
                        observed_component_relation = \
                            associate_observed_orebodies_to_components(
                                observed_raster,
                                layer_connectivity['component_labels'], meta,
                                area_id=_normalize_area_key(area_name),
                                threshold=PRIMARY_ENVELOPE_THRESHOLD,
                                connectivity=6)
                except Exception as exc:
                    print(f"  [area{area_name}] 层状连接诊断失败，主预测继续: {exc}")
                self.area_results[area_name] = {
                    'trainer': trainer, 'history': history,
                    'prospect_volume': volume, 'metrics': metrics,
                    'prospect_volume_raw': volume_raw,
                    'probability_formal': volume_raw,
                    'probability_inference_raw': details.get(
                        'probability_inference_raw_by_split', {}).get('train'),
                    'threshold': float((details.get('threshold_info') or {}).get(
                        'production_value', MINERALIZATION_DECISION_THRESHOLD)),
                    'threshold_source': (details.get('threshold_info') or {}).get(
                        'production_source', 'legacy_fixed_0.2'),
                    'validation_threshold': float((details.get(
                        'threshold_info') or {}).get(
                        'validation_value', MINERALIZATION_DECISION_THRESHOLD)),
                    'formal_threshold_available': bool((details.get(
                        'threshold_info') or {}).get('production_calibrated', False)),
                    'voxel_meta': meta, 'geo_features': geo_features,
                    'area_split_audit': area_split_audit,
                    'training_policy': area_split_audit.get('training_policy',
                                                            'standard_spatial_holdout'),
                    'grid_extent_source': area_split_audit.get(
                        'grid_extent_source', 'configured_or_train_holes'),
                    'frozen_lithology_prior': True,
                    'frozen_lithology_parameter_names': (
                        getattr(trainer, 'frozen_lithology_parameter_names', [])),
                    'voxel_decision': decision,
                    'voxel_fingerprint': decision['voxel_fingerprint'],
                    'training_config': copy.deepcopy(getattr(
                    self, 'training_config', DEFAULT_TRAINING_CONFIG)),
                    'grade_result': grade_result,
                    'redox_result': redox_result,
                    'voxel_semantics': semantics,
                    'grade_interval_predictions': grade_interval_predictions,
                    'layer_connectivity': layer_connectivity,
                    'observed_component_relation': observed_component_relation,
                    'grade_supported': bool(grade_result.get('supported', False)),
                    'grade_volume_quantity': self._compute_grade_volume_quantity(
                        grade_result, meta, details),
                    'grade_fingerprint': ((meta.get('grade') or {}).get('grade_fingerprint')),
                    'n_drillholes': int(area_split_audit['n_area_holes']),
                    '_target_grid': target_grid,
                    'evaluation_mode': ('split' if split_info is not None
                                        else 'train_only'),
                    'test_reason': (None if details.get('test_available')
                                    else 'no_independent_test_grid'),
                    **details,
                }

        return self.area_results

    # ------------------------------------------------------------------
    # 总地区预测
    # ------------------------------------------------------------------

    def train_total(self, df, area_list=None, mining_area_col='mining_area',
                    output_base='./checkpoints/acawlr_voxel',
                    split_info=None):
        """
        对整个区域 (所有矿区合并) 构建体素网格并训练 ASPNN。

        v0.5.1: 按 split_info 过滤钻孔。
        """
        print(f"  体素模式: 总地区预测")

        # v0.5.1: 按钻孔划分训练/验证集
        hole_col = 'hole_id'
        if split_info is not None and hole_col in df.columns:
            train_df, val_df, test_df, normalized_split = split_frames_by_hole_key(
                df, split_info, hole_col=hole_col,
                mining_area_col=mining_area_col)
            n_tr = len(normalized_split['train_holes'])
            n_va = len(normalized_split['val_holes'])
            n_te = len(normalized_split['test_holes'])
            print(f"  钻孔划分: train={n_tr} val={n_va} test={n_te}")
        else:
            train_df = df
            val_df = None
            test_df = None

        # v0.5.1: 使用预定义成图范围 (全矿区, 先查bounds再算体素)
        total_bounds = self.area_bounds.get('__ALL__', {})
        vx_range = total_bounds.get('x_range')
        vy_range = total_bounds.get('y_range')
        if vx_range:
            print(f"  体素成图范围 (全矿区): X{vx_range} Y{vy_range}")

        pad_to = 2 ** self.n_levels
        decision = self._resolve_voxel_decision(
            train_df, '__ALL__', x_range=vx_range, y_range=vy_range,
            pad_to=pad_to, vertical_reference_df=df)
        print(f"  总区体素策略: policy={decision['policy']} "
              f"requested={decision['requested_voxel_size_m']} "
              f"effective={decision['effective_voxel_size_m']} "
              f"status={decision['status']}")
        if decision['status'] == 'rejected':
            self.total_result = {
                'skipped': True, 'skip_reason': decision['reason'],
                'voxel_decision': decision,
                'voxel_fingerprint': decision['voxel_fingerprint'],
            }
            return self.total_result

        grid_spec = self._make_grid_spec(
            train_df, voxel_size=decision['effective_voxel_size_m'], pad_to=pad_to,
            x_range=vx_range, y_range=vy_range,
            voxel_decision=decision, vertical_reference_df=df)
        grade_data = split_info.get('grade_data') if split_info else None
        train_grade_intersections = pd.DataFrame() if grade_data is not None else None
        if grade_data is not None and {'mining_area', 'hole_id'}.issubset(train_df.columns):
            train_grade_holes = {
                (_normalize_area_key(area), str(hole).strip().casefold())
                for area, hole in zip(train_df['mining_area'], train_df['hole_id'])
                if pd.notna(area) and pd.notna(hole)
            }
            train_grade_intersections = self._select_grade_intersections(
                grade_data['intersections'], None, train_grade_holes)
        geo_features, target_grid, meta = self._build_split_grid(
            train_df, grid_spec, hole_reference_df=train_df,
            grade_data=grade_data)
        meta['voxel_decision'] = decision
        meta['voxel_fingerprint'] = decision['voxel_fingerprint']
        meta['bandwidth_m'] = decision['bandwidth_m']
        meta['channel_order_version'] = CHANNEL_ORDER_VERSION
        val_geo = val_target = val_meta = None
        test_geo = test_target = test_meta = None
        train_quantiles = ((meta.get('thickness_eval') or {}).get('quantiles'))
        if val_df is not None and len(val_df) >= 10:
            val_geo, val_target, val_meta = self._build_split_grid(
                val_df, grid_spec,
                thickness_quantiles=train_quantiles,
                hole_reference_df=train_df,
                grade_data=grade_data,
                grade_prior_intersections=train_grade_intersections,
                include_block_targets=False)
        if test_df is not None and len(test_df) > 0:
            test_geo, test_target, test_meta = self._build_split_grid(
                test_df, grid_spec,
                thickness_quantiles=train_quantiles,
                hole_reference_df=train_df,
                grade_data=grade_data,
                grade_prior_intersections=train_grade_intersections,
                include_block_targets=False)

        trainer, history, volume, metrics, volume_raw = self._train_on_grid(
            geo_features, target_grid, '全地区',
            f'{output_base}_all',
            f'{output_base}_all/logs',
            voxel_meta=meta,
            val_geo=val_geo, val_target=val_target, val_meta=val_meta,
            test_geo=test_geo, test_target=test_target, test_meta=test_meta)

        if trainer is not None:
            details = self._last_training_details or {}
            # Total-grid training intentionally does not fit the area-scoped
            # grade head. Keep this explicit so downstream exporters can
            # distinguish unsupported grade output from a missing variable.
            grade_result = details.get('grade_result') or {
                'supported': False,
                'trained': False,
                'reason': 'grade_training_not_run_for_total_grid',
            }
            details['grade_result'] = grade_result
            details['grade_supported'] = bool(grade_result.get('supported', False))
            try:
                from .thickness_conservation import (
                    evaluate_mineralized_thickness_by_hole)
                thickness_predictions = details.get(
                    'thickness_predictions_by_split', {})
                thickness_hole_evaluation = {}
                for split_name, split_df, split_meta in (
                        ('train', train_df, meta),
                        ('validation', val_df, val_meta),
                        ('test', test_df, test_meta)):
                    prediction = thickness_predictions.get(split_name)
                    if prediction is None or split_df is None or len(split_df) == 0:
                        continue
                    thickness_hole_evaluation[split_name] = \
                        evaluate_mineralized_thickness_by_hole(
                            prediction, split_meta, split_df)
                details['thickness_hole_evaluation'] = thickness_hole_evaluation
            except (KeyError, ValueError, RuntimeError) as exc:
                print(f"  [全地区] 按孔厚度积分失败: {exc}")
                details['thickness_hole_evaluation'] = {
                    'supported': False, 'reason': str(exc)}
            self.total_result = {
                'trainer': trainer, 'history': history,
                'prospect_volume': volume, 'metrics': metrics,
                'prospect_volume_raw': volume_raw,
                'probability_formal': volume_raw,
                'probability_inference_raw': details.get(
                    'probability_inference_raw_by_split', {}).get('train'),
                'probability_inference_raw_by_split': details.get(
                    'probability_inference_raw_by_split', {}),
                'voxel_meta': meta, 'geo_features': geo_features,
                'grade_result': grade_result,
                'grade_supported': bool(grade_result.get('supported', False)),
                'grade_volume_quantity': self._compute_grade_volume_quantity(
                    grade_result, meta, details),
                'voxel_decision': decision,
                'voxel_fingerprint': decision['voxel_fingerprint'],
                'training_config': copy.deepcopy(getattr(
                    self, 'training_config', DEFAULT_TRAINING_CONFIG)),
                '_target_grid': target_grid,
                'evaluation_mode': ('split' if split_info is not None
                                    else 'train_only'),
                'test_reason': (None if details.get('test_available')
                                else 'no_independent_test_grid'),
                **details,
            }
        return self.total_result

    # ------------------------------------------------------------------
    # Voxel→Tabular Bridge (v0.9.1)
    # ------------------------------------------------------------------

    def get_bridge(self):
        """
        Create a VoxelToTabularBridge from this pipeline's trained models.

        Lazily extracts and caches ASPNN anisotropy fields per area.
        Returns a bridge object that can sample ASPNN features at
        arbitrary tabular point locations.

        Returns
        -------
        VoxelToTabularBridge or None if no trained models are available.
        """
        has_trained = any(
            not (r.get('failed') or r.get('skipped'))
            for r in self.area_results.values()
        ) if self.area_results else False

        if not has_trained and self.total_result is None:
            print("  [Pipeline] 无已训练的 ASPNN 模型, 无法创建 Bridge")
            return None

        bridge = VoxelToTabularBridge(self, device=self.device)
        print(f"  [Pipeline] VoxelToTabularBridge 已创建 "
              f"(areas={list(self.area_results.keys())})")
        return bridge

    # ------------------------------------------------------------------
    # 2D 投影 + 可视化
    # ------------------------------------------------------------------

    def project_to_2d(self, volume, method='connected_area_weighted', voxel_meta=None,
                      target_grid=None, depth_weight_config=None,
                      component_projection_config=None, return_details=False,
                      domain_mask=None):
        """将 3D 前景体 (D,H,W) 沿 Z 轴投影到 2D (H,W)。

        正式投影只允许预测与显式地质先验参与。历史 target 调权必须同时
        传入 ``target_grid`` 和 ``depth_weight_config={'calibration_only': True,
        'tune_from_target': True}``，否则 fail closed，避免标签静默进入成图。
        """
        vol = np.asarray(volume)
        if vol.ndim != 3:
            vol = np.squeeze(vol)
        if vol.ndim == 3:
            valid_mask = (domain_mask if domain_mask is not None else
                          voxel_meta.get('valid_mask') if voxel_meta else None)
            if method == 'component_constrained_max':
                if valid_mask is None:
                    raise ValueError('component_constrained_max requires voxel_meta.valid_mask')
                from .voxel_diagnostics import component_constrained_max_projection
                depth = _get_depth_coords_from_meta(voxel_meta, vol.shape[0])
                details = component_constrained_max_projection(
                    vol, valid_mask, voxel_meta.get('spacing', (1, 1, 1)),
                    depth_coords=depth, config=component_projection_config)
                self.last_projection_diagnostics = {
                    'method': method, 'uses_targets': False,
                    'n_retained_components': int(details['component_table']['retained'].sum()),
                    'config': details['config'],
                }
                return details if return_details else details['constrained_max']
            if method in ('valid_max', 'valid_zmax', 'valid_projection_max'):
                if valid_mask is None:
                    valid_mask = np.ones_like(vol, dtype=bool)
                from .voxel_diagnostics import valid_projection
                self.last_projection_diagnostics = {
                    'method': 'valid_zmax',
                    'probability_source': 'raw_or_caller_supplied',
                    'uses_targets': False,
                    'semantics': 'valid-depth maximum',
                }
                return valid_projection(vol, valid_mask, 'valid_max')
            if method == 'valid_zmean':
                if valid_mask is None:
                    valid_mask = np.ones_like(vol, dtype=bool)
                from .voxel_diagnostics import valid_projection
                self.last_projection_diagnostics = {
                    'method': method,
                    'uses_targets': False,
                    'semantics': 'valid-depth arithmetic mean',
                }
                return valid_projection(vol, valid_mask, method)
            if method in ('connected_area_weighted', 'max_surface_weighted'):
                depth = _get_depth_coords_from_meta(voxel_meta, vol.shape[0])
                valid_mask = (domain_mask if domain_mask is not None else
                          voxel_meta.get('valid_mask') if voxel_meta else None)
                cfg = dict(depth_weight_config or {})
                # Production connected-area projection never applies a vertical
                # geological prior; all weights come from predicted connectivity.
                weights, diagnostics = _build_connected_area_depth_weights(
                    depth, vol, valid_mask=valid_mask, config=cfg)
                diagnostics['depth_prior_supported'] = False
                diagnostics['geological_prior_used'] = False
                self.last_projection_diagnostics = diagnostics
                return _project_weighted_depth(
                    vol, weights, valid_mask=valid_mask)
            if method in ('geological_weighted', 'depth_weighted', 'weighted'):
                raise ValueError(
                    'geological_weighted 已从正式生产投影中移除；'
                    '请使用 connected_area_weighted')
            if method == 'max':
                return vol.max(axis=0)
            elif method == 'mean':
                return vol.mean(axis=0)
            elif isinstance(method, int):
                return vol[method]
            return vol.max(axis=0)
        return vol

    def export_voxel_artifacts(self, save_dir='./figures_voxel', areas=None):
        """Persist compact 3-D semantics and 2-D conservation outputs before plotting.

        ``areas`` optionally restricts the export to specific area labels
        (e.g. ``['area1']``) so results can be streamed area by area.
        """
        import json

        os.makedirs(save_dir, exist_ok=True)
        _area_filter = set(areas) if areas else None
        for area_key, result in self.area_results.items():
            if result.get('failed') or result.get('skipped'):
                continue
            if (_area_filter is not None and
                    f'area{area_key}' not in _area_filter and
                    str(area_key) not in _area_filter):
                continue
            area_dir = os.path.join(save_dir, f'area{area_key}')
            os.makedirs(area_dir, exist_ok=True)
            artifact = build_voxel_semantic_artifact(result)
            meta = result.get('voxel_meta') or {}
            metadata = {
                'schema_version': 1,
                'area': str(area_key),
                'shape_zyx': list(artifact['valid_mask'].shape),
                'raw_shape_zyx': list(meta.get('raw_shape', ())),
                'pad_zyx': list(meta.get('pad', ())),
                'voxel_fingerprint': result.get('voxel_fingerprint'),
                'training_config': copy.deepcopy(getattr(
                    self, 'training_config', DEFAULT_TRAINING_CONFIG)),
                'checkpoint_best_epoch': getattr(result.get('trainer'), 'best_epoch', None),
                'data_split': 'train',
                'mask_source': 'train_holes',
                'semantic_codebook': {
                    '0': 'blank_invalid', '1': 'valid_no_lith_support',
                    '2': 'valid_predicted_lithology'},
                'lithology_codebook': {
                    '0': 'unknown_not_published',
                    **{str(i + 1): key for i, key in enumerate(artifact['lithology_keys'])}},
                'scientific_limit': (
                    'Predicted lithology is the dominant class from the proportion head, '
                    'primarily supervised by z-aggregated 2-D conservation proportions; '
                    'it is not voxelwise observed lithology.'),
            }
            save_payload = {
                'x_coords': np.asarray(meta.get('x_coords', [])),
                'y_coords': np.asarray(meta.get('y_coords', [])),
                'z_coords': np.asarray(meta.get('z_coords', [])),
                'depth_coords': np.asarray(meta.get('depth_coords', [])),
                'origin': np.asarray(meta.get('origin', [])),
                'spacing': np.asarray(meta.get('spacing', [])),
                'valid_mask': artifact['valid_mask'],
                'lith_evidence_mask': artifact['lith_evidence_mask'],
                'voxel_semantic_code': artifact['voxel_semantic_code'],
                'target_observed_raw': artifact['target_observed_raw'],
                'target_observed_fractional': artifact['target_observed_fractional'],
                'target_observed_conflict': artifact['target_observed_conflict'],
                'target_train_dilated': artifact['target_train_dilated'],
                'probability_raw': artifact['probability_raw'],
                'probability_binary': artifact['probability_binary'],
                'predicted_dominant_lithology': artifact['predicted_dominant_lithology'],
                'lithology_confidence': artifact['lithology_confidence'],
                'lithology_margin': artifact['lithology_margin'],
                'lithology_probabilities': artifact['lithology_probabilities'],
                'metadata_json': np.asarray(json.dumps(
                    metadata, ensure_ascii=False, sort_keys=True)),
            }
            semantic_path = os.path.join(area_dir, 'asppn_voxel_semantics.npz')
            np.savez_compressed(semantic_path, **save_payload)
            result['voxel_semantic_artifact'] = artifact
            print(f"  [area{area_key}] 体素语义已保存: {semantic_path}")

            inference_raw = (result.get('probability_inference_raw_by_split') or {}).get('train')
            if inference_raw is not None:
                raw_path = os.path.join(area_dir, 'asppn_probability_inference_raw.npz')
                raw_meta = {
                    'area': str(area_key),
                    'voxel_fingerprint': result.get('voxel_fingerprint'),
                    'threshold': float(result.get('threshold', MINERALIZATION_DECISION_THRESHOLD)),
                    'threshold_source': result.get('threshold_source'),
                    'valid_mask_source': 'drillhole_model_support',
                    'formal_field': 'prospect_volume',
                    'extrapolation_definition': 'inference_domain_mask & ~valid_mask',
                    'distance_field_semantics': meta.get(
                        'distance_to_nearest_hole_semantics'),
                }
                inference_raw = np.asarray(inference_raw, dtype=np.float32)
                formal_binary = (np.asarray(result['prospect_volume']) > 0).astype(np.uint8)
                support = np.asarray(meta.get('valid_mask', np.ones_like(inference_raw)), dtype=bool)
                save_probability_stream_npz(
                    raw_path, probability_raw=inference_raw,
                    probability_binary=formal_binary, valid_mask=support,
                    x_coords=meta.get('x_coords', []), y_coords=meta.get('y_coords', []),
                    z_coords=meta.get('z_coords', []), depth_coords=meta.get('depth_coords'),
                    origin=meta.get('origin'), spacing=meta.get('spacing'),
                    distance_to_nearest_hole_m=meta.get('distance_to_nearest_hole_m'),
                    extrapolation_flag=meta.get('extrapolation_flag'),
                    inference_domain_mask=meta.get('inference_domain_mask'),
                    metadata=raw_meta)
                result['probability_inference_raw_artifact'] = raw_path
                print(f"  [area{area_key}] 全域原始概率已保存: {raw_path}")

            redox_result = result.get('redox_result') or {}
            if redox_result.get('trained'):
                split_meta = {
                    'train': meta,
                    'validation': result.get('val_meta'),
                    'test': result.get('test_meta'),
                }
                for split_name, prediction in (
                        redox_result.get('predictions_by_split') or {}).items():
                    if not prediction or not prediction.get('supported'):
                        continue
                    redox_meta = (split_meta.get(split_name) or {}).get('redox') or {}
                    shape = np.asarray(prediction['probability_reduced']).shape
                    valid = np.asarray(
                        (split_meta.get(split_name) or {}).get(
                            'valid_mask', np.ones(shape, dtype=bool)), dtype=bool)
                    predicted = np.asarray(
                        prediction['predicted_class'], dtype=np.uint8).copy()
                    predicted[~valid] = 255
                    redox_metadata = {
                        'schema_version': 1,
                        'target': 'redox_color_proxy_binary_v1',
                        'area': str(area_key),
                        'split': split_name,
                        'formal': split_name == 'test',
                        'trained': True,
                        'class_names': ['reduced', 'oxidized'],
                        'class_sentinel_invalid': 255,
                        'hidden_input_channels': redox_result.get(
                            'hidden_channels', []),
                        'metrics': prediction.get('metrics'),
                        'voxel_fingerprint': result.get('voxel_fingerprint'),
                        'scientific_limit': (
                            'This is a drill-core color proxy for oxidation/reduction, '
                            'not a laboratory rock-geochemistry classification.'),
                    }
                    redox_path = os.path.join(
                        area_dir, f'asppn_redox_classification_{split_name}.npz')
                    np.savez_compressed(
                        redox_path,
                        x_coords=np.asarray((split_meta.get(split_name) or {}).get(
                            'x_coords', [])),
                        y_coords=np.asarray((split_meta.get(split_name) or {}).get(
                            'y_coords', [])),
                        z_coords=np.asarray((split_meta.get(split_name) or {}).get(
                            'z_coords', [])),
                        origin=np.asarray((split_meta.get(split_name) or {}).get(
                            'origin', [])),
                        spacing=np.asarray((split_meta.get(split_name) or {}).get(
                            'spacing', [])),
                        valid_mask=valid,
                        probability_reduced=np.where(
                            valid, prediction['probability_reduced'], np.nan),
                        probability_oxidized=np.where(
                            valid, prediction['probability_oxidized'], np.nan),
                        predicted_class=predicted,
                        confidence=np.where(valid, prediction['confidence'], np.nan),
                        entropy=np.where(valid, prediction['entropy'], np.nan),
                        redox_signed_score=np.where(
                            valid, prediction['signed_score'], np.nan),
                        observed_mask=np.asarray(
                            redox_meta.get('observed_mask', np.zeros(shape, dtype=bool))),
                        conflict_mask=np.asarray(
                            redox_meta.get('conflict_mask', np.zeros(shape, dtype=bool))),
                        source_grid=np.asarray(
                            redox_meta.get('source_grid', np.zeros(shape, dtype=np.uint8))),
                        target_grid=np.asarray(
                            redox_meta.get('target_grid', np.zeros(shape, dtype=np.int8))),
                        hole_code_grid=np.asarray(
                            redox_meta.get('hole_code_grid', np.full(shape, -1, dtype=np.int32))),
                        metadata_json=np.asarray(json.dumps(
                            redox_metadata, ensure_ascii=False, sort_keys=True)))
                    print(f"  [area{area_key}] redox {split_name} 已保存: {redox_path}")

            trainer = result.get('trainer')
            if trainer is not None and trainer._cons_T_grid is not None:
                valid2d = artifact['valid_mask'].any(axis=0)
                cons_payload = {
                    'x_coords': np.asarray(meta.get('x_coords', [])),
                    'y_coords': np.asarray(meta.get('y_coords', [])),
                    'valid_mask_2d': valid2d,
                    'total_thickness': np.asarray(trainer._cons_T_grid),
                    'metadata_json': np.asarray(json.dumps(
                        metadata, ensure_ascii=False, sort_keys=True)),
                }
                for key, value in trainer._cons_p_grids.items():
                    cons_payload[f'proportion_{key}'] = np.asarray(value).squeeze()
                for key, value in trainer._cons_t_grids.items():
                    cons_payload[f'thickness_{key}'] = np.asarray(value).squeeze()
                if trainer._cons_redox_grid is not None:
                    cons_payload['redox_grid_legacy_untrained'] = np.asarray(
                        trainer._cons_redox_grid)
                redox_train = ((result.get('redox_result') or {}).get(
                    'predictions_by_split') or {}).get('train')
                if redox_train and redox_train.get('supported'):
                    signed = np.asarray(redox_train['signed_score'], dtype=np.float32)
                    train_valid = np.asarray(meta.get('valid_mask'), dtype=bool)
                    signed_valid = np.where(train_valid, signed, np.nan)
                    count = np.sum(np.isfinite(signed_valid), axis=0)
                    summed = np.nansum(signed_valid, axis=0)
                    cons_payload['redox_signed_score'] = np.divide(
                        summed, count, out=np.full_like(summed, np.nan), where=count > 0)
                cons_path = os.path.join(area_dir, 'asppn_conservation_2d.npz')
                np.savez_compressed(cons_path, **cons_payload)
                print(f"  [area{area_key}] 二维守恒场已保存: {cons_path}")

        # Aggregate inference artifact is target-free and intentionally separate
        # from the per-area semantic artifacts.
        total_result = getattr(self, 'total_result', None)
        if total_result and not total_result.get('failed'):
            result = total_result
            inference_raw = result.get('probability_inference_raw')
            meta = result.get('voxel_meta') or {}
            if inference_raw is not None:
                area_dir = os.path.join(save_dir, 'all')
                os.makedirs(area_dir, exist_ok=True)
                raw_path = os.path.join(area_dir, 'asppn_probability_inference_raw.npz')
                raw = np.asarray(inference_raw, dtype=np.float32)
                formal_binary = (np.asarray(result['prospect_volume']) > 0).astype(np.uint8)
                support = np.asarray(meta.get('valid_mask', np.ones_like(raw)), dtype=bool)
                save_probability_stream_npz(
                    raw_path, probability_raw=raw, probability_binary=formal_binary,
                    valid_mask=support, x_coords=meta.get('x_coords', []),
                    y_coords=meta.get('y_coords', []), z_coords=meta.get('z_coords', []),
                    depth_coords=meta.get('depth_coords'), origin=meta.get('origin'),
                    spacing=meta.get('spacing'),
                    distance_to_nearest_hole_m=meta.get('distance_to_nearest_hole_m'),
                    extrapolation_flag=meta.get('extrapolation_flag'),
                    inference_domain_mask=meta.get('inference_domain_mask'),
                    metadata={
                        'area': 'all', 'voxel_fingerprint': result.get('voxel_fingerprint'),
                        'threshold': float(result.get('threshold', MINERALIZATION_DECISION_THRESHOLD)),
                        'threshold_source': result.get('threshold_source'),
                        'valid_mask_source': 'drillhole_model_support',
                        'extrapolation_definition': 'inference_domain_mask & ~valid_mask',
                    })
                result['probability_inference_raw_artifact'] = raw_path
                print(f"  [all] 全域原始概率已保存: {raw_path}")


    # 矿体高值体素 GNNWR 精化预测 + Shapley 分析 (整合成图)
    # ------------------------------------------------------------------



# ==============================================================================
# 便捷入口
# ==============================================================================

def run_voxel_prediction(df, feature_columns, area_list=None,
                         mining_area_col='mining_area',
                         spatial_columns=None,
                         target_column='target',
                         voxel_xy=None, voxel_z=None,
                         base_channels=6, n_levels=1, n_coefficients=4,
                         lr=1e-4, weight_decay=1e-4,
                         n_epochs=50, early_stop=40,
                         output_base='./checkpoints/acawlr_voxel',
                         figures_dir='./figure/voxel',
                         skip_total=False,
                         device=None,
                         area_bounds=None,
                         split_info=None,
                         use_interval_voxel=False,
                         area_voxel_config=None,
                         training_config=None):
    """
    一键运行体素预测管道: 分矿区 → 总地区 → 可视化。

    参数:
      df: 完整训练 DataFrame (采样点 或 岩性段)
      feature_columns: 特征列名
      area_list: 矿区列表 (None 则从 mining_area_col 自动检测)
      skip_total: 跳过全地区训练 (仅单矿区建模时使用)
      area_bounds: dict {area_key: {x_range, y_range}} 预定义成图范围
      split_info: dict {train_holes, val_holes, test_holes} 钻孔级划分
      use_interval_voxel: True=使用 build_voxel_from_intervals (无采样模式)
      training_config: 按 aspnn_main/redox_head/grade_head/exploratory 命名空间的训练配置
      ...其他参数见 VoxelPredictionPipeline
    """


    if area_list is None and mining_area_col in df.columns:
        area_list = sorted(df[mining_area_col].dropna().unique())

    # 自动选择真实坐标: z_absolute 优先
    if spatial_columns is None:
        z_col = 'z_absolute' if 'z_absolute' in df.columns else 'z'
        spatial_columns = ('x', 'y', z_col)

    has_areas = area_list and len(area_list) > 0

    pipeline = VoxelPredictionPipeline(
        feature_columns=feature_columns,
        spatial_columns=spatial_columns,
        target_column=target_column,
        voxel_xy=voxel_xy, voxel_z=voxel_z,
        base_channels=base_channels,
        n_levels=n_levels,
        n_coefficients=n_coefficients,
        lr=lr, weight_decay=weight_decay,
        n_epochs=n_epochs, early_stop=early_stop,
        device=device,
        area_bounds=area_bounds,
        use_interval_voxel=use_interval_voxel,
        area_voxel_config=area_voxel_config,
        training_config=training_config,
    )

    pipeline.split_info = split_info
    pipeline.grade_data = (split_info.get('grade_data')
                           if split_info is not None else None)
    pipeline.interface_metadata = copy.deepcopy(
        (split_info or {}).get('preprocessing', {}).get('interface', {
            'interface_feature_version': 'lithologic_interface_v2',
            'interface_definition': 'within-hole sandstone/non-sandstone lithologic transition',
            'interface_predictor_columns': [
                'dist_to_interface_log', 'interface_available'],
            'interface_feature_status': 'unavailable',
            'half_life_m': None,
            'half_life_source': 'not_used_default_log_distance',
            'half_life_candidates_m': [],
        }))
    pipeline.classified_holes = (split_info.get('classified_holes')
                                 if split_info is not None else None)

    # Step 1/3/4: 分矿区 —— 每训练完一个矿区就立即导出该区语义并出图（流式）。
    if has_areas:
        for _area in area_list:
            try:
                pipeline.train_per_area(
                    df, [_area], mining_area_col, output_base,
                    split_info=split_info)
            except Exception as _exc:
                import traceback
                print(f"  ⚠ 矿区 {_area} 训练失败: {_exc}")
                traceback.print_exc()
            _area_label = f'area{_area}'
            try:
                pipeline.export_voxel_artifacts(
                    save_dir=figures_dir, areas=[_area_label])
            except Exception as _exc:
                import traceback
                print(f"  ⚠ 矿区 {_area} 语义导出失败: {_exc}")
                traceback.print_exc()
            try:
                pipeline.generate_all_figures(
                    train_df=df, save_dir=figures_dir, areas=[_area_label])
            except Exception as _exc:
                import traceback
                print(f"  ⚠ 矿区 {_area} 可视化失败: {_exc}")
                traceback.print_exc()

    # Step 2: 总地区 (可跳过, 仅矿区1时不需要)
    if not skip_total:
        try:
            pipeline.train_total(df, area_list, mining_area_col, output_base,
                                 split_info=split_info)
        except Exception as e:
            print(f"  ⚠ 全地区训练失败: {e}")
            import traceback
            traceback.print_exc()
        try:
            pipeline.generate_all_figures(
                train_df=df, save_dir=figures_dir, areas=['all'])
        except Exception as e:
            print(f"  ⚠ 全地区可视化失败: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"  跳过全地区体素训练 (skip_total=True)")

    return pipeline


# Include private helpers because sibling implementation modules import them
# through this module's compatibility namespace.
__all__ = [name for name in globals() if not name.startswith('__')]
