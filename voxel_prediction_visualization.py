#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Visualization mixin for the voxel prediction pipeline."""

import copy
import json
import os
import warnings
from typing import Annotated
import numpy as np
import pandas as pd
import torch
from .voxel_output_contract import output_domains, output_metadata, volume_by_domain

from .voxel_prediction_config import *
from .voxel_prediction_support import *
from .voxel_prediction_support import (
    _get_depth_coords_from_meta,
    _select_refinement_volume,
    _targets_at_voxel_indices,
)
from .voxel_prediction_data import *
from .voxel_prediction_bridge import *

# Probability products used by this module:
#
# - probability_inference_raw: complete continuous model inference field.
#   Formal 2-D/3-D figures and red-white voxel rendering consume this product.
# - probability_masked: inference field clipped to the support/evaluation domain.
#   Metrics and loss/evaluation diagnostics consume this product only.
# - prospect_binary: thresholded binary decision field.  Area/volume statistics
#   consume this product; it is never a probability visualization input.
ProbabilityInferenceRaw = Annotated[np.ndarray, 'probability_inference_raw']
ProbabilityMasked = Annotated[np.ndarray, 'probability_masked']
ProspectBinary = Annotated[np.ndarray, 'prospect_binary']


def _resolve_shap_feature_names(feature_names, feature_count):
    names = list(feature_names)[:feature_count] if feature_names is not None else []
    names.extend(f'x{index}' for index in range(len(names), feature_count))
    return names


def _observed_mineralized_footprint_2d(voxel_meta, shape_2d):
    """Project observed mineralized interval voxels (target truth) to XY.

    Returns a (H, W) boolean footprint of where real mineralized voxels exist,
    or None when the metadata has no per-voxel target.  Used as a truth overlay
    on predicted 2D prospect maps so a drillhole that contains ore is never
    visually 'un-enclosed' just because the model missed its thin layer.
    """
    if not isinstance(voxel_meta, dict):
        return None
    target = voxel_meta.get('target_raw')
    if target is None or np.asarray(target).ndim != 3:
        return None
    positive = np.asarray(target) > 0
    if positive.shape[1:] != tuple(shape_2d):
        return None
    return positive.any(axis=0)


def _formal_orebody_geometry_mask(
        voxel_meta, probability_inference_raw: ProbabilityInferenceRaw,
        *, return_details=False):
    """Resolve the masks that constrain the publishable orebody surface.

    Only prediction-domain/effective-range masks constrain geometry.  Observed
    labels and classification-observation masks are evaluation products and
    must never clip a predicted orebody.  A 2-D mask is interpreted as an XY
    footprint and broadcast over Z; numeric fields are treated as
    positive/accepted where their values are > 0.
    """
    meta = voxel_meta if isinstance(voxel_meta, dict) else {}
    shape = np.asarray(probability_inference_raw).shape
    if len(shape) != 3:
        raise ValueError(f'probability_inference_raw must be 3-D, got {shape}')
    domain = np.isfinite(np.asarray(probability_inference_raw, dtype=np.float32))
    used = []
    counts = {}

    def _coerce(value, name):
        arr = np.asarray(value)
        if arr.shape == shape[1:]:
            arr = np.broadcast_to(arr, shape)
        elif arr.shape != shape:
            raise ValueError(f'{name} shape {arr.shape} != probability {shape}')
        if arr.dtype == bool:
            mask = arr.copy()
        else:
            mask = np.isfinite(arr) & (arr > 0)
        return np.asarray(mask, dtype=bool)

    def _first(candidates):
        for name in candidates:
            value = meta.get(name)
            if value is not None:
                return name, value
        return None, None

    # Hard geometry/domain constraints.
    groups = (
        ('inference_domain_mask', ('inference_domain_mask',)),
        ('padding_mask', ('padding_mask',)),
        # Stratiform post-inference constraint: GemPy true-orebody layer
        # combined with observed voxel thickness (geo_modeling.stratiform_mask).
        ('geo_mask', ('geo_mask',)),
    )
    for label, candidates in groups:
        name, value = _first(candidates)
        if value is None:
            continue
        try:
            mask = _coerce(value, name)
        except ValueError:
            raise
        if label == 'padding_mask':
            mask = ~mask
        domain &= mask
        used.append(name)
        counts[name] = int(mask.sum())
    domain &= np.isfinite(np.asarray(probability_inference_raw, dtype=np.float32))
    details = {
        'mask_source': ' & '.join(used) if used else 'finite_probability_only',
        'mask_components': used,
        'mask_component_voxels': counts,
        'mask_voxels': int(domain.sum()),
        'probability_source': 'probability_inference_raw',
        'external_reference_masks_ignored': ['sheet7_acceptance_mask'],
        # geo_mask band thickness is interpolated from observed voxel thickness.
        'uses_targets': 'geo_mask' in used,
        'uses_observed_support': 'geo_mask' in used,
    }
    if 'geo_mask' in used:
        details['geo_mask_details'] = meta.get('geo_mask_details')
    return (domain, details) if return_details else domain


def _orebody_mask_audit(probability, geometry, voxel_meta, thresholds=ENVELOPE_THRESHOLDS):
    probability = np.asarray(probability, dtype=np.float32)
    geometry = np.asarray(geometry, dtype=bool)
    if probability.shape != geometry.shape or probability.ndim != 3:
        raise ValueError('probability and geometry must be matching 3-D arrays')
    finite_geometry = geometry & np.isfinite(probability)
    support = np.asarray((voxel_meta or {}).get('valid_mask', np.zeros_like(geometry)), dtype=bool)
    if support.shape != geometry.shape:
        support = np.zeros_like(geometry, dtype=bool)
    distance = (voxel_meta or {}).get('distance_to_nearest_hole_m')
    result = {
        'geometry_voxels': int(finite_geometry.sum()),
        'support_voxels': int((finite_geometry & support).sum()),
        'extrapolation_voxels': int((finite_geometry & ~support).sum()),
        'xy_cells': int(finite_geometry.any(axis=0).sum()),
        'nonempty_layers': int(finite_geometry.any(axis=(1, 2)).sum()),
        'layer_voxel_min': int(finite_geometry.sum(axis=(1, 2)).min()),
        'layer_voxel_max': int(finite_geometry.sum(axis=(1, 2)).max()),
        'candidate_by_threshold': {},
        'distance_available': distance is not None,
    }
    if distance is not None:
        distance = np.asarray(distance)
        if distance.shape == geometry.shape:
            result['distance_min_m'] = float(np.nanmin(distance[finite_geometry])) if finite_geometry.any() else None
            result['distance_max_m'] = float(np.nanmax(distance[finite_geometry])) if finite_geometry.any() else None
    for threshold in thresholds:
        candidate = finite_geometry & (probability >= float(threshold))
        within_support = int((candidate & support).sum())
        within_250 = 0
        within_500 = 0
        if distance is not None and np.asarray(distance).shape == geometry.shape:
            within_250 = int((candidate & (distance <= 250.0)).sum())
            within_500 = int((candidate & (distance <= 500.0)).sum())
        result['candidate_by_threshold'][str(float(threshold))] = {
            'voxels': int(candidate.sum()),
            'nonempty_layers': int(candidate.any(axis=(1, 2)).sum()),
            'within_valid_mask': within_support,
            'outside_valid_mask': int(candidate.sum()) - within_support,
            'within_3d_hole_distance_250m': within_250,
            'within_3d_hole_distance_500m': within_500,
        }
    return result

def _build_exploratory_projection_domains(voxel_meta, probability):
    probability = np.asarray(probability)
    finite = np.isfinite(probability)
    meta = voxel_meta if isinstance(voxel_meta, dict) else {}
    inference = np.asarray(meta.get('inference_domain_mask', np.ones_like(probability)), dtype=bool)
    support = np.asarray(meta.get('valid_mask', np.zeros_like(probability)), dtype=bool)
    distance = np.asarray(meta.get('distance_to_nearest_hole_m', np.full_like(probability, np.inf)), dtype=float)
    available = bool(meta.get('distance_to_nearest_hole_available', False))
    real = finite & support
    inference_domain = finite & inference
    within_500 = inference_domain & (distance <= 500.0) if available else np.zeros_like(inference_domain)
    domains = {'real_domain': real, 'inference_within_500m': within_500, 'inference_domain': inference_domain}
    details = {'mask_version': 'projection_mask_v2', 'distance_available': available,
               'support_subset_inference': bool(np.all(~support | inference)),
               'distance_limit_m': 500.0, 'distance_curve': [], 'domains': {}}
    for name, mask in domains.items():
        details['domains'][name] = {'voxels': int(mask.sum()), 'xy_cells': int(mask.any(axis=0).sum()),
                                    'added_vs_real_voxels': int((mask & ~real).sum())}
    for limit in (100.0, 250.0, 500.0, 500.0):
        mask = inference_domain & (distance <= limit) if available else np.zeros_like(inference_domain)
        details['distance_curve'].append({'limit_m': limit, 'voxels': int(mask.sum())})
    return domains, details


def _expanded_exploratory_geometry_mask(probability, formal_geometry, render_domain,
                                        spacing, threshold=0.6, min_component_voxels=1):
    probability = np.asarray(probability)
    render = np.asarray(render_domain, dtype=bool) & np.isfinite(probability)
    projected = render.copy()
    xy = projected.any(axis=0)
    details = {'coverage_target_met': True, 'coverage_achieved_fraction_xy': 1.0,
               'buffer_radius_m': 0.0, 'coverage_policy': 'inference_domain_mask_without_buffer'}
    return render, projected, details


class VoxelVisualizationMixin:
    def generate_all_figures(self, train_df=None, save_dir='./figures_voxel',
                            tabular_model=None, exploratory_full_domain=False,
                            areas=None):
        """
        生成所有体素预测可视化: 3D体渲染 + 2D投影 + 深度切片。

        若提供 tabular_model (ACAWLR_Tabular), 则额外生成矿体高值体素
        GNNWR 精化预测图表: Shapley 瀑布图 / 摘要图 / 阈值分析 / 前景图 / 厚度图。

        ``areas`` 可选地限定只处理某些结果标签 (如 ``['area1']`` 或 ``['all']``)，
        以便每个部分算完立即出图 (流式生成)。
        """
        from .visual.prospect_mapper import (
            plot_2d_prospect_slice, plot_depth_slices,
            plot_mineralized_voxel_3d,
            plot_3d_voxel_red_green,
            plot_orebody_isosurface,
            plot_mineralization_numeric_summary)
        from .visual.orebody_3d_viz import (
            plot_3d_drillhole_with_orebody,
            plot_orebody_pointcloud_3d,
            plot_lithology_pointcloud_3d)
        from .visual.grade_viz import plot_orebody_grade_3d

        os.makedirs(save_dir, exist_ok=True)
        visualization_status = []

        def _record(label, output, status, path=None, reason=None, exc=None):
            entry = {'label': str(label), 'output': str(output),
                     'status': str(status)}
            if path is not None:
                entry['path'] = os.path.normpath(str(path))
            if reason is not None:
                entry['reason'] = str(reason)
            if exc is not None:
                entry['exception'] = type(exc).__name__
                entry['reason'] = str(exc)
            visualization_status.append(entry)

        def _record_exception(label, output, exc, path=None):
            _record(label, output, 'failed', path=path, exc=exc)

        to_process = {}
        if self.area_results:
            for area_name, r in self.area_results.items():
                to_process[f'area{area_name}'] = r
        if self.total_result:
            to_process['all'] = self.total_result
        if areas is not None:
            allowed = set(areas)
            to_process = {key: value for key, value in to_process.items()
                          if key in allowed}

        resource_rows = []
        for label, result in to_process.items():
            # v0.6.2: 跳过失败或跳过的矿区
            if result.get('failed') or result.get('skipped'):
                reason = result.get('error') or result.get('skip_reason') or 'unknown'
                print(f"  [{label}] 跳过可视化 (训练失败/跳过: {reason})")
                _record(label, 'all', 'skipped', reason=reason)
                continue
            def _parse_area_name(_label):
                if isinstance(_label, str) and _label.startswith('area'):
                    suffix = _label.replace('area', '', 1)
                    try:
                        return int(suffix)
                    except ValueError:
                        return suffix or _label
                return _label
            _area_name = _parse_area_name(label)
            classified_holes = getattr(self, 'classified_holes', None)
            if classified_holes is not None and len(classified_holes):
                classified_holes = classified_holes[
                    classified_holes['mining_area'] == _area_name].copy()
            prospect_binary: ProspectBinary = np.asarray(
                result['prospect_volume'], dtype=np.float32)
            meta = result['voxel_meta']
            xc = np.asarray(meta['x_coords'])
            yc = np.asarray(meta['y_coords'])
            # Orebody-range outline is drawn at the per-area production
            # threshold; the 0.60 envelope stays as a high-confidence inner line.
            _voxel_decision = (meta or {}).get('voxel_decision') or {}
            # Production geometry has one explicit policy for every area.  Do
            # not fall back to the area-specific training decision threshold.
            _prod_threshold = float(_voxel_decision.get(
                'production_threshold', PRODUCTION_THRESHOLD))
            _high_threshold = max(float(PRIMARY_ENVELOPE_THRESHOLD),
                                  _prod_threshold)
            geo = result.get('geo_features')
            # Keep the three probability products separate at the visualization
            # boundary.  In particular, prospect_volume_raw is masked and is
            # never promoted to a formal figure input.
            probability_masked: ProbabilityMasked = np.asarray(
                result.get('prospect_volume_raw', prospect_binary),
                dtype=np.float32)
            probability_inference_raw: ProbabilityInferenceRaw = result.get(
                'probability_inference_raw')
            inference_source = 'probability_inference_raw'
            if probability_inference_raw is None:
                probability_inference_raw = (
                    (result.get('probability_inference_raw_by_split') or {}).get(
                        'train'))
                if probability_inference_raw is not None:
                    inference_source = 'probability_inference_raw_by_split.train'
            if probability_inference_raw is not None:
                probability_inference_raw = np.asarray(
                    probability_inference_raw, dtype=np.float32)
            else:
                inference_source = 'missing_raw_probability'
            has_continuous = probability_inference_raw is not None
            if has_continuous:
                from .geo_modeling.voxel_grid import write_voxel_excel, load_area_volume_from_excel
                excel_area = _area_name if isinstance(_area_name, int) else 0
                excel_directory = os.path.join(save_dir, label)
                os.makedirs(excel_directory, exist_ok=True)
                excel_path = os.path.join(excel_directory, 'voxel_predictions.xlsx')
                write_voxel_excel(excel_path, probability_inference_raw, meta, excel_area,
                                  grade_result=result.get('grade_result'))
                excel_volume = load_area_volume_from_excel(excel_area, excel_path)
                probability_inference_raw = excel_volume['probability_raw']
                inference_source = f'excel:{excel_path}:{excel_volume["sheet_name"]}'
                result['visualization_source_excel'] = excel_path
            formal_display_meta = dict(meta)
            if has_continuous:
                display_domain = np.isfinite(probability_inference_raw)
                inference_domain = meta.get('inference_domain_mask')
                if inference_domain is not None:
                    display_domain &= np.asarray(inference_domain, dtype=bool)
                padding = meta.get('padding_mask')
                if padding is not None:
                    display_domain &= ~np.asarray(padding, dtype=bool)
                formal_display_meta = output_metadata(probability_inference_raw, meta)
            area_dir = os.path.join(save_dir, label)
            os.makedirs(area_dir, exist_ok=True)
            visualization_meta = dict(meta)
            geology_products = None
            geology_projection_mask = None
            # Soft implicit-layer mapping: train-only GemPy affinity down-weights
            # off-layer probability instead of the legacy hard geo_mask clip,
            # whose band is built from every hole's Sheet1 positives.
            mapping_probability = probability_inference_raw
            soft_layer = None
            layer_audit = (meta or {}).get('implicit_layer_prior') or {}
            layer_full = (meta or {}).get('implicit_layer_affinity_full')
            if (has_continuous and layer_audit.get('available') and layer_full is not None
                    and layer_audit.get('settings', {}).get('apply_mapping_weight', False)):
                layer_full = np.asarray(layer_full, dtype=np.float32)
                aligned = np.zeros(probability_inference_raw.shape, dtype=np.float32)
                depth, rows, columns = (min(a, b) for a, b in zip(
                    layer_full.shape, probability_inference_raw.shape))
                aligned[:depth, :rows, :columns] = layer_full[:depth, :rows, :columns]
                floor = float(layer_audit['settings']['mapping_floor'])
                from .implicit_layer_prior import soft_mapping_probability
                mapping_probability = soft_mapping_probability(
                    probability_inference_raw, aligned, floor)
                soft_layer = {'floor': floor, 'affinity': aligned}
                result['mapping_probability_policy'] = (
                    f'p_raw*({floor:g}+(1-{floor:g})*train_only_gempy_layer_affinity)')
            if has_continuous and soft_layer is not None:
                try:
                    from .geo_modeling.geology_products import write_geology_products
                    full_domain = output_domains(
                        mapping_probability, excel_volume['voxel_meta'])['prediction']
                    visualization_meta['geo_mask'] = full_domain
                    visualization_meta['geo_mask_details'] = {
                        'role': 'soft_implicit_layer_weighting_no_hard_clip',
                        'policy': result['mapping_probability_policy'],
                        'source': layer_audit.get('source'),
                        'uses_validation_or_test_labels': False}
                    plot_controls = (train_df[train_df['mining_area'].eq(_area_name)]
                                     if train_df is not None and 'mining_area' in train_df
                                     else train_df)
                    geology_products = write_geology_products(
                        _area_name, mapping_probability, excel_volume['voxel_meta'],
                        full_domain, area_dir, excel_path, excel_volume['sheet_name'],
                        include_slices=False, borehole_points=plot_controls,
                        geometry_evidence=visualization_meta['geo_mask_details'])
                    geology_projection_mask = geology_products['domains']['geology']
                    result['geology_visualization_audit'] = geology_products['audit_path']
                    result['geology_projection_values_artifact'] = geology_products[
                        'projection_values_path']
                    for name, product in geology_products['figures'].items():
                        _record(label, name, 'created', path=product['path'],
                                reason='soft_implicit_layer_mapping')
                    print(f"  [{label}] 软约束成图: {result['mapping_probability_policy']}")
                except Exception as exc:
                    _record_exception(label, 'soft_implicit_layer_products', exc)
                    print(f'  [WARN] [{label}] 软约束成图失败: {exc}')
            elif has_continuous and GEO_MASK_ENABLED:
                try:
                    from .geo_modeling.current_geo_mask import ensure_current_geo_mask
                    geo_mask, geo_info = ensure_current_geo_mask(
                        _area_name, excel_volume['voxel_meta'], area_dir,
                        workbook=(getattr(self, 'split_info', None) or {}).get(
                            'source_drillhole_excel'), external_root=GEO_MASK_ROOT)
                    visualization_meta['geo_mask'] = geo_mask
                    if geo_mask is not None:
                        visualization_meta['geo_mask_details'] = geo_info
                    else:
                        visualization_meta['geo_mask_load_failure'] = str(geo_info)
                        print(f'  [WARN] [{label}] 地质主图不可用，不回退到全域主图: {geo_info}')
                    if visualization_meta.get('geo_mask') is not None:
                        from .geo_modeling.geology_products import write_geology_products
                        source_controls = (visualization_meta.get('geo_mask_details') or {}).get(
                            'source_borehole_controls')
                        if source_controls:
                            plot_controls = pd.DataFrame(source_controls)
                        elif train_df is not None and len(train_df):
                            plot_controls = (train_df[train_df['mining_area'].eq(_area_name)]
                                             if 'mining_area' in train_df else train_df)
                        else:
                            plot_controls = classified_holes
                        if (plot_controls is not None and len(plot_controls) and
                                classified_holes is not None and len(classified_holes) and
                                'hole_id' in plot_controls.columns):
                            from .hole_classification import attach_hole_classes
                            plot_controls = attach_hole_classes(
                                plot_controls, classified_holes, area=_area_name)
                        geology_products = write_geology_products(
                            _area_name, probability_inference_raw, excel_volume['voxel_meta'],
                            visualization_meta['geo_mask'], area_dir, excel_path,
                            excel_volume['sheet_name'], include_slices=False,
                            borehole_points=plot_controls,
                            geometry_evidence=visualization_meta.get('geo_mask_details'))
                        geology_projection_mask = geology_products['domains']['geology']
                        result['geology_visualization_audit'] = geology_products['audit_path']
                        result['geology_projection_values_artifact'] = geology_products[
                            'projection_values_path']
                        for name, product in geology_products['figures'].items():
                            _record(label, name, 'created', path=product['path'],
                                    reason=product['artifact_role'])
                    else:
                        _record(label, 'prospect_2d_voxel_component_constrained_max.png', 'skipped',
                                reason='missing_geology_no_raw_main_map_fallback')
                except Exception as exc:
                    _record_exception(label, 'geology_aligned_products', exc)
                    print(f'  [WARN] [{label}] 地质一致图件失败: {exc}')
            elif has_continuous:
                _record(label, 'prospect_2d_voxel_component_constrained_max.png', 'skipped',
                        reason='geological_constraint_disabled_no_raw_main_map_fallback')
            occ_df = None
            p2d_stats = None

            display_policy = (AREA_VOXEL_CONFIG.get(_area_name) or {}).get('display_source_support')
            if has_continuous and display_policy and getattr(self, 'grade_data', None) is not None:
                try:
                    from .geo_modeling.display_support import export_source_display_support
                    result['display_source_support_audit'] = export_source_display_support(
                        probability_inference_raw, meta, self.grade_data, area_dir,
                        area=int(_area_name), **display_policy)
                    _record(label, 'source_expanded_display_projection.png', 'created',
                            path=os.path.join(area_dir, 'source_expanded_display_projection.png'),
                            reason='source_envelope_expansion_not_training_or_reserves')
                except Exception as exc:
                    _record_exception(label, 'source_expanded_display_support', exc)

            grade_result = result.get('grade_result') or {}
            if has_continuous and grade_result.get('supported'):
                from .geo_modeling.voxel_grid import GRADE_ARRAY_FIELDS
                grade_result = dict(grade_result)
                for key in GRADE_ARRAY_FIELDS:
                    grade_result.pop(key, None)
                    if key in excel_volume:
                        grade_result[key] = excel_volume[key]
                grade_result['source_excel'] = excel_path
                grade_result['source_sheet'] = excel_volume['sheet_name']
            grade_support_mask = grade_result.get('grade_valid_mask')
            if has_continuous and geology_projection_mask is not None and isinstance(_area_name, int):
                try:
                    from .visual.production_3d import write_production_3d_suite
                    from .geo_modeling.sources_observed import load_drillhole_frames
                    from .data_utils import DRILLHOLE_PATH
                    source_intervals, _ = load_drillhole_frames(
                        (getattr(self, 'split_info', None) or {}).get('source_drillhole_excel') or DRILLHOLE_PATH)
                    suite = write_production_3d_suite(_area_name, probability_inference_raw, meta,
                        geology_projection_mask, source_intervals, os.path.join(area_dir, 'production_3d'), grade_result)
                    result['production_3d_suite'] = suite
                    for name, product in suite['figures'].items():
                        _record(label, 'production_3d/' + name, product['status'],
                                path=product.get('path'), reason=product.get('reason', 'production_only'))
                except Exception as exc:
                    _record_exception(label, 'production_3d_suite', exc)
            if grade_support_mask is None:
                grade_support_mask = (meta.get('grade') or {}).get('grade_observed_mask')
            observed = None
            # Formal-orebody state shared by the probability/grade 3D block and
            # the formal orebody block below (fallback = raw probability body).
            formal_body = None
            formal_grade_result = None
            formal_grade_support = None
            formal_norm = None
            grade_result_exploratory = grade_result
            if grade_result.get('supported') and has_continuous:
                try:
                    from .visual.grade_viz import (
                        build_shared_grade_norm,
                        plot_observed_grade_intersections_3d)
                    grade_meta = meta.get('grade') or {}
                    observed = None
                    if train_df is not None and 'mining_area' in train_df.columns:
                        grade_data = getattr(self, 'grade_data', None)
                        if grade_data is not None:
                            observed = grade_data['intersections']
                            observed = observed[
                                (observed['area_id'] == _area_name) &
                                (observed['qc_status'] == 'valid')]
                    support_mask = grade_support_mask
                    grade_result_exploratory = grade_result
                    if support_mask is not None:
                        grade_result_exploratory = dict(grade_result)
                        grade_result_exploratory['grade_valid_mask'] = np.asarray(
                            support_mask, dtype=bool)
                        grade_result_exploratory['grade_semantics'] = 'support_only_observed_assay'
                    envelopes = build_probability_envelopes(
                         mapping_probability, meta, support_mask=support_mask,
                        valid_mask=(geology_projection_mask if geology_projection_mask is not None
                                    else np.zeros_like(probability_inference_raw, dtype=bool)))
                    result['probability_envelopes'] = envelopes
                    shared_grade_norm = build_shared_grade_norm(
                        grade_result_exploratory, envelopes, observed,
                        grade_support_mask=support_mask)
                    formal_grade_result = grade_result_exploratory
                    formal_grade_support = support_mask
                    formal_norm = shared_grade_norm
                    _grade_comps = (envelopes.get('components') or {})
                    if _grade_comps:
                        _prim = float(min(_grade_comps))
                        formal_body = np.asarray(
                            _grade_comps[_prim]['mask'], dtype=bool)
                        if geology_projection_mask is not None:
                            formal_body &= np.asarray(geology_projection_mask, dtype=bool)
                    if formal_body is not None:
                        _grade_fig = plot_orebody_grade_3d(
                             mapping_probability, meta, body_mask=formal_body,
                            grade_result=grade_result_exploratory,
                            grade_support_mask=support_mask,
                            norm=shared_grade_norm, area_label=label,
                            save_path=os.path.join(
                                area_dir, 'probability_grade_3d.png'))
                        _record(label, 'probability_grade_3d.png',
                                'generated' if _grade_fig is not None else 'skipped')
                        predicted_values = grade_result.get('predicted_conditional_grade_pct')
                        if predicted_values is not None:
                            predicted_grade = dict(grade_result)
                            predicted_grade['conditional_grade_pct'] = predicted_values
                            predicted_grade['grade_semantics'] = 'model_prediction_including_unvalidated_extrapolation'
                            predicted_support = grade_result['grade_prediction_valid_mask']
                            predicted_grade['grade_valid_mask'] = predicted_support
                            predicted_path = os.path.join(area_dir, 'probability_grade_3d_predicted.png')
                            predicted_figure = plot_orebody_grade_3d(
                                mapping_probability, meta, body_mask=formal_body,
                                grade_result=predicted_grade, grade_support_mask=predicted_support,
                                norm=shared_grade_norm, area_label=label, save_path=predicted_path)
                            _record(label, 'probability_grade_3d_predicted.png',
                                    'generated' if predicted_figure is not None else 'skipped',
                                    path=predicted_path, reason='model_prediction_including_unvalidated_extrapolation')
                        else:
                            _record(label, 'probability_grade_3d_predicted.png', 'skipped',
                                    reason='missing_model_predicted_grade_fields_no_measured_alias')
                    else:
                        _record(label, 'probability_grade_3d_predicted.png', 'skipped',
                                reason='missing_geological_orebody_no_full_domain_fallback')
                    if observed is not None and len(observed):
                        plot_observed_grade_intersections_3d(
                            observed, meta, shared_grade_norm,
                            area_label=label,
                            save_path=os.path.join(
                                area_dir, 'probability_grade_3d_observed.png'))
                except Exception as e:
                    _record_exception(label, 'grade_3d_products', e)
                    print(f"  [{label}] 三维品位图失败: {e}")
            else:
                _record(label, 'probability_grade_3d_predicted.png', 'skipped',
                        reason=grade_result.get('reason', 'grade_or_continuous_prediction_unavailable'))

            if has_continuous and geology_projection_mask is not None and isinstance(_area_name, int):
                try:
                    from .visual.resource_summary import (
                        calculate_resource_summary, plot_resource_summary,
                        occupancy_threshold)
                    policy = (AREA_VOXEL_CONFIG.get(_area_name) or {}).get('resource_policy') or {}
                    resource_domain = geology_projection_mask
                    resource_threshold = float(policy.get('threshold', PRODUCTION_THRESHOLD))
                    resource_probability = mapping_probability
                    fill_fraction = None
                    if policy.get('domain') == 'full_space':
                        resource_domain = output_domains(mapping_probability, meta)['prediction']
                    elif policy.get('domain') == 'production_geometry':
                        resource_domain = (np.asarray(geology_projection_mask, dtype=bool) &
                                           output_domains(probability_inference_raw, meta)['prediction'])
                        resource_probability = probability_inference_raw
                    elif policy.get('domain') == 'geology_band':
                        # Laterally continuous stratiform band (GemPy layers +
                        # Sheet1 intervals), same as the reference orebody figure.
                        from .geo_modeling.current_geo_mask import ensure_current_geo_mask
                        band, band_info = ensure_current_geo_mask(
                            _area_name, excel_volume['voxel_meta'], area_dir,
                            workbook=(getattr(self, 'split_info', None) or {}).get(
                                'source_drillhole_excel'), external_root=GEO_MASK_ROOT)
                        if band is None:
                            raise ValueError(f'geology band unavailable: {band_info}')
                        band_mask = np.asarray(band, dtype=bool)
                        # Lateral expansion: grow the band horizontally by N cells
                        expansion = int(policy.get('lateral_expansion_cells', 0))
                        if expansion > 0:
                            from scipy.ndimage import binary_dilation
                            struct = np.zeros((1, 2 * expansion + 1, 2 * expansion + 1), dtype=bool)
                            struct[0] = True
                            band_mask = binary_dilation(band_mask, structure=struct, iterations=1)
                        resource_domain = (band_mask &
                                           output_domains(probability_inference_raw, meta)['prediction'])
                        resource_probability = probability_inference_raw
                    if policy.get('thickness_fill') and getattr(self, 'grade_data', None) is not None:
                        from .visual.resource_summary import observed_thickness_fill
                        provisional = resource_domain & (resource_probability >= resource_threshold)
                        fill_fraction = observed_thickness_fill(
                            provisional, meta, self.grade_data['intersections'], _area_name)
                    if policy.get('target_space_fraction') is not None:
                        resource_threshold = occupancy_threshold(
                            resource_probability, resource_domain, float(policy['target_space_fraction']))
                    resource_row, _ = calculate_resource_summary(
                        resource_probability, meta, resource_domain,
                        grade_result.get('predicted_conditional_grade_pct'),
                        area=_area_name, threshold=resource_threshold,
                        density_t_m3=getattr(self, 'ore_density_t_m3', None),
                        fill_fraction=fill_fraction)
                    if policy:
                        resource_row.update(
                            resource_domain_policy=policy.get('domain', 'geology'),
                            target_space_fraction=policy.get('target_space_fraction'),
                            threshold_source=('occupancy_quantile_of_resource_probability'
                                              if policy.get('target_space_fraction') is not None
                                              else 'production_threshold'))
                        print(f"  [{label}] 资源量: domain={resource_row['resource_domain_policy']} "
                              f"P>={resource_threshold:.3f} space={resource_row['body_space_fraction']:.2%} "
                              f"metal={resource_row['contained_metal_t']:,.0f} t")
                    resource_rows.append(resource_row)
                    pd.DataFrame([resource_row]).to_excel(
                        os.path.join(area_dir, 'orebody_resource_summary.xlsx'), index=False)
                    plot_resource_summary([resource_row], os.path.join(area_dir, 'orebody_resource_summary.png'))
                    _record(label, 'orebody_resource_summary.png', 'generated')
                except Exception as exc:
                    _record_exception(label, 'orebody_resource_summary.png', exc)

            # ── 矿化体素红白渲染 (实测坐标, 主门槛0.60) ──
            if probability_inference_raw is None:
                _record(label, 'continuous_probability_products', 'skipped',
                        reason='missing_raw_probability')
                continue

            # ── 体素模型评价图表 (混淆矩阵/ROC/PR/阈值分析/分布) ──
            try:
                from .visual.metrics_viz import (
                    plot_roc_pr_curve, plot_confusion_matrix,
                    plot_prediction_distribution, plot_threshold_analysis)
                tgt_grid = result.get('_target_grid')
                if tgt_grid is not None:
                    # Keep voxel plots identical to the split report: raw
                    # any-overlap target, evidence mask, and production threshold.
                    metric_target = np.asarray(meta.get(
                        'target_raw_any_overlap', tgt_grid))
                    if metric_target.shape != np.asarray(tgt_grid).shape:
                        raise ValueError(
                            'target_raw_any_overlap shape must match target grid')
                    metric_mask, metric_mask_source = build_classification_evaluation_mask(
                        metric_target, voxel_meta=meta, split_name='train')
                    yt_full = metric_target[metric_mask]
                    yp_full = np.asarray(probability_masked)[metric_mask]
                    finite_mask = np.isfinite(yt_full) & np.isfinite(yp_full)
                    yt_full = yt_full[finite_mask]
                    yp_full = yp_full[finite_mask]
                    if len(yt_full) == 0:
                        raise ValueError('no finite voxel evaluation samples')
                    # Keep all samples for reported metrics. Only the curve
                    # rendering may be downsampled for large grids.
                    yt_plot, yp_plot = yt_full, yp_full
                    n_total = len(yt_full)
                    n_plot = n_total
                    if n_plot > 50000:
                        rng = np.random.default_rng(42)
                        idx = rng.choice(n_plot, 50000, replace=False)
                        yt_plot, yp_plot = yt_plot[idx], yp_plot[idx]
                        n_plot = len(yt_plot)
                        print(f"  [{label}] 评价曲线下采样: {n_total} → {n_plot}")
                    from .visual.threshold_reporting import (
                        select_report_threshold, threshold_comparison, voxel_sample_audit)
                    report_threshold, report_threshold_source = select_report_threshold(
                        result, _prod_threshold, REPORT_FROZEN_THRESHOLD)
                    comparison = threshold_comparison(yt_full, yp_full, report_threshold)
                    sample_audit = voxel_sample_audit(
                        metric_target, probability_masked, meta, metric_mask & np.isfinite(metric_target)
                        & np.isfinite(probability_masked))
                    with open(os.path.join(area_dir, 'voxel_sample_audit.json'),
                              'w', encoding='utf-8') as sample_handle:
                        json.dump(sample_audit, sample_handle, ensure_ascii=False, indent=2)
                    pd.DataFrame(sample_audit.get('per_hole', [])).to_csv(
                        os.path.join(area_dir, 'voxel_sample_counts_by_hole.csv'),
                        index=False, encoding='utf-8-sig')
                    with open(os.path.join(area_dir, 'voxel_threshold_comparison.json'),
                              'w', encoding='utf-8') as comparison_handle:
                        json.dump(comparison, comparison_handle, ensure_ascii=False, indent=2)
                    report_metrics = ProspectMetrics(
                        yt_full, yp_full, threshold=report_threshold, mode='binary')
                    curve_auc, curve_ap = plot_roc_pr_curve(
                        yt_plot, yp_plot, save_dir=area_dir, prefix='voxel_',
                        metric_y_true=yt_full, metric_y_pred=yp_full)
                    # No train confusion-matrix figure: the single published
                    # matrix is the held-out one below (train counts stay in JSON).
                    from .visual.sample_population import plot_support_prediction_counts
                    plot_support_prediction_counts(
                        metric_target, probability_masked,
                        np.asarray(meta.get('classification_observation_mask', metric_mask), dtype=bool),
                        np.asarray(meta.get('inference_support_mask', meta.get('valid_mask', metric_mask)), dtype=bool),
                        area_dir, threshold=report_threshold)
                    plot_prediction_distribution(
                        yt_full, yp_full, save_dir=area_dir, prefix='voxel_',
                        frozen_threshold=report_threshold, sample_split='train')
                    plot_threshold_analysis(
                        yt_full, yp_full, frozen_threshold=report_threshold,
                        save_dir=area_dir, prefix='voxel_', sample_split='train')
                    metrics_payload = {
                        'split': 'train',
                        'threshold': report_threshold,
                        'threshold_source': report_threshold_source,
                        'threshold_selection_metric': None,
                        'threshold_selection_value': None,
                        'evaluation_positive_count': int((yt_full == 1).sum()),
                        'evaluation_negative_count': int((yt_full == 0).sum()),
                        'evaluation_mask_count': int(len(yt_full)),
                        'grid_voxel_count': int(np.asarray(metric_target).size),
                        'sample_unit': 'unique_observed_voxel_not_interval_or_borehole',
                        'sample_audit': 'voxel_sample_audit.json',
                        'production_threshold_reference': float(_prod_threshold),
                        'evaluation_mask_semantics': metric_mask_source + '_and_finite',
                        'n_total': int(n_total),
                        'n_plot': int(n_plot),
                        'plot_downsample_seed': 42 if n_plot < n_total else None,
                        'roc_auc': float(report_metrics.auc),
                        'average_precision': float(report_metrics.average_precision),
                        'f1': float(report_metrics.f1),
                        'precision': float(report_metrics.precision),
                        'recall': float(report_metrics.recall),
                        'accuracy': float(report_metrics.accuracy),
                        'confusion_matrix': report_metrics.cm.tolist(),
                        'curve_roc_auc': float(curve_auc),
                        'curve_average_precision': float(curve_ap),
                    }
                    with open(os.path.join(area_dir, 'voxel_metrics.json'),
                              'w', encoding='utf-8') as metrics_handle:
                        json.dump(metrics_payload, metrics_handle,
                                  ensure_ascii=False, indent=2)
                    print(f"  [{label}] 体素评价图已保存 "
                          f"(split=train, n={n_total}, threshold={report_threshold:.2f})")
            except Exception as e:
                _record_exception(label, 'voxel_metrics', e)
                print(f"  [{label}] 体素评价图失败: {e}")

            # ── 独立 validation/test 评价 (上面的 voxel_metrics 仅为训练孔) ──
            try:
                from .visual.metrics_viz import plot_confusion_matrix
                from .visual.threshold_reporting import heldout_split_report
                info = result.get('threshold_info') or {}
                heldout_thresholds = {'production': float(_prod_threshold)}
                if info.get('selection_score') is not None:
                    heldout_thresholds[f"validation_{info.get('selection_metric', 'f1')}"] = float(
                        info['validation_value'])
                if info.get('validation_accuracy_threshold') is not None:
                    heldout_thresholds['validation_accuracy'] = float(
                        info['validation_accuracy_threshold'])
                heldout_reports = {}
                heldout_samples = {}
                for split_name, meta_key, volume_key, target_key in (
                        ('validation', 'val_meta', 'val_prospect_volume_raw', '_val_target_grid'),
                        ('test', 'test_meta', 'test_prospect_volume_raw', '_test_target_grid')):
                    split_meta, split_volume = result.get(meta_key), result.get(volume_key)
                    if split_meta is None or split_volume is None or result.get(target_key) is None:
                        continue
                    split_target = np.asarray(split_meta.get(
                        'target_raw_any_overlap', result[target_key]), dtype=np.float32)
                    split_mask, _ = build_classification_evaluation_mask(
                        split_target, voxel_meta=split_meta, split_name=split_name)
                    split_volume = np.asarray(split_volume, dtype=np.float32)
                    split_mask &= np.isfinite(split_target) & np.isfinite(split_volume)
                    if not split_mask.any():
                        continue
                    y_split, p_split = split_target[split_mask], split_volume[split_mask]
                    heldout_reports[split_name] = heldout_split_report(
                        y_split, p_split, heldout_thresholds, split_name)
                    heldout_samples[split_name] = (y_split, p_split)
                if heldout_reports:
                    # One confusion matrix only: threshold with the best
                    # validation MCC (balanced accuracy breaks ties), drawn on
                    # test.  Choosing by test results would be cherry-picking.
                    selection_split = 'validation' if 'validation' in heldout_reports else 'test'
                    candidates = heldout_reports[selection_split]['thresholds']
                    best_name = max(candidates, key=lambda name: (
                        candidates[name]['mcc'], candidates[name]['balanced_accuracy']))
                    shown_split = 'test' if 'test' in heldout_samples else selection_split
                    figure_policy = ((AREA_VOXEL_CONFIG.get(_area_name) or {})
                                     .get('confusion_matrix_figure') or {})
                    if (figure_policy.get('split') in heldout_samples and
                            figure_policy.get('threshold') in heldout_thresholds):
                        # Area policy: the threshold was selected on this same
                        # split, so the figure is an optimistic in-sample view.
                        shown_split = figure_policy['split']
                        best_name = figure_policy['threshold']
                        selection_split = f'area_policy({shown_split})'
                    y_shown, p_shown = heldout_samples[shown_split]
                    for stale in os.listdir(area_dir):
                        if stale.startswith('voxel_') and stale.endswith('_confusion_matrix.png'):
                            os.remove(os.path.join(area_dir, stale))
                    plot_confusion_matrix(
                        y_shown, p_shown, threshold=heldout_thresholds[best_name],
                        save_dir=area_dir, prefix='voxel_',
                        sample_split=f'{shown_split} | 阈值来源={best_name}')
                    heldout_reports['confusion_matrix_figure'] = {
                        'path': 'voxel_confusion_matrix.png', 'split': shown_split,
                        'threshold_name': best_name,
                        'threshold': heldout_thresholds[best_name],
                        'selected_by': (selection_split if selection_split.startswith('area_policy')
                                        else f'{selection_split}_mcc_then_balanced_accuracy'),
                        'in_sample_threshold': shown_split == 'validation',
                        'metrics': heldout_reports[shown_split]['thresholds'][best_name]}
                    with open(os.path.join(area_dir, 'voxel_metrics_heldout.json'),
                              'w', encoding='utf-8') as handle:
                        json.dump(heldout_reports, handle, ensure_ascii=False, indent=2)
                    figure = heldout_reports['confusion_matrix_figure']
                    print(f"  [{label}] 混淆矩阵: split={figure['split']} "
                          f"{figure['threshold_name']}@{figure['threshold']:.2f} "
                          f"(selected_by={figure['selected_by']})")
                    for split_name, report in heldout_reports.items():
                        if split_name == 'confusion_matrix_figure':
                            continue
                        summary = ' | '.join(
                            f"{name}@{record['threshold']:.2f} acc={record['accuracy']:.3f} "
                            f"bal={record['balanced_accuracy']:.3f} F1={record['f1']:.3f}"
                            for name, record in report['thresholds'].items())
                        print(f"  [{label}] {split_name} n={report['n']} "
                              f"AUC={report['roc_auc'] or float('nan'):.4f} "
                              f"AP={report['average_precision'] or float('nan'):.4f} "
                              f"majority_acc={report['majority_baseline_accuracy']:.3f} | {summary}")
            except Exception as e:
                _record_exception(label, 'voxel_metrics_heldout', e)
                print(f"  [{label}] 独立 split 评价失败: {e}")

            # ── 2D 投影 ──
            try:
                if geology_products is not None:
                    p2d = geology_products['projections']['geology']
                    p2d_stats = compute_prospect_2d_range_stats(
                        p2d, voxel_meta=formal_display_meta, area_label=label,
                        threshold=PRIMARY_ENVELOPE_THRESHOLD,
                        map_source='prospect_2d_voxel_component_constrained_max')
                    p2d_stats.to_csv(os.path.join(area_dir, 'prospect_2d_voxel_range_gte060.csv'),
                                    index=False, encoding='utf-8-sig')
            except Exception as exc:
                _record_exception(label, 'formal_2d_projection_and_exports', exc)

            try:
                zc = meta['z_coords']
                if (probability_inference_raw is not None and
                        probability_inference_raw.ndim == 3 and
                        probability_inference_raw.shape[0] == len(zc)):
                    v_t = mapping_probability
                else:
                    v_t = prospect_binary.squeeze()
                plot_depth_slices(
                    xc, yc, zc, (np.where(geology_projection_mask, v_t, np.nan)
                                 if geology_projection_mask is not None else v_t),
                    n_slices=4, save_dir=(area_dir if geology_projection_mask is not None
                                              else os.path.join(area_dir, 'diagnostics')),
                    z_axis_mode=meta.get('z_axis_mode', 'absolute_elevation'),
                    input_order='DHW')
            except Exception as e:
                _record_exception(label, 'depth_slices', e)
                print(f"  [{label}] 深度切片失败: {e}")

            # ── 导出 ASPNN 全部体素预测数据 ──
            try:
                vol = prospect_binary.squeeze()
                xc = meta['x_coords']
                yc = meta['y_coords']
                zc = meta['z_coords']
                nz, ny, nx = vol.shape
                # 导出全部体素 (不设阈值截断)
                zz, yy, xx = np.meshgrid(
                    np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
                depth_coords = _get_depth_coords_from_meta(meta, nz)
                export_df = pd.DataFrame({
                    'x': xc[np.clip(xx.flatten(), 0, len(xc)-1)],
                    'y': yc[np.clip(yy.flatten(), 0, len(yc)-1)],
                    'z': zc[np.clip(zz.flatten(), 0, len(zc)-1)],
                    'z_absolute': zc[np.clip(zz.flatten(), 0, len(zc)-1)],
                    'depth_from_reference': depth_coords[np.clip(zz.flatten(), 0, len(depth_coords)-1)],
                    'reference_elevation': meta.get('reference_elevation', np.nan),
                    'z_axis_mode': meta.get('z_axis_mode', ''),
                    'probability_binary': vol.flatten(),
                    'asppn_prob': vol.flatten(),  # legacy binary alias
                    'probability_threshold': float(result.get(
                        'threshold', MINERALIZATION_DECISION_THRESHOLD)),
                    'threshold_source': result.get('threshold_source', 'legacy_fixed_0.2'),
                    'map_source': 'raw_unanchored',
                })
                # v0.9.5: 附加原始连续概率
                if probability_inference_raw is not None:
                    _raw_flat = np.asarray(probability_inference_raw).squeeze()
                    if _raw_flat.ndim == 3 and _raw_flat.size == len(export_df):
                        export_df['probability_raw'] = _raw_flat.flatten()
                        export_df['asppn_prob_raw'] = _raw_flat.flatten()
                artifact = result.get('voxel_semantic_artifact')
                if artifact is None:
                    artifact = build_voxel_semantic_artifact(result)
                redox_train = ((result.get('redox_result') or {}).get(
                    'predictions_by_split') or {}).get('train')
                if redox_train and redox_train.get('supported'):
                    redox_class = np.asarray(
                        redox_train['predicted_class'], dtype=np.uint8).copy()
                    redox_class[~artifact['valid_mask']] = 255
                    export_df['rock_chemical_type_code'] = redox_class.flatten()
                    export_df['rock_chemical_confidence'] = np.where(
                        artifact['valid_mask'], redox_train['confidence'], np.nan).flatten()
                    export_df['redox_signed_score'] = np.where(
                        artifact['valid_mask'], redox_train['signed_score'], np.nan).flatten()
                export_df['valid_mask'] = artifact['valid_mask'].flatten().astype(np.uint8)
                export_df['lith_evidence_mask'] = artifact[
                    'lith_evidence_mask'].flatten().astype(np.uint8)
                export_df['voxel_semantic_code'] = artifact[
                    'voxel_semantic_code'].flatten().astype(np.uint8)
                export_df['predicted_dominant_lithology'] = artifact[
                    'predicted_dominant_lithology'].flatten().astype(np.int8)
                export_df['lithology_confidence'] = artifact[
                    'lithology_confidence'].flatten()
                export_df['lithology_margin'] = artifact[
                    'lithology_margin'].flatten()
                grade_result = result.get('grade_result') or {}
                if grade_result:
                    export_df['grade_scope'] = grade_result.get(
                        'grade_scope', 'area_mixed_observed_orebodies')
                    export_df['grade_authoritative_for_single_orebody'] = bool(
                        grade_result.get('authoritative_for_single_orebody', False))
                if grade_result.get('supported'):
                    grade_export_support = grade_result.get('grade_valid_mask')
                    if grade_export_support is None:
                        grade_export_support = (meta.get('grade') or {}).get(
                            'grade_observed_mask')
                    if grade_export_support is not None:
                        grade_export_support = np.asarray(
                            grade_export_support, dtype=bool)
                        if grade_export_support.shape != vol.shape:
                            raise ValueError(
                                'grade support mask shape mismatch during export')
                    for field in (
                        'conditional_grade_pct', 'grade_std_pct',
                        'grade_ci95_low_pct', 'grade_ci95_high_pct',
                        'expected_grade_pct', 'grade_prior_support',
                        'grade_prior_distance_m', 'predicted_conditional_grade_pct',
                        'predicted_grade_std_pct', 'predicted_grade_ci95_low_pct',
                        'predicted_grade_ci95_high_pct', 'predicted_expected_grade_pct',
                        'grade_prediction_valid_mask', 'grade_prediction_extrapolated_mask'):
                        if field not in grade_result:
                            continue
                        values = np.asarray(grade_result[field]).squeeze()
                        if values.shape == vol.shape:
                            if (grade_export_support is not None and
                                    not field.startswith('predicted_') and
                                    field not in ('grade_prior_support', 'grade_prior_distance_m',
                                                  'grade_prediction_valid_mask', 'grade_prediction_extrapolated_mask')):
                                values = np.where(
                                    grade_export_support, values, np.nan)
                            export_df[field] = values.flatten()
                    grade_values = export_df.get('conditional_grade_pct')
                    if grade_values is not None:
                        export_df['grade_class'] = np.where(
                            grade_values.isna(), 'unknown',
                            np.where(grade_values >= 0.01, 'high', 'low'))
                    # 使用更宽松的 valid_mask 策略
                    # Formal envelopes always use the canonical model domain.
                    envelopes = result.get('probability_envelopes') or build_probability_envelopes(
                        probability_inference_raw, meta,
                        support_mask=(meta.get('grade') or {}).get('grade_observed_mask'),
                        valid_mask=meta.get('valid_mask'))
                    result['probability_envelopes'] = envelopes
                    for threshold, payload in envelopes['components'].items():
                        suffix = f'{int(round(threshold * 100)):03d}'
                        export_df[f'envelope_gte_{suffix}'] = payload['mask'].flatten().astype(np.uint8)
                        export_df[f'component_id_{suffix}'] = payload['labels'].flatten()
                csv_path = os.path.join(area_dir, 'asppn_predictions.csv')
                export_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                n_total = len(export_df)
                print(f"  [{label}] ASPNN全部体素预测数据: {csv_path} ({n_total} voxels, 无阈值截断)")
            except Exception as e:
                _record_exception(label, 'asppn_predictions_csv', e)
                print(f"  [{label}] ASPNN数据导出失败: {e}")

            # ── ASPNN 预测矿体整体范围 + 垂向深度间断 ──
            try:
                range_df, gap_df = extract_asppn_orebody_range_and_depth_gaps(
                    prospect_volume=None,
                    voxel_meta=formal_display_meta,
                    area_label=label,
                    raw_volume=probability_inference_raw,
                    threshold=PRIMARY_ENVELOPE_THRESHOLD,
                    min_ore_voxels_per_slice=1,
                    min_gap_slices=1)
                range_path = os.path.join(area_dir, 'asppn_orebody_range.csv')
                gap_path = os.path.join(area_dir, 'asppn_orebody_depth_gaps.csv')
                range_df.to_csv(range_path, index=False, encoding='utf-8-sig')
                gap_df.to_csv(gap_path, index=False, encoding='utf-8-sig')
                n_gaps = int(range_df['n_depth_gaps'].iloc[0]) if len(range_df) else 0
                print(f"  [{label}] ASPNN矿体范围: {range_path}")
                print(f"  [{label}] ASPNN深度间断: {gap_path} ({n_gaps} 个间断)")
            except Exception as e:
                _record_exception(label, 'orebody_range_and_depth_gaps', e)
                print(f"  [{label}] ASPNN矿体范围导出失败: {e}")

            # ── 矿体高值体素 GNNWR 分析 (需提供 tabular_model) ──
            if tabular_model is not None and geo is not None:
                ore_dir = os.path.join(area_dir, 'ore_body')
                try:
                    self.generate_ore_body_figures(
                        result, tabular_model, self.feature_columns,
                        save_dir=ore_dir, high_threshold=PRIMARY_ENVELOPE_THRESHOLD,
                        area_key=_area_name,
                        status_callback=lambda entry: visualization_status.append(entry))
                except Exception as e:
                    _record_exception(label, 'orebody_gnnwr', e, ore_dir)
                    print(f"  [{label}] 矿体GNNWR分析失败: {e}")

            # ── v0.7.0: 矿体/岩体三维可视化 ──
            if train_df is not None and 'hole_id' in train_df.columns:
                orebody_dir = os.path.join(area_dir, 'orebody_3d')
                os.makedirs(orebody_dir, exist_ok=True)

                # 提取该矿区的 collar 和 intervals (v0.9.3: 类型兼容 int/float/str)
                if 'mining_area' in train_df.columns and _area_name != 'all':
                    _ma_col = train_df['mining_area']
                    # 尝试多种类型匹配
                    area_mask = (
                        (_ma_col == _area_name) |
                        (_ma_col == str(_area_name)) |
                        (_ma_col == float(_area_name))
                    )
                    area_df = train_df[area_mask].copy()
                    if len(area_df) == 0:
                        area_df = train_df
                else:
                    area_df = train_df

                # 构建钻孔口信息
                collar_cols = {'hole_id': 'hole_id', 'x': 'x', 'y': 'y'}
                elevation_col = 'elevation' if 'elevation' in area_df.columns else None
                z_top_col = 'z_top' if 'z_top' in area_df.columns else None
                has_z_bottom = 'z_bottom' in area_df.columns
                has_total_depth = 'total_depth' in area_df.columns

                collar_rows = []
                for hid in area_df['hole_id'].unique():
                    hole_data = area_df[area_df['hole_id'] == hid].iloc[0]
                    row = {'hole_id': hid, 'x': hole_data['x'], 'y': hole_data['y']}
                    if elevation_col:
                        row['elevation'] = hole_data[elevation_col]
                        row['z_top'] = hole_data[elevation_col]
                    elif z_top_col:
                        row['elevation'] = hole_data[z_top_col]
                        row['z_top'] = hole_data[z_top_col]
                    else:
                        z_col = self.spatial_columns[2] if len(self.spatial_columns) >= 3 else 'z'
                        if z_col in hole_data:
                            row['elevation'] = hole_data[z_col]
                            row['z_top'] = hole_data[z_col]
                        else:
                            row['elevation'] = 0.0
                            row['z_top'] = 0.0
                    if has_z_bottom:
                        row['z_bottom'] = hole_data['z_bottom']
                    elif has_total_depth:
                        row['total_depth'] = hole_data['total_depth']
                    collar_rows.append(row)
                area_collar = pd.DataFrame(collar_rows)

                # 构建 intervals (depth_from/depth_to 优先, 多种列名兼容)
                area_intervals = None
                for (_f, _t) in [('depth_from', 'depth_to'),
                                 ('seg_from', 'seg_to'),
                                 ('from_m', 'to_m')]:
                    if _f in area_df.columns and _t in area_df.columns:
                        area_intervals = area_df[['hole_id', _f, _t]].copy()
                        if _f != 'depth_from':
                            area_intervals = area_intervals.rename(
                                columns={_f: 'depth_from', _t: 'depth_to'})
                        break
                if area_intervals is not None:
                    for col_src, col_dst in [('lithology', 'lithology'),
                                              ('grain_size', 'lithology'),
                                              ('rock_type', 'lithology')]:
                        if col_src in area_df.columns:
                            area_intervals['lithology'] = area_df[col_src].values
                            break
                    if 'mineralized' in area_df.columns:
                        area_intervals['mineralized'] = area_df['mineralized'].values
                    elif 'target' in area_df.columns:
                        area_intervals['mineralized'] = area_df['target'].values

                print(f"  [{label}] 矿体3D: {len(area_collar)} 口钻孔, "
                      f"{len(area_intervals) if area_intervals is not None else 0} 段")

                if area_intervals is None:
                    print(f"  [{label}] 无可用段数据 (缺 depth_from/to), 跳过矿体3D")
                else:
                    try:
                        # 图1: 钻孔岩性 + 实测矿化段
                        plot_3d_drillhole_with_orebody(
                            collar=area_collar, intervals=area_intervals,
                            category_col='lithology',
                            save_path=os.path.join(orebody_dir, 'drillhole_orebody_3d.png'),
                            figsize=(16, 12), dpi=150,
                            title=f'{label} 钻孔岩性分段 + 实测矿化段')
                    except Exception as e:
                        _record_exception(label, 'drillhole_orebody_3d', e)
                        print(f"  [{label}] 钻孔+矿体图失败: {e}")

                    # ── 实测矿化段点云 ──
                    _ore_pts, _ore_vals = None, None
                    _ore_int = area_intervals
                    if 'mineralized' in _ore_int.columns:
                        _ore_int = _ore_int[_ore_int['mineralized'] > 0]
                    if len(_ore_int) > 0:
                        _ore_pts_list = []
                        for _, seg in _ore_int.iterrows():
                            h_match = area_collar[area_collar['hole_id'] == seg['hole_id']]
                            if len(h_match) == 0:
                                continue
                            h = h_match.iloc[0]
                            z_top = h.get('elevation', h.get('z_top', 0))
                            d_mid = (seg.get('depth_from', 0) + seg.get('depth_to', 0)) / 2.0
                            _ore_pts_list.append([h['x'], h['y'], z_top - d_mid])
                        if _ore_pts_list:
                            _ore_pts = np.array(_ore_pts_list)
                            _ore_vals = np.ones(len(_ore_pts))

                    if _ore_pts is not None and len(_ore_pts) >= 1:
                        try:
                            plot_orebody_pointcloud_3d(
                                sample_points=_ore_pts, sample_values=_ore_vals,
                                prob_threshold=0.0,
                                save_path=os.path.join(orebody_dir, 'ore_pointcloud_truth.png'),
                                figsize=(16, 12), dpi=150,
                                title=f'{label} 矿体三维点云 — 实测 (n={len(_ore_pts)})')
                        except Exception as e:
                            _record_exception(label, 'ore_pointcloud_truth', e)
                            print(f"  [{label}] 实测矿体点云失败: {e}")
                    else:
                        print(f"  [{label}] 无实测矿化段, 跳过实测矿体点云")

                    # v0.9.4: 拆分 try/except — 两张图独立报错
                    #   v0.9.5: 使用连续原始概率体替代二值体,
                    #   prob_threshold=0.15 确保所有含矿孔附近的弱信号也被显示
                    try:
                        plot_orebody_pointcloud_3d(
                            asppn_volume=probability_inference_raw, voxel_meta=meta,
                            prob_threshold=0.15,
                            save_path=os.path.join(orebody_dir, 'ore_pointcloud_3d.png'),
                            figsize=(16, 12), dpi=150,
                            title=f'{label} 矿体三维点云 — ASPNN连续概率 (p≥0.15)')
                    except Exception as e:
                        _record_exception(label, 'ore_pointcloud_3d', e)
                        print(f"  [{label}] ASPNN矿体点云(3D散点)失败: {e}")
                    try:
                        from ACAWLR.visual.orebody_3d_viz import plot_orebody_pointcloud_box
                        plot_orebody_pointcloud_box(
                            probability_inference_raw, voxel_meta=meta,
                            threshold=PRIMARY_ENVELOPE_THRESHOLD,
                            save_path=os.path.join(orebody_dir, 'ore_pointcloud_box.png'),
                            title=f'{label} 矿体 3D 箱型图 (ASPNN P≥0.60)')
                    except Exception as e:
                        _record_exception(label, 'ore_pointcloud_box', e)
                        print(f"  [{label}] ASPNN矿体点云(箱型图)失败: {e}")

                    try:
                        plot_lithology_pointcloud_3d(
                            collar=area_collar, intervals=area_intervals,
                            sample_interval=2.0,
                            save_path=os.path.join(orebody_dir, 'lithology_pointcloud_3d.png'),
                            figsize=(16, 12), dpi=150,
                            title=f'{label} 岩体三维点云 — 按岩性着色')
                    except Exception as e:
                        _record_exception(label, 'lithology_pointcloud_3d', e)
                        print(f"  [{label}] 岩体点云图失败: {e}")
            else:
                print(f"  [{label}] train_df 无 hole_id 列, 跳过矿体3D可视化")

            expected_outputs = [
                'probability_grade_3d.png',
                'probability_grade_3d_predicted.png', 'probability_grade_3d_observed.png',
                'voxel_red_white_3d.png',
                'voxel_roc_pr_curve.png', 'voxel_confusion_matrix.png',
                        'voxel_prediction_distribution.png', 'voxel_threshold_analysis.png',
                        'voxel_metrics.json',

                'prospect_2d_voxel_component_constrained_max.png',




                'prospect_2d_voxel_range_gte060.csv',

                'asppn_predictions.csv',
                'asppn_orebody_range.csv', 'asppn_orebody_depth_gaps.csv',
                'orebody_3d/drillhole_orebody_3d.png',
                'orebody_3d/ore_pointcloud_truth.png',
                'orebody_3d/ore_pointcloud_3d.png',
                'orebody_3d/ore_pointcloud_box.png',
                'orebody_3d/lithology_pointcloud_3d.png',
            ]
            recorded = {(item['label'], item['output']) for item in visualization_status}
            for output in expected_outputs:
                path = os.path.join(area_dir, output)
                if (label, output) in recorded:
                    continue
                if os.path.exists(path):
                    _record(label, output, 'success', path=path)
                elif output.startswith('probability_grade') and not grade_result.get('supported'):
                    _record(label, output, 'skipped', path=path,
                            reason='grade_head_not_supported')
                elif output == 'voxel_red_white_3d.png' and geology_products is None:
                    _record(label, output, 'skipped', path=path,
                            reason='missing_geology_no_raw_main_map_fallback')
                elif output.startswith('voxel_') and result.get('_target_grid') is None:
                    _record(label, output, 'skipped', path=path,
                            reason='target_grid_missing')
                elif output.startswith('orebody_3d/') and (
                        train_df is None or 'hole_id' not in train_df.columns):
                    _record(label, output, 'skipped', path=path,
                            reason='drillhole_dataframe_missing')
                else:
                    _record(label, output, 'failed', path=path,
                            reason='task_did_not_produce_output')

            recorded_paths = {os.path.abspath(item['path']) for item in visualization_status if item.get('path')
                              if item.get('label') == label}
            for root, _, filenames in os.walk(area_dir):
                for filename in filenames:
                    artifact_path = os.path.join(root, filename)
                    if os.path.abspath(artifact_path) in recorded_paths:
                        continue
                    _record(label, os.path.relpath(artifact_path, area_dir),
                            'success', path=artifact_path)

        if resource_rows:
            from .visual.resource_summary import plot_resource_summary
            pd.DataFrame(resource_rows).to_excel(os.path.join(save_dir, 'orebody_resource_summary.xlsx'), index=False)
            plot_resource_summary(resource_rows, os.path.join(save_dir, 'orebody_resource_summary.png'))
        surface_grade_data = (getattr(self, 'split_info', None) or {}).get('grade_data')
        if surface_grade_data is not None:
            try:
                from .orebody_resources import export_surface_resources
                export_surface_resources(surface_grade_data, save_dir,
                                         getattr(self, 'ore_density_t_m3', ORE_DENSITY_T_M3))
                _record('__run__', 'orebody_surface_resources.png', 'generated')
            except Exception as exc:
                _record_exception('__run__', 'orebody_surface_resources.png', exc)
        print(f"\n  体素可视化已保存: {save_dir}/")
        self._visualization_status = visualization_status
        manifest_paths = [
            os.path.join(save_dir, 'visualization_status.json'),
            os.path.join(save_dir, 'visualization_manifest.json'),
        ]
        for manifest_path in manifest_paths:
            try:
                with open(manifest_path, 'w', encoding='utf-8') as handle:
                    json.dump(visualization_status, handle, ensure_ascii=False,
                              indent=2, default=str)
            except Exception as e:
                _record('__run__', 'visualization_manifest_write', 'failed',
                        path=manifest_path, exc=e)
                print(f"  可视化状态清单写入失败: {e}")
        self._visualization_status = visualization_status
        return save_dir


    def generate_ore_body_figures(self, area_result, tabular_model,
                                   feature_names, save_dir='./figures_ore_body',
                                   high_threshold=0.5, area_key=None,
                                   status_callback=None):
        """
        矿体高值体素 GNNWR 全部分析图表 (重用现有 viz 模块)。

        流程:
          1. 从 ASPNN 前景体选取高值体素 (>threshold)
          2. 提取特征 → GNNWR 精化预测
          3. 计算 Shapley 值 (调用 compute_acawlr_shapley_fast)
          4. 阈值-性能分析 (调用 plot_threshold_analysis)
          5. Shapley 瀑布图 + 摘要图 + 空间分布 (调用 shapley_viz)
          6. GNNWR 精化前景图 + 精化潜势厚度图 (路径4 后处理)

        参数:
          area_result: dict {prospect_volume, geo_features, voxel_meta, metrics}
          tabular_model: ACAWLR_Tabular (含 spatial_weight_net)
          feature_names: list of str
          save_dir: str
          high_threshold: float 高值体素筛选阈值
        """
        from .visual.shapley_viz import (
            compute_acawlr_shapley_fast, plot_shapley_waterfall,
            plot_shapley_summary, plot_shapley_spatial, ShapleyExplainer)
        from .visual.metrics_viz import plot_threshold_analysis
        from .visual.prospect_mapper import plot_2d_prospect_slice

        os.makedirs(save_dir, exist_ok=True)

        def _ore_record(output, status, reason=None, exc=None):
            entry = {'label': str(area_key or 'ore_body'), 'output': str(output),
                     'status': str(status)}
            if reason is not None:
                entry['reason'] = str(reason)
            if exc is not None:
                entry['exception'] = type(exc).__name__
                entry['reason'] = str(exc)
            ore_status.append(entry)
            if status_callback is not None:
                status_callback(entry)
            return entry

        ore_status = []
        geo = area_result.get('geo_features')
        meta = area_result.get('voxel_meta')
        if meta is not None and meta.get('channel_order_version') != CHANNEL_ORDER_VERSION:
            print("  [ore_body][WARN] 体素通道顺序元数据缺失/过旧, 建议重训 ASPNN 后再做矿体精化")
        if meta is None or geo is None:
            _ore_record('ore_body_analysis', 'skipped', 'missing_geo_features_or_voxel_meta')
            print("  [ore_body] 缺少 geo_features 或 voxel_meta, 跳过矿体分析")
            return None

        # ── Step 1: 选取高值体素 ──
        volume, volume_source = _select_refinement_volume(area_result)
        if volume is None:
            _ore_record('ore_body_analysis', 'skipped', 'probability_volume_missing')
            print("  [ore_body] 缺少概率体, 跳过矿体分析")
            return None
        refinement_mask = np.asarray(
            meta.get('valid_mask', np.ones_like(volume)), dtype=bool).copy()
        display_policy = (AREA_VOXEL_CONFIG.get(area_key) or {}).get('display_source_support')
        if display_policy and getattr(self, 'grade_data', None) is not None:
            from .geo_modeling.display_support import expand_source_display_support
            refinement_mask, display_audit = expand_source_display_support(
                refinement_mask, meta, self.grade_data, area=int(area_key), **display_policy)
            area_result['display_source_support_audit'] = display_audit
        inference_domain = meta.get('inference_domain_mask')
        if inference_domain is not None:
            refinement_mask &= np.asarray(inference_domain, dtype=bool)
        padding = meta.get('padding_mask')
        if padding is not None:
            refinement_mask &= ~np.asarray(padding, dtype=bool)
        high_mask, high_indices, high_probs, n_high = \
            select_high_value_voxels(
                volume, high_threshold, valid_mask=refinement_mask)
        print(f'  [ore_body] 高值体来源: {volume_source}')
        if n_high < 5:
            _ore_record('ore_body_analysis', 'skipped', 'fewer_than_five_high_value_voxels')
            print(f"  [ore_body] 高值体素不足 ({n_high}<5), 跳过矿体分析")
            return None

        # ── Step 2: 提取特征 + 厚度 + GNNWR 精化预测 ──
        X_high, spatial_high, thick_vals = extract_high_voxel_features(
            geo, high_indices, meta, include_thickness=True)
        # 维度对齐: 优先按 voxel_meta['name_to_idx'] 与训练特征名对齐，避免通道顺序变更后错位。
        n_tab_feat = getattr(tabular_model, 'n_features', X_high.shape[1])
        feature_names_model = [str(f) for f in list(feature_names)[:n_tab_feat]] if feature_names is not None else []
        n2i = meta.get('name_to_idx', {})
        X_high_aligned = np.zeros((X_high.shape[0], n_tab_feat), dtype=np.float32)
        missing_cols = []
        if feature_names_model:
            for ci, col in enumerate(feature_names_model):
                idx = n2i.get(col)
                if idx is not None and idx < X_high.shape[1]:
                    X_high_aligned[:, ci] = X_high[:, idx]
                else:
                    missing_cols.append(col)
            if missing_cols:
                print(f"  [ore_body][WARN] 缺失 {len(missing_cols)} 个体素特征列, 已填0: {missing_cols[:5]}")
        else:
            X_high_aligned[:, :min(n_tab_feat, X_high.shape[1])] = X_high[:, :min(n_tab_feat, X_high.shape[1])]

        aniso_high = None
        aspnn_high = None
        if hasattr(tabular_model, 'geo_attention_gate'):
            try:
                bridge = self.get_bridge()
                if bridge is not None:
                    sample_key = area_key
                    if sample_key is None:
                        sample_key = area_result.get('area_key') or area_result.get('area')
                    aniso_dict = bridge.sample_aniso_at_points(spatial_high, sample_key)
                    aniso_high = np.column_stack([aniso_dict[k] for k in sorted(aniso_dict.keys())])
                    aspnn_high = bridge.sample_prospect_at_points(spatial_high, sample_key).reshape(-1, 1)
            except Exception as e:
                _ore_record('ore_bridge_features', 'failed', exc=e)
                print(f"  [ore_body][WARN] ASPNN增强特征采样失败, 回退零特征: {e}")
        gnnwr_preds, fw, biases = run_gnnwr_on_high_voxels(
            tabular_model, X_high_aligned, spatial_high, self.device,
            aniso_high=aniso_high, aspnn_prospect_high=aspnn_high)
        print(f"  [ore_body] GNNWR预测: mean={gnnwr_preds.mean():.4f} "
              f"max={gnnwr_preds.max():.4f}  n={n_high}")
        if thick_vals is not None and thick_vals.sum() > 0:
            thick_corr = float(np.corrcoef(gnnwr_preds, thick_vals)[0, 1])
            print(f"  [ore_body] GNNWR-厚度相关性: {thick_corr:.3f} "
                  f"(厚度mean={thick_vals.mean():.3f} max={thick_vals.max():.3f})")

        # ── Step 3: 阈值-性能分析 (全区域 ASPNN 预测 vs target) ──
        print("\n  [ore_body] 阈值-性能分析...")
        # 从 predict_grid 回溯 target (训练时保存在 result 中)
        tgt_grid = area_result.get('_target_grid')
        if tgt_grid is not None:
            try:
                tgt_flat = np.asarray(tgt_grid).flatten()
                vol_flat = volume.flatten()
                plot_threshold_analysis(
                    tgt_flat, vol_flat, frozen_threshold=float(
                        area_result.get('threshold', high_threshold)),
                    save_dir=save_dir, prefix='ore_')
            except Exception as e:
                _ore_record('ore_threshold_analysis', 'failed', exc=e)
                print(f"  [ore_body] 阈值分析失败: {e}")

        # ── Step 4: 计算矿体 Shapley 值 (复用 Step 2 已对齐的 X_high_aligned) ──
        print("\n  [ore_body] 计算矿体 GNNWR Shapley 值...")
        X_shap = X_high_aligned
        fn_shap = _resolve_shap_feature_names(feature_names, n_tab_feat)
        print(f"  [ore_body] Shapley输入: X={X_shap.shape}, spatial={spatial_high.shape}, "
              f"features={len(fn_shap)}")

        shap_values, base_values, fnames_out = compute_acawlr_shapley_fast(
            tabular_model, X_shap, spatial_high, feature_names=fn_shap)

        # 构造 ShapleyExplainer
        ore_explainer = ShapleyExplainer(model_type='acawlr_fast')
        ore_explainer.shap_values = shap_values
        ore_explainer.base_values = base_values
        ore_explainer.feature_names = list(fnames_out)
        ore_explainer.X = X_shap
        ore_explainer.spatial = spatial_high

        # Screening probabilities are not binary ground truth.  Use the real
        # target grid when available; otherwise keep this an unlabeled cohort.
        high_y_true = _targets_at_voxel_indices(
            tgt_grid, high_indices, expected_shape=high_mask.shape,
            expected_count=n_high)
        try:
            plot_shapley_summary(ore_explainer, save_dir=save_dir, prefix='ore_',
                                y_true=high_y_true)
            _ore_record('ore_shapley_summary', 'success')
        except Exception as e:
            _ore_record('ore_shapley_summary', 'failed', exc=e)
            print(f"  [ore_body] Shapley摘要失败: {e}")

        # 5b. 瀑布图 (top-3 GNNWR 预测最高的体素)
        top_indices = np.argsort(-gnnwr_preds)[:min(3, n_high)]
        for rank, vi in enumerate(top_indices):
            try:
                plot_shapley_waterfall(
                    ore_explainer, sample_idx=vi,
                    save_dir=save_dir, prefix=f'ore_top{rank+1}_')
            except Exception as e:
                _ore_record(f'ore_shapley_waterfall_{rank + 1}', 'failed', exc=e)
                print(f"  [ore_body] 瀑布图#{vi}失败: {e}")

        # 5c. Shapley 空间分布 (top-3 重要特征)
        importance = np.abs(shap_values).mean(axis=0)
        display_order = np.argsort(-importance)[:min(3, len(fnames_out))]
        for feat_idx in display_order:
            try:
                plot_shapley_spatial(
                    ore_explainer, spatial_high, feature_idx=feat_idx,
                    save_dir=save_dir, prefix='ore_')
            except Exception as e:
                _ore_record(f'ore_shapley_spatial_{feat_idx}', 'failed', exc=e)
                print(f"  [ore_body] Shapley空间分布 feat={feat_idx} 失败: {e}")

        # ── Step 5d: 岩性段厚度对矿体的 Shapley 归因 (v0.9.2) ──
        # 主 GNNWR 输入不含分岩性厚度通道, 这里用辅助岭回归量化各岩性段厚度
        # (thick_mudstone/siltstone/sandstone, 体素厚度场) 对矿体概率的边际贡献。
        try:
            from .visual.shapley_viz import plot_lith_thickness_shapley
            _lith_keys = ['mudstone', 'siltstone', 'sandstone']
            _n2i = meta.get('name_to_idx', {})
            _lith_idx = [_n2i[f'thick_{lk}'] for lk in _lith_keys
                         if f'thick_{lk}' in _n2i]
            if len(_lith_idx) == 3 and X_high.shape[1] > max(_lith_idx):
                _thick_lith = X_high[:, _lith_idx]  # (n_high, 3)
                _thick_arr = np.asarray(_thick_lith, dtype=np.float64)
                _prob_arr = np.asarray(gnnwr_preds, dtype=np.float64).reshape(-1)
                _spatial_arr = np.asarray(spatial_high, dtype=np.float64)
                _finite_rows = (np.isfinite(_thick_arr).all(axis=1) &
                                np.isfinite(_prob_arr) &
                                np.isfinite(_spatial_arr[:, :2]).all(axis=1))
                if (_finite_rows.sum() >= 2 and
                        np.unique(_prob_arr[_finite_rows]).size >= 2):
                    plot_lith_thickness_shapley(
                        _thick_arr[_finite_rows], _prob_arr[_finite_rows],
                        _spatial_arr[_finite_rows, :2],
                        [f'thick_{lk}' for lk in _lith_keys],
                        save_dir=save_dir, prefix='ore_')
                else:
                    print('  [ore_body] 厚度归因有效样本不足或预测无变化, 跳过')
            else:
                print("  [ore_body] 缺少 thick_{mudstone,siltstone,sandstone} 通道, "
                      "跳过岩性厚度归因")
        except Exception as e:
            _ore_record('ore_lith_thickness_shapley', 'failed', exc=e)
            print(f"  [ore_body] 岩性段厚度 Shapley 归因失败: {e}")

        # ── Step 6: 矿体前景图 (仅高值体素 GNNWR 预测, XY投影) ──
        print("\n  [ore_body] 矿体前景图 + GNNWR 精化潜势厚度图...")
        try:
            # 将高值体素 GNNWR 预测投影到 2D 网格
            x_vals = spatial_high[:, 0]
            y_vals = spatial_high[:, 1]
            dx = meta.get('spacing', (50, 50, 10))[0]
            dy = meta.get('spacing', (50, 50, 10))[1]
            x_min, x_max = x_vals.min(), x_vals.max()
            y_min, y_max = y_vals.min(), y_vals.max()
            nx = max(40, min(200, int(np.ceil((x_max - x_min) / dx))))
            ny = max(40, min(200, int(np.ceil((y_max - y_min) / dy))))

            # 前景: 每列 (x,y) 取 GNNWR 预测最大值
            prospect_2d = np.zeros((ny, nx), dtype=np.float32)
            thick_2d = np.zeros((ny, nx), dtype=np.float64)
            redox_2d = np.zeros((ny, nx), dtype=np.float32)  # 路径4 氧化还原掩膜
            dz = meta.get('spacing', (50, 50, 10))[2]

            # v0.9.2 修复: 提取每个高值体素的 redox_index (氧化还原), 用于路径4
            # 氧化/还原类型掩膜分割。redox_index 为 core 通道, 索引取自 voxel_meta。
            redox_idx = meta.get('name_to_idx', {}).get('redox_index')
            has_redox = redox_idx is not None and geo is not None
            redox_high = None
            if has_redox:
                gf = np.asarray(geo)
                if gf.ndim == 3:
                    gf = gf[np.newaxis]
                if redox_idx < gf.shape[0]:
                    _z = np.clip(high_indices[:, 0], 0, gf.shape[1] - 1)
                    _y = np.clip(high_indices[:, 1], 0, gf.shape[2] - 1)
                    _x = np.clip(high_indices[:, 2], 0, gf.shape[3] - 1)
                    redox_high = gf[redox_idx, _z, _y, _x].astype(np.float32)
                else:
                    has_redox = False

            for i in range(n_high):
                ix = int((x_vals[i] - x_min) / (x_max - x_min + 1e-8) * (nx - 1))
                iy = int((y_vals[i] - y_min) / (y_max - y_min + 1e-8) * (ny - 1))
                ix = max(0, min(nx - 1, ix))
                iy = max(0, min(ny - 1, iy))
                # 取该 (x,y) 列概率最高的体素, 同步记录其 redox (供氧化/还原分割)
                if gnnwr_preds[i] > prospect_2d[iy, ix]:
                    prospect_2d[iy, ix] = gnnwr_preds[i]
                    if has_redox and redox_high is not None:
                        redox_2d[iy, ix] = redox_high[i]
                thick_2d[iy, ix] += dz * gnnwr_preds[i]

            gx = np.linspace(x_min, x_max, nx)
            gy = np.linspace(y_min, y_max, ny)

            # ── GNNWR 精化前景图 (路径4) ──
            plot_2d_prospect_slice(
                gx, gy, prospect_2d, train_points=None,
                title=f'GNNWR 精化前景 (路径4 后处理, n={n_high})\n[高值体素 GNNWR 预测概率]',
                save_path=os.path.join(save_dir, 'path4_gnnwr_prospect.png'),
                figsize=(12, 10))

            # ── GNNWR 精化潜势厚度图 (路径4: Σ dz × gnnwr_pred) ──
            plot_2d_prospect_slice(
                gx, gy, thick_2d, train_points=None,
                value_kind='potential_thickness_m',
                title=f'GNNWR 精化潜势厚度 (路径4 后处理, n={n_high})\n[Σ(dz × GNNWR概率), 非物理厚度]',
                save_path=os.path.join(save_dir, 'path4_gnnwr_equivalent_potential.png'),
                figsize=(12, 10))

            # ── v0.9.2 修复: 路径4 氧化/还原类型前景图 ──
            # 旧版路径4 只画纯概率色块, 丢弃了 ASPNN/数据的 redox 信息, 导致无氧化类型岩性。
            # 现按 redox_index 符号分割: redox>0 氧化, redox<=0 还原 (与
            # lithology_mapper.render_conserved_thickness_maps 约定一致)。
            if has_redox:
                active = prospect_2d > 0
                ox_2d = np.where(active & (redox_2d > 0), prospect_2d, 0.0).astype(np.float32)
                rd_2d = np.where(active & (redox_2d <= 0), prospect_2d, 0.0).astype(np.float32)
                n_ox = int((ox_2d > 0).sum())
                n_rd = int((rd_2d > 0).sum())
                plot_2d_prospect_slice(
                    gx, gy, ox_2d, train_points=None,
                    title=f'GNNWR 精化前景 - 氧化类型 (路径4, redox>0)\n[氧化带高值体素, n_cell={n_ox}]',
                    save_path=os.path.join(save_dir, 'ore_prospectivity_gnnwr_oxidized.png'),
                    figsize=(12, 10))
                plot_2d_prospect_slice(
                    gx, gy, rd_2d, train_points=None,
                    title=f'GNNWR 精化前景 - 还原类型 (路径4, redox<=0)\n[还原带高值体素, n_cell={n_rd}]',
                    save_path=os.path.join(save_dir, 'ore_prospectivity_gnnwr_reduced.png'),
                    figsize=(12, 10))
                print(f"  [ore_body] 路径4 氧化/还原分割: 氧化格点={n_ox}, 还原格点={n_rd}")
            else:
                print("  [ore_body] 未找到 redox_index 通道, 跳过路径4 氧化/还原分割")
        except Exception as e:
            _ore_record('ore_foreground_and_thickness_maps', 'failed', exc=e)
            print(f"  [ore_body] 前景/厚度图失败: {e}")

        # ── Step 7: 导出 GNNWR 精化预测数据 ──
        try:
            export_cols = {'x': spatial_high[:, 0], 'y': spatial_high[:, 1],
                           'z': spatial_high[:, 2], 'gnnwr_prob': gnnwr_preds}
            # v0.5.1: 添加厚度信息
            if thick_vals is not None:
                export_cols['thickness_log1p'] = thick_vals
            # 添加 top-5 重要特征的 Shapley 值
            importance = np.abs(shap_values).mean(axis=0)
            top5 = np.argsort(-importance)[:min(5, len(fnames_out))]
            for k in top5:
                fname = fnames_out[k]
                safe_name = fname.replace('/', '_')[:30]
                export_cols[f'shap_{safe_name}'] = shap_values[:, k]
            export_df = pd.DataFrame(export_cols)
            csv_path = os.path.join(save_dir, 'gnnwr_predictions.csv')
            export_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"  [ore_body] GNNWR预测数据: {csv_path}")
        except Exception as e:
            _ore_record('ore_gnnwr_predictions_csv', 'failed', exc=e)
            print(f"  [ore_body] GNNWR数据导出失败: {e}")

        print(f"\n  [ore_body] 矿体分析完成 → {save_dir}/")
        recorded_paths = {item.get('path') for item in ore_status}
        for root, _, filenames in os.walk(save_dir):
            for filename in filenames:
                path = os.path.join(root, filename)
                if path not in recorded_paths:
                    _ore_record(os.path.relpath(path, save_dir), 'success')
        return {
            'n_high_voxels': n_high, 'threshold': high_threshold,
            'gnnwr_preds': gnnwr_preds, 'shapley_values': shap_values,
            'spatial_high': spatial_high, 'X_high': X_high,
            'visualization_status': ore_status,
        }


# Include the mixin and its imported compatibility names for the facade.
__all__ = [name for name in globals() if not name.startswith('__')]
