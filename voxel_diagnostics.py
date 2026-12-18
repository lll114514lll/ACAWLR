#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Cache-safe diagnostics for voxel probabilities and orebody topology.

These functions only read semantic artifacts or supplied arrays.  They never
mutate probabilities, labels, or checkpoints and deliberately keep observed
raw labels separate from dilated training labels.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_closing,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    label as ndi_label,
)
from .voxel_prediction_config import THICKNESS_FUSION_VERSION, ENVELOPE_THRESHOLDS


DEFAULT_THRESHOLDS = ENVELOPE_THRESHOLDS
DEFAULT_BANDS_M = (0.0, 50.0, 100.0, 200.0, np.inf)
DEFAULT_GEOMETRY_CANDIDATE_FLOOR = 0.40
DEFAULT_GEOMETRY_CANDIDATE_CEILING = 0.50
DEFAULT_MIN_GEOMETRY_COMPONENT_VOXELS = 100
DEFAULT_COMPONENT_PROJECTION_CONFIG = {
    'threshold': 0.60,
    'connectivity': 6,
    'min_component_voxels': 8,
    'min_component_volume_m3': 0.0,
    'min_drillhole_support': 0,
    'stability_min_fraction': 0.0,
}
MODEL_LAYER_GRAPH_SCHEMA_VERSION = 1


def predicted_component_key(area_id, threshold, connectivity, component_id):
    return (f'A{int(area_id)}:MP:CCMAX:T{int(round(float(threshold) * 100)):03d}:'
            f'K{int(connectivity):02d}:C{int(component_id):04d}')


def layer_component_graph(probability, valid_mask, spacing, *, area_id,
                          threshold=0.60, connectivity=6,
                          min_component_voxels=8, fingerprint=None):
    """Track thresholded raw-probability components between adjacent Z layers.

    The graph is diagnostic only: it never bridges empty layers or changes the
    probability/component arrays.
    """
    probability = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if probability.ndim != 3 or valid.shape != probability.shape:
        raise ValueError('probability and valid_mask must share a 3D shape')
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError('spacing must be positive finite (dx,dy,dz)')
    candidate = valid & np.isfinite(probability) & (probability >= float(threshold))
    labels3d, n_components = ndi_label(
        candidate, structure=connectivity_structure(connectivity))
    retained = np.zeros_like(labels3d, dtype=np.int32)
    component_rows = []
    next_component = 0
    for original_id in range(1, n_components + 1):
        mask = labels3d == original_id
        n_voxels = int(mask.sum())
        if n_voxels < int(min_component_voxels):
            continue
        next_component += 1
        retained[mask] = next_component
        z_indices = np.where(mask.any(axis=(1, 2)))[0]
        component_rows.append({
            'entity_namespace': 'model_predicted_component',
            'predicted_component_key': predicted_component_key(
                area_id, threshold, connectivity, next_component),
            'area_id': int(area_id), 'component_id_local': next_component,
            'threshold': float(threshold), 'connectivity': int(connectivity),
            'n_voxels': n_voxels,
            'volume_m3': n_voxels * float(np.prod(spacing)),
            'z_min_index': int(z_indices.min()),
            'z_max_index': int(z_indices.max()),
            'n_occupied_layers': int(len(z_indices)),
            'prob_mean': float(probability[mask].mean()),
            'prob_max': float(probability[mask].max()),
            'probability_source': 'prospect_volume_raw',
            'uses_targets': False, 'uses_observed_support': False,
            'fingerprint': fingerprint,
            'schema_version': MODEL_LAYER_GRAPH_SCHEMA_VERSION,
        })

    layer_labels = np.zeros_like(retained, dtype=np.int32)
    node_rows = []
    node_parent = {}
    next_node = 0
    structure2d = np.ones((3, 3), dtype=np.uint8)
    # Layer nodes intentionally use 8-neighbour planar components; the strict
    # 3-D component identity remains the requested 6/18/26 rule above.
    for z_index in range(retained.shape[0]):
        planar, n_planar = ndi_label(retained[z_index] > 0,
                                     structure=structure2d)
        for local_id in range(1, n_planar + 1):
            mask2d = planar == local_id
            parent_ids = retained[z_index][mask2d]
            parent_ids = parent_ids[parent_ids > 0]
            if not len(parent_ids):
                continue
            next_node += 1
            layer_labels[z_index][mask2d] = next_node
            parent_id = int(np.bincount(parent_ids).argmax())
            node_parent[next_node] = parent_id
            node_rows.append({
                'layer_node_id': next_node, 'z_index': z_index,
                'component_id_local': parent_id,
                'predicted_component_key': predicted_component_key(
                    area_id, threshold, connectivity, parent_id),
                'n_cells': int(mask2d.sum()),
                'area_m2': int(mask2d.sum()) * float(spacing[0] * spacing[1]),
            })

    edge_rows = []
    for z_index in range(retained.shape[0] - 1):
        source_ids = np.unique(layer_labels[z_index])
        target_ids = np.unique(layer_labels[z_index + 1])
        source_ids = source_ids[source_ids > 0]
        target_ids = target_ids[target_ids > 0]
        for source_id in source_ids:
            source_mask = layer_labels[z_index] == source_id
            source_parent = node_parent[int(source_id)]
            for target_id in target_ids:
                target_mask = layer_labels[z_index + 1] == target_id
                target_parent = node_parent[int(target_id)]
                overlap = source_mask & target_mask
                overlap_n = int(overlap.sum())
                dilated_overlap = 0
                link_type = None
                if source_parent == target_parent:
                    if overlap_n:
                        link_type = 'vertical_face'
                    else:
                        from scipy.ndimage import binary_dilation
                        dilated = binary_dilation(source_mask,
                                                  structure=np.ones((3, 3)))
                        dilated_overlap = int((dilated & target_mask).sum())
                        if dilated_overlap:
                            link_type = ('edge_or_corner' if connectivity in (18, 26)
                                         else 'same_3d_component')
                if link_type is None:
                    continue
                source_n, target_n = int(source_mask.sum()), int(target_mask.sum())
                edge_rows.append({
                    'entity_namespace': 'model_predicted_layer_edge',
                    'predicted_component_key': predicted_component_key(
                        area_id, threshold, connectivity, source_parent),
                    'source_layer_node_id': int(source_id),
                    'target_layer_node_id': int(target_id),
                    'source_z_index': z_index, 'target_z_index': z_index + 1,
                    'link_type': link_type,
                    'overlap_cells': overlap_n,
                    'dilated_overlap_cells': dilated_overlap,
                    'overlap_area_m2': overlap_n * float(spacing[0] * spacing[1]),
                    'source_overlap_ratio': overlap_n / max(source_n, 1),
                    'target_overlap_ratio': overlap_n / max(target_n, 1),
                    'vertical_distance_m': float(spacing[2]),
                    'uses_targets': False, 'changes_probability': False,
                    'schema_version': MODEL_LAYER_GRAPH_SCHEMA_VERSION,
                })

    edges = pd.DataFrame(edge_rows)
    summaries = pd.DataFrame(component_rows)
    if not summaries.empty:
        for index, row in summaries.iterrows():
            key = row['predicted_component_key']
            comp_edges = (edges[edges['predicted_component_key'] == key]
                          if not edges.empty else pd.DataFrame())
            source_counts = (comp_edges.groupby('source_z_index').size()
                             if not comp_edges.empty else pd.Series(dtype=int))
            target_counts = (comp_edges.groupby('target_z_index').size()
                             if not comp_edges.empty else pd.Series(dtype=int))
            summaries.loc[index, 'n_layer_edges'] = int(len(comp_edges))
            summaries.loc[index, 'n_split_layers'] = int((source_counts > 1).sum())
            summaries.loc[index, 'n_merge_layers'] = int((target_counts > 1).sum())
            summaries.loc[index, 'min_overlap_ratio'] = (
                float(comp_edges[['source_overlap_ratio', 'target_overlap_ratio']]
                      .min(axis=1).min()) if not comp_edges.empty else np.nan)
            summaries.loc[index, 'has_component_gap'] = (
                int(row['n_occupied_layers']) <
                int(row['z_max_index']) - int(row['z_min_index']) + 1)
    return {
        'component_labels': retained,
        'layer_labels': layer_labels,
        'component_summary': summaries,
        'layer_nodes': pd.DataFrame(node_rows),
        'layer_edges': edges,
        'provenance': {
            'entity_namespace': 'model_predicted_component',
            'probability_source': 'prospect_volume_raw',
            'threshold': float(threshold), 'connectivity': int(connectivity),
            'min_component_voxels': int(min_component_voxels),
            'uses_targets': False, 'uses_observed_support': False,
            'changes_probability': False,
            'schema_version': MODEL_LAYER_GRAPH_SCHEMA_VERSION,
        },
    }


def thin_candidate_components(probability, predicted_fraction, valid_mask, spacing,
                               *, threshold=0.60, min_fraction=0.05,
                               max_fraction=0.999, area_id=None, split_name=None):
    """Report probability components containing predicted sub-voxel thickness.

    This is a non-mutating candidate report.  It never bridges gaps or uses
    targets; small components are retained and explicitly labelled as thin
    candidates instead of being silently removed by the normal component filter.
    """
    probability = np.asarray(probability, dtype=np.float32)
    fraction = np.asarray(predicted_fraction, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if probability.ndim != 3 or fraction.shape != probability.shape or valid.shape != probability.shape:
        raise ValueError('probability, predicted_fraction, and valid_mask must share a 3D shape')
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    if not 0.0 <= float(min_fraction) <= float(max_fraction) <= 1.0:
        raise ValueError('thin candidate fraction bounds must be within [0,1]')
    candidate = (valid & np.isfinite(probability) & np.isfinite(fraction) &
                 (probability >= float(threshold)) &
                 (fraction >= float(min_fraction)) &
                 (fraction <= float(max_fraction)))
    labels, n_components = ndi_label(candidate, structure=connectivity_structure(6))
    rows = []
    for component_id in range(1, n_components + 1):
        mask = labels == component_id
        coords = np.where(mask)
        n_voxels = int(mask.sum())
        rows.append({
            'component_id': int(component_id),
            'area_id': area_id,
            'split': split_name,
            'threshold': float(threshold),
            'min_fraction': float(min_fraction),
            'max_fraction': float(max_fraction),
            'n_voxels': n_voxels,
            'volume_m3': n_voxels * float(np.prod(spacing)),
            'z_min_index': int(coords[0].min()),
            'z_max_index': int(coords[0].max()),
            'n_occupied_layers': int(np.unique(coords[0]).size),
            'probability_mean': float(probability[mask].mean()),
            'probability_max': float(probability[mask].max()),
            'fraction_mean': float(fraction[mask].mean()),
            'thickness_mean_m': float((fraction[mask] * spacing[2]).mean()),
            'export_status': 'thin_candidate',
            'changes_probability': False,
            'uses_targets': False,
        })
    return {
        'candidate_mask': candidate,
        'labels': labels.astype(np.int32),
        'component_table': pd.DataFrame(rows),
        'provenance': {
            'entity_namespace': 'model_predicted_thin_candidate',
            'probability_source': 'prospect_volume_raw',
            'thickness_source': 'predicted_mineralized_occupancy_fraction',
            'threshold': float(threshold),
            'fraction_bounds': (float(min_fraction), float(max_fraction)),
            'connectivity': 6,
            'uses_targets': False,
            'changes_probability': False,
            'area_id': area_id,
            'split': split_name,
        },
    }


def connectivity_structure(connectivity=6):
    """Return a ZYX connected-component footprint for 6/18/26 adjacency."""
    connectivity = int(connectivity)
    if connectivity not in (6, 18, 26):
        raise ValueError('connectivity must be one of 6, 18, 26')
    zz, yy, xx = np.indices((3, 3, 3)) - 1
    manhattan = np.abs(zz) + np.abs(yy) + np.abs(xx)
    return (manhattan <= {6: 1, 18: 2, 26: 3}[connectivity]).astype(np.uint8)


def build_prediction_orebody_components(
        probability, spacing, production_threshold,
        component_threshold=None, connectivity=26,
        min_component_voxels=DEFAULT_MIN_GEOMETRY_COMPONENT_VOXELS,
        min_component_volume_m3=0.0,
        min_component_extent_m=(0.0, 0.0, 0.0), close_iterations=1,
        gaussian_sigma_voxels=0.5, geometry_mask=None):
    """Prepare prediction-only orebody geometry for one final isosurface.

    Drillhole support and target masks are intentionally not used to clip or
    retain geometry.  ``geometry_mask`` is restricted to a numerical/domain
    mask supplied by the caller; the returned component table is prediction
    provenance only.
    """
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError(f'probability must be 3-D, got {probability.shape}')
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    production_threshold = float(production_threshold)
    if not 0.0 <= production_threshold <= 1.0:
        raise ValueError('production_threshold must be in [0, 1]')
    if component_threshold is None:
        finite_values = probability[np.isfinite(probability)]
        if finite_values.size:
            q70 = float(np.nanquantile(finite_values, 0.70))
            component_threshold = max(
                DEFAULT_GEOMETRY_CANDIDATE_FLOOR,
                min(DEFAULT_GEOMETRY_CANDIDATE_CEILING, q70))
        else:
            component_threshold = DEFAULT_GEOMETRY_CANDIDATE_CEILING
        component_threshold = max(production_threshold, component_threshold)
        component_threshold_source = 'adaptive_q70_clamped_0.40_0.50'
    else:
        component_threshold = float(component_threshold)
        component_threshold_source = 'caller'
    if not 0.0 <= component_threshold <= 1.0:
        raise ValueError('component_threshold must be in [0, 1]')
    if int(connectivity) != 26:
        raise ValueError('prediction orebody geometry requires connectivity=26')
    if int(close_iterations) != 1:
        raise ValueError('closing is limited to exactly one iteration')
    sigma = float(gaussian_sigma_voxels)
    if not np.isfinite(sigma) or not 0.0 <= sigma <= 1.0:
        raise ValueError('gaussian_sigma_voxels must be in [0, 1]')
    minima = np.asarray(min_component_extent_m, dtype=np.float64)
    if minima.shape != (3,) or not np.isfinite(minima).all() or np.any(minima < 0):
        raise ValueError('min_component_extent_m must be three non-negative values')

    finite = np.isfinite(probability)
    if geometry_mask is None:
        domain = finite.copy()
        domain_source = 'finite_prediction_only'
    else:
        domain = np.asarray(geometry_mask, dtype=bool)
        if domain.shape != probability.shape:
            raise ValueError('geometry_mask shape must match probability')
        domain &= finite
        domain_source = 'prediction_domain_and_finite'

    structure = connectivity_structure(26)
    candidate = domain & (probability >= component_threshold)
    seed_labels, n_seed = ndi_label(candidate, structure=structure)
    voxel_volume = float(np.prod(spacing))
    component_rows = []
    retained_seed = np.zeros_like(seed_labels, dtype=np.int32)
    retained_ids = []
    for original_id in range(1, n_seed + 1):
        mask = seed_labels == original_id
        coords = np.column_stack(np.where(mask))
        z0, y0, x0 = coords.min(axis=0)
        z1, y1, x1 = coords.max(axis=0)
        extents = np.array([
            (x1 - x0 + 1) * spacing[0],
            (y1 - y0 + 1) * spacing[1],
            (z1 - z0 + 1) * spacing[2]], dtype=np.float64)
        n_voxels = int(mask.sum())
        volume_m3 = n_voxels * voxel_volume
        reasons = []
        if n_voxels < int(min_component_voxels):
            reasons.append('below_min_component_voxels')
        if volume_m3 < float(min_component_volume_m3):
            reasons.append('below_min_component_volume_m3')
        if np.any(extents < minima):
            reasons.append('below_min_component_extent_m')
        retained = not reasons
        if retained:
            retained_ids.append(original_id)
            retained_seed[mask] = original_id
        component_rows.append({
            'original_component_id': original_id,
            'retained': retained,
            'rejection_reason': ';'.join(reasons),
            'n_voxels': n_voxels,
            'volume_m3': volume_m3,
            'x_extent_m': float(extents[0]),
            'y_extent_m': float(extents[1]),
            'z_extent_m': float(extents[2]),
            'n_occupied_layers': int(np.unique(coords[:, 0]).size),
            'prob_mean': float(probability[mask].mean()),
            'prob_max': float(probability[mask].max()),
            'component_threshold': component_threshold,
            'connectivity': 26,
        })

    # Never let a low production threshold re-expand a component selected at a
    # stricter candidate threshold.  This is the source of the old "0.20 then
    # close everything" geometry inflation.
    production_mask_threshold = max(production_threshold, component_threshold)
    production = domain & (probability >= production_mask_threshold)
    production_labels, _ = ndi_label(production, structure=structure)
    retained_production = np.zeros_like(production, dtype=bool)
    for component_id in np.unique(production_labels[production_labels > 0]):
        component = production_labels == component_id
        if np.any(component & (retained_seed > 0)):
            retained_production |= component
    # Component identity remains 26-neighbour, but closing uses 6-neighbour
    # adjacency to avoid diagonal 3-D dilation of thin bodies.
    close_structure = connectivity_structure(6).astype(bool)
    padded_production = np.pad(
        retained_production, 1, mode='constant', constant_values=False)
    closed = binary_closing(
        padded_production, structure=close_structure, iterations=1)[
            1:-1, 1:-1, 1:-1] & domain
    if sigma > 0.0:
        numerator = gaussian_filter(closed.astype(np.float32), sigma=sigma)
        denominator = gaussian_filter(domain.astype(np.float32), sigma=sigma)
        values = np.zeros_like(numerator, dtype=np.float32)
        np.divide(numerator, denominator, out=values, where=denominator > 1e-8)
    else:
        values = closed.astype(np.float32)
    values[~domain] = 0.0
    return {
        'seed_labels': seed_labels.astype(np.int32),
        'retained_seed_labels': retained_seed,
        'production_labels': production_labels.astype(np.int32),
        'production_mask': retained_production,
        'pre_close_mask': retained_production,
        'closed_mask': closed,
        'smoothed_field': values.astype(np.float32),
        'component_table': pd.DataFrame(component_rows),
        'production_threshold': production_threshold,
        'production_mask_threshold': production_mask_threshold,
        'component_threshold': component_threshold,
        'min_component_voxels': int(min_component_voxels),
        'component_threshold_source': component_threshold_source,
        'connectivity': 26,
        'mask_source': domain_source,
        'n_candidate_components': int(n_seed),
        'n_retained_components': int(len(retained_ids)),
        'n_rejected_components': int(n_seed - len(retained_ids)),
        'close_iterations': 1,
        'closing_kernel_radius_voxels': 1,
        'closing_connectivity': 6,
        'gaussian_sigma_voxels': sigma,
        'spacing': spacing.tolist(),
        'uses_targets': False,
        'uses_observed_support': False,
    }


def valid_projection(volume, valid_mask, method='valid_max'):
    """Project only valid Z samples; no invalid zeros enter a column result."""
    volume = np.asarray(volume, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if volume.ndim != 3 or valid.shape != volume.shape:
        raise ValueError('volume and valid_mask must have identical (Z,Y,X) shapes')
    finite = valid & np.isfinite(volume)
    if method == 'valid_max':
        out = np.where(finite, volume, -np.inf).max(axis=0)
    elif method == 'valid_zmean':
        numerator = np.where(finite, volume, 0.0).sum(axis=0)
        count = finite.sum(axis=0)
        out = numerator / np.maximum(count, 1)
    else:
        raise ValueError(f'unknown valid projection method: {method}')
    out = out.astype(np.float32)
    out[~finite.any(axis=0)] = np.nan
    return out


def thickness_fused_valid_zmean(volume, valid_mask, occupancy_fraction=None,
                                dz_m=None, blend_scale_m=5.0):
    """Project valid-depth means while preserving predicted thin intervals."""
    volume = np.asarray(volume, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    mean = valid_projection(volume, valid, 'valid_zmean')
    if occupancy_fraction is None:
        return mean, {
            'method': 'valid_zmean', 'thickness_fusion': False,
            'thickness_fusion_version': 'none',
            'thickness_source': None,
            'semantics': 'valid-depth arithmetic mean',
        }
    occupancy = np.asarray(occupancy_fraction, dtype=np.float32)
    if occupancy.shape != volume.shape or valid.shape != volume.shape:
        raise ValueError('volume, valid_mask and occupancy_fraction shapes must match')
    if dz_m is None:
        raise ValueError('dz_m is required for physical thickness fusion')
    layer_dz = np.asarray(dz_m, dtype=np.float32)
    if layer_dz.ndim == 0:
        layer_dz = np.full((volume.shape[0],), float(layer_dz))
    if (layer_dz.shape != (volume.shape[0],) or
            not np.isfinite(layer_dz).all() or (layer_dz <= 0).any()):
        raise ValueError('dz_m must be positive finite metres per Z layer')
    if not np.isfinite(blend_scale_m) or blend_scale_m <= 0:
        raise ValueError('blend_scale_m must be positive finite metres')
    finite_probability = valid & np.isfinite(volume)
    finite_occupancy = finite_probability & np.isfinite(occupancy)
    weights = np.where(
        finite_occupancy, np.clip(occupancy, 0.0, 1.0), 0.0) * (
            layer_dz[:, None, None])
    thickness_m = weights.sum(axis=0)
    weighted_sum = (
        np.where(finite_probability, volume, 0.0) * weights).sum(axis=0)
    weighted_mean = weighted_sum / np.maximum(thickness_m, 1e-8)
    blend = np.clip(thickness_m / float(blend_scale_m), 0.0, 1.0)
    has_thickness = thickness_m > 1e-8
    fused = ((1.0 - blend) * np.nan_to_num(mean, nan=0.0) +
             blend * weighted_mean).astype(np.float32)
    fused[~finite_probability.any(axis=0)] = np.nan
    return fused, {
        'method': 'valid_zmean_thickness_fused', 'thickness_fusion': True,
        'thickness_fusion_version': THICKNESS_FUSION_VERSION,
        'blend_scale_m': float(blend_scale_m),
        'predicted_thickness_max_m': float(thickness_m.max()),
        'predicted_thickness_mean_m': float(thickness_m[has_thickness].mean())
        if has_thickness.any() else 0.0,
        'dz_m': layer_dz.tolist(),
        'thickness_source': 'predicted_mineralized_occupancy_fraction',
        'thickness_weighted_columns': int(has_thickness.sum()),
        'semantics': (
            'valid-depth mean blended with occupancy-fraction-weighted mean '
            'by predicted mineralized thickness in metres divided by blend_scale_m'),
    }


def component_constrained_max_projection(probability, valid_mask, spacing,
                                        depth_coords=None, drillhole_support_mask=None,
                                        config=None):
    """Build a prediction-only six-neighbour component maximum projection.

    ``target_raw`` and ``target_train`` are deliberately absent from this API:
    labels must not choose, retain, rank, or project components.
    """
    cfg = dict(DEFAULT_COMPONENT_PROJECTION_CONFIG)
    if config:
        cfg.update(config)
    threshold = float(cfg['threshold'])
    connectivity = int(cfg['connectivity'])
    min_voxels = int(cfg['min_component_voxels'])
    min_volume = float(cfg['min_component_volume_m3'])
    min_support = int(cfg['min_drillhole_support'])
    stability_min = float(cfg['stability_min_fraction'])
    if (not 0.0 <= threshold <= 1.0 or connectivity not in (6, 18, 26)
            or min_voxels < 0 or min_volume < 0 or min_support < 0
            or not 0.0 <= stability_min <= 1.0):
        raise ValueError('invalid component projection configuration')
    if min_support > 0 and drillhole_support_mask is None:
        raise ValueError('min_drillhole_support requires an explicit prediction-safe support mask')

    prob = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if prob.ndim != 3 or valid.shape != prob.shape:
        raise ValueError('probability and valid_mask must have identical (Z,Y,X) shapes')
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    if depth_coords is None:
        depth = np.arange(prob.shape[0], dtype=np.float32)
    else:
        depth = np.asarray(depth_coords, dtype=np.float32).reshape(-1)
        if len(depth) < prob.shape[0]:
            raise ValueError('depth_coords must cover all Z layers')
        depth = depth[:prob.shape[0]]
    support = None
    if drillhole_support_mask is not None:
        support = np.asarray(drillhole_support_mask, dtype=bool)
        if support.shape != prob.shape:
            raise ValueError('drillhole_support_mask shape must match probability')

    finite_valid = valid & np.isfinite(prob)
    valid_2d = finite_valid.any(axis=0)
    valid_max = valid_projection(prob, valid, 'valid_max')
    candidate = finite_valid & (prob >= threshold)
    original_labels, n_original = ndi_label(candidate, structure=connectivity_structure(connectivity))
    labels = np.zeros_like(original_labels, dtype=np.int32)
    constrained = np.full(valid_2d.shape, np.nan, dtype=np.float32)
    constrained[valid_2d] = 0.0
    source_id = np.zeros(valid_2d.shape, dtype=np.int32)
    source_id[~valid_2d] = -1
    peak_depth = np.full(valid_2d.shape, np.nan, dtype=np.float32)
    rows = []
    next_id = 0
    voxel_volume = float(np.prod(spacing))

    for original_id in range(1, n_original + 1):
        mask = original_labels == original_id
        coords = np.column_stack(np.where(mask))
        n_voxels = len(coords)
        volume_m3 = n_voxels * voxel_volume
        n_support = int((mask & support).sum()) if support is not None else 0
        reasons = []
        if n_voxels < min_voxels:
            reasons.append('below_min_component_voxels')
        if volume_m3 < min_volume:
            reasons.append('below_min_component_volume_m3')
        if min_support > 0 and n_support < min_support:
            reasons.append('below_min_drillhole_support')
        if stability_min > 0:
            reasons.append('stability_filter_not_configured')
        retained = not reasons
        component_id = 0
        if retained:
            next_id += 1
            component_id = next_id
            labels[mask] = component_id
            for yx in np.unique(coords[:, 1:], axis=0):
                y_idx, x_idx = map(int, yx)
                z_idx = np.where(mask[:, y_idx, x_idx])[0]
                values = prob[z_idx, y_idx, x_idx]
                best = np.max(values)
                tied = z_idx[np.isclose(values, best)]
                # Smaller physical depth is deterministic and explicit.
                best_z = int(tied[np.argmin(depth[tied])])
                old = constrained[y_idx, x_idx]
                replace = (best > old or (np.isclose(best, old)
                           and (source_id[y_idx, x_idx] == 0
                                or component_id < source_id[y_idx, x_idx])))
                if replace:
                    constrained[y_idx, x_idx] = np.float32(best)
                    source_id[y_idx, x_idx] = component_id
                    peak_depth[y_idx, x_idx] = depth[best_z]
        z0, y0, x0 = coords.min(axis=0); z1, y1, x1 = coords.max(axis=0)
        rows.append({
            'component_id': component_id, 'original_component_id': original_id,
            'retained': retained, 'rejection_reason': ';'.join(reasons) or '',
            'threshold': threshold, 'connectivity': connectivity,
            'n_voxels': n_voxels, 'volume_m3': volume_m3,
            'n_drillhole_support': n_support,
            'stability_fraction': np.nan,
            'z_min_index': int(z0), 'z_max_index': int(z1),
            'y_min_index': int(y0), 'y_max_index': int(y1),
            'x_min_index': int(x0), 'x_max_index': int(x1),
            'depth_min_m': float(np.min(depth[coords[:, 0]])),
            'depth_max_m': float(np.max(depth[coords[:, 0]])),
            'prob_mean': float(prob[mask].mean()), 'prob_max': float(prob[mask].max()),
            'n_projected_cells': int(np.unique(coords[:, 1:], axis=0).shape[0]) if retained else 0,
            'projected_area_m2': (float(np.unique(coords[:, 1:], axis=0).shape[0] * spacing[0] * spacing[1])
                                  if retained else 0.0),
        })
    if rows:
        table = pd.DataFrame(rows)
    else:
        table = pd.DataFrame(columns=[
            'component_id', 'original_component_id', 'retained', 'rejection_reason',
            'threshold', 'connectivity', 'n_voxels', 'volume_m3', 'n_drillhole_support',
            'stability_fraction', 'z_min_index', 'z_max_index', 'y_min_index', 'y_max_index',
            'x_min_index', 'x_max_index', 'depth_min_m', 'depth_max_m', 'prob_mean',
            'prob_max', 'n_projected_cells', 'projected_area_m2'
        ])
    return {
        'constrained_max': constrained, 'source_component_id': source_id,
        'peak_depth_m': peak_depth, 'valid_max': valid_max,
        'valid_mask_2d': valid_2d, 'component_labels': labels,
        'component_table': table,
        'config': cfg,
        'provenance': {'probability_source': 'prospect_volume_raw',
                       'valid_mask_source': 'voxel_meta.valid_mask',
                       'uses_targets': False,
                       'drillhole_support_source': ('explicit_mask' if support is not None else 'disabled')},
    }


def _distance_to_valid_boundary(valid_mask, spacing):
    """Distance from valid voxels to the nearest invalid voxel in metres."""
    valid = np.asarray(valid_mask, dtype=bool)
    # A false shell makes array-face valid voxels real boundary voxels.
    padded = np.pad(valid, 1, constant_values=False)
    dz, dy, dx = map(float, spacing[::-1])
    return distance_transform_edt(padded, sampling=(dz, dy, dx))[1:-1, 1:-1, 1:-1]


def boundary_probability_report(probability, valid_mask, spacing,
                                target_raw=None, target_train=None,
                                bands_m=DEFAULT_BANDS_M):
    """Summarize raw probability by physical distance to valid-mask boundary."""
    prob = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(prob)
    if prob.ndim != 3 or valid.shape != prob.shape:
        raise ValueError('probability and valid_mask must have identical (Z,Y,X) shapes')
    distance = _distance_to_valid_boundary(valid_mask, spacing)
    raw = (np.zeros_like(valid, dtype=bool) if target_raw is None else
           np.nan_to_num(np.asarray(target_raw, dtype=np.float32), nan=0.0).astype(bool))
    train = (np.zeros_like(valid, dtype=bool) if target_train is None else
             np.nan_to_num(np.asarray(target_train, dtype=np.float32), nan=0.0).astype(bool))
    if raw.shape != prob.shape or train.shape != prob.shape:
        raise ValueError('target shapes must match probability')
    rows = []
    for low, high in zip(bands_m[:-1], bands_m[1:]):
        mask = valid & (distance >= low) & (distance < high)
        values = prob[mask]
        label = f'{low:g}-{high:g}m' if np.isfinite(high) else f'>={low:g}m'
        row = {'distance_band_m': label, 'distance_low_m': low,
               'distance_high_m': high, 'n_valid': int(mask.sum())}
        if len(values):
            row.update({
                'prob_mean': float(values.mean()), 'prob_median': float(np.median(values)),
                'prob_p90': float(np.quantile(values, .90)), 'prob_p95': float(np.quantile(values, .95)),
                'prob_p99': float(np.quantile(values, .99)), 'prob_max': float(values.max()),
                'ratio_ge_020': float((values >= .20).mean()),
                'ratio_ge_050': float((values >= .50).mean()),
                'ratio_ge_060': float((values >= .60).mean()),
                'ratio_ge_065': float((values >= .65).mean()),
                'ratio_ge_070': float((values >= .70).mean()),
                'target_raw_ratio': float(raw[mask].mean()),
                'target_train_ratio': float(train[mask].mean()),
            })
        rows.append(row)
    return pd.DataFrame(rows), distance


def exploratory_component_labels_26n(probability, valid_mask, spacing, *,
                                     thresholds=ENVELOPE_THRESHOLDS,
                                     min_component_voxels=1,
                                     fingerprint=None):
    """Label raw-probability exploratory components with strict 26-neighbour adjacency."""
    prob = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    spacing = np.asarray(spacing, dtype=np.float64)
    if prob.ndim != 3 or valid.shape != prob.shape:
        raise ValueError('probability and valid_mask must have identical 3-D shapes')
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    if int(min_component_voxels) < 1:
        raise ValueError('min_component_voxels must be at least one')
    outputs = {}
    for threshold in sorted(float(value) for value in thresholds):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError('exploratory thresholds must be within [0,1]')
        candidate = valid & np.isfinite(prob) & (prob >= threshold)
        original, n_components = ndi_label(
            candidate, structure=connectivity_structure(26))
        labels = np.zeros(prob.shape, dtype=np.int32)
        rows = []
        next_id = 0
        for original_id in range(1, n_components + 1):
            mask = original == original_id
            if int(mask.sum()) < int(min_component_voxels):
                continue
            next_id += 1
            labels[mask] = next_id
            z_idx, y_idx, x_idx = np.where(mask)
            rows.append({
                'threshold': threshold, 'connectivity': 26,
                'component_id': next_id, 'n_voxels': int(mask.sum()),
                'volume_m3': float(mask.sum() * np.prod(spacing)),
                'z_min_index': int(z_idx.min()), 'z_max_index': int(z_idx.max()),
                'y_min_index': int(y_idx.min()), 'y_max_index': int(y_idx.max()),
                'x_min_index': int(x_idx.min()), 'x_max_index': int(x_idx.max()),
                'n_occupied_layers': int(np.unique(z_idx).size),
                'prob_mean': float(prob[mask].mean()),
                'prob_max': float(prob[mask].max()), 'fingerprint': fingerprint,
            })
        outputs[threshold] = {
            'labels': labels, 'mask': labels > 0,
            'summary': pd.DataFrame(rows),
            'provenance': {
                'probability_source': 'probability_inference_raw',
                'connectivity': 26, 'exploratory': True,
                'min_component_voxels': int(min_component_voxels),
                'uses_targets': False, 'uses_observed_support': False,
                'fingerprint': fingerprint,
            },
        }
    return outputs


def build_governed_envelope_field(
        probability, spacing, distance_m, thresholds=ENVELOPE_THRESHOLDS,
        geometry_mask=None, support_radius_m=250.0, taper_m=100.0,
        sigma_xy_m=50.0, sigma_z_m=5.0, seed_level=0.70,
        min_component_voxels=20, min_xy_extent_m=100.0):
    """Hole-distance tapered, metre-smoothed, component-governed envelope field.

    1. Display domain = geometry mask with a cosine fade from
       ``support_radius_m`` to ``support_radius_m + taper_m`` (3-D distance
       to the nearest hole), so shells fade out instead of ending on a cliff.
    2. Domain-normalised anisotropic Gaussian smoothing with sigmas given in
       metres (``spacing`` is (dx, dy, dz); arrays are (z, y, x)).
    3. Components of ``field >= min(thresholds)`` (26-neighbour) are kept only
       when they reach ``seed_level`` (hysteresis) and the size/XY extent
       minima; rejected components are pushed below the outer level.

    Labels/targets are never used.  Returns the governed render field, the
    untapered smoothed probability and a per-component table.
    """
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError('probability must be 3-D')
    dx, dy, dz = (float(v) for v in np.asarray(spacing, dtype=np.float64))
    if min(dx, dy, dz) <= 0 or not np.isfinite([dx, dy, dz]).all():
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    distance = np.asarray(distance_m, dtype=np.float32)
    if distance.shape != probability.shape:
        raise ValueError('distance_m shape must match probability')
    if float(taper_m) <= 0:
        raise ValueError('taper_m must be positive')
    domain = np.isfinite(probability)
    if geometry_mask is not None:
        domain &= np.asarray(geometry_mask, dtype=bool)
    d = np.where(np.isfinite(distance), distance, np.inf)
    ramp = np.clip((float(support_radius_m) + float(taper_m) - d) / float(taper_m),
                   0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32)
    display = domain & (taper > 0)
    sigma = (float(sigma_z_m) / dz, float(sigma_xy_m) / dy, float(sigma_xy_m) / dx)
    numerator = gaussian_filter(
        np.where(display, probability, 0.0).astype(np.float32), sigma=sigma)
    denominator = gaussian_filter(display.astype(np.float32), sigma=sigma)
    smooth = np.zeros_like(probability)
    np.divide(numerator, denominator, out=smooth, where=denominator > 1e-4)
    smooth[~display] = 0.0
    field = smooth * taper

    outer = min(float(v) for v in thresholds)
    labels, n_components = ndi_label(field >= outer,
                                     structure=connectivity_structure(26))
    keep_ids, rows = [], []
    for component_id, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue
        mask = labels[sl] == component_id
        n_voxels = int(mask.sum())
        field_max = float(field[sl][mask].max())
        x_extent = (sl[2].stop - sl[2].start) * dx
        y_extent = (sl[1].stop - sl[1].start) * dy
        reasons = []
        if n_voxels < int(min_component_voxels):
            reasons.append('below_min_component_voxels')
        if field_max < float(seed_level):
            reasons.append('below_seed_level')
        if max(x_extent, y_extent) < float(min_xy_extent_m):
            reasons.append('below_min_xy_extent_m')
        if not reasons:
            keep_ids.append(component_id)
        rows.append({
            'threshold': outer, 'component_id': component_id,
            'retained': not reasons, 'rejection_reason': ';'.join(reasons),
            'n_voxels': n_voxels, 'volume_m3': n_voxels * dx * dy * dz,
            'x_extent_m': float(x_extent), 'y_extent_m': float(y_extent),
            'z_extent_m': float((sl[0].stop - sl[0].start) * dz),
            'field_max': field_max,
        })
    kept = np.isin(labels, keep_ids)
    rejected = (labels > 0) & ~kept
    governed = field.copy()
    governed[rejected] = np.minimum(governed[rejected], outer - 0.05)
    return {
        'render_field': governed.astype(np.float32),
        'smoothed_probability': smooth,
        'kept_mask': kept,
        'display_mask': display,
        'component_table': pd.DataFrame(rows),
        'n_candidate_components': int(n_components),
        'n_retained_components': len(keep_ids),
        'params': {
            'support_radius_m': float(support_radius_m), 'taper_m': float(taper_m),
            'sigma_xy_m': float(sigma_xy_m), 'sigma_z_m': float(sigma_z_m),
            'seed_level': float(seed_level),
            'min_component_voxels': int(min_component_voxels),
            'min_xy_extent_m': float(min_xy_extent_m),
        },
        'uses_targets': False, 'uses_observed_support': False,
    }


def build_exploratory_envelope_components(
        probability, spacing, thresholds=ENVELOPE_THRESHOLDS,
        geometry_mask=None, min_component_voxels=8,
        min_component_extent_m=(0.0, 0.0, 0.0), gaussian_sigma_voxels=0.35,
        lateral_only=False):
    """Build diagnostic components and one continuous probability field.

    Thresholds define diagnostic candidate masks only.  The field used by the
    renderer is a normalized Gaussian smoothing of the continuous probability
    volume, so every requested level is a genuine probability isosurface.
    Component-size settings are retained for diagnostics but never remove a
    high-probability candidate from the renderable field.
    """
    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 3:
        raise ValueError('probability must be 3-D')
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must be finite positive (dx,dy,dz)')
    domain = np.isfinite(probability)
    if geometry_mask is not None:
        domain &= np.asarray(geometry_mask, dtype=bool)
    minima = np.asarray(min_component_extent_m, dtype=np.float64)
    if minima.shape != (3,) or np.any(~np.isfinite(minima)) or np.any(minima < 0):
        raise ValueError('min_component_extent_m must be three non-negative values')
    structure = connectivity_structure(26)
    voxel_volume = float(np.prod(spacing))
    sigma = np.asarray(gaussian_sigma_voxels, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.repeat(sigma, 3)
    if sigma.shape != (3,) or np.any(~np.isfinite(sigma)) or np.any(sigma < 0):
        raise ValueError('gaussian_sigma_voxels must be a non-negative scalar or (z,y,x) tuple')
    if lateral_only:
        sigma[0] = 0.0
    numerator = gaussian_filter(
        np.where(domain, probability, 0.0).astype(np.float32), sigma=tuple(sigma))
    denominator = gaussian_filter(domain.astype(np.float32), sigma=tuple(sigma))
    field = np.zeros_like(numerator, dtype=np.float32)
    np.divide(numerator, denominator, out=field, where=denominator > 1e-8)
    field[~domain] = 0.0
    outputs = {}
    for threshold in sorted({float(v) for v in thresholds}, reverse=True):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError('exploratory thresholds must be within [0,1]')
        candidate = domain & (probability >= threshold)
        labels, n_components = ndi_label(candidate, structure=structure)
        retained = candidate.copy()
        rows = []
        for component_id in range(1, n_components + 1):
            mask = labels == component_id
            coords = np.column_stack(np.where(mask))
            z0, y0, x0 = coords.min(axis=0)
            z1, y1, x1 = coords.max(axis=0)
            extents = np.array([(x1 - x0 + 1) * spacing[0],
                                (y1 - y0 + 1) * spacing[1],
                                (z1 - z0 + 1) * spacing[2]])
            n_voxels = int(mask.sum())
            reasons = []
            if n_voxels < int(min_component_voxels):
                reasons.append('below_min_component_voxels')
            if np.any(extents < minima):
                reasons.append('below_min_component_extent_m')
            keep = True
            rows.append({
                'threshold': threshold, 'component_id': component_id,
                'retained': keep, 'rejection_reason': ';'.join(reasons),
                'n_voxels': n_voxels, 'volume_m3': n_voxels * voxel_volume,
                'x_extent_m': float(extents[0]), 'y_extent_m': float(extents[1]),
                'z_extent_m': float(extents[2]),
                'n_occupied_layers': int(np.unique(coords[:, 0]).size),
                'prob_mean': float(probability[mask].mean()),
                'prob_max': float(probability[mask].max()),
            })
        padded = np.pad(retained, 1, mode='constant', constant_values=False)
        closing_structure = structure.copy()
        if lateral_only:
            closing_structure[0] = False
            closing_structure[2] = False
        closed = binary_closing(padded, structure=closing_structure, iterations=1)[
            1:-1, 1:-1, 1:-1] & domain
        outputs[threshold] = {
            'threshold': threshold, 'candidate_mask': candidate,
            'component_labels': labels.astype(np.int32),
            'retained_mask': retained, 'closed_mask': closed,
            'smoothed_field': field, 'component_table': pd.DataFrame(rows),
            'n_candidate_components': int(n_components),
            'n_retained_components': int(sum(row['retained'] for row in rows)),
            'connectivity': 26, 'close_iterations': 1,
            'closing_axes': 'xy_only' if lateral_only else 'xyz',
            'gaussian_sigma_voxels': tuple(float(value) for value in sigma),
            'field_source': 'normalized_smoothed_probability',
            'mask_source': 'exploratory_domain_and_finite_probability',
            'uses_targets': False, 'uses_observed_support': False,
        }
    return outputs


def component_report(probability, valid_mask, spacing, thresholds=DEFAULT_THRESHOLDS,
                     connectivities=(6, 18, 26), target_raw=None):
    """Return per-component and summary topology reports without postprocessing."""
    prob = np.asarray(probability, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(prob)
    spacing = np.asarray(spacing, dtype=float)
    dz, dy, dx = spacing[::-1]
    raw = (np.zeros_like(valid, dtype=bool) if target_raw is None else
           np.nan_to_num(np.asarray(target_raw, dtype=np.float32), nan=0.0).astype(bool))
    rows, summary = [], []
    for threshold in thresholds:
        high = valid & (prob >= float(threshold))
        total = int(high.sum())
        for connectivity in connectivities:
            labels, n_components = ndi_label(high, structure=connectivity_structure(connectivity))
            sizes = []
            for cid in range(1, n_components + 1):
                mask = labels == cid
                coords = np.column_stack(np.where(mask))
                n = len(coords)
                sizes.append(n)
                z0, y0, x0 = coords.min(axis=0); z1, y1, x1 = coords.max(axis=0)
                rows.append({
                    'threshold': float(threshold), 'connectivity': int(connectivity),
                    'component_id': int(cid), 'n_voxels': n,
                    'volume_m3': float(n * np.prod(spacing)),
                    'fraction_of_threshold_volume': n / max(total, 1),
                    'z_min_index': int(z0), 'z_max_index': int(z1),
                    'y_min_index': int(y0), 'y_max_index': int(y1),
                    'x_min_index': int(x0), 'x_max_index': int(x1),
                    'z_extent_m': float((z1 - z0 + 1) * dz),
                    'y_extent_m': float((y1 - y0 + 1) * dy),
                    'x_extent_m': float((x1 - x0 + 1) * dx),
                    'prob_mean': float(prob[mask].mean()), 'prob_max': float(prob[mask].max()),
                    'touches_target_raw': bool((mask & raw).any()),
                })
            largest = max(sizes) if sizes else 0
            summary.append({
                'threshold': float(threshold), 'connectivity': int(connectivity),
                'n_high_voxels': total, 'n_components': int(n_components),
                'largest_component_voxels': int(largest),
                'largest_component_fraction': largest / max(total, 1),
                'fragmentation_index': int(n_components) / max(total, 1),
            })
    return pd.DataFrame(rows), pd.DataFrame(summary)


def analyze_semantic_artifact(artifact_path, output_dir=None, area=None):
    """Generate diagnostic CSVs/NPZ from an existing semantic artifact only."""
    artifact_path = Path(artifact_path)
    out_dir = Path(output_dir) if output_dir is not None else artifact_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(artifact_path, allow_pickle=False) as data:
        probability = data['probability_raw']
        valid = data['valid_mask'].astype(bool)
        raw = data['target_observed_raw'].astype(bool)
        train = data['target_train_dilated'].astype(bool)
        spacing = tuple(map(float, data['spacing']))
        if 'metadata_json' in data:
            raw_metadata = data['metadata_json']
            if isinstance(raw_metadata, np.ndarray) and raw_metadata.ndim == 0:
                raw_metadata = raw_metadata.item()
            if isinstance(raw_metadata, bytes):
                raw_metadata = raw_metadata.decode('utf-8')
            metadata = json.loads(str(raw_metadata))
        else:
            metadata = {}
        x, y, z = data['x_coords'], data['y_coords'], data['z_coords']
    boundary, distance = boundary_probability_report(probability, valid, spacing, raw, train)
    components, connectivity = component_report(probability, valid, spacing, target_raw=raw)
    projections = {name: valid_projection(probability, valid, name)
                   for name in ('valid_max', 'valid_zmean')}
    method_rows = []
    for name, projection in projections.items():
        finite = np.isfinite(projection)
        values = projection[finite]
        method_rows.append({'method': name, 'n_valid_cells': int(finite.sum()),
                            'prob_max': float(values.max()) if len(values) else np.nan,
                            'prob_p95': float(np.quantile(values, .95)) if len(values) else np.nan,
                            'n_ge_060': int((values >= .60).sum()) if len(values) else 0})
    boundary.to_csv(out_dir / 'boundary_probability_by_band.csv', index=False, encoding='utf-8-sig')
    components.to_csv(out_dir / 'orebody_components.csv', index=False, encoding='utf-8-sig')
    connectivity.to_csv(out_dir / 'orebody_connectivity_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(method_rows).to_csv(out_dir / 'projection_method_summary.csv', index=False, encoding='utf-8-sig')
    np.savez_compressed(out_dir / 'projection_maps.npz',
                        valid_max=projections['valid_max'], valid_zmean=projections['valid_zmean'],
                        valid_mask_2d=valid.any(axis=0), x_coords=x, y_coords=y, z_coords=z,
                        boundary_distance_m=distance)
    manifest = {'artifact': str(artifact_path), 'area': area, 'shape_zyx': list(probability.shape),
                'spacing_dxyz_m': list(spacing), 'metadata': metadata,
                'probability_source': 'probability_raw',
                'target_raw_source': 'target_observed_raw',
                'target_train_source': 'target_train_dilated'}
    with open(out_dir / 'diagnostic_manifest.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, default=str)
    return {'boundary': boundary, 'components': components,
            'connectivity': connectivity, 'projection_summary': pd.DataFrame(method_rows)}
