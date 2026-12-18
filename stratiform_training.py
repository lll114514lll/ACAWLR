"""Bounded XY evidence regularization derived only from a training fold."""

import numpy as np
from scipy.spatial import cKDTree


def build_training_layer_constraints(target, observation_mask, voxel_meta,
                                     max_distance_m=100.0, corridor_width_m=None):
    target = np.asarray(target)
    observed = np.asarray(observation_mask, dtype=bool)
    if target.ndim != 3 or observed.shape != target.shape:
        raise ValueError('training target and observation mask must share a 3-D grid')
    if not np.isfinite(max_distance_m) or max_distance_m <= 0:
        raise ValueError('max_distance_m must be positive and finite')
    corridor_width_m = (max(voxel_meta['spacing'][:2]) if corridor_width_m is None
                        else float(corridor_width_m))
    if not np.isfinite(corridor_width_m) or corridor_width_m <= 0:
        raise ValueError('corridor_width_m must be positive and finite')
    if observed.any() and not np.isfinite(target[observed]).all():
        raise ValueError('observed training targets must be finite')
    positive = observed & (target > 0)
    hole_index = voxel_meta.get('observation_hole_index')
    if hole_index is None or np.asarray(hole_index).shape != target.shape:
        raise ValueError('training constraints require fold-local observation_hole_index')
    hole_index = np.asarray(hole_index)
    coordinates = np.meshgrid(voxel_meta['y_coords'], voxel_meta['x_coords'], indexing='ij')
    queries = np.column_stack([coordinates[1].ravel(), coordinates[0].ravel()])
    if coordinates[0].shape != target.shape[1:]:
        raise ValueError('training XY coordinates do not match target grid')
    layer_mask = np.zeros_like(observed)
    for depth_index in range(target.shape[0]):
        positive_flat = positive[depth_index].ravel()
        source_points = queries[positive_flat]
        source_holes = hole_index[depth_index].ravel()[positive_flat]
        anchors = np.asarray([source_points[source_holes == code].mean(axis=0)
                              for code in np.unique(source_holes[source_holes >= 0])])
        if len(anchors) < 2:
            continue
        distances, indices = cKDTree(anchors).query(queries, k=2)
        nearest = anchors[indices[:, 0]]
        second = anchors[indices[:, 1]]
        segment = second - nearest
        length_squared = np.sum(segment * segment, axis=1)
        fraction = np.sum((queries - nearest) * segment, axis=1) / np.maximum(length_squared, 1e-12)
        between = (fraction >= 0) & (fraction <= 1)
        projection = nearest + np.clip(fraction, 0, 1)[:, None] * segment
        perpendicular = np.linalg.norm(queries - projection, axis=1)
        allowed = ((distances[:, 1] <= max_distance_m) & between &
                   (perpendicular <= corridor_width_m))
        layer_mask[depth_index] = allowed.reshape(target.shape[1:])
    layer_mask &= ~(observed & ~positive)
    before = np.cumsum(positive, axis=0) > 0
    after = np.cumsum(positive[::-1], axis=0)[::-1] > 0
    protected_gap = observed & ~positive & before & after
    inference = voxel_meta.get('inference_domain_mask')
    padding = voxel_meta.get('padding_mask')
    for values, invert in ((inference, False), (padding, True)):
        if values is not None:
            values = np.asarray(values, dtype=bool)
            if values.shape != target.shape:
                raise ValueError('training domain shape mismatch')
            layer_mask &= ~values if invert else values
            protected_gap &= ~values if invert else values
    edges = (int((layer_mask[:, 1:, :] & layer_mask[:, :-1, :]).sum()) +
             int((layer_mask[:, :, 1:] & layer_mask[:, :, :-1]).sum()))
    return {'layer_mask': layer_mask, 'protected_gap': protected_gap,
            'audit': {'source': 'training_fold_observed_labels_only',
                      'uses_sheet7': False, 'uses_full_area_geo_mask': False,
                      'xy_support_radius_m': float(max_distance_m),
                      'xy_corridor_width_m': corridor_width_m,
                      'unknown_layer_role': 'soft_positive_regularization_not_classification_labels',
                      'layer_voxels': int(layer_mask.sum()), 'xy_edges': edges,
                      'protected_gap_voxels': int(protected_gap.sum()),
                      'z_connection_edges': 0, 'unknown_voxels_are_not_negative': True}}
