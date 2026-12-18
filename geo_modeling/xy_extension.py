"""Bounded post-inference XY extension of existing, separated column profiles."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def extend_column_profiles(mask, voxel_meta, radius_m, negative_mask=None):
    mask = np.asarray(mask, dtype=bool)
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if mask.ndim != 3 or spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('XY extension requires DHW mask and positive finite spacing')
    if not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError('XY extension radius must be finite and nonnegative')
    added = np.zeros_like(mask)
    footprint = mask.any(axis=0)
    audit = {'radius_m': float(radius_m), 'role': 'bounded_inferred_xy_extrapolation_not_observed_truth',
             'uses_probability_or_prior': False, 'z_dilation': False,
             'method': 'nearest_existing_column_profile_outside_existing_footprint',
             'source_columns': int(footprint.sum()), 'added_columns': 0, 'added_voxels': 0}
    if radius_m == 0 or not footprint.any():
        return added, audit
    distance, nearest = distance_transform_edt(~footprint, sampling=spacing[1::-1], return_indices=True)
    rows, columns = np.where(~footprint & (distance <= radius_m))
    added[:, rows, columns] = mask[:, nearest[0, rows, columns], nearest[1, rows, columns]]
    edge_control = np.zeros(footprint.shape, dtype=bool)
    control_columns = voxel_meta.get('interpretation_control_columns')
    if control_columns is not None:
        edge_control = np.asarray(control_columns, dtype=bool)
        if edge_control.shape != footprint.shape:
            raise ValueError('interpretation_control_columns shape mismatch in XY extension')
    outer_ring = np.zeros_like(footprint)
    outer_ring[[0, -1], :] = True
    outer_ring[:, [0, -1]] = True
    permitted_edge = (distance_transform_edt(~edge_control, sampling=spacing[1::-1]) <= radius_m
                      if edge_control.any() else np.zeros_like(footprint))
    added &= ~(outer_ring & ~permitted_edge)[None, :, :]
    audit['outermost_xy_ring_policy'] = 'allowed_only_within_radius_of_control_columns'
    for name, invert in (('inference_domain_mask', False), ('padding_mask', True)):
        values = voxel_meta.get(name)
        if values is not None:
            values = np.asarray(values, dtype=bool)
            if values.shape != mask.shape:
                raise ValueError(f'{name} shape mismatch in XY extension')
            added &= ~values if invert else values
    if negative_mask is not None:
        negative_mask = np.asarray(negative_mask, dtype=bool)
        if negative_mask.shape != mask.shape:
            raise ValueError('negative mask shape mismatch in XY extension')
        added &= ~negative_mask
    audit.update(added_columns=int(added.any(axis=0).sum()), added_voxels=int(added.sum()))
    return added, audit
