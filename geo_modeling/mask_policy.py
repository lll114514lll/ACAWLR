"""Resolve Area2 post-inference geometry from physical grid/support parameters."""

import numpy as np

from ..voxel_prediction_config import AREA_VOXEL_CONFIG


def resolve_interpretation_mask_policy(area, voxel_meta):
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Mask policy requires positive finite dx, dy, dz')
    try:
        area_key = int(area)
    except (ValueError, TypeError):
        area_key = area
    config = AREA_VOXEL_CONFIG.get(area_key, {})
    settings = config.get('post_inference_geometry')
    policy = {'area': area_key, 'spacing_m': spacing.tolist(), 'boundary_m': 100.,
              'lateral_gap_m': 100., 'z_buffer_m': 5., 'min_vertical_gap_m': 5.,
              'policy': 'unchanged_default_post_inference_geometry',
              'uses_probability_threshold_to_fit_mask': False,
              'uses_sheet7': False, 'affects_training_labels': False}
    lateral = config.get('observed_lateral_geometry', {})
    lateral_values = np.asarray([lateral.get('max_distance_m', 0.),
                                lateral.get('width_cells', 2.) * max(spacing[:2]),
                                lateral.get('vertical_tolerance_m', 60.),
                                lateral.get('max_slope', .2)], dtype=float)
    if not np.isfinite(lateral_values).all() or lateral_values[0] < 0 or (lateral_values[1:] <= 0).any():
        raise ValueError('Observed lateral geometry requires finite nonnegative distance and positive constraints')
    policy.update(zip(('observed_lateral_max_m', 'observed_lateral_width_m',
                       'observed_lateral_vertical_m', 'observed_lateral_slope'), lateral_values.tolist()))
    extension_cells = float(config.get('interpretation_xy_extension_cells', 0.))
    if not np.isfinite(extension_cells) or extension_cells < 0:
        raise ValueError('XY interpretation extension must be finite and nonnegative')
    policy['xy_extension_m'] = min(extension_cells * max(spacing[:2]),
                                   float(config.get('bandwidth_m', [np.inf])[0]))
    if settings is None:
        return policy
    factors = np.asarray([settings[name] for name in ('boundary_cells', 'lateral_gap_cells',
                          'z_buffer_cells', 'min_vertical_gap_cells')], dtype=float)
    if not np.isfinite(factors).all() or (factors < 0).any():
        raise ValueError('Mask policy cell factors must be nonnegative and finite')
    bandwidth_xy = float(config['bandwidth_m'][0])
    training_support = float(settings['xy_support_radius_m'])
    boundary_cap = float(settings.get('boundary_max_m', bandwidth_xy))
    lateral_cap = float(settings.get('lateral_gap_max_m', training_support))
    if not np.isfinite([boundary_cap, lateral_cap]).all() or min(boundary_cap, lateral_cap) <= 0:
        raise ValueError('Mask physical caps must be positive and finite')
    if not np.isfinite([bandwidth_xy, training_support]).all() or min(bandwidth_xy, training_support) <= 0:
        raise ValueError('Mask support/bandwidth must be positive and finite')
    horizontal_cell = float(max(spacing[:2]))
    policy.update(boundary_m=min(factors[0] * horizontal_cell, bandwidth_xy, boundary_cap),
                  lateral_gap_m=min(factors[1] * horizontal_cell, bandwidth_xy, training_support, lateral_cap),
                  z_buffer_m=float(factors[2] * spacing[2]),
                  min_vertical_gap_m=float(factors[3] * spacing[2]),
                  bandwidth_xy_m=bandwidth_xy, training_support_radius_m=training_support,
                  policy='area_config_cells_capped_by_physical_support',
                  effective_boundary_cells=min(factors[0] * horizontal_cell, bandwidth_xy, boundary_cap) / horizontal_cell,
                  effective_lateral_gap_cells=min(factors[1] * horizontal_cell, bandwidth_xy, training_support, lateral_cap) / horizontal_cell)
    return policy


def stratiform_mask_kwargs(policy):
    return {name: policy[name] for name in ('lateral_gap_m', 'z_buffer_m', 'min_vertical_gap_m',
                'xy_extension_m',
                'observed_lateral_max_m', 'observed_lateral_width_m',
                'observed_lateral_vertical_m', 'observed_lateral_slope')}
