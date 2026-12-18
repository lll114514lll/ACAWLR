"""Explicit, shared domains for voxel figures and geometric volume exports."""

import numpy as np
import pandas as pd


DISPLAY_LEVELS = (0.50, 0.70, 0.90)
LEVEL_COLORS = ('#2ca25f', '#fdae6b', '#de2d26')


def output_domains(probability, voxel_meta, geo_mask=None):
    probability = np.asarray(probability)
    prediction = np.isfinite(probability)
    for key, invert in (('inference_domain_mask', False), ('padding_mask', True)):
        values = voxel_meta.get(key)
        if values is not None:
            values = np.asarray(values, dtype=bool)
            if values.shape != probability.shape:
                raise ValueError(f'{key} shape does not match probability')
            prediction &= ~values if invert else values
    observed_support = voxel_meta.get('support_mask', voxel_meta.get('valid_mask'))
    support = np.zeros_like(prediction)
    if observed_support is not None:
        observed_support = np.asarray(observed_support, dtype=bool)
        if observed_support.shape != probability.shape:
            raise ValueError('support_mask shape does not match probability')
        support = prediction & observed_support
    domains = {'prediction': prediction, 'support': support,
               'extrapolation': prediction & ~support}
    if geo_mask is not None:
        geo_mask = np.asarray(geo_mask, dtype=bool)
        if geo_mask.shape != probability.shape:
            raise ValueError('geo_mask shape does not match probability')
        domains['geology'] = prediction & geo_mask
        domains['support_geology'] = support & geo_mask
    return domains


def output_metadata(probability, voxel_meta, domain='prediction', geo_mask=None):
    domains = output_domains(probability, voxel_meta, geo_mask)
    if domain not in domains:
        raise ValueError(f'Output domain unavailable: {domain}')
    metadata = dict(voxel_meta)
    metadata.update(valid_mask=domains[domain], support_mask=domains['support'],
                    output_domain=domain)
    return metadata


def masked_max_projection(probability, domain_mask):
    probability = np.asarray(probability)
    domain = np.asarray(domain_mask, dtype=bool)
    if probability.ndim != 3 or domain.shape != probability.shape:
        raise ValueError('projection requires matching DHW probability and domain')
    domain = domain & np.isfinite(probability)
    maximum = np.max(np.where(domain, probability, -np.inf), axis=0)
    return np.where(np.isfinite(maximum), maximum, np.nan)


def _boundary_control_connections(core, boundary, control_columns, spacing, boundary_m):
    from heapq import heappop, heappush
    from itertools import product
    from scipy.ndimage import binary_dilation

    restored = np.zeros_like(core)
    targets = core & boundary & control_columns[None]
    interior = core & ~boundary
    if not targets.any() or not interior.any():
        return restored
    edge = core & boundary
    seeds = edge & binary_dilation(interior, structure=np.ones((3, 3, 3), dtype=bool))
    if not seeds.any():
        return restored
    offsets = [(offset, float(np.linalg.norm(np.asarray(offset) * spacing[::-1])))
               for offset in product((-1, 0, 1), repeat=3) if any(offset)]
    shape = core.shape
    limit = boundary_m + float(np.linalg.norm(spacing[:2]))
    distances = {}
    parents = {}
    pending = []
    for point in map(tuple, np.argwhere(seeds)):
        nearest = np.inf
        for offset, step in offsets:
            neighbour = tuple(point[axis] + offset[axis] for axis in range(3))
            if (all(0 <= neighbour[axis] < shape[axis] for axis in range(3))
                    and interior[neighbour]):
                nearest = min(nearest, step)
        distances[point] = nearest
        parents[point] = None
        heappush(pending, (nearest, point))
    while pending:
        distance, point = heappop(pending)
        if distance != distances[point] or distance > limit:
            continue
        for offset, step in offsets:
            neighbour = tuple(point[axis] + offset[axis] for axis in range(3))
            if (not all(0 <= neighbour[axis] < shape[axis] for axis in range(3))
                    or not edge[neighbour]):
                continue
            candidate = distance + step
            if candidate <= limit and candidate < distances.get(neighbour, np.inf):
                distances[neighbour] = candidate
                parents[neighbour] = point
                heappush(pending, (candidate, neighbour))
    for target in map(tuple, np.argwhere(targets)):
        if target not in parents:
            continue
        point = target
        while point is not None and not restored[point]:
            restored[point] = True
            point = parents[point]
    return restored


def interpretation_domains(probability, voxel_meta, geo_mask, boundary_m=100., control_columns=None):
    from scipy.ndimage import distance_transform_edt

    if geo_mask is None:
        raise ValueError('geology unavailable; raw prediction is not a main-map fallback')
    if np.asarray(probability).ndim != 3:
        raise ValueError('interpretation requires DHW probability')
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('spacing must contain positive finite dx, dy, dz')
    if not np.isfinite(boundary_m) or boundary_m < 0:
        raise ValueError('boundary_m must be nonnegative and finite')
    domains = output_domains(probability, voxel_meta, geo_mask)
    original_core = domains['geology']
    xy_domain = domains['prediction'].any(axis=0)
    distance = distance_transform_edt(
        np.pad(xy_domain, 1, constant_values=False), sampling=spacing[1::-1])[1:-1, 1:-1]
    boundary = domains['prediction'] & (distance[None] <= boundary_m)
    control = voxel_meta.get('classification_observation_mask')
    if control_columns is None and control is not None:
        control = np.asarray(control, dtype=bool)
        if control.shape != np.asarray(probability).shape:
            raise ValueError('classification observation shape mismatch')
        control_columns = control.any(axis=0)
    control_connections = np.zeros_like(original_core)
    if control_columns is None:
        edge_allowed = np.ones_like(original_core)
    else:
        control_columns = np.asarray(control_columns, dtype=bool)
        if control_columns.shape != original_core.shape[1:]:
            raise ValueError('control columns shape mismatch')
        edge_allowed = ~boundary | control_columns[None]
        control_connections = _boundary_control_connections(
            original_core, boundary, control_columns, spacing, boundary_m) & ~edge_allowed
        edge_allowed |= control_connections
    core = original_core & edge_allowed
    candidates = domains['support'] & ~original_core & edge_allowed
    domains['geology'] = core
    domains['support_geology'] = domains['support'] & core
    domains.update(prediction_candidates=candidates,
                   geology_with_candidates=core | candidates,
                   interpretation_excluded=domains['prediction'] & ~(core | candidates),
                   boundary=boundary, boundary_removed=domains['prediction'] & ~edge_allowed,
                   boundary_control_connections=control_connections,
                   geology_before_boundary=original_core)
    return domains


def interpretation_audit(probability, voxel_meta, geo_mask, area_label, boundary_m=100., control_columns=None):
    domains = interpretation_domains(probability, voxel_meta, geo_mask, boundary_m, control_columns)
    cell_volume = float(np.prod(voxel_meta['spacing']))
    rows = []
    for name in ('prediction', 'geology', 'prediction_candidates',
                 'geology_with_candidates', 'interpretation_excluded', 'boundary_removed'):
        for threshold in DISPLAY_LEVELS:
            high = domains[name] & (probability >= threshold)
            rows.append({'area': area_label, 'domain': name, 'threshold': threshold,
                         'orebody_voxels': int(high.sum()),
                         'xy_columns': int(high.any(axis=0).sum()),
                         'boundary_voxels': int((high & domains['boundary']).sum()),
                         'orebody_volume_m3': int(high.sum()) * cell_volume,
                         'quantity_role': 'diagnostic_threshold_geometry_not_reserves'})
    return pd.DataFrame(rows)


def volume_by_domain(probability, voxel_meta, area_label, geo_mask=None):
    domains = output_domains(probability, voxel_meta, geo_mask)
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('spacing must contain positive finite dx, dy, dz')
    cell_volume = float(np.prod(spacing))
    rows = []
    for name, domain in domains.items():
        valid_count = int(domain.sum())
        for threshold in DISPLAY_LEVELS:
            count = int((domain & (probability >= threshold)).sum())
            rows.append({'area': area_label, 'domain': name, 'threshold': threshold,
                         'study_valid_voxels': valid_count, 'orebody_voxels': count,
                         'study_volume_m3': valid_count * cell_volume,
                         'orebody_volume_m3': count * cell_volume,
                         'occupancy_ratio': count / valid_count if valid_count else 0.0,
                         'occupancy_percent': 100.0 * count / valid_count if valid_count else 0.0,
                         'quantity_role': 'diagnostic_threshold_geometry_not_reserves'})
    return pd.DataFrame(rows)


def range_by_domain(probability, voxel_meta, area_label, domain_mask,
                    thresholds=DISPLAY_LEVELS):
    """Return physical XYZ bounds and occupied volume for each probability level."""
    probability = np.asarray(probability, dtype=float)
    domain = np.asarray(domain_mask, dtype=bool)
    if probability.ndim != 3 or domain.shape != probability.shape:
        raise ValueError('range requires matching DHW probability and domain')
    coordinates = [np.asarray(voxel_meta[key], dtype=float)
                   for key in ('z_coords', 'y_coords', 'x_coords')]
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    cell_volume = float(np.prod(spacing))
    rows = []
    for threshold in thresholds:
        selected = domain & np.isfinite(probability) & (probability >= float(threshold))
        indices = np.argwhere(selected)
        if len(indices):
            z, y, x = (coordinates[axis][indices[:, axis]] for axis in range(3))
            bounds = dict(x_min=float(x.min()), x_max=float(x.max()),
                          y_min=float(y.min()), y_max=float(y.max()),
                          z_min=float(z.min()), z_max=float(z.max()))
        else:
            bounds = {key: np.nan for key in
                      ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')}
        rows.append({'area': area_label, 'threshold': float(threshold),
                     'voxel_count': int(len(indices)),
                     'volume_m3': float(len(indices) * cell_volume),
                     'xy_column_count': int(selected.any(axis=0).sum()), **bounds})
    return pd.DataFrame(rows)

