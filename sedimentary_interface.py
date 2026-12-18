"""Fold-local, experimental sedimentary geometry; never mineralization labels."""

import contextlib
import hashlib
import io
import os

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree

from .spatial_priors import _lithologic_interface_class


CHANNELS = (
    'interface_distance_signed', 'interface_distance_abs',
    'interface_normal_x', 'interface_normal_y', 'interface_normal_z',
    'interface_available', 'interface_confidence', 'interface_extrapolated',
)
DEFAULTS = {
    'enabled': False, 'support_radius_m': 1500., 'distance_scale_m': 20.,
    'correlation_tolerance_m': 20., 'min_holes': 4,
    'resolution': (20, 20, 64), 'area2_weight': .5,
    'tangent_weight': .02, 'cross_weight': .002, 'cross_tolerance': .25,
}


def experiment_config(config=None):
    values = {**DEFAULTS, **(config or {})}
    if config is None:
        values['enabled'] = os.environ.get('ACAWLR_SEDIMENTARY_EXPERIMENT', '0') == '1'
    for name in ('support_radius_m', 'distance_scale_m', 'correlation_tolerance_m'):
        if not np.isfinite(values[name]) or values[name] <= 0:
            raise ValueError(f'{name} must be positive and finite')
    for name in ('area2_weight', 'cross_tolerance'):
        if not np.isfinite(values[name]) or not 0 <= values[name] <= 1:
            raise ValueError(f'{name} must be within [0,1]')
    for name in ('tangent_weight', 'cross_weight'):
        if not np.isfinite(values[name]) or values[name] < 0:
            raise ValueError(f'{name} must be nonnegative and finite')
    if values['min_holes'] < 3 or int(values['min_holes']) != values['min_holes']:
        raise ValueError('min_holes must be an integer >=3')
    if len(values['resolution']) != 3 or any(int(size) != size or size < 3 for size in values['resolution']):
        raise ValueError('resolution must contain three integers >=3')
    return values


def contact_points(frame):
    from .data_utils import parse_lithology
    records = []
    for (area, hole), group in frame.groupby(['mining_area', 'hole_id'], sort=True):
        group = group.sort_values('depth_from', kind='mergesort')
        states = [_lithologic_interface_class(
            parse_lithology(value)[1] or parse_lithology(value)[0]) for value in group['rock_type']]
        for position in range(len(group) - 1):
            left, right = group.iloc[position], group.iloc[position + 1]
            if states[position] is None or states[position + 1] is None or states[position] == states[position + 1]:
                continue
            endpoints = np.asarray([left['depth_to'], right['depth_from']], float)
            if not np.isfinite(endpoints).all() or abs(endpoints[0] - endpoints[1]) > .01:
                continue
            xyz = np.asarray([left['x'], left['y'], left['elevation'] - endpoints.mean()], float)
            if not np.isfinite(xyz).all():
                continue
            records.append({'area': area, 'hole': str(hole).strip().casefold(),
                            'x': xyz[0], 'y': xyz[1], 'z': xyz[2],
                            'direction': int(states[position + 1] - states[position])})
    return pd.DataFrame(records, columns=['area', 'hole', 'x', 'y', 'z', 'direction'])


def select_contact_horizon(frame, config=None):
    settings = experiment_config(config)
    points = contact_points(frame)
    candidates = []
    for direction, group in points.groupby('direction', sort=True):
        for elevation in group['z'].to_numpy():
            selected = group[np.abs(group['z'] - elevation) <= settings['correlation_tolerance_m']].copy()
            selected['offset'] = np.abs(selected['z'] - elevation)
            selected = selected.sort_values(['offset', 'hole']).drop_duplicates(['area', 'hole'])
            xyz = selected[['x', 'y', 'z']].to_numpy(float)
            if len(xyz) < settings['min_holes'] or np.linalg.matrix_rank(xyz[:, :2] - xyz[:, :2].mean(axis=0)) < 2:
                continue
            matrix = np.column_stack([xyz[:, :2] - xyz[:, :2].mean(axis=0), np.ones(len(xyz))])
            residual = float(np.sqrt(np.mean((matrix @ np.linalg.lstsq(matrix, xyz[:, 2], rcond=None)[0] - xyz[:, 2]) ** 2)))
            candidates.append(((-len(xyz), residual, float(elevation), int(direction)), selected))
    if not candidates:
        raise ValueError('no candidate interface with sufficient independent non-collinear training holes')
    return min(candidates, key=lambda candidate: candidate[0])[1].drop(columns='offset')


class SedimentaryInterface:
    def __init__(self, state):
        self.state = state
        self.settings = state['settings']
        self.controls = np.asarray(state['controls'], float)
        self.tree = cKDTree(self.controls[:, :2])
        self.hull = Delaunay(self.controls[:, :2])
        self.axes = tuple(np.asarray(axis, float) for axis in state['axes'])
        self.fields = {name: RegularGridInterpolator(
            self.axes, np.asarray(values, float), bounds_error=False, fill_value=np.nan)
            for name, values in state['fields'].items()}

    @classmethod
    def fit(cls, frame, config=None, *, bounds=None):
        settings = experiment_config(config)
        areas = frame['mining_area'].dropna().unique()
        if len(areas) != 1:
            raise ValueError('sedimentary interface must be fitted to exactly one area')
        selected = select_contact_horizon(frame, settings)
        controls = selected[['x', 'y', 'z']].to_numpy(float)
        center = controls.mean(axis=0)
        matrix = np.column_stack([controls[:, :2] - center[:2], np.ones(len(controls))])
        slopes = np.linalg.lstsq(matrix, controls[:, 2], rcond=None)[0]
        residual = float(np.sqrt(np.mean((matrix @ slopes - controls[:, 2]) ** 2)))
        heldout_errors = []
        for index in range(len(controls)):
            retained = np.arange(len(controls)) != index
            if np.linalg.matrix_rank(matrix[retained]) == 3:
                fitted = np.linalg.lstsq(matrix[retained], controls[retained, 2], rcond=None)[0]
                heldout_errors.append(float(matrix[index] @ fitted - controls[index, 2]))
        support_residual = (float(np.sqrt(np.mean(np.square(heldout_errors))))
                            if heldout_errors else settings['distance_scale_m'])
        normal = np.array([-slopes[0], -slopes[1], 1.])
        normal /= np.linalg.norm(normal)
        if bounds is None:
            margin = settings['support_radius_m']
            bounds = [[controls[:, axis].min() - margin, controls[:, axis].max() + margin] for axis in range(2)]
            bounds.append([controls[:, 2].min() - 100., controls[:, 2].max() + 100.])
        limits = np.asarray(bounds, float)
        if limits.shape != (3, 2) or not np.isfinite(limits).all() or np.any(limits[:, 1] <= limits[:, 0]):
            raise ValueError('interface bounds must contain three increasing finite axis pairs')
        axes = tuple(np.linspace(lower, upper, size) for (lower, upper), size in zip(bounds, settings['resolution']))
        from .geo_modeling.gempy_models import require_gempy
        gp = require_gempy()
        points = gp.data.SurfacePointsTable.from_arrays(
            x=controls[:, 0], y=controls[:, 1], z=controls[:, 2], names=np.full(len(controls), 'sedimentary_contact'))
        orientations = gp.data.OrientationsTable.from_arrays(
            x=np.array([center[0]]), y=np.array([center[1]]), z=np.array([center[2]]),
            G_x=np.array([normal[0]]), G_y=np.array([normal[1]]), G_z=np.array([normal[2]]),
            names=np.array(['sedimentary_contact']))
        with contextlib.redirect_stdout(io.StringIO()):
            model = gp.create_geomodel(
                project_name='fold_local_sedimentary_contact',
                extent=[value for pair in bounds for value in pair], resolution=list(settings['resolution']),
                structural_frame=gp.data.StructuralFrame.from_data_tables(points, orientations))
            solution = gp.compute_model(model)
        scalar = np.asarray(solution.raw_arrays.scalar_field_matrix[0], float).reshape(settings['resolution'])
        level = float(np.asarray(solution.raw_arrays.scalar_field_at_surface_points[0]).reshape(-1)[0])
        axes = tuple(np.linspace(pair[0] + step / 2, pair[1] - step / 2, size)
                     for pair, step, size in zip(bounds, [(upper - lower) / size for (lower, upper), size in zip(bounds, settings['resolution'])], settings['resolution']))
        gradient = np.gradient(scalar, *axes, edge_order=1)
        magnitude = np.sqrt(sum(values ** 2 for values in gradient))
        valid = np.isfinite(magnitude) & (magnitude > 1e-12)
        orientation_sign = 1. if np.nanmedian(gradient[2]) >= 0 else -1.
        distance = np.divide(orientation_sign * (scalar - level), magnitude,
                             out=np.full_like(scalar, np.nan), where=valid)
        fields = {'distance': distance}
        fields.update({f'normal_{axis}': np.divide(orientation_sign * values, magnitude,
                       out=np.full_like(values, np.nan), where=valid)
                       for axis, values in zip(('x', 'y', 'z'), gradient)})
        state = {'settings': settings, 'controls': controls, 'axes': axes, 'fields': fields,
                 'area': str(areas[0]), 'residual_m': max(residual, support_residual),
                 'training_residual_m': residual, 'loo_plane_residual_m': support_residual,
                 'fit_holes': sorted(set(frame['hole_id'].astype(str).str.strip().str.casefold())),
                 'control_holes': selected['hole'].tolist(),
                 'source': 'training_fold_Sheet1_lithology_only',
                 'correlation': 'exploratory_same_transition_elevation_window_not_validated_stratigraphy',
                 'distance_semantics': 'first_order_implicit_level_over_gradient_metres_not_exact_signed_distance',
                 'uses_mineralization_labels': False}
        state['fingerprint'] = hashlib.sha256(
            controls.tobytes() + repr(settings).encode() + repr(state['fit_holes']).encode()).hexdigest()
        return cls(state)

    def sample(self, xyz):
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        result = np.zeros((len(xyz), len(CHANNELS)), np.float32)
        result[:, 7] = 1.
        if not len(xyz):
            return result
        distance = self.fields['distance'](xyz)
        normals = np.column_stack([self.fields[f'normal_{axis}'](xyz) for axis in ('x', 'y', 'z')])
        inside = self.hull.find_simplex(xyz[:, :2]) >= 0
        nearest = self.tree.query(xyz[:, :2])[0]
        density = self.tree.query_ball_point(xyz[:, :2], self.settings['support_radius_m'], return_length=True)
        available = np.isfinite(distance) & np.isfinite(normals).all(axis=1) & (np.linalg.norm(normals, axis=1) > 1e-6)
        confidence = (np.exp(-nearest / self.settings['support_radius_m']) *
                      np.minimum(density / self.settings['min_holes'], 1.) *
                      np.exp(-self.state['residual_m'] / self.settings['distance_scale_m']))
        if float(self.state['area']) == 2.:
            confidence *= self.settings['area2_weight']
        confidence *= inside & available
        confidence *= np.exp(-np.nan_to_num(np.abs(distance), nan=0.) / self.settings['distance_scale_m'])
        result[available, 0] = distance[available]
        result[available, 1] = np.abs(distance[available])
        result[available, 2:5] = normals[available] / np.linalg.norm(normals[available], axis=1)[:, None]
        result[:, 5] = available
        result[:, 6] = confidence
        result[:, 7] = ~inside | ~available
        return result

    def prior_features(self, xyz, include_availability=True):
        sampled = self.sample(xyz)
        confidence = sampled[:, 6:7]
        features = np.column_stack([np.tanh(sampled[:, 0] / self.settings['distance_scale_m']) * confidence[:, 0],
                                np.tanh(sampled[:, 1] / self.settings['distance_scale_m']) * confidence[:, 0],
                                sampled[:, 2:5] * confidence, sampled[:, 5:]])
        if not include_availability:
            features[:, 5] = 0.
            features[:, 7] = 0.
        return features


def append_voxel_fields(result, model):
    geo, target, meta = result
    shape = target.shape
    depth, row, column = np.meshgrid(meta['z_coords'], meta['y_coords'], meta['x_coords'], indexing='ij')
    fields = (model.sample(np.column_stack([column.ravel(), row.ravel(), depth.ravel()])).T.reshape((8,) + shape)
              if model is not None else np.zeros((8,) + shape, np.float32))
    if model is None:
        fields[7] = 1.
    allowed = ~np.asarray(meta.get('padding_mask', np.zeros(shape, bool)), bool)
    fields[:, ~allowed] = 0.
    fields[7, ~allowed] = 1.
    old_core = meta['channel_slices']['core'].stop
    original_names = list(meta['all_channel_names'])
    existing = original_names.index('interface_available') if 'interface_available' in original_names[:old_core] else None
    names = list(CHANNELS)
    if existing is not None:
        geo = geo.copy()
        geo[existing] = fields[5]
        fields = np.delete(fields, 5, axis=0)
        names.remove('interface_available')
    added = len(names)
    geo = np.concatenate([geo[:old_core], fields, geo[old_core:]], axis=0)
    meta['core_channel_names'] = list(meta['core_channel_names']) + names
    meta['all_channel_names'] = original_names[:old_core] + names + original_names[old_core:]
    meta['name_to_idx'] = {name: index for index, name in enumerate(meta['all_channel_names'])}
    meta['idx_to_name'] = {index: name for name, index in meta['name_to_idx'].items()}
    meta['channel_slices'] = {name: slice(bounds.start + (added if name != 'core' else 0), bounds.stop + added)
                            for name, bounds in meta['channel_slices'].items()}
    for name in ('thickness_channel_idx', 'lith_thick_channel_idx'):
        if name in meta:
            meta[name] += added
    for name in ('thickness_channel_slice', 'lith_thick_channel_slice'):
        if name in meta:
            bounds = meta[name]
            meta[name] = slice(bounds.start + added, bounds.stop + added)
    meta['sedimentary_interface'] = ({name: value for name, value in model.state.items() if name not in ('axes', 'fields')}
                                    if model is not None else {'status': 'unavailable', 'source': 'training_fold_only'})
    if model is not None:
        meta['sedimentary_interface']['controls'] = model.controls.tolist()
    meta['sedimentary_constraint_fields'] = {
        name: geo[meta['name_to_idx'][name]].copy() for name in CHANNELS}
    if model is not None:
        confidence = meta['sedimentary_constraint_fields']['interface_confidence']
        for name in CHANNELS[:2]:
            index = meta['name_to_idx'][name]
            geo[index] = np.tanh(geo[index] / model.settings['distance_scale_m']) * confidence
        for name in CHANNELS[2:5]:
            index = meta['name_to_idx'][name]
            geo[index] *= confidence
    for name in ('interface_available', 'interface_extrapolated'):
        geo[meta['name_to_idx'][name]] = 0.
    meta['sedimentary_interface']['availability_input_policy'] = 'audit_and_constraint_fields_only'
    meta['sedimentary_interface']['input_transform'] = 'tanh_metric_distance_over_scale_and_normals_times_confidence'
    return geo, target, meta


def geometry_loss(logits, fields, config=None):
    import torch
    settings = experiment_config(config)
    zero = logits.sum() * 0.
    if fields is None or not settings['enabled']:
        return zero
    probability = torch.sigmoid(logits).squeeze(1)
    confidence = fields['interface_confidence'].to(logits.device)
    signed = fields['interface_distance_signed'].to(logits.device)
    if confidence.shape != probability.shape or signed.shape != probability.shape:
        raise ValueError('sedimentary fields must match prediction shape')
    tangent, cross = zero, zero
    tangent_count, cross_count = 0, 0
    for axis, normal_name in ((1, 'z'), (2, 'y'), (3, 'x')):
        left = [slice(None)] * 4
        right = [slice(None)] * 4
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        normal = fields[f'interface_normal_{normal_name}'].to(logits.device)
        weight = torch.minimum(confidence[left], confidence[right])
        crossing = signed[left] * signed[right] < 0
        tangent_weights = weight * (1. - .5 * (normal[left].square() + normal[right].square())).clamp(0, 1) * ~crossing
        cross_weights = weight * .5 * (normal[left].square() + normal[right].square()) * crossing
        if 'observed_positive' in fields:
            positive = fields['observed_positive'].to(logits.device).bool()
            cross_weights = cross_weights * ~(positive[left] & positive[right])
        tangent = tangent + (tangent_weights * (probability[left] - probability[right]).abs()).sum()
        cross = cross + (cross_weights * (probability[left] * probability[right] - settings['cross_tolerance']).clamp_min(0)).sum()
        tangent_count += int((tangent_weights > 0).sum().item())
        cross_count += int((cross_weights > 0).sum().item())
    return (settings['tangent_weight'] * tangent / max(tangent_count, 1) +
            settings['cross_weight'] * cross / max(cross_count, 1))
