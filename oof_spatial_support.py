"""Fold-local physical support and planar Sheet7 soft evidence."""

import hashlib

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay, QhullError, cKDTree


DEFAULT_SUPPORT_CONFIG = {
    'xy_bandwidth_m': 200.0,
    'z_bandwidth_m': 20.0,
    'nearest_distance_scale_m': 200.0,
    'control_radius_m': 50.0,
    'local_radius_m': 1000.0,
    'min_local_holes': 2,
    'sheet7_source_independent': False,
}
PRIOR_COLUMNS = ['aspnn_prospect', 'aspnn_sheet7_prior']
PRIOR_MASK_COLUMNS = ['aspnn_prior_available', 'aspnn_sheet7_available']
SUPPORT_COLUMNS = [
    'aspnn_nearest_hole_distance_m', 'aspnn_local_support_holes',
    'aspnn_nearest_dx_m', 'aspnn_nearest_dy_m',
    'aspnn_nearest_xy_distance_m', 'aspnn_nearest_z_distance_m',
    'aspnn_hole_support_available', 'aspnn_between_controls',
    'aspnn_sheet7_resolution_x_m', 'aspnn_sheet7_resolution_y_m',
    'aspnn_sheet7_coverage', 'aspnn_sheet7_inside_extent',
    'aspnn_nearest_interval_distance_m',
    'aspnn_nearest_hole_xy_distance_m',
    'aspnn_xy_kernel', 'aspnn_z_kernel', 'aspnn_nearest_hole_weight',
    'aspnn_local_support_weight',
]

AVAILABILITY_COLUMNS = {
    'interface_available', 'interface_extrapolated',
    'aspnn_hole_support_available', 'aspnn_between_controls',
    'aspnn_sheet7_coverage', 'aspnn_sheet7_inside_extent',
    'aspnn_sheet7_resolution_x_m', 'aspnn_sheet7_resolution_y_m',
    'valid_mask', 'classification_observation_mask', 'inference_support_mask',
    'geo_mask', 'boundary_mask', 'sheet7_available', 'sheet7_coverage',
    'sheet7_inside_extent',
    'geo_ma', 'supported_prediction_candidate',
}
UNPROVEN_INTERFACE_COLUMNS = {'dist_to_interface_log', 'dist_to_interface'}
PHYSICAL_ENCODING_COLUMNS = {
    'aspnn_xy_kernel', 'aspnn_z_kernel', 'aspnn_nearest_hole_weight',
    'aspnn_local_support_weight',
}


def shortcut_feature(column):
    name = str(column).lower()
    return (name in AVAILABILITY_COLUMNS | UNPROVEN_INTERFACE_COLUMNS or
            name.endswith('_mask') or
            ('sheet7' in name and any(token in name for token in
                                     ('coverage', 'extent', 'resolution'))))


def availability_audit(frame, columns, target_column='target'):
    records = []
    for column in columns:
        if not shortcut_feature(column) or column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce')
        target = pd.to_numeric(frame[target_column], errors='coerce')
        usable = np.isfinite(values) & np.isfinite(target)
        flag = values[usable] > 0
        labels = target[usable] > 0
        records.append({
            'column': column, 'action': 'excluded_from_residual_inputs',
            'rows': int(usable.sum()), 'available_fraction': float(flag.mean()) if len(flag) else None,
            'positive_rate_available': float(labels[flag].mean()) if flag.any() else None,
            'positive_rate_unavailable': float(labels[~flag].mean()) if (~flag).any() else None,
            'interpretation': 'shortcut_risk_not_proof_of_label_leakage',
        })
    return records


class Sheet7SoftReference:
    def __init__(self, reference):
        self.reference = reference or {}
        points = self.reference.get('points')
        if points is not None:
            frame = points[['X', 'Y', 'grid_code']].apply(pd.to_numeric, errors='coerce')
            frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=['X', 'Y'])
            frame = frame.groupby(['X', 'Y'], as_index=False)['grid_code'].mean()
            coordinates = frame[['X', 'Y']].to_numpy(float)
            values = frame['grid_code'].to_numpy(float)
            if len(coordinates) < 3:
                raise ValueError('Sheet7 requires at least three distinct XY points')
            self.interpolator = LinearNDInterpolator(coordinates, values, fill_value=np.nan)
            self.tree = cKDTree(coordinates)
            axes = [np.unique(coordinates[:, axis]) for axis in range(2)]
            self.order = 'xy'
        else:
            axes = [np.asarray(self.reference['grid_x'], float),
                    np.asarray(self.reference['grid_y'], float)]
            values = np.asarray(self.reference['grid'], float)
            if any(axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                   for axis in axes) or values.shape != (len(axes[1]), len(axes[0])):
                raise ValueError('Sheet7 grid requires finite XY axes and a matching YX field')
            for axis in range(2):
                if axes[axis][0] > axes[axis][-1]:
                    axes[axis] = axes[axis][::-1]
                    values = np.flip(values, axis=1 - axis)
                if np.any(np.diff(axes[axis]) <= 0):
                    raise ValueError('Sheet7 axes must be strictly monotonic')
            self.interpolator = RegularGridInterpolator(
                (axes[1], axes[0]), values, bounds_error=False, fill_value=np.nan)
            self.tree = None
            self.order = 'yx'
        self.resolution = tuple(float(np.median(np.diff(axis))) if len(axis) > 1 else 0.
                                for axis in axes)
        self.extent = (float(axes[0].min()), float(axes[0].max()),
                       float(axes[1].min()), float(axes[1].max()))
        digest = hashlib.sha256()
        for array in axes + [values]:
            digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            digest.update(np.ascontiguousarray(array, dtype=np.float64).tobytes())
        if points is not None:
            digest.update(np.ascontiguousarray(coordinates, dtype=np.float64).tobytes())
        self.source_fingerprint = digest.hexdigest()

    def sample(self, xy):
        xy = np.asarray(xy, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise ValueError('Sheet7 queries must be finite XY coordinates')
        xmin, xmax, ymin, ymax = self.extent
        inside = ((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) &
                  (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax))
        values = np.asarray(self.interpolator(xy if self.order == 'xy' else xy[:, ::-1])).reshape(-1)
        covered = inside & np.isfinite(values) & (values >= 0) & (values <= 1)
        if self.tree is not None:
            distance = self.tree.query(xy)[0]
            covered &= distance <= 2 * max(self.resolution)
        return values, covered, inside

    @property
    def metadata(self):
        return {'extent_xy': list(self.extent), 'resolution_xy_m': list(self.resolution),
                'source_fingerprint': self.source_fingerprint,
                'semantics': 'planar_soft_evidence_not_voxel_probability',
                'source_independent': bool(self.reference.get('source_independent', False))}


def fold_spatial_support(fit_df, query_df, spatial_columns, *, config=None,
                         sheet7=None, exclude_same_hole=False):
    settings = {**DEFAULT_SUPPORT_CONFIG, **(config or {})}
    bandwidths = [settings[name] for name in
                  ('xy_bandwidth_m', 'z_bandwidth_m', 'nearest_distance_scale_m')]
    if not np.isfinite(bandwidths).all() or min(bandwidths) <= 0:
        raise ValueError('physical distance scales must be finite and positive')
    if (not np.isfinite([settings['control_radius_m'], settings['local_radius_m'],
                         settings['min_local_holes']]).all() or
            settings['control_radius_m'] < 0 or settings['local_radius_m'] <= 0 or
            settings['min_local_holes'] < 2 or
            int(settings['min_local_holes']) != settings['min_local_holes']):
        raise ValueError('invalid fold-local support radii or hole count')
    coords = list(spatial_columns[:3])
    if len(coords) != 3:
        raise ValueError('physical support requires separate X, Y and Z coordinates')
    fit_points = fit_df[coords].to_numpy(float)
    query_points = query_df[coords].to_numpy(float)
    if not np.isfinite(fit_points).all() or not np.isfinite(query_points).all():
        raise ValueError('support coordinates must be finite')
    fit_groups = (fit_df['mining_area'].astype(str) + '|' +
                  fit_df['hole_id'].astype(str).str.strip().str.casefold()).to_numpy()
    query_groups = (query_df['mining_area'].astype(str) + '|' +
                    query_df['hole_id'].astype(str).str.strip().str.casefold()).to_numpy()
    output = pd.DataFrame(0., index=np.arange(len(query_df)), columns=SUPPORT_COLUMNS)
    batches = np.unique(query_groups) if exclude_same_hole else [None]
    for group in batches:
        rows = np.flatnonzero(query_groups == group) if group is not None else np.arange(len(query_df))
        eligible = fit_groups != group if group is not None else np.ones(len(fit_df), bool)
        points = fit_points[eligible]
        if not len(points) or not len(rows):
            continue
        holes = pd.DataFrame(points[:, :2], columns=['x', 'y'])
        holes['group'] = fit_groups[eligible]
        hole_xy = holes.groupby('group')[['x', 'y']].median().to_numpy()
        queries = query_points[rows]
        distance, nearest = cKDTree(points).query(queries)
        delta = queries - points[nearest]
        xy_distance = cKDTree(hole_xy).query(queries[:, :2])[0]
        counts = np.array([len(neighbors) for neighbors in cKDTree(hole_xy).query_ball_point(
            queries[:, :2], settings['local_radius_m'])])
        inside = np.zeros(len(rows), bool)
        if len(hole_xy) >= 3:
            try:
                inside = Delaunay(hole_xy).find_simplex(queries[:, :2]) >= 0
            except QhullError:
                pass
        between = (inside & (xy_distance > settings['control_radius_m']) &
                   (counts >= settings['min_local_holes']))
        fields = [distance, counts, delta[:, 0], delta[:, 1],
                  np.linalg.norm(delta[:, :2], axis=1), np.abs(delta[:, 2]),
                  np.ones(len(rows)), between]
        output.loc[rows, SUPPORT_COLUMNS[:8]] = np.column_stack(fields)
        output.loc[rows, 'aspnn_nearest_interval_distance_m'] = distance
        output.loc[rows, 'aspnn_nearest_hole_xy_distance_m'] = xy_distance
        scale = np.array([settings['xy_bandwidth_m'], settings['xy_bandwidth_m'],
                          settings['z_bandwidth_m']])
        nearest_scaled = cKDTree(points / scale).query(queries / scale)[1]
        scaled_delta = (queries - points[nearest_scaled]) / scale
        output.loc[rows, 'aspnn_xy_kernel'] = np.exp(-.5 * np.sum(scaled_delta[:, :2] ** 2, axis=1))
        output.loc[rows, 'aspnn_z_kernel'] = np.exp(-.5 * scaled_delta[:, 2] ** 2)
        output.loc[rows, 'aspnn_nearest_hole_weight'] = np.exp(-distance / settings['nearest_distance_scale_m'])
        output.loc[rows, 'aspnn_local_support_weight'] = 1. - np.exp(-counts / settings['min_local_holes'])
    output['aspnn_sheet7_prior'] = .5
    output['aspnn_sheet7_available'] = False
    if sheet7 is not None and len(query_df):
        values, coverage, inside = sheet7.sample(query_points[:, :2])
        available = coverage & output['aspnn_between_controls'].to_numpy(bool)
        output['aspnn_sheet7_prior'] = np.where(available, values, .5)
        output['aspnn_sheet7_available'] = available
        output['aspnn_sheet7_resolution_x_m'] = sheet7.resolution[0]
        output['aspnn_sheet7_resolution_y_m'] = sheet7.resolution[1]
        output['aspnn_sheet7_coverage'] = coverage
        output['aspnn_sheet7_inside_extent'] = inside
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(fit_points, dtype=np.float64).tobytes())
    digest.update('|'.join(fit_groups).encode('utf-8'))
    output.attrs['provenance'] = {
        'fit_groups': sorted(set(fit_groups)), 'fit_geometry_fingerprint': digest.hexdigest(),
        'settings': settings, 'exclude_same_hole': bool(exclude_same_hole),
        'uses_query_labels': False, 'hole_distance_semantics': '3d_nearest_observed_interval_center_m',
        'sheet7_independence_confirmed': bool(sheet7 is not None and sheet7.metadata['source_independent']),
    }
    return output
