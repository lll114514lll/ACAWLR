"""Rasterize source Sheet1 mineralized intervals for post-inference geometry."""

import numpy as np
import pandas as pd


def rasterize_sheet1_mineralization(intervals, voxel_meta, area=None):
    axes = [np.asarray(voxel_meta[name], dtype=float)
            for name in ('z_coords', 'y_coords', 'x_coords')]
    spacing = np.asarray(voxel_meta['spacing'], dtype=float)
    if (spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any() or
            any(axis.ndim != 1 or not len(axis) or not np.isfinite(axis).all() or
                (np.diff(axis) <= 0).any() for axis in axes)):
        raise ValueError('Sheet1 evidence requires finite increasing axes and positive spacing')
    z_coords, y_coords, x_coords = axes
    mask = np.zeros(tuple(len(axis) for axis in axes), dtype=bool)
    records = []
    frame = intervals.copy() if intervals is not None else pd.DataFrame()
    if len(frame):
        required = {'hole_id', 'x', 'y', 'mineralized'}
        if not required.issubset(frame.columns):
            raise ValueError(f'Sheet1 evidence missing columns: {sorted(required - set(frame.columns))}')
        if area is not None:
            if 'mining_area' not in frame:
                raise ValueError('Sheet1 area filtering requires mining_area')
            frame = frame[pd.to_numeric(frame.mining_area, errors='coerce').eq(int(area))]
        source_geometry = {'elevation', 'depth_from', 'depth_to'}.issubset(frame.columns)
        if not source_geometry and not {'z_top_absolute', 'z_bottom_absolute'}.issubset(frame.columns):
            raise ValueError('Sheet1 evidence requires collar elevation/depth or absolute interval geometry')
        frame = frame[pd.to_numeric(frame.mineralized, errors='coerce').gt(0)].copy()
        if source_geometry:
            frame['top_z'] = (pd.to_numeric(frame.elevation, errors='coerce') -
                              pd.to_numeric(frame.depth_from, errors='coerce'))
            frame['bottom_z'] = (pd.to_numeric(frame.elevation, errors='coerce') -
                                 pd.to_numeric(frame.depth_to, errors='coerce'))
        else:
            frame['top_z'] = pd.to_numeric(frame.z_top_absolute, errors='coerce')
            frame['bottom_z'] = pd.to_numeric(frame.z_bottom_absolute, errors='coerce')
        for point in frame.itertuples(index=False):
            values = pd.to_numeric(pd.Series([point.x, point.y, point.top_z, point.bottom_z]),
                                   errors='coerce').to_numpy(float)
            record = {'hole_id': str(point.hole_id), 'x': values[0], 'y': values[1],
                      'top_z_m': values[2], 'bottom_z_m': values[3],
                      'mineralized': float(point.mineralized), 'voxels': 0}
            if not np.isfinite(values).all() or values[2] <= values[3]:
                record['status'] = 'invalid_interval_geometry'
            else:
                column = int(np.abs(x_coords - values[0]).argmin())
                row = int(np.abs(y_coords - values[1]).argmin())
                inside = (abs(x_coords[column] - values[0]) <= spacing[0] / 2 + 1e-6 and
                          abs(y_coords[row] - values[1]) <= spacing[1] / 2 + 1e-6)
                overlap = np.minimum(z_coords + spacing[2] / 2, values[2]) - np.maximum(
                    z_coords - spacing[2] / 2, values[3])
                selected = overlap > 1e-9
                if not inside:
                    record['status'] = 'outside_xy_grid'
                elif not selected.any():
                    record['status'] = 'outside_z_grid'
                else:
                    mask[selected, row, column] = True
                    record.update(status='retained', voxels=int(selected.sum()))
            records.append(record)
    table = pd.DataFrame(records, columns=['hole_id', 'x', 'y', 'top_z_m', 'bottom_z_m',
                                           'mineralized', 'voxels', 'status'])
    retained = table[table.status.eq('retained')]
    details = {'source': 'source_Sheet1_mineralized_gt_zero', 'area': area,
               'coordinate_contract': 'absolute_collar_elevation_minus_depth',
               'rasterization': 'positive_interval_cell_overlap_at_actual_hole_xy',
               'interval_semantics': 'mineralized_record_interval_not_invented_subinterval_location',
               'positive_intervals': len(table), 'retained_intervals': len(retained),
               'mineralized_holes': int(table.hole_id.nunique()),
               'retained_holes': int(retained.hole_id.nunique()),
               'observed_voxels': int(mask.sum()), 'observed_columns': int(mask.any(axis=0).sum()),
               'status_counts': {str(key): int(value) for key, value in table.status.value_counts().items()},
               'uses_sheet7': False, 'uses_prediction_or_prior_as_label': False,
               'role': 'post_inference_observation_conditioned_geometry_not_independent_evaluation'}
    return {'mask': mask, 'intervals': table, 'details': details}


def rasterize_sheet1_nonmineralized(intervals, voxel_meta, area=None):
    frame = intervals.copy() if intervals is not None else pd.DataFrame()
    if len(frame):
        values = pd.to_numeric(frame['mineralized'], errors='coerce')
        frame = frame[values.eq(0)].copy()
        frame['mineralized'] = 1.
    return rasterize_sheet1_mineralization(frame, voxel_meta, area)['mask']
