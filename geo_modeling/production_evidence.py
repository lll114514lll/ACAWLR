import numpy as np
import pandas as pd

from .sheet1_evidence import rasterize_sheet1_mineralization, rasterize_sheet1_nonmineralized


def collar_extent(frame, spacing, margin_m=200., configured=None):
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Collar extent requires positive finite spacing')
    if not np.isfinite(margin_m) or margin_m < 0:
        raise ValueError('Collar margin must be nonnegative and finite')
    result = dict(configured or {})
    for axis, cell in zip(('x', 'y'), spacing[:2]):
        values = pd.to_numeric(frame[axis], errors='coerce').to_numpy(float)
        values = values[np.isfinite(values)]
        if not values.size:
            raise ValueError('Collar extent requires finite coordinates')
        margin = max(float(margin_m), 2 * float(cell))
        bounds = (float(values.min() - margin), float(values.max() + margin))
        previous = result.get(axis + '_range')
        if previous is not None:
            bounds = (min(bounds[0], previous[0]), max(bounds[1], previous[1]))
        result[axis + '_range'] = bounds
    return result


def production_evidence(intervals, meta, area):
    frame = intervals.copy()
    frame = frame[pd.to_numeric(frame['mining_area'], errors='coerce').eq(int(area))]
    shape = tuple(len(meta[name]) for name in ('z_coords', 'y_coords', 'x_coords'))
    positive = rasterize_sheet1_mineralization(frame, meta, area)['mask']
    negative = rasterize_sheet1_nonmineralized(frame, meta, area)
    values = pd.to_numeric(frame['mineralized'], errors='coerce')
    positive_holes = set(frame.loc[values.gt(0), 'hole_id'])
    negative_holes = set(frame.loc[values.eq(0), 'hole_id']) - positive_holes
    barren = np.zeros(shape[1:], dtype=bool)
    controls = np.zeros_like(barren)
    records = []
    for point in frame[['hole_id', 'x', 'y']].drop_duplicates('hole_id').itertuples(index=False):
        column = int(np.abs(np.asarray(meta['x_coords']) - point.x).argmin())
        row = int(np.abs(np.asarray(meta['y_coords']) - point.y).argmin())
        inside = (abs(meta['x_coords'][column] - point.x) <= meta['spacing'][0] / 2 + 1e-6 and
                  abs(meta['y_coords'][row] - point.y) <= meta['spacing'][1] / 2 + 1e-6)
        if inside:
            controls[row, column] = True
            if point.hole_id in negative_holes:
                barren[row, column] = True
        records.append({'hole_id': str(point.hole_id), 'x': float(point.x), 'y': float(point.y),
                        'inside_grid': bool(inside), 'source_positive': point.hole_id in positive_holes,
                        'source_barren': point.hole_id in negative_holes})
    barren &= ~positive.any(axis=0)
    excluded = (negative & ~positive) | barren[None]
    return {'positive': positive, 'negative': negative, 'excluded': excluded,
            'control_columns': controls, 'controls': records,
            'audit': {'source': 'Sheet1_source_observations_production_only',
                      'independent_evaluation': False, 'labels_modified': False,
                      'unknown_assigned_negative': False,
                      'barren_column_policy': 'exclude_interpreted_ore_not_raw_predictions_or_labels',
                      'barren_columns': int(barren.sum()),
                      'positive_negative_overlap_cells': int((positive & negative).sum()),
                      'same_cell_conflict_policy': 'positive_overlap_retained_report_conflict',
                      'outside_grid_holes': [row['hole_id'] for row in records if not row['inside_grid']]}}


def constrain_production_geometry(geometry, evidence, extra_positive=None):
    geometry = np.asarray(geometry, dtype=bool)
    if geometry.shape != evidence['positive'].shape:
        raise ValueError('Production evidence and geometry must share a grid')
    candidate = geometry.copy()
    conflicts = 0
    if extra_positive is not None:
        extra_positive = np.asarray(extra_positive, dtype=bool)
        if extra_positive.shape != geometry.shape:
            raise ValueError('Extra source evidence shape mismatch')
        candidate |= extra_positive
        conflicts = int((extra_positive & evidence['excluded']).sum())
    result = (candidate | evidence['positive']) & ~evidence['excluded']
    audit = dict(evidence['audit'], excluded_geometry_cells=int((candidate & ~result).sum()),
                 grade_vs_Sheet1_conflict_cells=conflicts,
                 cross_source_conflict_policy='Sheet1_nonmineralized_veto_in_production_only',
                 retained_positive_cells=int((result & evidence['positive']).sum()))
    return result, audit
