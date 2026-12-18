"""Preserve native Sheet7 samples and their actual coverage for comparisons."""

import numpy as np
import pandas as pd


def reference_from_points(frame, source_excel=None):
    points = frame[['X', 'Y', 'grid_code']].apply(pd.to_numeric, errors='coerce').dropna()
    if points.empty or not np.isfinite(points.to_numpy()).all():
        raise ValueError('Sheet7 requires finite XY and score samples')
    coordinates, indices, spacing = [], [], []
    for name in ('X', 'Y'):
        unique = np.unique(np.round(points[name].to_numpy(float), 4))
        steps = np.diff(unique)
        steps = steps[steps > 1e-4]
        if not len(steps):
            raise ValueError('Sheet7 requires at least two coordinates on each axis')
        step = float(np.median(steps))
        origin = float(unique[0])
        positions = np.rint((points[name].to_numpy(float) - origin) / step).astype(int)
        if np.max(np.abs(origin + positions * step - points[name])) > 1e-3:
            raise ValueError('Sheet7 coordinates are not a regular native lattice')
        coordinates.append(origin + np.arange(int(positions.max()) + 1) * step)
        indices.append(positions)
        spacing.append(step)
    grid_size = len(coordinates[0]) * len(coordinates[1])
    if grid_size > 10000000:
        raise ValueError('Sheet7 native grid too large; review coordinate precision')
    flat = indices[1] * len(coordinates[0]) + indices[0]
    if len(np.unique(flat)) != len(flat):
        raise ValueError('duplicate Sheet7 native cells; resolve conflicting source scores')
    grid = np.full((len(coordinates[1]), len(coordinates[0])), np.nan, dtype=np.float32)
    grid[indices[1], indices[0]] = points.grid_code.to_numpy(float)
    return {'points': points, 'grid': grid, 'grid_x': coordinates[0], 'grid_y': coordinates[1],
            'n_points': len(points), 'range': (float(points.grid_code.min()), float(points.grid_code.max())),
            'source_excel': str(source_excel) if source_excel is not None else None,
            'source_sheet': 'Sheet7', 'source_independent': False,
            'grid_contract': 'native_lattice_no_convex_hull_gap_fill',
            'native_spacing_m': spacing, 'source_point_count': len(points)}


def load_sheet7_reference(workbook):
    return reference_from_points(pd.read_excel(workbook, sheet_name='Sheet7'), workbook)
