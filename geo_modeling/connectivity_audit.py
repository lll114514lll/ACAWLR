"""Audit hole coverage separately from XY and three-dimensional connectivity."""

import numpy as np
import pandas as pd
from scipy.ndimage import label

from ..voxel_output_contract import DISPLAY_LEVELS, masked_max_projection


def audit_hole_connectivity(probability, voxel_meta, domain, boreholes=None):
    probability = np.asarray(probability)
    domain = np.asarray(domain, dtype=bool)
    if probability.ndim != 3 or domain.shape != probability.shape:
        raise ValueError('Connectivity audit requires matching DHW grids')
    x_coords, y_coords = (np.asarray(voxel_meta[name]) for name in ('x_coords', 'y_coords'))
    records, summaries = [], []
    maximum = masked_max_projection(probability, domain)
    holes = pd.DataFrame() if boreholes is None else boreholes.copy()
    if len(holes):
        if 'hole_id' not in holes:
            holes['hole_id'] = [f'point_{index}' for index in range(len(holes))]
        holes = holes.dropna(subset=['x', 'y']).drop_duplicates(['hole_id', 'x', 'y'])
    for threshold in (None, *DISPLAY_LEVELS):
        selected = domain & np.isfinite(probability)
        if threshold is not None:
            selected &= probability >= threshold
        xy_components, xy_count = label(selected.any(axis=0), np.ones((3, 3)))
        volume_components, volume_count = label(selected, np.ones((3, 3, 3)))
        sizes = np.bincount(xy_components.ravel())
        sizes[0] = 0
        largest = int(sizes.argmax()) if sizes.max() else 0
        covered, connected = 0, 0
        for point in holes.itertuples(index=False):
            column, row = abs(x_coords - point.x).argmin(), abs(y_coords - point.y).argmin()
            inside = (abs(x_coords[column] - point.x) <= voxel_meta['spacing'][0] / 2 + 1e-6 and
                      abs(y_coords[row] - point.y) <= voxel_meta['spacing'][1] / 2 + 1e-6)
            code = int(xy_components[row, column]) if inside else 0
            volume_codes = (np.unique(volume_components[:, row, column]) if inside else [])
            volume_codes = [int(value) for value in volume_codes if value]
            in_largest = bool(code and code == largest)
            covered += bool(code)
            connected += in_largest
            records.append({'hole_id': point.hole_id, 'x': point.x, 'y': point.y,
                            'threshold': threshold, 'inside_grid': bool(inside),
                            'geology_max_probability': float(maximum[row, column]) if inside else np.nan,
                            'xy_component_id': code, 'xy_component_columns': int(sizes[code]) if code else 0,
                            'in_largest_xy_component': in_largest,
                            'three_dimensional_component_ids': ','.join(map(str, volume_codes)),
                            'status': 'connected_to_largest_xy' if in_largest else
                                      'separate_xy_component' if code else
                                      'outside_grid' if not inside else 'no_geology_or_below_threshold'})
        summaries.append({'threshold': threshold, 'xy_components': xy_count,
                          'three_dimensional_components': volume_count,
                          'covered_holes': covered, 'holes_in_largest_xy_component': connected,
                          'total_holes': len(holes), 'connectivity_neighbors': {'xy': 8, 'xyz': 26}})
    return pd.DataFrame(records), summaries
