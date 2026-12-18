"""Mask-preserving XY display smoothing, separate from probability diagnostics."""

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label


def probability_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list('ore_probability_gradual',
        [(0., '#f0f5f8'), (.25, '#c4dfe4'), (.45, '#8cc9b3'), (.60, '#2ca25f'),
         (.65, '#89b66b'), (.70, '#e4c177'), (.75, '#fdae6b'), (.80, '#eb744b'),
         (.90, '#de2d26'), (1., '#99000d')], N=1024)


def orebody_probability_colormap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list('orebody_probability_orange_red',
        [(0., '#fff7ed'), (.20, '#fee8c8'), (.40, '#fdd49e'),
         (.60, '#fdbb84'), (.75, '#fc8d59'), (.90, '#ef6548'),
         (1., '#d94801')], N=1024)


def projection_view(values, grid_x, grid_y, borehole_table=None, margin_cells=2):
    grid_x, grid_y = np.asarray(grid_x, dtype=float), np.asarray(grid_y, dtype=float)
    dx, dy = np.median(np.diff(grid_x)), np.median(np.diff(grid_y))
    rows, columns = np.where(np.isfinite(values))
    x_points, y_points = grid_x[columns], grid_y[rows]
    if borehole_table is not None and len(borehole_table):
        coordinates = borehole_table[['x', 'y']].to_numpy(float)
        coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
        x_points, y_points = np.r_[x_points, coordinates[:, 0]], np.r_[y_points, coordinates[:, 1]]
    if not len(x_points):
        x_points, y_points = grid_x, grid_y
    bounds = (float(x_points.min() - (margin_cells + .5) * dx),
              float(x_points.max() + (margin_cells + .5) * dx),
              float(y_points.min() - (margin_cells + .5) * dy),
              float(y_points.max() + (margin_cells + .5) * dy))
    aspect = (bounds[1] - bounds[0]) / (bounds[3] - bounds[2])
    root_aspect = np.sqrt(max(aspect, 1e-6))
    size = (min(15., max(8., 8. * root_aspect)),
            min(10., max(6., 8. / root_aspect)))
    return bounds, size


def smooth_probability_display(values, grid_x, grid_y, sigma_m=None):
    values = np.asarray(values, dtype=float)
    grid_x, grid_y = np.asarray(grid_x, dtype=float), np.asarray(grid_y, dtype=float)
    if values.shape != (len(grid_y), len(grid_x)) or min(values.shape) < 2:
        raise ValueError('Display probabilities must match two nontrivial XY axes')
    if (not np.isfinite(grid_x).all() or not np.isfinite(grid_y).all() or
            (np.diff(grid_x) <= 0).any() or (np.diff(grid_y) <= 0).any()):
        raise ValueError('Display axes must be finite and strictly increasing')
    dx, dy = float(np.median(np.diff(grid_x))), float(np.median(np.diff(grid_y)))
    if not np.isfinite([dx, dy]).all() or min(dx, dy) <= 0:
        raise ValueError('Display axes must be finite and increasing')
    sigma_m = min(dx, dy) if sigma_m is None else float(sigma_m)
    if not np.isfinite(sigma_m) or sigma_m < 0:
        raise ValueError('Display sigma must be finite and nonnegative')
    output = values.copy()
    finite = np.isfinite(values)
    components, count = label(finite)
    if sigma_m > 0:
        for component, bounds in enumerate(find_objects(components), start=1):
            mask = components[bounds] == component
            weights = gaussian_filter(mask.astype(float), (sigma_m / dy, sigma_m / dx),
                                      mode='constant', cval=0.)
            numerator = gaussian_filter(np.where(mask, values[bounds], 0.),
                                        (sigma_m / dy, sigma_m / dx), mode='constant', cval=0.)
            filtered = np.divide(numerator, weights, out=np.zeros_like(numerator), where=weights > 0)
            component_output = output[bounds]
            component_output[mask] = filtered[mask]
    changed = np.abs(output[finite] - values[finite])
    return output, {'role': 'display_only_no_metric_or_volume_changes',
                    'method': 'component_local_normalized_gaussian_xy', 'sigma_m': sigma_m,
                    'sigma_xy_cells': [sigma_m / dx, sigma_m / dy],
                    'finite_components': int(count), 'finite_domain_unchanged': True,
                    'fills_missing_cells': False, 'z_smoothing': False,
                    'max_probability_change': float(changed.max()) if changed.size else 0.}


def resample_masked_xy(values, grid_x, grid_y, query_x, query_y):
    from scipy.interpolate import RegularGridInterpolator

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    numerator = RegularGridInterpolator((grid_y, grid_x), np.where(finite, values, 0.),
                                         bounds_error=False, fill_value=0.)
    weights = RegularGridInterpolator((grid_y, grid_x), finite.astype(float),
                                       bounds_error=False, fill_value=0.)
    domain = RegularGridInterpolator((grid_y, grid_x), finite.astype(float), method='nearest',
                                      bounds_error=False, fill_value=0.)
    query_grid_x, query_grid_y = np.meshgrid(query_x, query_y)
    points = np.column_stack([query_grid_y.ravel(), query_grid_x.ravel()])
    support = weights(points)
    allowed = (domain(points) > .5) & (support > 0)
    result = np.full(len(points), np.nan)
    np.divide(numerator(points), support, out=result, where=allowed)
    return result.reshape(len(query_y), len(query_x))
