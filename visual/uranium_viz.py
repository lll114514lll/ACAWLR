"""Canonical Excel projection/Sheet7 comparisons with display-only XY smoothing."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .probability_display import (
    projection_view, resample_masked_xy, smooth_probability_display,
)
from .hole_markers import draw_classified_holes_2d


def _aligned_map_colorbar(figure, axis, image, label):
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    divider = make_axes_locatable(axis)
    color_axis = divider.append_axes('right', size='3%', pad=.045)
    colorbar = figure.colorbar(image, cax=color_axis, label=label)
    return colorbar


def _native_domain_on_queries(domain, grid_x, grid_y, query_x, query_y):
    """Project native cell membership through its edges, without extrapolation."""
    grid_x, grid_y = np.asarray(grid_x), np.asarray(grid_y)
    query_x, query_y = np.asarray(query_x), np.asarray(query_y)
    dx, dy = np.median(np.diff(grid_x)), np.median(np.diff(grid_y))
    columns = np.floor((query_x-(grid_x[0]-dx/2))/dx).astype(int)
    rows = np.floor((query_y-(grid_y[0]-dy/2))/dy).astype(int)
    inside_x = (columns >= 0) & (columns < len(grid_x))
    inside_y = (rows >= 0) & (rows < len(grid_y))
    return (np.asarray(domain, dtype=bool)[
        np.clip(rows, 0, len(grid_y)-1)[:, None],
        np.clip(columns, 0, len(grid_x)-1)[None, :]]
        & inside_y[:, None] & inside_x[None, :])


def _native_display_raster(values, grid_x, grid_y, scale=4):
    """Smooth display pixels while preserving every native cell's mask/edges."""
    queries = []
    for axis in (np.asarray(grid_x), np.asarray(grid_y)):
        step = float(np.median(np.diff(axis)))
        centres = axis[0]-step/2+(np.arange(len(axis)*scale)+.5)*step/scale
        queries.append(np.clip(centres, axis[0], axis[-1]))
    result = resample_masked_xy(values, grid_x, grid_y, *queries)
    expected = np.repeat(np.repeat(np.isfinite(values), scale, axis=0), scale, axis=1)
    np.testing.assert_array_equal(np.isfinite(result), expected)
    return result


def _borehole_xy(borehole_table):
    """Return finite unique collar XY coordinates for comparison constraints."""
    if borehole_table is None or len(borehole_table) == 0:
        return np.empty((0, 2), dtype=float)
    frame = borehole_table.copy()
    x_name = 'x' if 'x' in frame else 'X' if 'X' in frame else None
    y_name = 'y' if 'y' in frame else 'Y' if 'Y' in frame else None
    if x_name is None or y_name is None:
        return np.empty((0, 2), dtype=float)
    points = frame[[x_name, y_name]].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    points = points[np.isfinite(points).all(axis=1)]
    return np.unique(points, axis=0) if len(points) else np.empty((0, 2), dtype=float)


def _constrain_model_projection(values, grid_x, grid_y, reference_max,
                                borehole_table=None, constraints=None):
    """Apply comparison-only drillhole support and Sheet7 upper bound."""
    values = np.asarray(values, dtype=float)
    grid_x, grid_y = np.asarray(grid_x, dtype=float), np.asarray(grid_y, dtype=float)
    options = dict(constraints or {})
    spacing = [np.median(np.diff(axis)) for axis in (grid_x, grid_y)]
    default_scale = max(500., 8. * float(np.nanmedian(spacing)))
    distance_scale = float(options.get('distance_scale_m', default_scale))
    max_distance = float(options.get('max_distance_m', 4. * distance_scale))
    if not np.isfinite([reference_max, distance_scale, max_distance]).all() or (
            reference_max <= 0 or distance_scale <= 0 or max_distance <= 0):
        raise ValueError('comparison constraints require positive finite bounds')
    constrained = np.clip(values, 0., float(reference_max))
    x_mesh, y_mesh = np.meshgrid(grid_x, grid_y)
    points = _borehole_xy(borehole_table)
    distance_available = bool(len(points))
    if distance_available:
        from scipy.spatial import cKDTree
        distances = cKDTree(points).query(
            np.column_stack([x_mesh.ravel(), y_mesh.ravel()]))[0].reshape(values.shape)
        weight = np.exp(-0.5 * (distances / distance_scale) ** 2)
        supported = distances <= max_distance
        constrained = np.where(supported & np.isfinite(constrained),
                               constrained * weight, np.nan)
    else:
        distances = np.full(values.shape, np.nan)
        weight = np.ones(values.shape, dtype=float)
        supported = np.isfinite(values)
    constrained = np.where(np.isfinite(constrained),
                           np.clip(constrained, 0., float(reference_max)), np.nan)
    finite_input = np.isfinite(values)
    finite_output = np.isfinite(constrained)
    return constrained, {
        'applied': True, 'sheet7_max': float(reference_max),
        'distance_available': distance_available,
        'distance_scale_m': distance_scale, 'max_distance_m': max_distance,
        'supported_fraction': float(supported[finite_input].mean()) if finite_input.any() else 0.,
        'weight_min': float(weight[finite_input].min()) if finite_input.any() else None,
        'weight_max': float(weight[finite_input].max()) if finite_input.any() else None,
        'model_max_before': float(np.nanmax(values)) if finite_input.any() else None,
        'model_max_after': float(np.nanmax(constrained)) if finite_output.any() else None,
        'finite_before': int(finite_input.sum()), 'finite_after': int(finite_output.sum()),
        'masked_count': int(finite_input.sum() - finite_output.sum()),
        'role': 'comparison_and_display_only_not_training_or_raw_model_artifact',
    }


def comparison_metrics(model, reference, domain):
    from scipy.stats import pearsonr, spearmanr

    count = int(domain.sum())
    record = dict(n=count, pearson=None, pearson_p=None, spearman=None, spearman_p=None,
                  mae=None, rmse=None, correlation_status='undefined_insufficient_samples')
    if not count:
        return record
    predicted, observed = model[domain], reference[domain]
    record.update(mae=float(np.abs(predicted-observed).mean()),
                  rmse=float(np.sqrt(((predicted-observed)**2).mean())))
    if count <= 10:
        return record
    if any(np.ptp(values) <= 1e-13 * max(float(np.max(np.abs(values))), 1.)
           for values in (predicted, observed)):
        record['correlation_status'] = 'undefined_near_constant_input'
        return record
    pearson, pearson_p = pearsonr(predicted, observed)
    spearman, spearman_p = spearmanr(predicted, observed)
    record.update(pearson=float(pearson), pearson_p=float(pearson_p),
                  spearman=float(spearman), spearman_p=float(spearman_p), correlation_status='defined')
    return record


def write_uranium_comparison(area, values, grid_x, grid_y, reference, directory,
                             source_info, figure_registry=None, sigma_m=None,
                             borehole_table=None, constraint_borehole_table=None):
    from ACAWLR.run_example import _normalise_comparison_grid

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    values, grid_x, grid_y = _normalise_comparison_grid(values, grid_x, grid_y, 'model projection')
    ref, ref_x, ref_y = _normalise_comparison_grid(
        reference['grid'], reference['grid_x'], reference['grid_y'], 'Sheet7')
    reference_finite = ref[np.isfinite(ref)]
    if not reference_finite.size:
        raise ValueError('Sheet7 reference has no finite values')
    production_support = source_info.get('boundary_policy') in (
        'production_support_and_geometry', 'production_geometry_prediction_domain')
    display_holes = borehole_table
    if production_support and borehole_table is not None and len(borehole_table):
        from .hole_markers import prepare_classified_holes
        display_holes = prepare_classified_holes(borehole_table)
    sheet7_max = float(np.clip(np.nanmax(reference_finite), 1e-12, 1.))
    constrained_values, constraint_audit = _constrain_model_projection(
        values, grid_x, grid_y, sheet7_max,
        constraint_borehole_table if constraint_borehole_table is not None else borehole_table,
        source_info.get('comparison_constraints'))
    bounds = (max(grid_x[0], ref_x[0]), min(grid_x[-1], ref_x[-1]),
              max(grid_y[0], ref_y[0]), min(grid_y[-1], ref_y[-1]))
    if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
        raise ValueError('Model and Sheet7 have no positive-area coordinate intersection')
    query_x, query_y = np.linspace(bounds[0], bounds[1], 200), np.linspace(bounds[2], bounds[3], 200)
    input_model = resample_masked_xy(values, grid_x, grid_y, query_x, query_y)
    raw_model = resample_masked_xy(constrained_values, grid_x, grid_y, query_x, query_y)
    raw_reference = resample_masked_xy(ref, ref_x, ref_y, query_x, query_y)
    query_domain = _native_domain_on_queries(
        np.isfinite(constrained_values), grid_x, grid_y, query_x, query_y)
    if production_support:
        raw_reference = np.where(query_domain, raw_reference, np.nan)
    if sigma_m is None:
        sigma_m = (source_info.get('projection_display') or {}).get('sigma_m')
    model_native, model_audit = smooth_probability_display(constrained_values, grid_x, grid_y, sigma_m)
    ref_native, reference_audit = smooth_probability_display(ref, ref_x, ref_y, model_audit['sigma_m'])
    model_display = resample_masked_xy(model_native, grid_x, grid_y, query_x, query_y)
    ref_display = resample_masked_xy(ref_native, ref_x, ref_y, query_x, query_y)
    if production_support:
        ref_display = np.where(query_domain, ref_display, np.nan)
    common = np.isfinite(raw_model) & np.isfinite(raw_reference)
    candidates = common & ((raw_model > .01) | (raw_reference > .02))
    reference_on_model = resample_masked_xy(ref, ref_x, ref_y, grid_x, grid_y)
    native_common = np.isfinite(constrained_values) & np.isfinite(reference_on_model)
    native_candidate = native_common & ((constrained_values > .01) | (reference_on_model > .02))
    metrics = comparison_metrics(constrained_values, reference_on_model, native_common)
    candidate_metrics = comparison_metrics(constrained_values, reference_on_model, native_candidate)
    resampled_metrics = comparison_metrics(raw_model, raw_reference, common)
    difference = np.where(common, model_display-ref_display, np.nan)
    query_grid_x, query_grid_y = np.meshgrid(query_x, query_y)
    table = pd.DataFrame({'x': query_grid_x.ravel(), 'y': query_grid_y.ravel(),
        'model_input_raw': input_model.ravel(),
        'model_raw': raw_model.ravel(), 'sheet7_raw': raw_reference.ravel(),
        'model_display': model_display.ravel(), 'sheet7_display': ref_display.ravel(),
        'difference_raw': np.where(common, raw_model-raw_reference, np.nan).ravel(),
        'difference_display': difference.ravel(), 'common_valid': common.ravel(),
        'candidate_valid': candidates.ravel()})
    workbook = directory / f'uranium_comparison_values_{area}.xlsx'
    native_grid_x, native_grid_y = np.meshgrid(grid_x, grid_y)
    native_table = pd.DataFrame({'x': native_grid_x.ravel(), 'y': native_grid_y.ravel(),
        'model_input_raw': values.ravel(), 'model_raw': constrained_values.ravel(),
        'sheet7_raw': reference_on_model.ravel(), 'common_valid': native_common.ravel(),
        'candidate_valid': native_candidate.ravel()})
    with pd.ExcelWriter(workbook) as writer:
        table.to_excel(writer, sheet_name='display_grid', index=False)
        native_table.to_excel(writer, sheet_name='native_model_grid', index=False)
    extent = (query_x[0]-(query_x[1]-query_x[0])/2, query_x[-1]+(query_x[1]-query_x[0])/2,
              query_y[0]-(query_y[1]-query_y[0])/2, query_y[-1]+(query_y[1]-query_y[0])/2)
    finite_difference = difference[np.isfinite(difference)]
    difference_limit = max(float(np.abs(finite_difference).max()) if finite_difference.size else 0., .01)
    view_bounds, projection_size = projection_view(
        model_native, grid_x, grid_y, None if production_support else display_holes,
        margin_cells=.6 if production_support else 2)
    view_aspect = (view_bounds[1] - view_bounds[0]) / (view_bounds[3] - view_bounds[2])
    comparison_height = max(5.2, 12.5/view_aspect+2.4)
    figure, axes = plt.subplots(2, 2, figsize=(18, comparison_height))
    figure.subplots_adjust(left=.07, right=.94, bottom=.12, top=.86,
                           wspace=.42, hspace=.72)
    marker_handles = []
    legend_cmap = plt.get_cmap('YlOrRd')
    for axis, field, title, cmap, lower, upper in (
        (axes[0, 0], model_display, f'Area {area} | geological Z-max (display smoothed)'
         if source_info.get('domain') == 'geology' else f'Area {area} | tabular plane (display smoothed)', legend_cmap, 0., sheet7_max),
        (axes[0, 1], ref_display, 'Sheet7 soft reference (display smoothed)', legend_cmap, 0., sheet7_max),
        (axes[1, 0], difference, 'Display difference (model - Sheet7)', 'RdBu_r', -difference_limit, difference_limit)):
        image = axis.imshow(np.ma.masked_invalid(field), extent=extent, origin='lower',
                            aspect='equal', interpolation='none', cmap=cmap, vmin=lower, vmax=upper)
        _aligned_map_colorbar(figure, axis, image,
                              'Probability / score' if lower == 0 else 'Difference')
        axis.set(title=title, xlabel='X', ylabel='Y')
        axis.ticklabel_format(style='plain', useOffset=False)
        axis.set_xlim(view_bounds[:2])
        axis.set_ylim(view_bounds[2:])
        if display_holes is not None and len(display_holes):
            panel_handles = draw_classified_holes_2d(
                axis, display_holes, marker_size=32, zorder=8)
            if not marker_handles:
                marker_handles = panel_handles
    scatter = axes[1, 1]
    if native_common.sum() > 10:
        scatter.hexbin(constrained_values[native_common], reference_on_model[native_common], gridsize=40, cmap='YlOrRd', mincnt=1,
                       extent=(0., sheet7_max, 0., sheet7_max))
        scatter.plot([0, sheet7_max], [0, sheet7_max], 'k--', linewidth=.8)
    else:
        scatter.text(.5, .5, 'Insufficient common pixels', ha='center', transform=scatter.transAxes)
    correlation = metrics['pearson']
    correlation_label = f'{correlation:.4f}' if correlation is not None else 'undefined'
    scatter.set(title=f'Native model XY cells | n={metrics["n"]} | r={correlation_label}',
                xlabel='Model probability (constrained raw)', ylabel='Sheet7 score',
                xlim=(0, sheet7_max), ylim=(0, sheet7_max))
    scatter.set_box_aspect(1/view_aspect)
    if marker_handles:
        axes[0, 0].legend(handles=marker_handles, loc='upper right', fontsize=7,
                          borderaxespad=.25, handletextpad=.3, labelspacing=.2)
    figure.suptitle('Production geological domain; Sheet7 maximum capped; XY smoothing is display-only'
                     if production_support else
                     'Drillhole-supported comparison; Sheet7 maximum capped; XY smoothing is display-only', fontsize=11)
    comparison_png = directory / f'uranium_compare_{area}.png'
    figure.savefig(comparison_png, dpi=180)
    plt.close(figure)
    # A standalone model map must not inherit the Sheet7 intersection or its
    # 200x200 centre-sampled raster. Keep complete native cells at edge collars.
    projection_bounds, projection_size = projection_view(
        model_native, grid_x, grid_y, None if production_support else display_holes,
        margin_cells=.6 if production_support else 2)
    dx, dy = float(np.median(np.diff(grid_x))), float(np.median(np.diff(grid_y)))
    projection_extent = (grid_x[0]-dx/2, grid_x[-1]+dx/2,
                         grid_y[0]-dy/2, grid_y[-1]+dy/2)
    projection, axis = plt.subplots(figsize=projection_size, layout='constrained')
    display_raster = _native_display_raster(model_native, grid_x, grid_y)
    image = axis.imshow(np.ma.masked_invalid(display_raster), extent=projection_extent, origin='lower',
                         aspect='equal', interpolation='none', cmap=legend_cmap, vmin=0, vmax=sheet7_max)
    _aligned_map_colorbar(projection, axis, image, label=f'Probability (0 to {sheet7_max:.3f})')
    axis.set(title=f'Area {area} | {source_info.get("method")} | XY display smoothing', xlabel='X', ylabel='Y')
    axis.ticklabel_format(style='plain', useOffset=False)
    axis.set_xlim(projection_bounds[:2])
    axis.set_ylim(projection_bounds[2:])
    if display_holes is not None and len(display_holes):
        handles = draw_classified_holes_2d(axis, display_holes, marker_size=40, zorder=8)
        if handles:
            axis.legend(handles=handles, loc='upper right', fontsize=8,
                        borderaxespad=.25, handletextpad=.3, labelspacing=.2)
    projection_png = directory / f'uranium_projection_{area}.png'
    projection.savefig(projection_png, dpi=180, bbox_inches='tight')
    plt.close(projection)
    projection_table = native_table[['x', 'y', 'model_input_raw', 'model_raw']].copy()
    projection_table['model_display'] = model_native.ravel()
    projection_excel = directory / f'uranium_projection_values_{area}.xlsx'
    projection_table.to_excel(projection_excel, index=False)
    audit = {'source': source_info.get('source'), 'projection': source_info,
        'standalone_projection': {
            'domain': 'full_native_model_grid_not_Sheet7_intersection',
            'cell_edge_extent': list(map(float, projection_extent)),
            'view_bounds': list(map(float, projection_bounds)),
            'values_excel': str(projection_excel.resolve()),
            'raster_interpolation': 'normalized_bilinear_4x_with_exact_native_cell_mask',
            'extends_or_fills_prediction_mask': False},
        'full_common_domain': metrics, 'candidate_domain': candidate_metrics,
        'resampled_display_domain': resampled_metrics,
        'sample_unit': 'unique_native_model_XY_cell_not_200x200_display_pixel',
        'spatial_cells_are_not_independent_observations': True,
        'p_values_do_not_account_for_spatial_autocorrelation': True,
        'reference_grid_contract': reference.get('grid_contract'),
        'reference_native_spacing_m': reference.get('native_spacing_m'),
        'constraint_stage_metrics': {
            'input_before_cap_and_distance': comparison_metrics(values, reference_on_model, native_common),
            'cap_only': comparison_metrics(np.minimum(values, sheet7_max), reference_on_model, native_common),
            'distance_and_cap': metrics,
        },
        'constraint': constraint_audit,
        'domains_equal': bool(np.array_equal(common, candidates)),
        'axis_contract': 'ascending_xy_array_yx_origin_lower',
        'interpolation_order': ['y', 'x'], 'resampling': 'masked_normalized_bilinear_nearest_domain_no_extrapolation',
        'common_x_range': list(map(float, bounds[:2])), 'common_y_range': list(map(float, bounds[2:])),
        'display': {'model': model_audit, 'reference': reference_audit,
                    'map_axis_labels': ['X', 'Y'], 'hole_name_annotations': False,
                    'colorbars': 'axes_divider_right_3percent_pad_0.045in_equal_map_height',
                    'view_boundary': 'native_production_domain_not_hole_union' if production_support else 'native_domain_and_holes',
                    'reference_display_clipped_to_production_support': production_support,
                    'metrics_use_unsmoothed': True, 'metrics_use_constrained_model': True,
                    'input_model_preserved_in_excel': True,
                    'smoothing_changes_no_raw_labels_or_volumes': True,
                    'legend': {'colormap': 'YlOrRd', 'vmin': 0., 'vmax': sheet7_max,
                               'source': 'historical_GNNWR_uranium_compare'}},
        'comparison_role': 'descriptive_Sheet7_soft_evidence_not_independent_validation',
        'reference_source': {'excel': reference.get('source_excel'), 'sheet': reference.get('source_sheet'),
                             'source_independent': reference.get('source_independent', False)},
        'borehole_markers': {
            'source': 'Sheet9 hole_class' if borehole_table is not None and len(borehole_table)
            else None,
            'classes': (display_holes['hole_class'].value_counts().to_dict()
                        if display_holes is not None and 'hole_class' in display_holes else {}),
            'barren_markers_omitted': False,
            'changes_model_values': False,
        },
        'constraint_boreholes': {
            'source': 'all area drillhole XY coordinates' if
            constraint_borehole_table is not None and len(constraint_borehole_table) else None,
            'count': int(len(_borehole_xy(constraint_borehole_table))) if
            constraint_borehole_table is not None else int(len(_borehole_xy(borehole_table))),
        },
        'values_excel': str(workbook.resolve()), 'figures': [str(comparison_png.resolve()), str(projection_png.resolve())]}
    (directory / f'uranium_compare_{area}.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    if figure_registry is not None:
        for kind, path in (('comparison', comparison_png), ('projection', projection_png)):
            figure_registry.register_existing(path, f'uranium.area{area}.{kind}',
                domain=source_info.get('domain'), source_excel=source_info.get('projection_excel'), display_only_smoothing=True)
    return audit
