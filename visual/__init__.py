"""ACAWLR visualization public API.

The package keeps the small, dependency-light helpers available eagerly and
loads plotting implementations only when one of their public names is used.
This prevents ``import ACAWLR.visual`` from importing optional ML and image
processing dependencies just to access metadata or style helpers.
"""

from __future__ import annotations

import importlib

from .feature_metadata import (
    build_feature_metadata,
    feature_schema_hash,
    feature_units_map,
    validate_feature_schema,
)
from .figure_registry import FigureRegistry
from .scale_cache import VisualScaleCache
from .style import (
    LINE_COLORS,
    CMAP_ORE_PROB,
    THEME,
    VisualTheme,
    apply_acawlr_style,
    format_axes_utm,
    get_diverging_cmap,
    get_probability_cmap,
    get_sequential_cmap,
    save_figure,
)
from .volume_axes import (
    canonicalize_volume_3d,
    describe_volume_order,
    meta_shape_dhw,
    volume_dhw_to_hwd,
)


_LAZY_ATTRS = {
    # Quantitative metrics
    **{name: 'metrics_viz' for name in (
        'plot_roc_pr_curve', 'plot_confusion_matrix',
        'plot_prediction_distribution', 'plot_threshold_analysis',
        'plot_all_quantitative', 'compute_best_threshold',
        'plot_reliability_diagram', 'plot_spatial_performance',
        'plot_probability_calibration',
    )},
    # Prospect maps and orebody layers
    **{name: 'prospect_mapper' for name in (
        'plot_2d_prospect_slice', 'plot_depth_slices',
        'plot_3d_prospect_volume', 'plot_mineralized_voxel_3d',
        'plot_3d_voxel_red_green', 'plot_orebody_isosurface',
        'plot_mineralization_numeric_summary', 'plot_spatial_comparison',
        'plot_3d_drillhole_comparison', 'generate_full_dashboard',
    )},
    **{name: 'orebody_layer_viz' for name in (
        'plot_observed_orebody_layer_meshes', 'plot_orebody_grade_mesh',
    )},
    # Shapley explanations
    **{name: 'shapley_viz' for name in (
        'ShapleyExplainer', 'compute_shapley_ols', 'compute_shapley_gwr',
        'compute_shapley_acawlr', 'compute_acawlr_shapley_fast',
        'plot_shapley_summary', 'plot_shapley_spatial',
        'plot_shapley_waterfall', 'plot_shapley_dependence',
        'plot_all_shapley',
    )},
    # Stratigraphy and lithology
    **{name: 'stratigraphy_viz' for name in (
        'plot_elevation_drillholes', 'plot_mining_area_comparison',
        'plot_stratigraphic_column', 'plot_multi_column_comparison',
    )},
    **{name: 'lithology_mapper' for name in (
        'classify_oxidation', 'filter_lithology',
        'draw_lithology_prospectivity', 'draw_lithology_thickness',
        'draw_ore_potential', 'draw_lithology_dashboard',
        'draw_total_thickness_field', 'draw_conserved_lithology_thickness',
        'draw_lithology_proportion', 'render_conserved_thickness_maps',
        'render_3d_lithology_volume', 'render_ore_from_conservation',
        'draw_constant_thickness_map', 'draw_lithology_thickness_direct',
    )},
    # P-V analysis
    **{name: 'pv_curve' for name in (
        'compute_pv_curve', 'compute_pv_curve_3d', 'plot_pv_curve',
        'plot_pv_comparison', 'generate_pv_curve',
    )},
    # Drillhole and spatial field rendering
    **{name: 'drillhole_3d_viz' for name in (
        'plot_3d_drillhole_segments', 'plot_3d_drillhole_assays',
        'plot_3d_section_panels', 'plot_2d_section_log',
        'project_drillholes_to_section', 'generate_drillhole_dashboard',
        'plot_from_strat_model', 'DEFAULT_LITH_COLORS',
        'DEFAULT_ALTERATION_COLORS', 'DEFAULT_ROCK_TYPE_COLORS',
    )},
    **{name: 'interpolation' for name in (
        'build_3d_grid', 'grid_coordinates', 'idw_3d', 'rbf_3d',
        'kriging_3d', 'interpolate_3d', 'extract_isosurfaces',
    )},
    **{name: 'spatial_field_viz' for name in (
        'draw_coordinate_box', 'draw_volume_slices', 'draw_isosurfaces',
        'render_spatial_field', 'render_field_with_isosurfaces',
        'render_pointcloud_field', 'generate_spatial_field_dashboard',
        'depth_to_xyz', 'render_from_collar_assays',
    )},
    'draw_network_diagram': 'architecture_viz',
    **{name: 'orebody_3d_viz' for name in (
        'plot_3d_drillhole_with_orebody', 'plot_orebody_pointcloud_3d',
        'plot_lithology_pointcloud_3d', 'generate_orebody_dashboard',
    )},
}


__all__ = [
    'FigureRegistry', 'VisualScaleCache',
    'VisualTheme', 'THEME', 'LINE_COLORS', 'CMAP_ORE_PROB',
    'apply_acawlr_style', 'format_axes_utm', 'get_probability_cmap',
    'get_sequential_cmap', 'get_diverging_cmap', 'save_figure',
    'build_feature_metadata', 'validate_feature_schema',
    'feature_schema_hash', 'feature_units_map',
    'canonicalize_volume_3d', 'describe_volume_order', 'meta_shape_dhw',
    'volume_dhw_to_hwd',
    *_LAZY_ATTRS,
]


def __getattr__(name):
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = importlib.import_module(f'.{module_name}', __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
