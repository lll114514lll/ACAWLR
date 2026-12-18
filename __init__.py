"""ACAWLR public package API with lazy module loading.

Importing the package itself stays lightweight.  Model, training, scientific
Python, and optional visualization dependencies are loaded only when one of
their public names is requested.
"""

from __future__ import annotations

import importlib


_LAZY_ATTRS = {}


def _register(module_name, names):
    for name in names:
        _LAZY_ATTRS[name] = (module_name, name)


_register('models', (
    'ACAWLR_Tabular', 'ACAWLR_Voxel', 'ACAWLR_Hybrid',
    'GeologicalGNNWR', 'GeologicalAttentionGate', 'SpatialFieldRefiner',
    'make_acawlr',
))
_register('networks', (
    'AnisotropicConv3d', 'BottleneckAnisotropic3d', 'SpatialWeightNetwork',
    'GeologicalEncoder3D', 'GeologicalAttentionFusion', 'AnisotropyEstimator',
    'AnisotropyConditionedConv3d', 'BottleneckAnisotropyConditioned3d',
    'ASPPDecoder', 'AnisotropicVoxelBackbone3D', 'ASPNN',
))
_register('spatial_proximity', (
    'ProximityReferenceSet', 'ProximityEncoding', 'WPCAProximityTransformer',
    'PaperASPNN2D', 'ExtendedWPCAASPNN3D', 'fit_proximity_classifier',
    'predict_proximity_probability', 'build_proximity_reference_set',
))
_register('model_comparison', (
    'IntervalContract', 'BalancedCompositeHoleKFold', 'NestedOOFComparison',
    'build_interval_contract', 'interval_metrics', 'paired_cluster_bootstrap',
    'select_default_arm',
))
_register('datasets', (
    'TabularProspectDataset', 'VoxelProspectDataset', 'HybridProspectDataset',
    'DepthWindowDataset', 'AugmentedTabularDataset', 'PriorAwareTabularDataset',
    'ASPNNFieldDataset', 'make_depth_window_dataset', 'classify_features',
    'inject_measurement_noise', 'split_data', 'split_data_stratified',
    'split_data_by_mining_area', 'load_split_config', 'apply_split_config',
    'HOLE_SPLIT_SCHEMA_VERSION', 'make_hole_key_series', 'normalize_split_info',
    'hole_key_mask', 'holdout_validation_by_hole_key', 'split_frames_by_hole_key',
    'feature_independence_report',
))
_register('utils', (
    'AdaptiveFocalLoss', 'MultiTaskLoss', 'ProspectMetrics',
    'ACAWLR_TabularTrainer', 'ACAWLR_VoxelTrainer',
    'compare_optimizers_schedulers', 'OPTIMIZER_SCHEDULER_COMBOS',
))
_register('buffer_analysis', (
    'multi_ring_buffer', 'build_gaspg_grid',
    'rasterize_positive_labels',
))
_register('voxel_interp', (
    'build_voxel_grid', 'voxel_anisotropic_kde', 'compare_voxel_vs_idw',
    'plot_interp_comparison',
))
_register('voxel_prediction', (
    'VoxelPredictionPipeline', 'VoxelPatchDataset', 'VoxelToTabularBridge',
    'FoldLocalVoxelPrior', 'build_voxel_from_tabular',
    'build_voxel_from_intervals', 'run_voxel_prediction',
    'compute_thickness_metrics', 'extract_high_voxel_features',
    'extract_asppn_orebody_range_and_depth_gaps', 'scan_threshold_validation',
    'evaluate_on_valid_mask', 'compress_voxel_channels',
))
_register('stratigraphy', (
    'StratigraphicColumn', 'StratigraphicModel', 'MiningAreaManager',
))
_register('data_utils', (
    'PROVENANCE_CONFIG', 'load_iron_staining_from_excel', 'compute_iron_distance',
    'load_radon_from_excel', 'compute_radon_distance', 'encode_redox_color',
    'read_drillhole_data', 'quarantine_confirmed_coordinate_outliers',
    'derive_interval_geometry', 'assign_orebody_event_ids',
    'merge_consecutive_mineralized', 'parse_lithology', 'parse_rock_types',
    '_compress_lithology', 'filter_allowed_lithologies', 'VALID_LITHOLOGY_GROUPS',
    'DRILLHOLE_PATH', 'OXIDIZED_COLORS', 'REDUCED_COLORS',
))
_register('spatial_priors', (
    'is_sandstone', 'get_sandstone_permeability', 'compute_sandstone_mask',
    'compute_channel_distances', 'add_interface_proximity',
    'interface_half_life_candidates', 'fit_interface_half_life',
    'compute_connectivity_features', 'compute_prior_constraint',
    'add_spatial_priors', 'compute_voxel_sandstone_prior', 'SANDSTONE_TYPES',
    'GRAIN_PERMEABILITY',
))
_register('thickness_conservation', (
    'compute_total_thickness_per_hole', 'build_total_thickness_field',
    'compute_lithology_proportion_scores', 'softmax_normalize_proportions',
    'nonnegative_normalize_proportions', 'reconstruct_lithology_thickness',
    'compute_conserved_lithology_maps', 'export_conservation_report',
    'evaluate_thin_layer_voxels', 'LITHOLOGY_KEYS', 'LITH_LABELS',
))
_register('conservation_layer', (
    'TotalThicknessField', 'ProportionPredictor', 'ThicknessReconstructor',
    'ConservationLoss', 'ThreeLayerConservation', 'build_conservation_from_holes',
))
_register('drillhole_gnnwr', (
    'DrillholeGNNWR', 'DrillholeDataset', 'DrillholeGNNWRTrainer',
    'DrillholeGNNWRPipeline', 'aggregate_drillhole_features',
    'run_drillhole_gnnwr',
))
_register('grade_data', (
    'GRADE_AREA_SHEETS', 'inspect_grade_workbook', 'load_grade_data',
    'classify_grade',
))
_register('orebody_grade', (
    'GradeModelConfig', 'leave_one_hole_out_grade_cv', 'build_closed_orebody_mesh',
    'build_orebody_grade_product', 'grade_mesh_vertex_values',
    'export_orebody_grade_product',
))
_register('orebody_continuity', (
    'observed_orebody_key', 'build_orebody_interval_crosswalk',
    'summarize_orebody_crosswalk', 'diagnose_observed_orebody_support',
    'build_observed_orebody_layer_meshes', 'flatten_observed_layer_meshes',
    'rasterize_observed_orebody_intersections',
    'associate_observed_orebodies_to_components',
))
_register('voxel_diagnostics', (
    'connectivity_structure', 'component_report', 'layer_component_graph',
    'predicted_component_key', 'thin_candidate_components',
))
# GemPy 地质建模子包；gempy 本身按需 import，导入 ACAWLR 时不会加载它。
_register('geo_modeling', (
    'DataSourceReport', 'detect_data_sources',
    'InterfacePair', 'SupportPolicy', 'SupportAssessment',
    'ModelOutcome', 'assess_support',
    'plan_local_extent', 'select_sample_points', 'rasterize_local_result',
    'load_area_voxel_meta', 'load_area_volume', 'VoxelArtifactMissing',
    'load_observed_orebody_pairs', 'load_predicted_orebody_pairs',
    'load_truth_voxel_pairs', 'load_lithology_indicator_pairs',
    'binary_metrics', 'interval_hit_rate', 'volume_summary',
    'run_geo_modeling',
    # 成图
    'COLOR_ORE_TRUE', 'COLOR_ORE_PRED', 'COLOR_TRUTH_VOXEL',
    'voxel_boundary_quads', 'plot_objects_3d', 'plot_comparison_3d',
    'plot_hole_validation', 'lithology_color',
))

_LAZY_ATTRS.update({
    'buffer_idw_interpolate': ('buffer_analysis', 'idw_interpolate'),
})

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name):
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module_name, attribute_name = target
    module = importlib.import_module(f'.{module_name}', __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
