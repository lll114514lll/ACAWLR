"""Compatibility and import-boundary tests for the split voxel modules."""

import importlib
import warnings


_EXPECTED = (
    'VoxelPredictionPipeline',
    'VoxelPatchDataset',
    'FoldLocalVoxelPrior',
    'build_voxel_from_tabular',
    'build_voxel_from_intervals',
    'run_voxel_prediction',
    'compute_thickness_metrics',
    'extract_high_voxel_features',
    'extract_asppn_orebody_range_and_depth_gaps',
    'scan_threshold_validation',
    'evaluate_on_valid_mask',
    'compress_voxel_channels',
    '_build_interval_voxel_overlap_table',
    '_aggregate_interval_voxel_overlaps',
)


def test_voxel_facade_reexports_historical_symbols():
    facade = importlib.import_module('ACAWLR.voxel_prediction')
    assert all(hasattr(facade, name) for name in _EXPECTED)


def test_split_modules_import_without_facade_cycle():
    for name in (
        'ACAWLR.voxel_prediction_config',
        'ACAWLR.voxel_prediction_support',
        'ACAWLR.voxel_prediction_data',
        'ACAWLR.voxel_prediction_bridge',
        'ACAWLR.voxel_prediction_visualization',
        'ACAWLR.voxel_prediction_pipeline',
    ):
        module = importlib.import_module(name)
        assert module is not None


def test_summary_writer_import_filters_legacy_distutils_warning():
    utils = importlib.import_module('ACAWLR.utils')
    utils.SummaryWriter = None
    utils._SUMMARY_WRITER_INITIALIZED = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        writer_cls = utils._get_summary_writer()
    assert writer_cls is None or callable(writer_cls)
    assert not any(
        'distutils Version classes are deprecated' in str(item.message)
        for item in caught)


def test_facade_objects_are_implementation_objects():
    facade = importlib.import_module('ACAWLR.voxel_prediction')
    assert facade.VoxelPredictionPipeline.__module__ == (
        'ACAWLR.voxel_prediction_pipeline')
    assert facade.VoxelPatchDataset.__module__ == (
        'ACAWLR.voxel_prediction_data')
    assert facade.FoldLocalVoxelPrior.__module__ == (
        'ACAWLR.voxel_prediction_bridge')
    assert facade.VoxelVisualizationMixin.__module__ == (
        'ACAWLR.voxel_prediction_visualization')
    assert facade.VoxelPredictionPipeline.generate_all_figures is not None


def test_bridge_fingerprint_is_explicitly_imported_and_stable():
    from types import SimpleNamespace

    from ACAWLR import VoxelToTabularBridge

    pipeline = SimpleNamespace(area_results={}, total_result=None)
    bridge = VoxelToTabularBridge(pipeline)
    assert bridge.bridge_fingerprint is None
    pipeline.area_results = {1: {'voxel_fingerprint': 'first'}}
    first = bridge.bridge_fingerprint
    assert first == bridge.bridge_fingerprint
    pipeline.area_results[1]['voxel_fingerprint'] = 'second'
    assert bridge.bridge_fingerprint != first


def test_bridge_projection_uses_full_inference_probability_and_domain():
    from types import SimpleNamespace

    import numpy as np

    from ACAWLR import VoxelToTabularBridge

    raw = np.full((2, 2, 2), 0.4, dtype=np.float32)
    support = np.zeros_like(raw, dtype=bool)
    support[0, 0, 0] = True
    domain = np.ones_like(raw, dtype=bool)
    captured = {}

    def project_to_2d(volume, **kwargs):
        captured['volume'] = volume
        captured['domain_mask'] = kwargs['domain_mask']
        return volume.mean(axis=0)

    meta = {
        'x_coords': np.arange(2), 'y_coords': np.arange(2),
        'z_coords': np.arange(2), 'valid_mask': support,
        'inference_domain_mask': domain,
    }
    pipeline = SimpleNamespace(
        area_results={1: {
            'voxel_fingerprint': 'raw-domain',
            'probability_inference_raw': raw,
            'prospect_volume_raw': np.zeros_like(raw),
            'voxel_meta': meta,
        }},
        total_result=None, project_to_2d=project_to_2d)
    bridge = VoxelToTabularBridge(pipeline)

    projected, _, _ = bridge.project_prospect_2d(1)

    assert np.array_equal(captured['volume'], raw)
    assert np.array_equal(captured['domain_mask'], domain)
    assert projected.shape == (2, 2)
    assert bridge.prospect_projection_info[1]['extrapolated_voxels'] == 7
    assert bridge.prospect_projection_info[1]['mask_version'] == 'projection_mask_v2'
    assert bridge.prospect_projection_info[1]['buffer_basis'] == 'nearest_hole_interval'
    assert bridge.prospect_projection_info[1]['data_version'] == 'audited_coordinates_v1'


def test_bridge_projection_excludes_padding_and_requires_inference_mask():
    from types import SimpleNamespace

    import numpy as np
    import pytest

    from ACAWLR import VoxelToTabularBridge

    raw = np.ones((2, 2, 2), dtype=np.float32)
    domain = np.ones_like(raw, dtype=bool)
    padding = np.zeros_like(raw, dtype=bool)
    padding[:, 1, 1] = True
    captured = {}

    def project_to_2d(volume, **kwargs):
        captured['mask'] = kwargs['domain_mask']
        return np.where(kwargs['domain_mask'].any(axis=0), 0.8, np.nan)

    meta = {
        'x_coords': np.arange(2), 'y_coords': np.arange(2),
        'z_coords': np.arange(2), 'valid_mask': np.zeros_like(raw, dtype=bool),
        'inference_domain_mask': domain, 'padding_mask': padding,
    }
    pipeline = SimpleNamespace(
        area_results={1: {
            'probability_inference_raw': raw, 'voxel_meta': meta,
        }}, total_result=None, project_to_2d=project_to_2d)
    bridge = VoxelToTabularBridge(pipeline)

    projection, _, _ = bridge.project_prospect_2d(1)

    assert not captured['mask'][:, 1, 1].any()
    assert np.isnan(projection[1, 1])
    assert bridge.prospect_projection_info[1]['domain_voxels'] == 6
    assert bridge.prospect_projection_info[1]['projected_pixels'] == 3

    del meta['inference_domain_mask']
    with pytest.raises(ValueError, match='inference_domain_mask'):
        bridge.project_prospect_2d(1)
