import numpy as np
import pandas as pd
import pytest

from ACAWLR.voxel_prediction_data import _bounded_thickness_centers


@pytest.mark.parametrize('q33,q66', [(5.0, 5.0), (3.0, 10.0)])
def test_thickness_centers_stay_distinct_and_reachable_at_five_metre_dz(q33, q66):
    thin, middle, thick = _bounded_thickness_centers(q33, q66, 5.0)
    assert 0 < thin < middle < thick < 5.0

from ACAWLR.voxel_prediction import (
    MINERALIZATION_DECISION_THRESHOLD,
    VoxelPredictionPipeline,
    _fixed_threshold_split_evaluation,
    _select_refinement_volume,
    build_voxel_from_tabular,
    build_voxel_from_intervals,
)


def _interval_df(targets):
    rows = []
    for i, target in enumerate(targets):
        rows.append({
            'hole_id': f'H{i}',
            'x': float(i * 10),
            'y': 0.0,
            'depth_from': 0.0,
            'depth_to': 10.0 + i,
            'elevation': 100.0,
            'z_top_absolute': 100.0,
            'z_bottom_absolute': 90.0 - i,
            'z_center_absolute': 95.0 - i / 2.0,
            'reference_elevation': 100.0,
            'grain_size': '细砂岩',
            'redox_index': -0.5,
            'target': float(target),
            'mineralized': float(target),
        })
    return pd.DataFrame(rows)


def _build(df, z_range=(80.0, 110.0), quantiles=None, hole_reference_df=None):
    return build_voxel_from_intervals(
        df,
        feature_columns=['redox_index', 'target', 'mineralized'],
        target_column='target',
        voxel_size=(10.0, 10.0, 5.0),
        xy_bandwidth=10.0,
        z_bandwidth=5.0,
        pad_to=1,
        x_range=(-10.0, 30.0),
        y_range=(-10.0, 10.0),
        z_range=z_range,
        thickness_quantiles=quantiles,
        hole_reference_df=hole_reference_df,
    )


def test_interval_model_input_is_independent_of_target_labels():
    negative = _interval_df([0, 0])
    positive = _interval_df([1, 1])

    geo_neg, target_neg, meta_neg = _build(negative)
    geo_pos, target_pos, meta_pos = _build(positive)

    assert meta_neg['all_channel_names'] == meta_pos['all_channel_names']
    assert 'target' not in meta_neg['all_channel_names']
    assert 'mineralized' not in meta_neg['all_channel_names']
    assert np.allclose(geo_neg, geo_pos)
    assert target_neg.sum() == 0
    assert target_pos.sum() > 0
    assert meta_neg['thickness_source'] == 'all_segments_prediction_safe'
    assert meta_neg['thickness_eval']['mineralized_thickness_grid'].sum() == 0
    assert meta_pos['thickness_eval']['mineralized_thickness_grid'].sum() > 0


def test_voxel_data_helpers_are_explicitly_available_and_tabular_path_is_aligned():
    from ACAWLR import voxel_prediction_data as data_module
    from ACAWLR import voxel_prediction_visualization as visualization_module

    for name in (
            '_prediction_safe_feature_columns',
            '_infer_reference_elevation_from_df',
            '_infer_vertical_axis_mode',
            '_pad_to_multiple'):
        assert callable(getattr(data_module, name))

    assert visualization_module.ProbabilityInferenceRaw is not None
    assert visualization_module.ProbabilityMasked is not None
    assert visualization_module.ProspectBinary is not None

    frame = pd.DataFrame({
        'x': [0.0, 10.0],
        'y': [0.0, 0.0],
        'z': [100.0, 95.0],
        'hole_id': ['H1', 'H1'],
        'feature': [2.0, 4.0],
        'target': [1.0, 0.0],
        'mineralized': [1.0, 0.0],
    })
    geo, target, meta = build_voxel_from_tabular(
        frame,
        feature_columns=['feature', 'target', 'mineralized'],
        voxel_size=(10.0, 10.0, 5.0),
        xy_bandwidth=10.0,
        z_bandwidth=5.0,
        pad_to=2,
        x_range=(-10.0, 20.0),
        y_range=(-10.0, 10.0),
        z_range=(90.0, 105.0),
    )

    assert meta['effective_feature_columns'] == ['feature']
    assert meta['all_channel_names'][0] == 'feature'
    assert geo.shape[1:] == target.shape == meta['valid_mask'].shape
    assert tuple(meta['shape']) == target.shape
    assert tuple(meta['raw_shape']) == tuple(
        size - pad for size, pad in zip(target.shape, meta['pad']))
    assert 'conservation_meta' not in meta
    assert meta['conservation_meta_status'] == 'unavailable_no_interval_columns'


def test_refinement_prefers_raw_probability_over_binary_volume():
    raw = np.zeros((2, 2, 3), dtype=np.float32)
    raw[0, 0, 0] = 0.9
    raw[1, 1, 1] = 0.7
    binary = np.ones_like(raw, dtype=np.float32)
    volume, source = _select_refinement_volume({
        'prospect_volume_raw': raw, 'prospect_volume': binary})
    assert source == 'prospect_volume_raw'
    assert np.array_equal(volume, raw)


def test_refinement_binary_fallback_is_explicit():
    with pytest.warns(RuntimeWarning, match='raw'):
        volume, source = _select_refinement_volume({
            'prospect_volume': np.ones((1, 1, 1), dtype=np.float32)})
    assert source == 'prospect_volume_binary_fallback'
    assert volume.shape == (1, 1, 1)


def test_fixed_grid_spec_keeps_split_shapes_and_channels_aligned():
    train = _interval_df([0, 1])
    val = _interval_df([1]).assign(x=20.0)
    test = _interval_df([0]).assign(x=30.0)

    train_geo, train_target, train_meta = _build(train, hole_reference_df=train)
    quantiles = train_meta['thickness_eval']['quantiles']
    val_geo, val_target, val_meta = _build(
        val, quantiles=quantiles, hole_reference_df=train)
    test_geo, test_target, test_meta = _build(
        test, quantiles=quantiles, hole_reference_df=train)

    assert train_geo.shape == val_geo.shape == test_geo.shape
    assert train_target.shape == val_target.shape == test_target.shape
    assert train_meta['all_channel_names'] == val_meta['all_channel_names']
    assert val_meta['all_channel_names'] == test_meta['all_channel_names']
    assert np.allclose(train_meta['origin'], val_meta['origin'])
    assert np.allclose(train_meta['origin'], test_meta['origin'])
    assert val_meta['thickness_eval']['quantile_source'] == 'train_reference'
    assert test_meta['thickness_eval']['quantile_source'] == 'train_reference'


def test_split_sets_are_rejected_when_they_overlap():
    pipeline = VoxelPredictionPipeline(
        feature_columns=['redox_index'],
        target_column='target',
        use_interval_voxel=True,
        n_epochs=1,
    )
    df = _interval_df([0, 1, 0])
    split_info = {
        'train_holes': {'H0', 'H1'},
        'val_holes': {'H1'},
        'test_holes': {'H2'},
    }
    with pytest.raises(ValueError, match='重叠'):
        pipeline.train_total(df, split_info=split_info)


def test_total_training_reports_unsupported_grade_without_grade_head_run(
        monkeypatch):
    pipeline = VoxelPredictionPipeline(
        feature_columns=['redox_index'],
        target_column='target',
        use_interval_voxel=True,
        n_epochs=1,
    )
    df = _interval_df([0, 1])
    decision = {
        'status': 'accepted',
        'policy': 'test',
        'requested_voxel_size_m': (10.0, 10.0, 5.0),
        'effective_voxel_size_m': (10.0, 10.0, 5.0),
        'bandwidth_m': (10.0, 10.0, 5.0),
        'voxel_fingerprint': 'test-fingerprint',
    }
    meta = {
        'valid_mask': np.ones((1, 1, 1), dtype=bool),
        'shape': (1, 1, 1),
    }
    monkeypatch.setattr(
        pipeline, '_resolve_voxel_decision',
        lambda *args, **kwargs: decision)
    monkeypatch.setattr(
        pipeline, '_make_grid_spec',
        lambda *args, **kwargs: {'shape': (1, 1, 1)})
    monkeypatch.setattr(
        pipeline, '_build_split_grid',
        lambda *args, **kwargs: (
            np.zeros((1, 1, 1, 1), dtype=np.float32),
            np.zeros((1, 1, 1), dtype=np.float32),
            meta,
        ))
    monkeypatch.setattr(
        pipeline, '_train_on_grid',
        lambda *args, **kwargs: (
            object(), {'epochs': 1}, np.zeros((1, 1, 1)),
            {'split': 'train'}, np.zeros((1, 1, 1)),
        ))

    result = pipeline.train_total(df)

    assert result['grade_result']['supported'] is False
    assert result['grade_result']['trained'] is False
    assert result['grade_result']['reason'] == (
        'grade_training_not_run_for_total_grid')
    assert result['grade_supported'] is False
    assert result['grade_volume_quantity']['supported'] is False


def test_valid_max_exploratory_projection_uses_full_inference_domain():
    pipeline = VoxelPredictionPipeline(
        feature_columns=['redox_index'],
        target_column='target',
        use_interval_voxel=True,
        n_epochs=1,
    )
    probability = np.array([
        [[0.9, 0.2]],
        [[0.4, 0.8]],
    ], dtype=np.float32)
    drillhole_support = np.array([
        [[True, False]],
        [[False, False]],
    ])
    inference_domain = np.ones_like(drillhole_support, dtype=bool)
    display_mask = inference_domain & np.isfinite(probability)
    meta = {
        'valid_mask': display_mask,
        'inference_domain_mask': inference_domain,
        'display_domain_mask': display_mask,
    }

    projected = pipeline.project_to_2d(
        probability, method='valid_max', voxel_meta=meta,
        domain_mask=display_mask)

    assert np.allclose(projected, [[0.9, 0.8]])
    assert pipeline.last_projection_diagnostics['method'] == 'valid_zmax'
    assert np.isnan(
        pipeline.project_to_2d(
            probability, method='valid_max',
            voxel_meta={'valid_mask': drillhole_support})[0, 1])


def test_fixed_threshold_evaluation_never_selects_a_threshold():
    assert MINERALIZATION_DECISION_THRESHOLD == 0.20
    target = np.array([0, 0, 1, 1], dtype=np.float32)
    pred = np.array([0.1, 0.4, 0.35, 0.9], dtype=np.float32)
    meta = {'valid_mask': np.ones(4, dtype=bool)}

    metrics, details = _fixed_threshold_split_evaluation(
        target, pred, meta, threshold=0.3, split_name='test')

    assert metrics is not None
    assert details['threshold'] == 0.3
    assert details['split'] == 'test'
    assert details['n_valid'] == 4
