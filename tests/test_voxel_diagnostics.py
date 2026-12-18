import numpy as np
import pytest

from ACAWLR.voxel_diagnostics import (
    boundary_probability_report,
    build_prediction_orebody_components,
    component_constrained_max_projection,
    component_report,
    connectivity_structure,
    layer_component_graph,
    thin_candidate_components,
    thickness_fused_valid_zmean,
    valid_projection,
)
from ACAWLR.voxel_prediction import VoxelPatchDataset, VoxelPredictionPipeline


def test_prediction_orebody_components_use_26n_and_ignore_support_mask():
    probability = np.zeros((3, 3, 3), dtype=np.float32)
    probability[0, 0, 0] = 0.8
    probability[1, 1, 1] = 0.8
    support = np.zeros_like(probability, dtype=bool)
    result = build_prediction_orebody_components(
        probability, (10.0, 10.0, 5.0), production_threshold=0.6,
        min_component_voxels=1, geometry_mask=np.ones_like(probability, bool))
    assert result['connectivity'] == 26
    assert result['n_candidate_components'] == 1
    assert result['production_mask'].sum() == 2


def test_prediction_orebody_components_closes_one_voxel_gap_only():
    probability = np.zeros((3, 1, 5), dtype=np.float32)
    probability[1, 0, 0] = 0.8
    probability[1, 0, 2] = 0.8
    probability[1, 0, 1] = 0.8
    result = build_prediction_orebody_components(
        probability, (1.0, 1.0, 1.0), production_threshold=0.6,
        min_component_voxels=1)
    assert result['closed_mask'].sum() >= result['pre_close_mask'].sum()


def test_prediction_components_use_adaptive_floor_minimum_size_and_6n_closing():
    probability = np.full((7, 7, 7), 0.1, dtype=np.float32)
    probability[0:5, 0:5, 0:5] = 0.8
    probability[6, 0, 6] = 0.8
    result = build_prediction_orebody_components(
        probability, (1.0, 1.0, 1.0), production_threshold=0.2)
    assert 0.40 <= result['component_threshold'] <= 0.50
    assert result['component_threshold_source'] == (
        'adaptive_q70_clamped_0.40_0.50')
    assert result['n_rejected_components'] >= 1
    assert result['n_retained_components'] == 1
    assert result['production_mask_threshold'] >= result['component_threshold']
    assert result['closing_connectivity'] == 6


def test_prediction_components_reject_small_seed_components():
    probability = np.zeros((3, 3, 3), dtype=np.float32)
    probability[0, 0, 0] = 0.9
    result = build_prediction_orebody_components(
        probability, (1.0, 1.0, 1.0), production_threshold=0.2,
        component_threshold=0.4, min_component_voxels=100)
    assert result['n_candidate_components'] == 1
    assert result['n_retained_components'] == 0
    assert result['component_table'].iloc[0]['rejection_reason'] == (
        'below_min_component_voxels')


    probability = np.array([[[0.8]]], dtype=np.float32)
    fraction = np.array([[[0.4]]], dtype=np.float32)
    original = probability.copy()
    result = thin_candidate_components(
        probability, fraction, np.ones_like(probability, dtype=bool),
        (10.0, 10.0, 5.0), threshold=0.6,
        min_fraction=0.05, max_fraction=0.999, area_id=1, split_name='test')
    assert len(result['component_table']) == 1
    assert result['component_table'].iloc[0].export_status == 'thin_candidate'
    assert result['component_table'].iloc[0].n_voxels == 1
    assert np.array_equal(probability, original)
    assert result['provenance']['changes_probability'] is False


def test_layer_component_graph_tracks_adjacent_layers_without_bridging_gap():
    probability = np.zeros((4, 4, 4), dtype=np.float32)
    probability[0, 0:2, 0:2] = 0.8
    probability[1, 0:2, 0:2] = 0.8
    probability[3, 2:4, 2:4] = 0.9
    graph = layer_component_graph(
        probability, np.ones_like(probability, dtype=bool),
        (10., 10., 5.), area_id=1, min_component_voxels=4)
    assert len(graph['component_summary']) == 2
    assert len(graph['layer_edges']) == 1
    edge = graph['layer_edges'].iloc[0]
    assert edge.link_type == 'vertical_face'
    assert edge.vertical_distance_m == 5.0
    assert graph['provenance']['uses_targets'] is False
    assert graph['provenance']['changes_probability'] is False


def test_layer_component_graph_respects_6_vs_26_neighbour_semantics():
    probability = np.zeros((2, 3, 3), dtype=np.float32)
    probability[0, 0, 0] = 0.8
    probability[1, 1, 1] = 0.8
    valid = np.ones_like(probability, dtype=bool)
    graph6 = layer_component_graph(
        probability, valid, (10., 10., 5.), area_id=1,
        connectivity=6, min_component_voxels=1)
    graph26 = layer_component_graph(
        probability, valid, (10., 10., 5.), area_id=1,
        connectivity=26, min_component_voxels=1)
    assert len(graph6['component_summary']) == 2
    assert len(graph6['layer_edges']) == 0
    assert len(graph26['component_summary']) == 1
    assert len(graph26['layer_edges']) == 1


    pipeline = VoxelPredictionPipeline(['f'], use_interval_voxel=True, n_levels=1)
    volume = np.array([
        [[0.2, 0.7], [0.1, 0.4]],
        [[0.8, 0.3], [0.6, 0.9]],
    ], dtype=np.float32)
    meta = {'valid_mask': np.ones_like(volume, dtype=bool)}
    projected = pipeline.project_to_2d(
        volume, method='valid_zmax', voxel_meta=meta)
    assert np.allclose(projected, volume.max(axis=0))
    assert pipeline.last_projection_diagnostics['uses_targets'] is False


def test_pipeline_valid_zmax_excludes_invalid_high_values():
    pipeline = VoxelPredictionPipeline(['f'], use_interval_voxel=True, n_levels=1)
    volume = np.array([[[0.2, 0.99]], [[0.95, 0.3]]], dtype=np.float32)
    valid = np.array([[[True, False]], [[False, True]]])
    projected = pipeline.project_to_2d(
        volume, method='valid_zmax', voxel_meta={'valid_mask': valid})
    assert projected.shape == (1, 2)
    assert np.allclose(projected, [[0.2, 0.3]])


def test_geological_weighted_is_removed_from_production_projection():
    pipeline = VoxelPredictionPipeline(['f'], use_interval_voxel=True, n_levels=1)
    volume = np.array([[[0.1]], [[0.9]], [[0.2]]], dtype=np.float32)
    meta = {
        'valid_mask': np.ones_like(volume, dtype=bool),
        'depth_coords': np.array([100., 200., 300.], dtype=np.float32),
        'z_axis_mode': 'depth_positive_down',
    }
    with pytest.raises(ValueError, match='connected_area_weighted'):
        pipeline.project_to_2d(
            volume, method='geological_weighted', voxel_meta=meta)


def test_connected_area_projection_has_no_depth_prior():
    pipeline = VoxelPredictionPipeline(['f'], use_interval_voxel=True, n_levels=1)
    volume = np.array([[[0.1]], [[0.9]], [[0.2]]], dtype=np.float32)
    meta = {
        'valid_mask': np.ones_like(volume, dtype=bool),
        'depth_coords': np.array([100., 200., 300.], dtype=np.float32),
        'z_axis_mode': 'depth_positive_down',
    }
    projected = pipeline.project_to_2d(
        volume, method='connected_area_weighted', voxel_meta=meta)
    assert np.isfinite(projected).all()
    assert pipeline.last_projection_diagnostics['method'] == 'connected_area_weighted'
    assert pipeline.last_projection_diagnostics.get('depth_prior_supported') is False
    assert pipeline.last_projection_diagnostics.get('connected_sigma_m', 0) > 0


def test_valid_projections_ignore_invalid_depth_samples():
    volume = np.array([[[0.9, 0.0]], [[0.1, 0.99]]], dtype=np.float32)
    valid = np.array([[[True, False]], [[True, False]]])
    maximum = valid_projection(volume, valid, 'valid_max')
    mean = valid_projection(volume, valid, 'valid_zmean')
    assert np.isclose(maximum[0, 0], 0.9)
    assert np.isclose(mean[0, 0], 0.5)
    assert np.isnan(maximum[0, 1])
    assert np.isnan(mean[0, 1])


def test_thickness_fused_mean_preserves_thin_layer_and_falls_back_without_it():
    volume = np.array([[[0.1]], [[0.9]], [[0.4]]], dtype=np.float32)
    valid = np.ones_like(volume, dtype=bool)
    occupancy = np.array([[[0.0]], [[0.2]], [[0.0]]], dtype=np.float32)

    plain = valid_projection(volume, valid, 'valid_zmean')
    fused, details = thickness_fused_valid_zmean(volume, valid, occupancy,
                                                 dz_m=5.0)

    assert np.isclose(plain[0, 0], (0.1 + 0.9 + 0.4) / 3)
    assert fused[0, 0] > plain[0, 0]
    assert np.isclose(fused[0, 0], 0.8 * plain[0, 0] + 0.2 * 0.9)
    assert details['thickness_fusion'] is True
    assert details['thickness_fusion_version'] == 'physical_thickness_v2'
    assert details['thickness_weighted_columns'] == 1
    fallback, fallback_details = thickness_fused_valid_zmean(volume, valid)
    assert np.allclose(fallback, plain)
    assert fallback_details['thickness_fusion'] is False


def test_thickness_fused_mean_does_not_fill_invalid_columns():
    volume = np.array([[[0.8, np.nan]], [[0.2, np.nan]]], dtype=np.float32)
    valid = np.array([[[True, False]], [[True, False]]])
    occupancy = np.ones_like(volume)

    projected, _ = thickness_fused_valid_zmean(volume, valid, occupancy,
                                               dz_m=5.0)

    assert np.isfinite(projected[0, 0])
    assert np.isnan(projected[0, 1])


def test_physical_thickness_fusion_is_stable_across_z_resolutions():
    coarse = np.array([0.1, 0.9, 0.2], dtype=np.float32)[:, None, None]
    fine = np.repeat(coarse, 2, axis=0)
    coarse_occupancy = np.array([0, 0.2, 0], dtype=np.float32)[:, None, None]
    fine_occupancy = np.repeat(coarse_occupancy, 2, axis=0)

    coarse_result, coarse_meta = thickness_fused_valid_zmean(
        coarse, np.ones_like(coarse, bool), coarse_occupancy, dz_m=5.0)
    fine_result, fine_meta = thickness_fused_valid_zmean(
        fine, np.ones_like(fine, bool), fine_occupancy, dz_m=2.5)

    assert np.allclose(coarse_result, fine_result)
    assert coarse_meta['predicted_thickness_max_m'] == pytest.approx(1.0)
    assert fine_meta['predicted_thickness_max_m'] == pytest.approx(1.0)


def test_physical_thickness_fusion_rejects_unknown_layer_thickness():
    volume = np.ones((2, 1, 1), dtype=np.float32)
    with pytest.raises(ValueError, match='dz_m'):
        thickness_fused_valid_zmean(volume, np.ones_like(volume, bool), volume)


def test_connectivity_distinguishes_face_edge_and_corner_touching():
    assert connectivity_structure(6).sum() == 7
    assert connectivity_structure(18).sum() == 19
    assert connectivity_structure(26).sum() == 27
    volume = np.zeros((3, 3, 3), dtype=np.float32)
    volume[0, 0, 0] = volume[1, 1, 1] = .8
    valid = np.ones_like(volume, dtype=bool)
    _, summary = component_report(volume, valid, (1, 1, 1), thresholds=(.6,))
    by_conn = summary.set_index('connectivity')['n_components'].to_dict()
    assert by_conn[6] == 2
    assert by_conn[18] == 2
    assert by_conn[26] == 1


def test_boundary_report_uses_physical_valid_boundary():
    probability = np.full((3, 5, 5), .2, dtype=np.float32)
    probability[:, 0, :] = .8
    valid = np.ones_like(probability, dtype=bool)
    report, distance = boundary_probability_report(
        probability, valid, spacing=(50, 50, 5))
    assert distance[1, 0, :].max() <= 10.0
    assert report.n_valid.sum() == valid.sum()
    populated = report[report.n_valid > 0]
    assert np.isclose(populated.iloc[0].prob_mean, .32)


def test_component_constrained_projection_is_prediction_only_and_six_neighbour():
    probability = np.zeros((3, 3, 3), dtype=np.float32)
    # Eight face-connected voxels form retained component 1.
    probability[0:2, 0:2, 0:2] = .7
    # A corner-touching high voxel stays a rejected one-voxel component in 6N.
    probability[2, 2, 2] = .95
    valid = np.ones_like(probability, dtype=bool)
    result = component_constrained_max_projection(
        probability, valid, (10, 10, 5), depth_coords=[100, 90, 80])
    table = result['component_table']
    assert table.retained.sum() == 1
    assert set(table.rejection_reason.dropna()) >= {'', 'below_min_component_voxels'}
    assert result['source_component_id'][0, 0] == 1
    assert result['constrained_max'][0, 0] == np.float32(.7)
    assert result['source_component_id'][2, 2] == 0
    assert np.isnan(result['peak_depth_m'][2, 2])
    assert result['provenance']['uses_targets'] is False


def test_component_projection_fails_closed_for_support_filter_without_mask():
    probability = np.full((2, 2, 2), .7, dtype=np.float32)
    valid = np.ones_like(probability, dtype=bool)
    try:
        component_constrained_max_projection(
            probability, valid, (1, 1, 1),
            config={'min_drillhole_support': 1})
    except ValueError as exc:
        assert 'support mask' in str(exc)
    else:
        raise AssertionError('support filter must not silently use target labels')


def test_positive_patch_sampling_keeps_boundary_positive_inside_patch():
    geo = np.zeros((1, 8, 8, 8), dtype=np.float32)
    target = np.zeros((8, 8, 8), dtype=np.float32)
    target[-1, -1, -1] = 1.0
    dataset = VoxelPatchDataset(
        geo, target, patch_sizes=[(4, 4, 4)], n_samples=2,
        valid_mask=np.ones_like(target, dtype=bool), enable_noise=False,
        pos_center_prob=1.0, neg_ring_prob=0.0)
    assert any(np.array_equal(row, [7, 7, 7]) for row in dataset._pos_locations)
    for _ in range(10):
        d0, h0, w0, _ = dataset._sample_patch_location()
        assert d0 <= 7 < d0 + 4
        assert h0 <= 7 < h0 + 4
        assert w0 <= 7 < w0 + 4
