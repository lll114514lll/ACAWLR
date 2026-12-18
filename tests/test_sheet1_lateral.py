import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import label

from ACAWLR.geo_modeling.stratiform_mask import build_stratiform_geo_mask
from ACAWLR.geo_modeling.connectivity_audit import audit_hole_connectivity
from ACAWLR.geo_modeling.sheet1_evidence import rasterize_sheet1_nonmineralized


def inputs():
    meta = {'x_coords': np.arange(20) * 50., 'y_coords': np.arange(8) * 50.,
            'z_coords': np.arange(40) * 5., 'spacing': [50., 50., 5.]}
    layers = np.zeros((40, 8, 20), dtype=int)
    layers[10:12, 1:7, 8:18] = 1
    observed = np.zeros_like(layers, dtype=bool)
    observed[10:12, 3, [2, 5, 10]] = True
    return meta, layers, observed


def build(layers, observed, meta, **kwargs):
    settings = dict(observed_lateral_max_m=600., observed_lateral_width_m=50.,
                    observed_lateral_vertical_m=30., z_buffer_m=0.)
    settings.update(kwargs)
    return build_stratiform_geo_mask(layers, observed, meta, **settings)


def test_observed_edge_holes_join_through_bounded_same_layer_corridors():
    meta, layers, observed = inputs()
    original = layers.copy()
    result = build(layers, observed, meta)
    components, _ = label(result['mask'].any(axis=0), np.ones((3, 3)))
    assert components[3, 2] == components[3, 10] != 0
    assert result['mask'][10:12, 3, 2].all()
    assert not result['mask'][:, :, :2].any()
    assert not result['mask'][15:].any()
    assert result['details']['observed_lateral_connection']['added_voxels'] > 0
    assert all(link['corridor_profile'] == 'rounded_taper_0.45_to_1.0_to_0.45'
               for link in result['details']['observed_lateral_connection']['links'])
    assert not result['details']['observed_lateral_connection']['uses_prediction_or_prior']
    assert np.isfinite(result['centre_z_m'][result['mask'].any(axis=0)]).all()
    np.testing.assert_array_equal(layers, original)


def test_area1_policy_connects_western_mineralized_controls_not_barren_control():
    from ACAWLR.geo_modeling.mask_policy import (
        resolve_interpretation_mask_policy, stratiform_mask_kwargs,
    )
    from ACAWLR.voxel_output_contract import interpretation_domains

    meta = {'x_coords': np.arange(42) * 50., 'y_coords': np.arange(16) * 50.,
            'z_coords': np.arange(40) * 5., 'spacing': [50., 50., 5.]}
    layers = np.zeros((40, 16, 42), dtype=int)
    layers[10:12, 3:13, 32:40] = 1
    observed = np.zeros_like(layers, dtype=bool)
    observed[10:12, 6, [2, 17, 33]] = True
    observed[10:12, 10, 17] = True
    negative = np.zeros_like(observed)
    negative[:, 15, 17] = True
    controls = np.zeros(layers.shape[1:], dtype=bool)
    controls[6, [2, 17, 33]] = True
    controls[[10, 15], 17] = True
    meta['interpretation_control_columns'] = controls
    meta['padding_mask'] = np.zeros_like(observed)
    meta['padding_mask'][:, :, -1] = True
    policy = resolve_interpretation_mask_policy(1, meta)
    result = build_stratiform_geo_mask(
        layers, observed, meta, observed_negative_mask=negative,
        **stratiform_mask_kwargs(policy))
    probability = np.full(layers.shape, .4)
    interpreted = interpretation_domains(probability, meta, result['mask'],
                                         policy['boundary_m'], controls)['geology']
    components, _ = label(interpreted.any(axis=0), np.ones((3, 3)))
    main_component = components[6, 33]
    assert main_component != 0
    assert components[6, 2] == components[6, 17] == components[10, 17] == main_component
    assert not interpreted[:, 15, 17].any()
    assert not (interpreted & meta['padding_mask']).any()
    assert not (interpreted & negative).any()
    assert not (interpreted & (probability >= .5)).any()
    assert result['details']['observed_lateral_connection']['added_voxels'] > 0
    assert not policy['affects_training_labels']
    np.testing.assert_array_equal(probability, .4)


def test_beyond_support_is_not_force_connected():
    meta, layers, observed = inputs()
    result = build(layers, observed, meta, observed_lateral_max_m=100.)
    assert result['details']['observed_lateral_connection']['added_voxels'] == 0
    assert result['mask'][10, 3, 2]
    assert not result['mask'][:, 3, 3:5].any()


def test_different_layer_nearby_hole_does_not_shorten_western_same_layer_support():
    meta = {'x_coords': np.arange(42)*50., 'y_coords': np.arange(9)*50.,
            'z_coords': np.arange(60)*5., 'spacing': [50., 50., 5.]}
    layers = np.zeros((60, 9, 42), int)
    layers[40:42, 2:7, 34:40] = 1
    layers[10:12, 2:7, 17:20] = 2
    observed = np.zeros_like(layers, bool)
    observed[40:42, 4, [2, 4, 34, 36]] = True
    observed[10:12, 4, 18] = True
    old = build(layers, observed, meta, observed_lateral_max_m=1000.)
    old_components, _ = label(old['mask'], np.ones((3, 3, 3)))
    assert old_components[40, 4, 2] != old_components[40, 4, 34]
    new = build(layers, observed, meta, observed_lateral_max_m=1800.)
    components, _ = label(new['mask'], np.ones((3, 3, 3)))
    assert components[40, 4, 2] == components[40, 4, 34] != 0
    assert components[10, 4, 18] != components[40, 4, 2]
    assert not new['mask'][15:35].any()
    assert any(link['distance_m'] > 1000. for link in new['details']['observed_lateral_connection']['links'])
    assert all(link['distance_m'] <= 1800. for link in new['details']['observed_lateral_connection']['links'])


def test_no_corridor_from_one_unsupported_observed_hole():
    meta, layers, observed = inputs()
    observed[:, :, 5:] = False
    result = build(layers, observed, meta)
    assert result['details']['observed_lateral_connection']['status'] == 'insufficient_independent_columns'
    assert not result['inferred_lateral_mask'].any()


def test_distinct_vertical_layers_remain_separate():
    meta, layers, observed = inputs()
    layers[25:27, 1:7, 8:18] = 2
    observed[25:27, 3, [2, 5, 10]] = True
    result = build(layers, observed, meta)
    assert result['mask'][10, 3, 4] and result['mask'][25, 3, 4]
    assert not result['mask'][15:22, :, :8].any()
    assert result['details']['preserves_vertical_gaps']


@pytest.mark.parametrize('restriction', ['negative', 'padding', 'domain'])
def test_new_corridors_respect_negative_observations_and_grid_limits(restriction):
    meta, layers, observed = inputs()
    blocked = np.zeros_like(observed)
    blocked[:, :, 4] = True
    settings = {}
    if restriction == 'negative':
        settings['observed_negative_mask'] = blocked
    elif restriction == 'padding':
        meta['padding_mask'] = blocked
    else:
        meta['inference_domain_mask'] = ~blocked
    result = build(layers, observed, meta, **settings)
    assert not result['inferred_lateral_mask'][:, :, 4].any()
    components, _ = label(result['mask'].any(axis=0), np.ones((3, 3)))
    assert components[3, 2] != components[3, 10]
    assert result['mask'][10, 3, 2]


def test_large_slope_does_not_connect_unrelated_runs():
    meta, layers, observed = inputs()
    observed[:, 3, 2] = False
    observed[3:5, 3, 2] = True
    result = build(layers, observed, meta, observed_lateral_vertical_m=60.,
                   observed_lateral_slope=.01)
    components, _ = label(result['mask'].any(axis=0), np.ones((3, 3)))
    assert components[3, 2] != components[3, 10]


def test_thin_sloping_corridor_has_actual_three_dimensional_connectivity():
    meta, layers, observed = inputs()
    observed[:, 3, 2] = False
    observed[4:5, 3, 2] = True
    observed[:, 3, 5] = False
    observed[7:8, 3, 5] = True
    result = build(layers, observed, meta, observed_lateral_vertical_m=40.)
    components, _ = label(result['mask'], np.ones((3, 3, 3)))
    assert components[4, 3, 2] == components[10, 3, 10] != 0
    assert all(link['connectivity_check'] == 'three_dimensional_26_neighbors'
               for link in result['details']['observed_lateral_connection']['links'])


def test_outer_observation_uses_compatible_peer_without_unbounded_core_extrapolation():
    meta, layers, observed = inputs()
    observed[:, 3, 2] = False
    observed[19:20, 3, 2] = True
    observed[:, 3, 5] = False
    observed[15:16, 3, 5] = True
    result = build(layers, observed, meta, observed_lateral_vertical_m=30.)
    components, _ = label(result['mask'].any(axis=0), np.ones((3, 3)))
    assert components[3, 2] == components[3, 10] != 0
    assert any(node['layer_assignment'] == 'compatible_observed_peer_chain'
               for node in result['details']['observed_lateral_connection']['matched_observed_runs'])


def test_connectivity_audit_distinguishes_coverage_from_threshold_connectivity():
    meta, layers, observed = inputs()
    result = build(layers, observed, meta)
    probability = np.full(layers.shape, .4)
    probability[:, :, 8:] = .8
    original = probability.copy()
    holes = pd.DataFrame({'hole_id': ['edge', 'main'], 'x': [100., 500.], 'y': [150., 150.]})
    table, summary = audit_hole_connectivity(probability, meta, result['mask'], holes)
    assert summary[0]['holes_in_largest_xy_component'] == 2
    at_threshold = table[table.threshold.eq(.5)].set_index('hole_id')
    assert at_threshold.loc['edge', 'status'] == 'no_geology_or_below_threshold'
    assert at_threshold.loc['edge', 'geology_max_probability'] == .4
    assert at_threshold.loc['main', 'in_largest_xy_component']
    np.testing.assert_array_equal(probability, original)


def test_negative_raster_never_converts_missing_mineralization_to_negative():
    meta, _, _ = inputs()
    frame = pd.DataFrame({'hole_id': ['negative', 'missing', 'positive'],
                          'mining_area': [1] * 3, 'x': [100., 250., 500.], 'y': [150.] * 3,
                          'elevation': [100.] * 3, 'depth_from': [45.] * 3,
                          'depth_to': [50.] * 3, 'mineralized': [0., np.nan, .5]})
    negative = rasterize_sheet1_nonmineralized(frame, meta, 1)
    assert negative[:, 3, 2].any()
    assert not negative[:, 3, 5].any()
    assert not negative[:, 3, 10].any()


@pytest.mark.parametrize('setting', [dict(observed_lateral_max_m=-1.),
                                    dict(observed_lateral_width_m=0.),
                                    dict(observed_lateral_vertical_m=np.nan),
                                    dict(observed_lateral_slope=0.)])
def test_invalid_corridor_parameters_are_rejected(setting):
    meta, layers, observed = inputs()
    with pytest.raises(ValueError):
        build(layers, observed, meta, **setting)
