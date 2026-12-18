import numpy as np
import pytest
from scipy.ndimage import label

from ACAWLR.voxel_output_contract import interpretation_domains, masked_max_projection


def edge_inputs():
    probability = np.full((3, 9, 10), .55)
    geology = np.zeros(probability.shape, dtype=bool)
    geology[1, 4, 6:10] = True
    controls = np.zeros(probability.shape[1:], dtype=bool)
    controls[4, 9] = True
    meta = {'spacing': (50., 50., 5.)}
    return probability, meta, geology, controls


def test_boundary_hole_retains_existing_short_3d_connection_without_promoting_probability():
    probability, meta, geology, controls = edge_inputs()
    before = probability.copy()
    domains = interpretation_domains(probability, meta, geology, 100., controls)
    assert domains['boundary_control_connections'].sum() == 1
    assert domains['boundary_control_connections'][1, 4, 8]
    assert not domains['boundary_removed'][1, 4, 8]
    assert domains['boundary_removed'][0, 4, 8]
    assert label(domains['geology'], np.ones((3, 3, 3)))[1] == 1
    assert not (domains['geology'] & ~geology).any()
    assert not (masked_max_projection(probability, domains['geology']) >= .6).any()
    np.testing.assert_array_equal(probability, before)


def test_boundary_without_controls_does_not_restore_other_edge_geology():
    probability, meta, geology, controls = edge_inputs()
    controls[:] = False
    domains = interpretation_domains(probability, meta, geology, 100., controls)
    assert not domains['boundary_control_connections'].any()
    assert not domains['geology'][:, :, 8:].any()


def test_existing_different_layers_are_not_joined_by_xy_overlap():
    probability, meta, geology, controls = edge_inputs()
    geology[:] = False
    geology[0, 4, 8:10] = True
    geology[2, 4, 6:9] = True
    domains = interpretation_domains(probability, meta, geology, 100., controls)
    assert not domains['boundary_control_connections'].any()
    assert not domains['geology'][:, :, 8].any()
    assert domains['geology'][0, 4, 9]
    assert not domains['geology'][1].any()


@pytest.mark.parametrize('excluded', ['padding_mask', 'inference_domain_mask', 'nan'])
def test_connection_cannot_cross_excluded_prediction_voxels(excluded):
    probability, meta, geology, controls = edge_inputs()
    if excluded == 'nan':
        probability[:, :, 8] = np.nan
    else:
        mask = np.zeros_like(geology)
        mask[:, :, 8] = True
        meta[excluded] = ~mask if excluded == 'inference_domain_mask' else mask
    domains = interpretation_domains(probability, meta, geology, 100., controls)
    assert not domains['boundary_control_connections'].any()
    assert not domains['geology'][:, :, 8].any()


def test_long_edge_detour_is_not_restored():
    probability = np.full((3, 12, 14), .8)
    geology = np.zeros_like(probability, dtype=bool)
    geology[1, 2, 10:14] = True
    geology[1, 2:7, 13] = True
    controls = np.zeros(probability.shape[1:], dtype=bool)
    controls[6, 13] = True
    domains = interpretation_domains(probability, {'spacing': (50., 50., 5.)},
                                     geology, 100., controls)
    assert not domains['boundary_control_connections'].any()
    assert domains['geology'][1, 6, 13]
    assert not domains['geology'][1, 2, 12]


def test_observation_controls_and_anisotropic_spacing_use_same_connection_rule():
    probability, meta, geology, controls = edge_inputs()
    meta['spacing'] = (40., 25., 5.)
    meta['classification_observation_mask'] = np.zeros_like(geology)
    meta['classification_observation_mask'][1] = controls
    domains = interpretation_domains(probability, meta, geology, 80.)
    assert domains['boundary_control_connections'][1, 4, 8]
    assert label(domains['geology'], np.ones((3, 3, 3)))[1] == 1
